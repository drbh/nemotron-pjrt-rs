use anyhow::Result;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, SyncSender},
    },
    time::{Duration, Instant},
};
const LIMITS: [f64; 12] = [
    0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1., 5., 30., 120.,
];
#[derive(Default)]
struct Histogram {
    counts: [u64; 12],
    count: u64,
    sum: f64,
}
#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub completed: AtomicU64,
    pub rejected: AtomicU64,
    pub timed_out: AtomicU64,
    pub cancelled: AtomicU64,
    pub failures: AtomicU64,
    pub batches: AtomicU64,
    pub tokens: AtomicU64,
    histograms: Mutex<BTreeMap<String, Histogram>>,
}
impl Metrics {
    pub fn observe(&self, name: &str, seconds: f64) {
        let mut all = self.histograms.lock().unwrap();
        let h = all.entry(name.into()).or_default();
        h.count += 1;
        h.sum += seconds;
        for (i, limit) in LIMITS.iter().enumerate() {
            if seconds <= *limit {
                h.counts[i] += 1;
            }
        }
    }
    pub fn render(&self) -> String {
        let mut s = String::new();
        for (name, counter) in [
            ("requests", &self.requests),
            ("completed", &self.completed),
            ("rejected", &self.rejected),
            ("timed_out", &self.timed_out),
            ("cancelled", &self.cancelled),
            ("failures", &self.failures),
            ("batches", &self.batches),
            ("tokens", &self.tokens),
        ] {
            s.push_str(&format!(
                "# TYPE nemotron_{name}_total counter\nnemotron_{name}_total {}\n",
                counter.load(Ordering::Relaxed)
            ));
        }
        for (name, h) in self.histograms.lock().unwrap().iter() {
            let name = format!("nemotron_{name}_seconds");
            s.push_str(&format!("# TYPE {name} histogram\n"));
            for (i, limit) in LIMITS.iter().enumerate() {
                s.push_str(&format!(
                    "{name}_bucket{{le=\"{limit}\"}} {}\n",
                    h.counts[i]
                ));
            }
            s.push_str(&format!(
                "{name}_bucket{{le=\"+Inf\"}} {}\n{name}_count {}\n{name}_sum {}\n",
                h.count, h.count, h.sum
            ));
        }
        s
    }
}
enum Message {
    Event(Value),
    Flush(mpsc::Sender<bool>),
}
#[derive(Clone)]
pub struct Trace {
    tx: Option<SyncSender<Message>>,
    origin: Instant,
    pub dropped: Arc<AtomicU64>,
    pub errors: Arc<AtomicU64>,
}
impl Trace {
    pub fn open(path: Option<PathBuf>, max_bytes: u64, max_files: usize) -> Result<Self> {
        let dropped = Arc::new(AtomicU64::new(0));
        let errors = Arc::new(AtomicU64::new(0));
        let origin = Instant::now();
        let Some(path) = path else {
            return Ok(Self {
                tx: None,
                origin,
                dropped,
                errors,
            });
        };
        anyhow::ensure!(
            max_bytes >= 1024 && max_files > 0,
            "invalid trace retention"
        );
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let (tx, rx) = mpsc::sync_channel::<Message>(8192);
        let errs = errors.clone();
        std::thread::Builder::new()
            .name("trace-writer".into())
            .spawn(move || {
                let mut file = file;
                let mut size = file.metadata().map(|m| m.len()).unwrap_or(0);
                while let Ok(message) = rx.recv() {
                    let event = match message {
                        Message::Event(event) => event,
                        Message::Flush(reply) => {
                            let _ = reply.send(file.flush().is_ok());
                            continue;
                        }
                    };
                    let result = (|| -> std::io::Result<()> {
                        let mut bytes = serde_json::to_vec(&event)?;
                        bytes.push(b'\n');
                        if size + bytes.len() as u64 > max_bytes {
                            file.flush()?;
                            for n in (1..max_files).rev() {
                                let old = PathBuf::from(format!("{}.{}", path.display(), n));
                                if old.exists() {
                                    fs::rename(old, format!("{}.{}", path.display(), n + 1))?;
                                }
                            }
                            fs::rename(&path, format!("{}.1", path.display()))?;
                            file = OpenOptions::new().create(true).append(true).open(&path)?;
                            size = 0;
                        }
                        file.write_all(&bytes)?;
                        size += bytes.len() as u64;
                        Ok(())
                    })();
                    if result.is_err() {
                        errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let _ = file.flush();
            })?;
        Ok(Self {
            tx: Some(tx),
            origin,
            dropped,
            errors,
        })
    }
    pub fn flush(&self, timeout: Duration) -> bool {
        let Some(tx) = &self.tx else {
            return true;
        };
        let (reply, done) = mpsc::channel();
        tx.try_send(Message::Flush(reply)).is_ok() && done.recv_timeout(timeout).unwrap_or(false)
    }
    pub fn record(
        &self,
        name: &str,
        track: String,
        start: Instant,
        duration: Duration,
        args: Value,
    ) {
        if let Some(tx) = &self.tx {
            let event = json!({"name":name,"cat":"nemotron-pjrt","ph":"X","pid":std::process::id(),"tid":track,"ts":start.saturating_duration_since(self.origin).as_micros() as u64,"dur":duration.as_micros() as u64,"args":args});
            if tx.try_send(Message::Event(event)).is_err() {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
