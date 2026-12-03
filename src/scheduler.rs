use crate::{
    runtime::{Engine, Output, Shape},
    telemetry::{Metrics, Trace},
};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU8, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, oneshot};
pub const STARTING: u8 = 0;
pub const READY: u8 = 1;
pub const DRAINING: u8 = 2;
pub const FAILED: u8 = 3;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Query,
    Passage,
}
pub struct Reply {
    pub vectors: Vec<Vec<f32>>,
    pub queue_ms: f64,
    pub compute_ms: f64,
    pub batches: Vec<u64>,
}
#[derive(Debug, Clone)]
pub enum Failure {
    Deadline,
    Unavailable,
}
pub struct Job {
    pub id: u64,
    pub rows: Vec<Vec<u32>>,
    pub kind: Kind,
    pub deadline: Instant,
    pub enqueued: Instant,
    pub reply: oneshot::Sender<std::result::Result<Reply, Failure>>,
    pub _permit: Option<OwnedSemaphorePermit>,
    next: usize,
    out: Vec<Vec<f32>>,
    costs: Vec<f64>,
    last_finished: Instant,
    queue_ms: f64,
    compute_ms: f64,
    batches: Vec<u64>,
}
impl Job {
    pub fn new(
        id: u64,
        rows: Vec<Vec<u32>>,
        kind: Kind,
        deadline: Instant,
        reply: oneshot::Sender<std::result::Result<Reply, Failure>>,
        permit: OwnedSemaphorePermit,
    ) -> Self {
        let now = Instant::now();
        let count = rows.len();
        Self {
            id,
            rows,
            kind,
            deadline,
            enqueued: now,
            reply,
            _permit: Some(permit),
            next: 0,
            out: vec![Vec::new(); count],
            costs: Vec::new(),
            last_finished: now,
            queue_ms: 0.,
            compute_ms: 0.,
            batches: Vec::new(),
        }
    }
}
pub struct Queue {
    pending: VecDeque<Job>,
    pub reserved_ms: f64,
    pub tokens: usize,
    pub active: Option<Instant>,
    pub costs: BTreeMap<usize, f64>,
    pub shapes: Vec<Shape>,
    pub failed: Option<String>,
}
pub struct Shared {
    pub state: AtomicU8,
    pub queue: Mutex<Queue>,
    pub wake: Condvar,
    pub metrics: Metrics,
    pub trace: Trace,
    pub started: Instant,
}
#[derive(Clone, Copy)]
pub struct Config {
    pub max_tokens: usize,
    pub max_batch_tokens: usize,
    pub query_budget_ms: f64,
    pub document_budget_ms: f64,
    pub batch_delay: Duration,
}
impl Shared {
    pub fn new(trace: Trace) -> Self {
        Self {
            state: AtomicU8::new(STARTING),
            queue: Mutex::new(Queue {
                pending: VecDeque::new(),
                reserved_ms: 0.,
                tokens: 0,
                active: None,
                costs: BTreeMap::new(),
                shapes: Vec::new(),
                failed: None,
            }),
            wake: Condvar::new(),
            metrics: Metrics::default(),
            trace,
            started: Instant::now(),
        }
    }
    pub fn admit(&self, mut job: Job, cfg: Config) -> std::result::Result<(), &'static str> {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if self.state.load(Ordering::Acquire) != READY {
            return Err("worker unavailable");
        }
        for row in &job.rows {
            let bucket = q
                .costs
                .range(row.len()..)
                .next()
                .ok_or("unsupported length")?;
            job.costs.push(*bucket.1);
        }
        let cost: f64 = job.costs.iter().sum();
        let tokens: usize = job.rows.iter().map(Vec::len).sum();
        let budget = match job.kind {
            Kind::Query => cfg.query_budget_ms,
            Kind::Passage => cfg.document_budget_ms,
        };
        if q.tokens + tokens > cfg.max_tokens {
            return Err("outstanding token limit");
        }
        if q.reserved_ms + cost > budget
            || q.reserved_ms + cost
                > job
                    .deadline
                    .saturating_duration_since(Instant::now())
                    .as_secs_f64()
                    * 1000.
        {
            return Err("estimated completion exceeds budget");
        }
        q.reserved_ms += cost;
        q.tokens += tokens;
        q.pending.push_back(job);
        self.wake.notify_one();
        Ok(())
    }
    pub fn drain(&self) {
        let _q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if self.state.load(Ordering::Acquire) != FAILED {
            self.state.store(DRAINING, Ordering::Release);
        }
        self.wake.notify_all();
    }
    pub fn fail(&self, error: String) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.failed = Some(error);
        self.state.store(FAILED, Ordering::Release);
        while let Some(job) = q.pending.pop_front() {
            let _ = job.reply.send(Err(Failure::Unavailable));
        }
        q.reserved_ms = 0.;
        q.tokens = 0;
        self.wake.notify_all();
    }
}
pub trait Backend {
    fn forward(&mut self, shape: Shape, rows: &[Vec<u32>]) -> Result<Output>;
}
impl Backend for Engine {
    fn forward(&mut self, shape: Shape, rows: &[Vec<u32>]) -> Result<Output> {
        Engine::forward(self, shape, rows)
    }
}
fn bucket(shapes: &[Shape], length: usize) -> usize {
    shapes
        .iter()
        .filter(|s| s.tokens >= length)
        .map(|s| s.tokens)
        .min()
        .expect("admitted length")
}
fn prune(q: &mut Queue, shared: &Shared) {
    let mut retained = VecDeque::new();
    while let Some(job) = q.pending.pop_front() {
        if job.reply.is_closed() || Instant::now() >= job.deadline {
            q.reserved_ms = (q.reserved_ms - job.costs[job.next..].iter().sum::<f64>()).max(0.);
            q.tokens -= job.rows[job.next..].iter().map(Vec::len).sum::<usize>();
            if job.reply.is_closed() {
                shared.trace.record(
                    "queue.cancelled",
                    format!("request-{}", job.id),
                    job.enqueued,
                    job.enqueued.elapsed(),
                    json!({"request_id":job.id}),
                );
            } else {
                let _ = job.reply.send(Err(Failure::Deadline));
            }
        } else {
            retained.push_back(job);
        }
    }
    q.pending = retained;
}
pub fn worker<B: Backend>(backend: &mut B, shared: Arc<Shared>, cfg: Config) -> Result<()> {
    let mut streak = 0;
    let mut batch_id = 0;
    loop {
        let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        prune(&mut q, &shared);
        if shared.state.load(Ordering::Acquire) == FAILED {
            return Ok(());
        }
        if q.pending.is_empty() {
            if shared.state.load(Ordering::Acquire) == DRAINING {
                return Ok(());
            }
            drop(
                shared
                    .wake
                    .wait_timeout(q, Duration::from_millis(100))
                    .unwrap(),
            );
            continue;
        }
        if shared.state.load(Ordering::Acquire) == READY
            && let Some(delay) = cfg.batch_delay.checked_sub(q.pending[0].enqueued.elapsed())
        {
            drop(shared.wake.wait_timeout(q, delay).unwrap());
            continue;
        }
        let has_docs = q.pending.iter().any(|j| j.kind == Kind::Passage);
        let kind = if (streak >= 8 && has_docs) || !q.pending.iter().any(|j| j.kind == Kind::Query)
        {
            Kind::Passage
        } else {
            Kind::Query
        };
        if kind == Kind::Query {
            streak += 1;
        } else {
            streak = 0;
        }
        let first = q.pending.iter().position(|j| j.kind == kind).unwrap();
        let length = bucket(
            &q.shapes,
            q.pending[first].rows[q.pending[first].next].len(),
        );
        let max_batch = q
            .shapes
            .iter()
            .filter(|s| {
                s.tokens == length && (s.batch == 1 || s.batch * s.tokens <= cfg.max_batch_tokens)
            })
            .map(|s| s.batch)
            .max()
            .unwrap();
        let mut active = Vec::new();
        let mut rows = Vec::new();
        let mut targets = Vec::new();
        while rows.len() < max_batch {
            let Some(index) = q
                .pending
                .iter()
                .position(|j| j.kind == kind && bucket(&q.shapes, j.rows[j.next].len()) == length)
            else {
                break;
            };
            let mut job = q.pending.remove(index).unwrap();
            let wi = active.len();
            while job.next < job.rows.len()
                && rows.len() < max_batch
                && bucket(&q.shapes, job.rows[job.next].len()) == length
            {
                targets.push((wi, job.next));
                rows.push(job.rows[job.next].clone());
                job.next += 1;
            }
            active.push(job);
        }
        let shape = *q
            .shapes
            .iter()
            .filter(|s| s.tokens == length && s.batch >= rows.len())
            .min_by_key(|s| s.batch)
            .unwrap();
        let at = Instant::now();
        q.active = Some(at);
        drop(q);
        batch_id += 1;
        for job in &mut active {
            let wait = at.saturating_duration_since(job.last_finished);
            job.queue_ms += wait.as_secs_f64() * 1000.;
            shared.metrics.observe("queue", wait.as_secs_f64());
            shared.trace.record(
                "request.queue",
                format!("request-{}", job.id),
                job.last_finished,
                wait,
                json!({"request_id":job.id,"batch_id":batch_id}),
            );
            job.batches.push(batch_id);
        }
        let result = backend.forward(shape, &rows);
        let elapsed = at.elapsed();
        shared.metrics.batches.fetch_add(1, Ordering::Relaxed);
        shared.metrics.observe("batch", elapsed.as_secs_f64());
        let ids: Vec<_> = active.iter().map(|j| j.id).collect();
        if let Ok(output) = &result {
            for phase in &output.phases {
                shared.trace.record(
                    phase.name,
                    "inference".into(),
                    phase.at,
                    phase.duration,
                    json!({"batch_id":batch_id,"request_ids":ids}),
                );
            }
            shared
                .metrics
                .observe("upload", output.timings.upload_ms / 1000.);
            shared
                .metrics
                .observe("execute", output.timings.execute_ms / 1000.);
            shared
                .metrics
                .observe("download_normalize", output.timings.download_ms / 1000.);
        }

        shared.trace.record("batch.total","inference".into(),at,elapsed,json!({"batch_id":batch_id,"request_ids":ids,"actual_batch":rows.len(),"executed_batch":shape.batch,"executed_tokens":shape.tokens,"actual_tokens":rows.iter().map(Vec::len).sum::<usize>(),"timings":result.as_ref().ok().map(|r|r.timings),"success":result.is_ok()}));
        let mut q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.active = None;
        match result {
            Ok(output) => {
                ensure!(
                    output.vectors.len() == targets.len(),
                    "backend returned wrong rows"
                );
                for ((wi, si), vector) in targets.into_iter().zip(output.vectors) {
                    q.reserved_ms = (q.reserved_ms - active[wi].costs[si]).max(0.);
                    q.tokens -= active[wi].rows[si].len();
                    shared
                        .metrics
                        .tokens
                        .fetch_add(active[wi].rows[si].len() as u64, Ordering::Relaxed);
                    active[wi].out[si] = vector;
                }
                for mut job in active {
                    job.compute_ms += elapsed.as_secs_f64() * 1000.;
                    job.last_finished = Instant::now();
                    if job.next == job.rows.len() {
                        let reply = if Instant::now() >= job.deadline {
                            Err(Failure::Deadline)
                        } else {
                            Ok(Reply {
                                vectors: job.out,
                                queue_ms: job.queue_ms,
                                compute_ms: job.compute_ms,
                                batches: job.batches,
                            })
                        };
                        let _ = job.reply.send(reply);
                    } else {
                        q.pending.push_back(job);
                    }
                }
            }
            Err(error) => {
                for job in active {
                    let _ = job.reply.send(Err(Failure::Unavailable));
                }
                drop(q);
                return Err(error);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::Timings;
    use tokio::sync::Semaphore;
    struct Fake {
        calls: Vec<(Shape, Vec<Vec<u32>>)>,
        fail: bool,
    }
    impl Backend for Fake {
        fn forward(&mut self, shape: Shape, rows: &[Vec<u32>]) -> Result<Output> {
            self.calls.push((shape, rows.to_vec()));
            ensure!(!self.fail, "injected backend failure");
            Ok(Output {
                phases: Vec::new(),
                vectors: rows.iter().map(|r| vec![r[0] as f32, 1.]).collect(),
                timings: Timings::default(),
            })
        }
    }
    fn setup() -> (Arc<Shared>, Config) {
        let shared = Arc::new(Shared::new(Trace::open(None, 1024, 1).unwrap()));
        {
            let mut q = shared.queue.lock().unwrap();
            q.costs = BTreeMap::from([(8, 1.), (16, 2.)]);
            q.shapes = vec![
                Shape {
                    tokens: 8,
                    batch: 1,
                },
                Shape {
                    tokens: 8,
                    batch: 2,
                },
                Shape {
                    tokens: 8,
                    batch: 4,
                },
                Shape {
                    tokens: 16,
                    batch: 1,
                },
            ];
        }
        shared.state.store(READY, Ordering::Release);
        (
            shared,
            Config {
                max_tokens: 1024,
                max_batch_tokens: 32,
                query_budget_ms: 1000.,
                document_budget_ms: 1000.,
                batch_delay: Duration::ZERO,
            },
        )
    }
    fn job(
        id: u64,
        rows: Vec<Vec<u32>>,
        kind: Kind,
    ) -> (Job, oneshot::Receiver<std::result::Result<Reply, Failure>>) {
        let (tx, rx) = oneshot::channel();
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        (
            Job::new(
                id,
                rows,
                kind,
                Instant::now() + Duration::from_secs(10),
                tx,
                permit,
            ),
            rx,
        )
    }
    #[test]
    fn batches_different_lengths_and_preserves_multi_input_order() {
        let (shared, cfg) = setup();
        let (a, mut ar) = job(1, vec![vec![3; 3], vec![9; 9], vec![5; 5]], Kind::Query);
        let (b, mut br) = job(2, vec![vec![7; 7]], Kind::Query);
        shared.admit(a, cfg).unwrap();
        shared.admit(b, cfg).unwrap();
        shared.drain();
        let mut fake = Fake {
            calls: Vec::new(),
            fail: false,
        };
        worker(&mut fake, shared.clone(), cfg).unwrap();
        let a = ar.try_recv().unwrap().unwrap();
        assert_eq!(a.vectors, vec![vec![3., 1.], vec![9., 1.], vec![5., 1.]]);
        assert_eq!(br.try_recv().unwrap().unwrap().vectors, vec![vec![7., 1.]]);
        assert!(fake.calls.iter().any(|(shape, rows)| shape.tokens == 8
            && rows.len() == 2
            && rows[0].len() != rows[1].len()));
        let q = shared.queue.lock().unwrap();
        assert_eq!(q.tokens, 0);
        assert_eq!(q.reserved_ms, 0.);
    }
    #[test]
    fn query_stream_cannot_starve_documents() {
        let (shared, cfg) = setup();
        shared.queue.lock().unwrap().shapes = vec![Shape {
            tokens: 8,
            batch: 1,
        }];
        let mut replies = Vec::new();
        for id in 1..=20 {
            let (j, r) = job(id, vec![vec![id as u32]], Kind::Query);
            shared.admit(j, cfg).unwrap();
            replies.push(r);
        }
        let (j, r) = job(99, vec![vec![99]], Kind::Passage);
        shared.admit(j, cfg).unwrap();
        replies.push(r);
        shared.drain();
        let mut fake = Fake {
            calls: Vec::new(),
            fail: false,
        };
        worker(&mut fake, shared, cfg).unwrap();
        assert_eq!(
            fake.calls.iter().position(|(_, rows)| rows[0][0] == 99),
            Some(8)
        );
    }
    #[test]
    fn admission_counts_active_work_and_rejects_without_leaking() {
        let (shared, mut cfg) = setup();
        cfg.query_budget_ms = 1.5;
        let (j, _r) = job(1, vec![vec![1; 4]], Kind::Query);
        shared.admit(j, cfg).unwrap();
        let (j, _r2) = job(2, vec![vec![2; 4]], Kind::Query);
        assert!(shared.admit(j, cfg).is_err());
        assert_eq!(shared.queue.lock().unwrap().tokens, 4);
        shared.fail("test".into());
        assert_eq!(shared.queue.lock().unwrap().tokens, 0);
        let (j, _r3) = job(3, vec![vec![3]], Kind::Query);
        assert!(shared.admit(j, cfg).is_err());
    }
    #[test]
    fn cancelled_and_expired_work_never_executes() {
        let (shared, cfg) = setup();
        let (j, r) = job(1, vec![vec![1; 4]], Kind::Query);
        shared.admit(j, cfg).unwrap();
        drop(r);
        let (mut j, mut r) = job(2, vec![vec![2; 4]], Kind::Query);
        j.deadline = Instant::now() + Duration::from_secs(10);
        shared.admit(j, cfg).unwrap();
        shared
            .queue
            .lock()
            .unwrap()
            .pending
            .back_mut()
            .unwrap()
            .deadline = Instant::now() - Duration::from_secs(1);
        shared.drain();
        let mut fake = Fake {
            calls: Vec::new(),
            fail: false,
        };
        worker(&mut fake, shared.clone(), cfg).unwrap();
        assert!(fake.calls.is_empty());
        assert!(matches!(r.try_recv().unwrap(), Err(Failure::Deadline)));
        assert_eq!(shared.queue.lock().unwrap().tokens, 0);
    }
    #[test]
    fn backend_failure_releases_current_and_pending_replies() {
        let (shared, cfg) = setup();
        let (j, mut r) = job(1, vec![vec![1; 4], vec![2; 9]], Kind::Query);
        shared.admit(j, cfg).unwrap();
        shared.drain();
        let mut fake = Fake {
            calls: Vec::new(),
            fail: true,
        };
        assert!(worker(&mut fake, shared.clone(), cfg).is_err());
        shared.fail("backend error".into());
        assert!(matches!(r.try_recv().unwrap(), Err(Failure::Unavailable)));
        assert_eq!(shared.queue.lock().unwrap().tokens, 0);
    }
}
