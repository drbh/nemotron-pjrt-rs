use crate::{
    runtime::{Bundle, Engine, verified, within},
    scheduler::{self, Config, FAILED, Failure, Job, Kind, READY, STARTING, Shared},
    telemetry::Trace,
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{Request, State},
    http::{HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::Args as ClapArgs;
use serde::Deserialize;
use serde_json::json;
use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;
use tokio::sync::{Semaphore, oneshot};
#[derive(Clone, ClapArgs)]
pub struct Args {
    #[arg(long)]
    pub plugin: PathBuf,
    #[arg(long)]
    pub bundle: PathBuf,
    #[arg(long, default_value = "127.0.0.1:8098")]
    pub addr: SocketAddr,
    #[arg(long, default_value_t = 128)]
    pub max_requests: usize,
    #[arg(long, default_value_t = 1024)]
    pub max_connections: usize,
    #[arg(long, default_value_t = 120)]
    pub connection_idle_secs: u64,
    #[arg(long, default_value_t = 32)]
    pub max_inputs: usize,
    #[arg(long, default_value_t = 1048576)]
    pub max_body_bytes: usize,
    #[arg(long, default_value_t = 131072)]
    pub max_outstanding_tokens: usize,
    #[arg(long, default_value_t = 4096)]
    pub max_batch_tokens: usize,
    #[arg(long)]
    pub max_input_tokens: Option<usize>,
    #[arg(long, default_value_t = 2)]
    pub tokenizer_threads: usize,
    #[arg(long, default_value_t = 200)]
    pub batch_delay_us: u64,
    #[arg(long, default_value_t = 100)]
    pub query_budget_ms: u64,
    #[arg(long, default_value_t = 60000)]
    pub document_budget_ms: u64,
    #[arg(long, default_value_t = 1000)]
    pub query_timeout_ms: u64,
    #[arg(long, default_value_t = 65000)]
    pub document_timeout_ms: u64,
    #[arg(long, default_value_t = 3000)]
    pub body_timeout_ms: u64,
    #[arg(long, default_value_t = 1800)]
    pub startup_timeout_secs: u64,
    #[arg(long, default_value_t = 120)]
    pub execution_timeout_secs: u64,
    #[arg(long, default_value_t = 30)]
    pub drain_timeout_secs: u64,
    #[arg(long)]
    pub trace_file: Option<PathBuf>,
    #[arg(long, default_value_t = 16777216)]
    pub trace_max_bytes: u64,
    #[arg(long, default_value_t = 4)]
    pub trace_rotations: usize,
}
#[derive(Clone)]
struct App {
    shared: Arc<Shared>,
    tokenizer: Arc<Tokenizer>,
    bundle: Arc<Bundle>,
    args: Args,
    config: Config,
    permits: Arc<Semaphore>,
    tokenizers: Arc<Semaphore>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    One(String),
    Many(Vec<String>),
}
#[derive(Deserialize, Default, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum InputType {
    #[default]
    Query,
    Passage,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddingRequest {
    input: Input,
    model: Option<String>,
    #[serde(default)]
    input_type: InputType,
    dimensions: Option<usize>,
    encoding_format: Option<String>,
}
fn error(code: StatusCode, message: &str) -> Response {
    (
        code,
        Json(json!({"error":{"message":message,"type":"request_error","code":code.as_u16()}})),
    )
        .into_response()
}
fn finish(
    app: &App,
    id: u64,
    start: Instant,
    mut response: Response,
    timing: Option<String>,
) -> Response {
    let status = response.status();
    let duration = start.elapsed();
    response.headers_mut().insert(
        "x-request-id",
        HeaderValue::from_str(&format!("{}-{id}", std::process::id())).unwrap(),
    );
    if let Some(t) = timing {
        response.headers_mut().insert(
            "server-timing",
            HeaderValue::from_str(&format!(
                "service;dur={:.3}, {t}",
                duration.as_secs_f64() * 1000.
            ))
            .unwrap(),
        );
    } else {
        response.headers_mut().insert(
            "server-timing",
            HeaderValue::from_str(&format!(
                "service;dur={:.3}",
                duration.as_secs_f64() * 1000.
            ))
            .unwrap(),
        );
    }
    if status == StatusCode::TOO_MANY_REQUESTS {
        response
            .headers_mut()
            .insert("retry-after", HeaderValue::from_static("1"));
    }
    if status.is_success() {
        app.shared.metrics.completed.fetch_add(1, Ordering::Relaxed);
    } else {
        app.shared.metrics.rejected.fetch_add(1, Ordering::Relaxed);
        if status == StatusCode::GATEWAY_TIMEOUT {
            app.shared.metrics.timed_out.fetch_add(1, Ordering::Relaxed);
        }
    }
    app.shared
        .metrics
        .observe("request", duration.as_secs_f64());
    app.shared.trace.record(
        "request.total",
        format!("request-{id}"),
        start,
        duration,
        json!({"request_id":id,"status":status.as_u16()}),
    );
    response
}
struct RequestGuard {
    shared: Arc<Shared>,
    id: u64,
    start: Instant,
    finished: Arc<AtomicBool>,
}
impl Drop for RequestGuard {
    fn drop(&mut self) {
        if !self.finished.load(Ordering::Relaxed) {
            self.shared
                .metrics
                .cancelled
                .fetch_add(1, Ordering::Relaxed);
            self.shared.trace.record(
                "request.cancelled",
                format!("request-{}", self.id),
                self.start,
                self.start.elapsed(),
                json!({"request_id":self.id}),
            );
        }
    }
}
async fn embeddings(State(app): State<App>, request: Request) -> Response {
    let start = Instant::now();
    let id = app.shared.metrics.requests.fetch_add(1, Ordering::Relaxed) + 1;
    let finished = Arc::new(AtomicBool::new(false));
    let _guard = RequestGuard {
        shared: app.shared.clone(),
        id,
        start,
        finished: finished.clone(),
    };
    let respond = |status, message| {
        finished.store(true, Ordering::Relaxed);
        finish(&app, id, start, error(status, message), None)
    };
    if app.shared.state.load(Ordering::Acquire) != READY {
        return respond(StatusCode::SERVICE_UNAVAILABLE, "worker not ready");
    }
    if request
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.split(';').next().unwrap().trim())
        != Some("application/json")
    {
        return respond(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    let permit = match app.permits.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => return respond(StatusCode::TOO_MANY_REQUESTS, "request capacity reached"),
    };
    let body = match tokio::time::timeout(
        Duration::from_millis(app.args.body_timeout_ms),
        to_bytes(request.into_body(), app.args.max_body_bytes),
    )
    .await
    {
        Ok(Ok(b)) => b,
        Ok(Err(_)) => return respond(StatusCode::PAYLOAD_TOO_LARGE, "body exceeds byte limit"),
        Err(_) => return respond(StatusCode::REQUEST_TIMEOUT, "body read timed out"),
    };
    let req: EmbeddingRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(_) => return respond(StatusCode::BAD_REQUEST, "invalid embedding request"),
    };
    if req
        .model
        .as_ref()
        .is_some_and(|m| m != &app.bundle.model_id)
    {
        return respond(StatusCode::NOT_FOUND, "model not loaded");
    }
    if req.encoding_format.as_ref().is_some_and(|v| v != "float") {
        return respond(StatusCode::BAD_REQUEST, "only float encoding is supported");
    }
    let dimensions = req.dimensions.unwrap_or(app.bundle.embedding_dim);
    if !(1..=app.bundle.embedding_dim).contains(&dimensions) {
        return respond(
            StatusCode::BAD_REQUEST,
            "dimensions outside embedding range",
        );
    }
    let texts = match req.input {
        Input::One(s) => vec![s],
        Input::Many(s) => s,
    };
    if texts.is_empty()
        || texts.len() > app.args.max_inputs
        || texts.iter().any(|s| s.trim().is_empty())
    {
        return respond(
            StatusCode::BAD_REQUEST,
            "input must contain a bounded nonempty list of nonempty strings",
        );
    }
    let kind = match req.input_type {
        InputType::Query => Kind::Query,
        InputType::Passage => Kind::Passage,
    };
    let timeout = match kind {
        Kind::Query => app.args.query_timeout_ms,
        Kind::Passage => app.args.document_timeout_ms,
    };
    let deadline = start + Duration::from_millis(timeout);
    let tokenizer_permit = match app.tokenizers.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => return respond(StatusCode::TOO_MANY_REQUESTS, "tokenizer capacity reached"),
    };
    let tok = app.tokenizer.clone();
    let bundle = app.bundle.clone();
    let max_length = app.args.max_input_tokens.unwrap_or(bundle.max_length);
    let submitted = Instant::now();
    let task = tokio::task::spawn_blocking(move || {
        let _tokenizer_permit = tokenizer_permit;
        let at = Instant::now();
        let prefix = match kind {
            Kind::Query => &bundle.query_prefix,
            Kind::Passage => &bundle.passage_prefix,
        };
        let rows = texts
            .iter()
            .map(|text| {
                let text = if bundle.escape_special_tokens {
                    text.replace('[', "[\u{200c}").replace('<', "<\u{200c}")
                } else {
                    text.clone()
                };
                let encoded = tok
                    .encode(format!("{prefix}{text}"), false)
                    .map_err(|_| "tokenization failed")?;
                let ids = encoded.get_ids().to_vec();
                if ids.is_empty() || ids.len() > max_length {
                    return Err("input exceeds token limit (truncation is disabled)");
                }
                if ids.iter().any(|&id| id as usize >= bundle.vocab_size) {
                    return Err("tokenizer produced an invalid token");
                }
                Ok(ids)
            })
            .collect::<std::result::Result<Vec<_>, _>>();
        (rows, permit, at, at.elapsed())
    });
    let (rows, permit, token_start, token_time) =
        match tokio::time::timeout_at(deadline.into(), task).await {
            Ok(Ok(v)) => v,
            Ok(Err(_)) => return respond(StatusCode::INTERNAL_SERVER_ERROR, "tokenizer failed"),
            Err(_) => return respond(StatusCode::GATEWAY_TIMEOUT, "request deadline exceeded"),
        };
    app.shared.trace.record(
        "tokenizer.wait",
        format!("request-{id}"),
        submitted,
        token_start.duration_since(submitted),
        json!({"request_id":id}),
    );
    app.shared.trace.record(
        "tokenize",
        format!("request-{id}"),
        token_start,
        token_time,
        json!({"request_id":id}),
    );
    app.shared
        .metrics
        .observe("tokenize", token_time.as_secs_f64());
    let rows = match rows {
        Ok(r) => r,
        Err(e) => return respond(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    let tokens: usize = rows.iter().map(Vec::len).sum();
    let (tx, rx) = oneshot::channel();
    let job = Job::new(id, rows, kind, deadline, tx, permit);
    if let Err(e) = app.shared.admit(job, app.config) {
        let status = if app.shared.state.load(Ordering::Acquire) == READY {
            StatusCode::TOO_MANY_REQUESTS
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        return respond(status, e);
    }
    let mut reply = match tokio::time::timeout_at(deadline.into(), rx).await {
        Ok(Ok(Ok(r))) => r,
        Ok(Ok(Err(Failure::Deadline))) | Err(_) => {
            return respond(StatusCode::GATEWAY_TIMEOUT, "request deadline exceeded");
        }
        _ => {
            return respond(
                StatusCode::SERVICE_UNAVAILABLE,
                "inference worker unavailable",
            );
        }
    };
    for row in &mut reply.vectors {
        row.truncate(dimensions);
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            return respond(StatusCode::INTERNAL_SERVER_ERROR, "invalid embedding norm");
        }
        for v in row {
            *v /= norm;
        }
    }
    let data: Vec<_> = reply
        .vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| json!({"object":"embedding","index":index,"embedding":embedding}))
        .collect();
    let response=Json(json!({"object":"list","model":app.bundle.model_id,"data":data,"usage":{"prompt_tokens":tokens,"total_tokens":tokens}})).into_response();
    finished.store(true, Ordering::Relaxed);
    let mut response = finish(
        &app,
        id,
        start,
        response,
        Some(format!(
            "tokenize;dur={:.3}, queue;dur={:.3}, compute;dur={:.3}",
            token_time.as_secs_f64() * 1000.,
            reply.queue_ms,
            reply.compute_ms
        )),
    );
    response.headers_mut().insert(
        "x-batch-ids",
        HeaderValue::from_str(
            &reply
                .batches
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(","),
        )
        .unwrap(),
    );
    response
}
async fn live(State(app): State<App>) -> Response {
    if app.shared.state.load(Ordering::Acquire) == FAILED {
        error(StatusCode::SERVICE_UNAVAILABLE, "worker failed")
    } else {
        Json(json!({"status":"alive"})).into_response()
    }
}
async fn ready(State(app): State<App>) -> Response {
    if app.shared.state.load(Ordering::Acquire) == READY {
        Json(json!({"status":"ready","max_input_tokens":app.args.max_input_tokens.unwrap_or(app.bundle.max_length),"overlength_policy":"reject"})).into_response()
    } else {
        error(StatusCode::SERVICE_UNAVAILABLE, "worker not ready")
    }
}
async fn models(State(app): State<App>) -> Response {
    Json(json!({"object":"list","data":[{"id":app.bundle.model_id,"object":"model","owned_by":"local"}]})).into_response()
}
async fn metrics(State(app): State<App>) -> Response {
    let mut text = app.shared.metrics.render();
    let q = app.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
    text.push_str(&format!("nemotron_ready {}\nnemotron_outstanding_tokens {}\nnemotron_reserved_seconds {}\nnemotron_trace_dropped_total {}\nnemotron_trace_errors_total {}\n",u8::from(app.shared.state.load(Ordering::Acquire)==READY),q.tokens,q.reserved_ms/1000.,app.shared.trace.dropped.load(Ordering::Relaxed),app.shared.trace.errors.load(Ordering::Relaxed)));
    ([("content-type", "text/plain; version=0.0.4")], text).into_response()
}
fn watchdog_reason(
    shared: &Shared,
    startup: Duration,
    execution: Duration,
) -> Option<&'static str> {
    let state = shared.state.load(Ordering::Acquire);
    let q = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
    if state == FAILED {
        Some("inference worker failed")
    } else if state == STARTING && shared.started.elapsed() > startup {
        Some("startup watchdog expired")
    } else if q.active.is_some_and(|at| at.elapsed() > execution) {
        Some("execution watchdog expired")
    } else {
        None
    }
}
async fn shutdown_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("SIGTERM handler");
    tokio::select! {_ = term.recv()=>{},_ = tokio::signal::ctrl_c()=>{}}
}
pub fn run(args: Args) -> Result<()> {
    ensure!(
        args.max_requests > 0
            && args.max_connections > 0
            && args.connection_idle_secs > 0
            && args.max_inputs > 0
            && args.max_inputs <= 256
            && args.max_body_bytes > 0
            && args.tokenizer_threads > 0
            && args.max_outstanding_tokens > 0
            && args.max_batch_tokens > 0,
        "invalid capacity limits"
    );
    ensure!(
        [
            args.query_timeout_ms,
            args.document_timeout_ms,
            args.body_timeout_ms,
            args.startup_timeout_secs,
            args.execution_timeout_secs,
            args.drain_timeout_secs,
            args.query_budget_ms,
            args.document_budget_ms
        ]
        .iter()
        .all(|v| *v > 0),
        "timeouts and budgets must be positive"
    );
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(args.tokenizer_threads)
        .enable_all()
        .build()?;
    let result = rt.block_on(serve(args));
    rt.shutdown_timeout(Duration::from_secs(1));
    result
}
async fn serve(args: Args) -> Result<()> {
    let bundle = Arc::new(Bundle::read(&args.bundle)?);
    if let Some(max) = args.max_input_tokens {
        ensure!(
            (1..=bundle.max_length).contains(&max),
            "invalid pool input cap"
        );
    }
    let tokenizer_data = verified(
        &within(&args.bundle, &bundle.tokenizer.file)?,
        &bundle.tokenizer.sha256,
    )?;
    let mut tokenizer =
        Tokenizer::from_bytes(tokenizer_data).map_err(|e| anyhow::anyhow!(e.to_string()))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let trace = Trace::open(
        args.trace_file.clone(),
        args.trace_max_bytes,
        args.trace_rotations,
    )?;
    let shared = Arc::new(Shared::new(trace));
    let config = Config {
        max_tokens: args.max_outstanding_tokens,
        max_batch_tokens: args.max_batch_tokens,
        query_budget_ms: args.query_budget_ms as f64,
        document_budget_ms: args.document_budget_ms as f64,
        batch_delay: Duration::from_micros(args.batch_delay_us),
    };
    let listener = crate::transport::Listener {
        tcp: tokio::net::TcpListener::bind(args.addr).await?,
        slots: Arc::new(Semaphore::new(args.max_connections)),
        idle: Duration::from_secs(args.connection_idle_secs),
    };
    let app = App {
        shared: shared.clone(),
        tokenizer: Arc::new(tokenizer),
        bundle: bundle.clone(),
        permits: Arc::new(Semaphore::new(args.max_requests)),
        tokenizers: Arc::new(Semaphore::new(args.tokenizer_threads)),
        args: args.clone(),
        config,
    };
    let (done_tx, done_rx) = oneshot::channel();
    let worker_shared = shared.clone();
    let worker_args = args.clone();
    let worker = std::thread::Builder::new()
        .name("pjrt-inference".into())
        .spawn(move || {
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                    let (mut engine, costs) =
                        Engine::load(&worker_args.plugin, &worker_args.bundle, &bundle)?;
                    {
                        let mut q = worker_shared
                            .queue
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        q.costs = costs;
                        q.shapes = engine.shapes();
                    }
                    let _ = worker_shared.state.compare_exchange(
                        STARTING,
                        READY,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    scheduler::worker(&mut engine, worker_shared.clone(), config)
                }));
            if let Err(message) = match result {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) => Err(format!("{e:#}")),
                Err(_) => Err("inference worker panicked".into()),
            } {
                worker_shared
                    .metrics
                    .failures
                    .fetch_add(1, Ordering::Relaxed);
                eprintln!("{}", json!({"event":"worker_failed","error":message}));
                worker_shared.fail(message);
            }
            let _ = done_tx.send(());
        })?;
    let router = Router::new()
        .route("/health/live", get(live))
        .route("/health/ready", get(ready))
        .route("/health", get(ready))
        .route("/v1/models", get(models))
        .route("/metrics", get(metrics))
        .route("/v1/embeddings", post(embeddings))
        .with_state(app);
    let (stop_tx, stop_rx) = oneshot::channel();
    let mut http = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .await
    });
    let monitor = async {
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            if let Some(reason) = watchdog_reason(
                &shared,
                Duration::from_secs(args.startup_timeout_secs),
                Duration::from_secs(args.execution_timeout_secs),
            ) {
                return reason;
            }
        }
    };
    let mut http_finished = false;
    let fatal = tokio::select! {_ = shutdown_signal()=>None,reason=monitor=>Some(reason), _result=&mut http=>{http_finished=true;Some("HTTP listener stopped unexpectedly")}};
    shared.drain();
    let _ = stop_tx.send(());
    eprintln!(
        "{}",
        json!({"event":"draining","reason":fatal.unwrap_or("signal")})
    );
    let drained = tokio::time::timeout(Duration::from_secs(args.drain_timeout_secs), async {
        if !http_finished {
            http.await.context("HTTP task panicked")??;
        }
        done_rx.await.context("worker completion lost")?;
        Ok::<(), anyhow::Error>(())
    })
    .await;
    match drained {
        Ok(result) => {
            result?;
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("worker panicked"))?;
        }
        Err(_) => {
            eprintln!(
                "{}",
                json!({"event":"forced_exit","reason":"drain deadline exceeded"})
            );
            std::process::exit(1);
        }
    }
    let trace = shared.trace.clone();
    let flushed = tokio::task::spawn_blocking(move || trace.flush(Duration::from_secs(2)))
        .await
        .unwrap_or(false);
    if !flushed {
        eprintln!("{}", json!({"event":"trace_flush_failed"}));
    }
    if let Some(reason) = fatal {
        anyhow::bail!(reason);
    }
    ensure!(
        shared.state.load(Ordering::Acquire) != FAILED,
        "worker failed while draining"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn watchdog_distinguishes_startup_execution_idle_and_failure() {
        let shared = Shared::new(Trace::open(None, 1024, 1).unwrap());
        assert_eq!(
            watchdog_reason(&shared, Duration::ZERO, Duration::from_secs(1)),
            Some("startup watchdog expired")
        );
        shared.state.store(READY, Ordering::Release);
        assert_eq!(
            watchdog_reason(&shared, Duration::ZERO, Duration::ZERO),
            None
        );
        shared.queue.lock().unwrap().active = Some(Instant::now() - Duration::from_secs(2));
        assert_eq!(
            watchdog_reason(&shared, Duration::ZERO, Duration::from_secs(1)),
            Some("execution watchdog expired")
        );
        shared.fail("injected failure".into());
        assert_eq!(
            watchdog_reason(&shared, Duration::ZERO, Duration::ZERO),
            Some("inference worker failed")
        );
    }
}
