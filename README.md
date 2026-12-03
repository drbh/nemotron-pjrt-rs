# Nemotron Rust/PJRT

Rust HTTP serving for JAX-exported embedding models. Python is used only for artifact export and validation; serving uses a native PJRT plugin.

## Build and serve

```bash
nix develop
cargo build --release --locked
target/release/nemotron-pjrt-rs serve \
  --plugin /path/to/pjrt_plugin.so --bundle /path/to/bundle \
  --addr 127.0.0.1:8098 --trace-file ./trace.jsonl
```

Supply a matching plugin and immutable model/tokenizer bundle. Use `uv sync --locked` and `scripts/export.py --help` / `scripts/bundle.py --help` on the artifact-build machine; export requires an external checkpoint and fastnemotron model source. The serving host needs neither Python nor that source checkout.

## API and behavior

- `POST /v1/embeddings`: `input` string/list, optional `input_type` (`query`/`passage`).
- `GET /v1/models`, `/health/live`, `/health/ready`, `/metrics`.
- Prewarmed length buckets, continuous batching, bounded admission and deadlines.
- Oversized inputs are rejected; use separate pools to isolate short and long work.
- Internal trusted service; authentication and TLS belong at an upstream proxy.

Use `serve --help` for limits and tracing options, `bench --help` for runtime checks. A systemd example is in [deploy/nemotron-pjrt.service](deploy/nemotron-pjrt.service).

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
uv sync --locked
uv run ruff check .
uv run ruff format --check .
```

CPU checks verify numerical correctness. On a single TPU v6e, 512-token requests at concurrency 1 measured **5.24–5.25 ms median** and **5.61–5.63 ms p99** over local HTTP (two runs of 2,048 requests each).
