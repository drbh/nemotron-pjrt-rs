"""Independently gate all embedding rows and retain input/output artifact hashes."""

import argparse
import hashlib
import json
import math
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("artifact", type=Path)
p.add_argument("--output", required=True, type=Path)
a = p.parse_args()
m = json.loads((a.artifact / "manifest.json").read_text())
r = json.loads((a.artifact / "rust-report.json").read_text())
j = json.loads((a.artifact / "jax-reference.json").read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


assert r["manifest_sha256"] == j["manifest_sha256"] == sha(a.artifact / "manifest.json")
assert len(r["output"]) == len(j["output"]) == math.prod(m["output_shape"])
dim = m["output_shape"][-1]
rows = []
for offset in range(0, len(r["output"]), dim):
    x = j["output"][offset : offset + dim]
    y = r["output"][offset : offset + dim]
    assert all(math.isfinite(v) for v in x + y)
    nx = math.sqrt(sum(v * v for v in x))
    ny = math.sqrt(sum(v * v for v in y))
    cos = sum(a * b for a, b in zip(x, y, strict=True)) / (nx * ny)
    error = max(abs(a - b) for a, b in zip(x, y, strict=True))
    passed = error <= 0.005 and cos >= 0.9999 and (not m["normalize"] or abs(ny - 1) <= 1e-4)
    rows.append(
        {"max_abs_error": error, "cosine_similarity": cos, "actual_norm": ny, "passed": passed}
    )
report = {
    "passed": all(row["passed"] for row in rows),
    "rows": rows,
    "platform": m["platform"],
    "attention": m["attention"],
    "input_shapes": [op["shape"] for op in m["inputs"][-2:]],
    "resident_operands": r["resident_operand_count"],
    "python_in_rust_runtime": r["python_in_runtime"],
    "samples": r["samples"],
    "hashes": {
        n: sha(a.artifact / n) for n in ["manifest.json", "rust-report.json", "jax-reference.json"]
    },
    "limitations": [
        "Same exported graph compared across JAX and Rust/PJRT; not an independent model or retrieval-quality validation.",
        "Device completion and host-copy samples, not HTTP latency or production p99.",
    ],
}
a.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
assert report["passed"]
