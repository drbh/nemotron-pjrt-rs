"""Compare a served full-model text embedding with the exported JAX graph."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx
import jax
import ml_dtypes
import numpy as np
from jax import export
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--artifact", type=Path, required=True)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--url")
p.add_argument("--reference-only", action="store_true")
p.add_argument("--expected", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
m = json.loads((a.artifact / "manifest.json").read_text())
if a.expected:
    saved = json.loads(a.expected.read_text())
    assert (
        saved["manifest_sha256"]
        == hashlib.sha256((a.artifact / "manifest.json").read_bytes()).hexdigest()
    )
    expected = np.array(saved["embedding"], dtype=np.float32)
    text, ids = saved["text"], saved["ids"]
    batch, length = saved["shape"]
else:
    exp = export.deserialize((a.artifact / "exported.jax").read_bytes())
    tokenizer = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    text = "hello world"
    ids = tokenizer.encode("query: " + text, add_special_tokens=False).ids
    batch, length = m["inputs"][-2]["shape"]
    assert batch == 1 and len(ids) <= length
    leaves = []
    for op in m["inputs"][:-2]:
        arr = np.memmap(
            a.artifact / op["file"],
            mode="r",
            dtype=ml_dtypes.bfloat16 if op["dtype"] == "bfloat16" else op["dtype"],
            shape=tuple(op["shape"]),
        )
        leaves.append(jax.device_put(arr))
    input_ids = np.ones((1, length), dtype=np.int32)
    input_ids[0, : len(ids)] = ids
    leaves.extend([jax.device_put(input_ids), jax.device_put(np.array([len(ids)], dtype=np.int32))])
    args, kwargs = jax.tree.unflatten(exp.in_tree, leaves)
    expected = np.array(exp.call(*args, **kwargs), dtype=np.float32, copy=True)[0]
    expected /= np.linalg.norm(expected)

    if a.reference_only:
        a.output.write_text(
            json.dumps(
                dict(
                    embedding=expected.tolist(),
                    text=text,
                    ids=ids,
                    shape=[batch, length],
                    manifest_sha256=hashlib.sha256(
                        (a.artifact / "manifest.json").read_bytes()
                    ).hexdigest(),
                )
            )
            + "\n"
        )
        print("reference saved", a.output)
        raise SystemExit(0)
assert a.url
with httpx.Client(base_url=a.url, timeout=120, trust_env=False) as client:
    for _ in range(120):
        try:
            if client.get("/health/ready").status_code == 200:
                break
        except httpx.ConnectError:
            pass
        time.sleep(0.5)
    else:
        raise RuntimeError("server readiness timeout")
    response = client.post("/v1/embeddings", json={"input": text})
    response.raise_for_status()
    body = response.json()
a.output.with_suffix(".response.json").write_text(json.dumps(body) + "\n")
actual = np.array(body["data"][0]["embedding"], dtype=np.float64)
reference = expected.astype(np.float64)
cosine = float(np.dot(actual, reference) / np.linalg.norm(actual) / np.linalg.norm(reference))
error = float(np.max(np.abs(actual - reference)))
assert body["usage"]["prompt_tokens"] == len(ids)
report = dict(
    passed=bool(cosine >= 0.9999 and error <= 0.005 and abs(np.linalg.norm(actual) - 1) <= 1e-4),
    cosine_similarity=cosine,
    max_abs_error=error,
    norm=float(np.linalg.norm(actual)),
    actual_tokens=len(ids),
    executed_shape=[batch, length],
    dimensions=len(actual),
    platform=m["platform"],
    server_timing=response.headers["server-timing"],
    request_id=response.headers["x-request-id"],
    batch_ids=response.headers["x-batch-ids"],
    artifact_manifest_sha256=hashlib.sha256(
        (a.artifact / "manifest.json").read_bytes()
    ).hexdigest(),
    limitation="One full-model CPU HTTP correctness check; not a load test or TPU validation.",
)
a.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
assert report["passed"]
