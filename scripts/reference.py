"""Run the saved JAX artifact for numerical comparison with the Rust process."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import ml_dtypes
import numpy as np
from jax import export

p = argparse.ArgumentParser()
p.add_argument("artifact", type=Path)
a = p.parse_args()
m = json.loads((a.artifact / "manifest.json").read_text())
assert jax.devices()[0].platform == m["platform"]
exp = export.deserialize((a.artifact / "exported.jax").read_bytes())
leaves = []
for op in m["inputs"]:
    data = np.memmap(
        a.artifact / op["file"],
        mode="r",
        dtype=ml_dtypes.bfloat16 if op["dtype"] == "bfloat16" else op["dtype"],
        shape=tuple(op["shape"]),
    )
    leaves.append(jax.device_put(data))
jax.block_until_ready(leaves)
args, kwargs = jax.tree.unflatten(exp.in_tree, leaves)
start = time.monotonic()
y = np.array(exp.call(*args, **kwargs), dtype=np.float32, copy=True)
if m["normalize"]:
    y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
(a.artifact / "jax-reference.json").write_text(
    json.dumps(
        {
            "output": y.reshape(-1).tolist(),
            "compile_execute_seconds": time.monotonic() - start,
            "jax": jax.__version__,
            "manifest_sha256": hashlib.sha256(
                (a.artifact / "manifest.json").read_bytes()
            ).hexdigest(),
        }
    )
    + "\n"
)
print("reference complete", y.shape, flush=True)
