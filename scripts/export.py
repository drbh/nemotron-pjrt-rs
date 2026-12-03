"""Export JAX computation and explicit operands; Rust executes without Python."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import export

p = argparse.ArgumentParser()
p.add_argument("--output", required=True, type=Path)
p.add_argument("--model", type=Path)
p.add_argument("--source", type=Path)
p.add_argument("--tokens", type=int, default=16)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--reuse-weights", type=Path)
p.add_argument("--platform", default="cpu", choices=["cpu", "tpu"])
p.add_argument("--attention", default="xla")
p.add_argument("--reference", action="store_true")
p.add_argument("--valid-tokens", type=int)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
inputs = []
start = time.monotonic()


def save(x):
    x = np.asarray(x)
    name = f"operand-{len(inputs):03}.bin"
    raw = x.tobytes(order="C")
    (a.output / name).write_bytes(raw)
    inputs.append(
        {
            "file": name,
            "dtype": str(x.dtype),
            "shape": list(x.shape),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    )
    return jax.ShapeDtypeStruct(x.shape, x.dtype)


if a.model:
    assert a.source and 1 <= a.tokens <= 32768
    sys.path.insert(0, str(a.source))
    from checkpoint import parameters
    from model import Model

    c = json.loads((a.model / "config.json").read_text())["text_config"]
    model = Model.__new__(Model)
    model.config = c
    model.dtype = jnp.bfloat16
    model.attention = a.attention
    model.block_q = 128
    model.block_kv = 128
    assert 1 <= a.batch <= 8
    if a.reuse_weights:
        old = json.loads((a.reuse_weights / "manifest.json").read_text())
        assert Path(old["model"]).resolve() == a.model.resolve()
        assert (
            old["source_sha256"] == hashlib.sha256((a.source / "model.py").read_bytes()).hexdigest()
        )
        previous = export.deserialize((a.reuse_weights / "exported.jax").read_bytes())
        leaves = [jax.ShapeDtypeStruct(op["shape"], np.dtype(op["dtype"])) for op in old["inputs"]]
        (previous_args, _kwargs) = jax.tree.unflatten(previous.in_tree, leaves)
        params = previous_args[0]
        for op in old["inputs"][:-2]:
            source = a.reuse_weights / op["file"]
            target = a.output / op["file"]
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
            inputs.append(op)
    else:
        params = {"layers": tuple({} for _ in range(c["num_hidden_layers"]))}
        for path, value in parameters(a.model):
            abstract = save(value)
            if len(path) == 1:
                params[path[0]] = abstract
            else:
                params["layers"][path[1]][path[2]] = abstract
    ids = np.tile(np.arange(a.tokens, dtype=np.int32)[None, :] + 100, (a.batch, 1))
    valid = a.tokens if a.valid_tokens is None else a.valid_tokens
    assert 1 <= valid <= a.tokens
    args = (params, save(ids), save(np.full(a.batch, valid, dtype=np.int32)))
    fn = jax.jit(model._forward)
    (a.output / "model-source.py").write_bytes((a.source / "model.py").read_bytes())
else:
    args = tuple(
        save(x)
        for x in (
            np.arange(32, dtype=np.float32).reshape(4, 8) / 10,
            np.arange(24, dtype=np.float32).reshape(8, 3) / 20,
        )
    )
    fn = jax.jit(lambda x, w: jnp.tanh(x @ w))
exp = export.export(fn, platforms=[a.platform])(*args)
(a.output / "module.mlir").write_text(exp.mlir_module())
(a.output / "exported.jax").write_bytes(exp.serialize())
assert tuple(exp.module_kept_var_idx) == tuple(range(len(inputs))), exp.module_kept_var_idx
reference = None
if a.platform == "cpu" and (a.reference or not a.model):
    import ml_dtypes

    leaves = [
        np.fromfile(
            a.output / op["file"],
            dtype=ml_dtypes.bfloat16 if op["dtype"] == "bfloat16" else op["dtype"],
        ).reshape(op["shape"])
        for op in inputs
    ]
    actual = jax.tree.unflatten(jax.tree.structure(args), leaves)
    y = np.array(fn(*actual), dtype=np.float32, copy=True)
    if a.model:
        y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
    reference = y.reshape(-1).tolist()
manifest = {
    "schema": 1,
    "valid_lengths": [valid] * a.batch if a.model else None,
    "jax": jax.__version__,
    "platform": a.platform,
    "attention": a.attention,
    "model": str(a.model) if a.model else None,
    "source_sha256": hashlib.sha256((a.source / "model.py").read_bytes()).hexdigest()
    if a.source
    else None,
    "module": "module.mlir",
    "module_sha256": hashlib.sha256((a.output / "module.mlir").read_bytes()).hexdigest(),
    "inputs": inputs,
    "reference": reference,
    "normalize": bool(a.model),
    "export_seconds": time.monotonic() - start,
    "output_shape": list(exp.out_avals[0].shape),
    "calling_convention": exp.calling_convention_version,
}
(a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({k: v for k, v in manifest.items() if k not in ["inputs", "reference"]}))
