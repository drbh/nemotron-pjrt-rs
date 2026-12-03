"""Small real PJRT graph for HTTP tests; explicitly not a Nemotron quality benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from bundle import build
from jax import export
from tokenizers import Tokenizer, models, pre_tokenizers

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
vocab = {
    word: i
    for i, word in enumerate(
        [
            "[UNK]",
            "query",
            ":",
            "passage",
            "hello",
            "world",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
        ]
    )
}
tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer.save(str(a.output / "tokenizer.json"))


@jax.jit
def forward(weights, ids, lengths):
    x = weights[ids]
    mask = jnp.arange(ids.shape[1])[None, :] < lengths[:, None]
    y = jnp.sum(jnp.where(mask[:, :, None], x, 0), axis=1) / lengths[:, None]
    return y / jnp.linalg.norm(y, axis=-1, keepdims=True)


weights = (np.arange(16 * 8, dtype=np.float32).reshape(16, 8) % 17 + 1) / 17
artifacts = []
for tokens in [8, 16]:
    for batch in [1, 2, 4]:
        root = a.output / f"b{batch}-s{tokens}"
        root.mkdir()
        args = (weights, np.ones((batch, tokens), dtype=np.int32), np.ones(batch, dtype=np.int32))
        exp = export.export(forward)(*args)
        (root / "module.mlir").write_text(exp.mlir_module())
        (root / "exported.jax").write_bytes(exp.serialize())
        operands = []
        for i, x in enumerate(args):
            raw = x.tobytes()
            name = f"operand-{i}.bin"
            (root / name).write_bytes(raw)
            operands.append(
                dict(
                    file=name,
                    dtype=str(x.dtype),
                    shape=list(x.shape),
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
        m = dict(
            schema=1,
            platform="cpu",
            module="module.mlir",
            module_sha256=hashlib.sha256((root / "module.mlir").read_bytes()).hexdigest(),
            inputs=operands,
            reference=None,
            normalize=True,
            output_shape=[batch, 8],
        )
        (root / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
        artifacts.append(root)
build(artifacts, a.output / "tokenizer.json", a.output / "bundle", "test-fixture", 16, escape=False)
print(a.output / "bundle")
