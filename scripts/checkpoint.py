"""Stream the existing worker's operand layout without initializing device weights."""

import json
import math
import struct
from pathlib import Path

import ml_dtypes
import numpy as np


def parameters(directory):
    directory = Path(directory)
    full = json.loads((directory / "config.json").read_text())
    c = full["text_config"]
    assert c["model_type"] == "ministral3" and not c["is_causal"] and full["pooling"] == "avg"
    files = list(directory.glob("*.safetensors"))
    assert len(files) == 1
    with files[0].open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))

    def weight(name):
        meta = header["language_model." + name + ".weight"]
        assert meta["dtype"] == "BF16"
        return np.memmap(
            files[0],
            dtype=ml_dtypes.bfloat16,
            mode="r",
            offset=8 + n + meta["data_offsets"][0],
            shape=tuple(meta["shape"]),
        )

    # Yield sorted-pytree order, with paths for rebuilding abstract parameter structure.
    r = c["rope_parameters"]
    dim = c["head_dim"]
    assert r["rope_type"] == "yarn"

    def correction(rot):
        return (
            dim
            * math.log(r["original_max_position_embeddings"] / (rot * 2 * math.pi))
            / (2 * math.log(r["rope_theta"]))
        )

    low = max(0, math.floor(correction(r["beta_fast"])))
    high = min(dim - 1, math.ceil(correction(r["beta_slow"])))
    if high == low:
        high += 0.001
    freq = np.array(
        [
            (1 - (t := min(1, max(0, (i - low) / (high - low)))) + t / r["factor"])
            / r["rope_theta"] ** (2 * i / dim)
            for i in range(dim // 2)
        ],
        dtype=np.float32,
    )
    angles = np.arange(32768, dtype=np.float32)[:, None] * freq[None, :]

    def mscale(m):
        return 1 if r["factor"] <= 1 else 1 + 0.1 * m * math.log(r["factor"])

    scale = mscale(r["mscale"]) / mscale(r["mscale_all_dim"])
    yield ("cos",), (np.cos(angles) * scale).astype(ml_dtypes.bfloat16)
    yield ("embed",), weight("embed_tokens")
    for i in range(c["num_hidden_layers"]):
        pre = f"layers.{i}."
        for key, value in [
            ("down", lambda: weight(pre + "mlp.down_proj").T),
            (
                "gate_up",
                lambda: (
                    np.concatenate(
                        [weight(pre + "mlp." + n + "_proj") for n in ["gate", "up"]], axis=0
                    ).T
                ),
            ),
            ("out", lambda: weight(pre + "self_attn.o_proj").T),
            ("post", lambda: weight(pre + "post_attention_layernorm")),
            ("pre", lambda: weight(pre + "input_layernorm")),
            (
                "qkv",
                lambda: (
                    np.concatenate(
                        [weight(pre + "self_attn." + n + "_proj") for n in ["q", "k", "v"]], axis=0
                    ).T
                ),
            ),
        ]:
            yield ("layers", i, key), value()
    yield ("norm",), weight("norm")
    yield (
        ("qscale",),
        (
            1
            + r["llama_4_scaling_beta"]
            * np.log1p(np.arange(32768) // r["original_max_position_embeddings"])
        ).astype(ml_dtypes.bfloat16),
    )
    yield ("sin",), (np.sin(angles) * scale).astype(ml_dtypes.bfloat16)
