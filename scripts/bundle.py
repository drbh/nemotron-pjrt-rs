"""Package verified shape artifacts and a pinned tokenizer for Rust serving."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def build(
    artifacts,
    tokenizer,
    output,
    model_id,
    vocab_size,
    query_prefix="query: ",
    passage_prefix="passage: ",
    escape=True,
):
    output.mkdir(parents=True, exist_ok=False)
    tokenizer_hash = digest(tokenizer)
    shutil.copyfile(tokenizer, output / "tokenizer.json")
    shapes = []
    seen = set()
    weights = None
    platform = None
    dimension = None
    for source in artifacts:
        m = json.loads((source / "manifest.json").read_text())
        assert m["normalize"] and len(m["inputs"]) >= 2
        batch, tokens = m["inputs"][-2]["shape"]
        assert 1 <= batch <= 8 and 1 <= tokens <= 32768
        assert m["inputs"][-2]["dtype"] == "int32"
        assert m["inputs"][-1]["dtype"] == "int32" and m["inputs"][-1]["shape"] == [batch]
        assert (batch, tokens) not in seen
        seen.add((batch, tokens))
        signature = [(op["sha256"], op["dtype"], op["shape"]) for op in m["inputs"][:-2]]
        if weights is not None:
            assert (
                weights == signature
                and platform == m["platform"]
                and dimension == m["output_shape"][1]
            )
        else:
            weights, platform, dimension = signature, m["platform"], m["output_shape"][1]
        assert m["output_shape"] == [batch, dimension]
        relative = Path("shapes") / f"b{batch}-s{tokens}"
        directory = output / relative
        directory.mkdir(parents=True)
        module = source / m["module"]
        assert digest(module) == m["module_sha256"]
        shutil.copyfile(module, directory / "module.mlir")
        m["module"] = "module.mlir"
        for index, op in enumerate(m["inputs"]):
            original = source / op["file"]
            assert digest(original) == op["sha256"]
            if index < len(m["inputs"]) - 2:
                dest = output / "weights" / f"{op['sha256']}.bin"
                if not dest.exists():
                    link(original, dest)
                op["file"] = os.path.relpath(dest, directory)
            else:
                dest = directory / f"operand-{index}.bin"
                link(original, dest)
                op["file"] = dest.name
        (directory / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
        shapes.append(str(relative))
    assert seen and all((1, length) in seen for _, length in seen)
    bundle = dict(
        schema=1,
        model_id=model_id,
        tokenizer=dict(file="tokenizer.json", sha256=tokenizer_hash),
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
        escape_special_tokens=escape,
        vocab_size=vocab_size,
        embedding_dim=dimension,
        max_length=max(length for _, length in seen),
        artifacts=shapes,
    )
    (output / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    return bundle


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", action="append", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model-id", default="nvidia/Nemotron-3.5-Embed-1B-BF16")
    a = p.parse_args()
    config = json.loads((a.model / "config.json").read_text())["text_config"]
    print(
        json.dumps(
            build(
                a.artifact, a.model / "tokenizer.json", a.output, a.model_id, config["vocab_size"]
            ),
            indent=2,
        )
    )
