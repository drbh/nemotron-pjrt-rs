"""Exercise the actual HTTP server and PJRT fixture, not a mocked inference endpoint."""

import argparse
import asyncio
import json
import shutil
import signal
import socket
import subprocess
from pathlib import Path

import httpx
import numpy as np
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--binary", type=Path, default=Path("target/release/nemotron-pjrt-rs"))
p.add_argument("--plugin", type=Path, required=True)
p.add_argument("--fixture", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
checks = []


class Server:
    def __init__(self, name, *extra):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.trace = a.output / f"{name}.trace.jsonl"
        self.log = (a.output / f"{name}.log").open("w")
        self.argv = [
            str(a.binary.resolve()),
            "serve",
            "--plugin",
            str(a.plugin.resolve()),
            "--bundle",
            str((a.fixture / "bundle").resolve()),
            "--addr",
            f"0.0.0.0:{port}",
            "--trace-file",
            str(self.trace.resolve()),
            "--query-budget-ms",
            "10000",
            "--query-timeout-ms",
            "10000",
            "--tokenizer-threads",
            "8",
            "--batch-delay-us",
            "10000",
            "--max-body-bytes",
            "1024",
        ]
        # Replace options when testing a deliberately tighter limit.
        for i in range(0, len(extra), 2):
            option, value = extra[i : i + 2]
            if option in self.argv:
                self.argv[self.argv.index(option) + 1] = value
            else:
                self.argv.extend([option, value])
        self.proc = subprocess.Popen(
            self.argv,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        self.client = httpx.AsyncClient(
            base_url=self.url,
            timeout=15,
            trust_env=False,
        )

    async def ready(self):
        for _ in range(300):
            assert self.proc.poll() is None, self.log.name
            try:
                if (await self.client.get("/health/ready")).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.05)
        raise AssertionError("startup timeout")

    async def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        try:
            code = await asyncio.to_thread(self.proc.wait, 10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            await asyncio.to_thread(self.proc.wait)
            raise
        finally:
            await self.client.aclose()
            self.log.close()
        assert code == 0, self.log.name


tokenizer = Tokenizer.from_file(str(a.fixture / "tokenizer.json"))
weights = (np.arange(16 * 8, dtype=np.float32).reshape(16, 8) % 17 + 1) / 17


def expected(text, kind="query", dimensions=8):
    ids = tokenizer.encode(f"{kind}: {text}", add_special_tokens=False).ids
    y = weights[ids].mean(axis=0)[:dimensions]
    return y / np.linalg.norm(y), len(ids)


async def main():
    server = await Server("normal").ready()
    try:
        c = server.client
        assert (await c.get("/v1/models")).json()["data"][0]["id"] == "test-fixture"
        cases = [
            (dict(input="hello", model="missing"), 404),
            (dict(input=[]), 400),
            (dict(input=""), 400),
            (dict(input="hello", dimensions=99), 400),
            (dict(input="hello", encoding_format="base64"), 400),
            (dict(input="hello " * 40), 422),
            (dict(input=123), 400),
            (dict(input="hello", unknown=True), 400),
        ]
        for body, status in cases:
            r = await c.post("/v1/embeddings", json=body)
            assert r.status_code == status, (body, r.text)
        assert (
            await c.post(
                "/v1/embeddings", json={"input": "hello"}, headers={"Authorization": "Bearer wrong"}
            )
        ).status_code == 200
        assert (
            await c.post("/v1/embeddings", content="{}", headers={"Content-Type": "text/plain"})
        ).status_code == 415
        assert (
            await c.post(
                "/v1/embeddings", content="x" * 2048, headers={"Content-Type": "application/json"}
            )
        ).status_code == 413
        checks.append(
            "unauthenticated serving, model selection, JSON/body/input/dimension/token limits"
        )
        texts = ["hello", "hello world", "one two three four five six seven", "one two"]
        for kind in ["query", "passage"]:
            r = await c.post(
                "/v1/embeddings", json={"input": texts, "input_type": kind, "dimensions": 4}
            )
            assert r.status_code == 200, r.text
            body = r.json()
            for index, (row, text) in enumerate(zip(body["data"], texts, strict=True)):
                assert row["index"] == index
                np.testing.assert_allclose(row["embedding"], expected(text, kind, 4)[0], atol=1e-6)
            assert body["usage"]["prompt_tokens"] == sum(expected(text, kind)[1] for text in texts)
            assert "queue;dur=" in r.headers["server-timing"] and r.headers["x-batch-ids"]
        checks.append(
            "prefixes, dynamic masks, cross-length batches, output order, dimensions, usage"
        )
        responses = await asyncio.gather(
            *(c.post("/v1/embeddings", json={"input": texts[i % 2]}) for i in range(8))
        )
        assert all(r.status_code == 200 for r in responses), [r.status_code for r in responses]
        metrics = (await c.get("/metrics")).text
        assert (
            "nemotron_trace_dropped_total 0" in metrics
            and "nemotron_outstanding_tokens 0" in metrics
        )
        checks.append("concurrent requests, metrics, timing headers")
    finally:
        await server.stop()
    events = [json.loads(line) for line in server.trace.read_text().splitlines()]
    assert any(e["name"] == "batch.total" and e["args"]["actual_batch"] > 1 for e in events)
    assert any(e["name"] == "batch.total" and e["args"]["executed_tokens"] == 16 for e in events)
    assert not any(
        "hello" in json.dumps(e) or "integration-only-key" in json.dumps(e) for e in events
    )
    totals = [e for e in events if e["name"] == "request.total"]
    assert len(totals) == 8 + 3 + 2 + 8
    checks.append("trace correlation, batching observed, trace flush, no prompt/key logging")
    overload = await Server("overload", "--max-requests", "1", "--batch-delay-us", "200000").ready()
    try:
        first = asyncio.create_task(overload.client.post("/v1/embeddings", json={"input": "hello"}))
        for _ in range(100):
            if "nemotron_outstanding_tokens 3\n" in (await overload.client.get("/metrics")).text:
                break
            await asyncio.sleep(0.002)
        else:
            raise AssertionError("first request was not admitted")
        second = await overload.client.post("/v1/embeddings", json={"input": "world"})
        assert second.status_code == 429 and second.headers["retry-after"] == "1"
        assert (await first).status_code == 200
        checks.append("bounded request admission and Retry-After")
        in_flight = asyncio.create_task(
            overload.client.post("/v1/embeddings", json={"input": "hello"})
        )
        for _ in range(50):
            metrics = (await overload.client.get("/metrics")).text
            if "nemotron_outstanding_tokens 3\n" in metrics:
                break
            await asyncio.sleep(0.005)
        else:
            raise AssertionError("request was not admitted before shutdown")
        overload.proc.send_signal(signal.SIGTERM)
        assert (await in_flight).status_code == 200
        checks.append("SIGTERM drains admitted work")
    finally:
        await overload.stop()
    timeout = await Server(
        "timeout", "--query-timeout-ms", "20", "--batch-delay-us", "200000"
    ).ready()
    try:
        assert (
            await timeout.client.post("/v1/embeddings", json={"input": "hello"})
        ).status_code == 504
        await asyncio.sleep(0.25)
        metrics = (await timeout.client.get("/metrics")).text
        assert (
            "nemotron_outstanding_tokens 0\n" in metrics
            and "nemotron_timed_out_total 1\n" in metrics
        )
        checks.append("deadline and queued-work cleanup")
    finally:
        await timeout.stop()
    slow = await Server("slow-body", "--body-timeout-ms", "50").ready()
    try:
        host, port = slow.url.removeprefix("http://").split(":")
        reader, writer = await asyncio.open_connection(host, int(port))
        writer.write(
            b"POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer integration-only-key\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{"
        )
        await writer.drain()
        header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 2)
        assert b"408" in header.split(b"\r\n")[0]
        writer.close()
        await writer.wait_closed()
        checks.append("slow request body times out")
    finally:
        await slow.stop()
    bad_bundle = a.output / "corrupt-bundle"
    shutil.copytree(a.fixture / "bundle", bad_bundle)
    manifest_path = next((bad_bundle / "shapes").glob("*/manifest.json"))
    manifest = json.loads(manifest_path.read_text())
    manifest["module_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    bad = Server("corrupt", "--bundle", str(bad_bundle.resolve()))
    try:
        for _ in range(100):
            if bad.proc.poll() is not None:
                break
            try:
                assert (await bad.client.get("/health/ready")).status_code != 200
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.05)
        assert bad.proc.poll() is not None and bad.proc.returncode != 0
        checks.append("corrupt artifact fails startup, never becomes ready, exits nonzero")
    finally:
        if bad.proc.poll() is None:
            bad.proc.kill()
            await asyncio.to_thread(bad.proc.wait)
        await bad.client.aclose()
        bad.log.close()
    (a.output / "report.json").write_text(
        json.dumps(
            {
                "passed": True,
                "checks": checks,
                "binary": str(a.binary.resolve()),
                "fixture": str(a.fixture.resolve()),
                "note": "Real PJRT CPU fixture, not full Nemotron or TPU performance validation.",
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(checks, indent=2))


asyncio.run(main())
