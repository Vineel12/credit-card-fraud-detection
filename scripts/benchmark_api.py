"""Measure API latency and throughput against a running server.

Usage:  python scripts/benchmark_api.py [--url http://localhost:8000]

Each request is sent in a single socket write with TCP_NODELAY. Python's
http.client sends headers and body separately, which triggers ~40 ms of
delayed-ACK waiting and makes the API look ~10x slower than it is.
Every phase uses its own X-API-Key so the per-client rate limits don't interfere.
"""

import argparse
import json
import socket
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def post(host: str, port: int, path: str, body, key: str):
    data = json.dumps(body).encode()
    request = (
        f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
        f"X-API-Key: {key}\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n"
    ).encode() + data
    start = time.perf_counter()
    with socket.create_connection((host, port)) as s:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.sendall(request)
        response = b""
        while chunk := s.recv(65536):
            response += chunk
    total_ms = (time.perf_counter() - start) * 1000
    head, _, payload = response.partition(b"\r\n\r\n")
    head_text = head.decode()
    if " 200 " not in head_text.splitlines()[0]:
        sys.exit(f"{path} failed: {head_text.splitlines()[0]}")
    server_ms = float(
        next(
            line.split(":")[1]
            for line in head_text.splitlines()
            if line.lower().startswith("x-process-time-ms")
        )
    )
    return total_ms, server_ms, json.loads(payload)


def pct(values, p):
    return statistics.quantiles(values, n=100)[p - 1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "creditcard.csv")
    args = parser.parse_args()
    url = urlparse(args.url)
    host, port = url.hostname, url.port or 80

    rows = pd.read_csv(args.data, nrows=3000).drop(columns="Class").to_dict("records")
    for row in rows[:10]:
        post(host, port, "/api/v1/predict", row, "bench-warmup")

    single = [post(host, port, "/api/v1/predict", r, "bench-predict") for r in rows[10:100]]
    explain = [post(host, port, "/api/v1/explain", r, "bench-explain") for r in rows[100:190]]
    batches = [
        post(
            host,
            port,
            "/api/v1/predict/batch",
            {"transactions": rows[i * 1000 : (i + 1) * 1000]},
            "bench-batch",
        )
        for i in range(3)
    ]

    for name, results in (("single /predict", single), ("/explain", explain)):
        total = [r[0] for r in results]
        server = [r[1] for r in results]
        print(
            f"{name:<16} end-to-end p50 {pct(total, 50):5.1f} ms, p95 {pct(total, 95):5.1f} ms | "
            f"server p50 {pct(server, 50):4.1f} ms"
        )
    batch_ms = statistics.median(r[0] for r in batches)
    print(f"batch of 1000    {batch_ms:.0f} ms -> ~{1000 / batch_ms * 1000:,.0f} transactions/s")


if __name__ == "__main__":
    main()
