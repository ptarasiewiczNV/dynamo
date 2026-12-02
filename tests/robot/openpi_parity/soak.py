# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay many seeded observations against two OpenPI servers.

Each of ``--connections`` robots sends ``--requests`` seeded observations in a
closed loop (wait for the action chunk, then send the next), first to ``--a``
and then to ``--b``. Reports whether every reply is byte-identical, the largest
action difference if not, and the latency of each server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from typing import Any

import numpy as np
import websockets

from .scenarios import make_obs
from .wire import droid_actions, pack, unpack


async def robot(
    url: str, robot_id: int, requests: int, image_hw: tuple[int, int]
) -> list[tuple[bytes, float]]:
    out: list[tuple[bytes, float]] = []
    async with websockets.connect(url, max_size=None, ping_interval=None) as ws:
        await ws.recv()  # handshake
        for i in range(requests):
            obs = make_obs(robot_id * 100_000 + i, image_hw=image_hw)
            obs["session_id"] = f"robot-{robot_id}"
            obs["seed"] = robot_id * 100_000 + i
            payload = pack(obs)
            started = time.perf_counter()
            await ws.send(payload)
            reply = await ws.recv()
            out.append((bytes(reply), time.perf_counter() - started))
    return out


async def run(
    url: str, connections: int, requests: int, image_hw: tuple[int, int]
) -> tuple[list[list[tuple[bytes, float]]], float]:
    started = time.perf_counter()
    results = await asyncio.gather(
        *(robot(url, r, requests, image_hw) for r in range(connections))
    )
    return list(results), time.perf_counter() - started


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def summarize(
    name: str, results: list[list[tuple[bytes, float]]], wall: float
) -> dict[str, Any]:
    lat = [latency for conn in results for _, latency in conn]
    summary = {
        "server": name,
        "requests": len(lat),
        "wall_s": round(wall, 2),
        "chunks_per_s": round(len(lat) / wall, 3),
        "p50_ms": round(statistics.median(lat) * 1e3, 1),
        "p90_ms": round(pct(lat, 0.90) * 1e3, 1),
        "p99_ms": round(pct(lat, 0.99) * 1e3, 1),
        "max_ms": round(max(lat) * 1e3, 1),
    }
    print(json.dumps(summary))
    return summary


async def amain(args: argparse.Namespace) -> int:
    async with websockets.connect(args.a, max_size=None) as ws:
        cfg = unpack(await ws.recv())
    image_hw = tuple(int(v) for v in cfg["image_resolution"])

    for url in (args.a, args.b):  # warm both paths
        await run(url, 1, 2, image_hw)

    summaries = []
    replies = []
    for name, url in (("a", args.a), ("b", args.b)):
        results, wall = await run(url, args.connections, args.requests, image_hw)
        summaries.append(summarize(name, results, wall))
        replies.append(results)

    total = identical = 0
    max_abs_err = 0.0
    invalid_a = invalid_b = 0
    for conn_a, conn_b in zip(*replies):
        for (bytes_a, _), (bytes_b, _) in zip(conn_a, conn_b):
            total += 1
            identical += int(bytes_a == bytes_b)
            try:
                decoded_a = droid_actions(unpack(bytes_a))
            except (TypeError, KeyError, ValueError):
                decoded_a = None
                invalid_a += 1
            try:
                decoded_b = droid_actions(unpack(bytes_b))
            except (TypeError, KeyError, ValueError):
                decoded_b = None
                invalid_b += 1
            if decoded_a is None or decoded_b is None or bytes_a == bytes_b:
                continue
            if decoded_a.shape == decoded_b.shape:
                max_abs_err = max(
                    max_abs_err, float(np.abs(decoded_a - decoded_b).max())
                )
            else:
                max_abs_err = float("inf")
    overhead = summaries[1]["p50_ms"] - summaries[0]["p50_ms"]
    result = {
        "replies": total,
        "byte_identical": identical,
        "non_action_replies_on_a": invalid_a,
        "non_action_replies_on_b": invalid_b,
        "max_abs_err": max_abs_err,
        "p50_overhead_ms_b_minus_a": round(overhead, 1),
    }
    print(json.dumps(result))
    if args.report:
        with open(args.report, "w") as fh:
            json.dump(
                {"args": vars(args), "servers": summaries, "result": result},
                fh,
                indent=1,
            )
    return 0 if identical == total and invalid_a == invalid_b == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--a", required=True, help="reference WebSocket URL (vLLM-Omni)"
    )
    parser.add_argument("--b", required=True, help="candidate WebSocket URL (Dynamo)")
    parser.add_argument("--connections", type=int, default=1)
    parser.add_argument(
        "--requests", type=int, default=20, help="requests per connection"
    )
    parser.add_argument("--report")
    sys.exit(asyncio.run(amain(parser.parse_args())))


if __name__ == "__main__":
    main()
