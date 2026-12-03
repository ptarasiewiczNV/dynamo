# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure concurrent RoboLab WebSocket clients against the LIBERO example."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier
from time import perf_counter

import numpy as np
from client import observation
from robolab.eval.websocket_transport import MsgPackWebSocketTransport


def run(url: str, envs: int, rounds: int, warmup: int):
    ready = Barrier(envs, timeout=30)
    with ExitStack() as stack, ThreadPoolExecutor(envs) as pool:
        clients = []
        inputs = [observation(env) for env in range(envs)]
        for _ in inputs:
            client = MsgPackWebSocketTransport(url, metadata_timeout=10)
            stack.callback(client.close)
            client.connect()
            clients.append(client)

        def request(env):
            ready.wait()
            start = perf_counter()
            actions = clients[env].request(inputs[env], timeout=120)["actions"]
            end = perf_counter()
            if (
                actions.ndim != 2
                or actions.shape[0] == 0
                or actions.shape[1] != 7
                or not np.isfinite(actions).all()
            ):
                raise ValueError(f"Invalid LIBERO action chunk for environment {env}")
            if clients[env].server_metadata.get("policy") == "demo":
                np.testing.assert_array_equal(
                    actions[0], inputs[env]["observation/state"][:7]
                )
            return start, end

        durations = []
        latencies = []
        for step in range(warmup + rounds):
            timings = list(pool.map(request, range(envs)))
            if step >= warmup:
                durations.append(
                    max(end for _, end in timings) - min(start for start, _ in timings)
                )
                latencies.extend(end - start for start, end in timings)
    p50, p95 = 1000 * np.percentile(latencies, [50, 95])
    print(
        f"{len(latencies)} observations, {len(latencies) / sum(durations):.1f} observations/s, "
        f"round trip p50 {p50:.1f} ms, p95 {p95:.1f} ms"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime/robot/openpi")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if min(args.envs, args.rounds) < 1 or args.warmup < 0:
        parser.error(
            "--envs and --rounds must be positive and --warmup must be nonnegative"
        )
    run(args.url, args.envs, args.rounds, args.warmup)
