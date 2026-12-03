# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Send one synthetic LIBERO observation per environment to the Dynamo frontend."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np


def observation(env: int) -> dict:
    return {
        "observation/state": env + np.arange(8, dtype=np.float32) / 10,
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "prompt": "pick up the block",
    }


def infer(url: str, env: int, ready: Barrier):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    client = WebsocketClientPolicy(host=url)
    ready.wait(timeout=30)
    return client.get_server_metadata(), client.infer(observation(env))["actions"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime/robot/openpi")
    parser.add_argument("--envs", type=int, default=1)
    args = parser.parse_args()
    if args.envs < 1:
        parser.error("--envs must be positive")
    ready = Barrier(args.envs)
    with ThreadPoolExecutor(max_workers=args.envs) as pool:
        calls = [pool.submit(infer, args.url, env, ready) for env in range(args.envs)]
        for env, call in enumerate(calls):
            metadata, actions = call.result()
            print(f"Environment {env}, server metadata: {metadata}")
            print(f"Actions {actions.shape} {actions.dtype}")
            print(actions[0])
