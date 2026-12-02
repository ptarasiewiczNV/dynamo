# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a Cosmos3 DROID policy through RoboLab and validate its episode results."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robolab", type=Path, required=True, help="RoboLab checkout")
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh run directory"
    )
    parser.add_argument(
        "--endpoint", default="ws://localhost:8000/v1/realtime/robot/openpi"
    )
    parser.add_argument("--model", required=True, help="Registered Dynamo model name")
    parser.add_argument("--task", default="BananaInBowlTask")
    parser.add_argument("--seed", type=int, default=0, help="Simulator seed")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--device", default="cuda:0", help="Isaac device")
    parser.add_argument(
        "--video-mode", choices=("none", "sensor", "viewport", "all"), default="none"
    )
    parser.add_argument(
        "--timeout", type=int, default=1800, help="Wall-clock budget in seconds"
    )
    args = parser.parse_args()
    if min(args.runs, args.envs, args.timeout) < 1 or args.seed < 0:
        parser.error(
            "runs, envs and timeout must be positive and seed must be non-negative"
        )
    endpoint = urlsplit(args.endpoint)
    if (
        endpoint.scheme not in ("ws", "wss")
        or not endpoint.hostname
        or endpoint.query
        or endpoint.fragment
        or endpoint.username
        or endpoint.password
    ):
        parser.error("supply a ws(s) endpoint without credentials, query or fragment")
    uri = urlunsplit(endpoint._replace(query=urlencode({"model": args.model})))
    output = args.output.resolve()
    robolab = args.robolab.resolve()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=robolab, text=True
    ).strip()
    command = [
        sys.executable,
        "-m",
        "policies.cosmos3.run",
        "--headless",
        "--device",
        args.device,
        "--task",
        args.task,
        "--seed",
        str(args.seed),
        "--num-runs",
        str(args.runs),
        "--num-envs",
        str(args.envs),
        "--remote-uri",
        uri,
        "--output-folder-name",
        str(output),
        "--video-mode",
        args.video_mode,
    ]
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"robolab_revision": revision, "endpoint": uri, "command": command}
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    subprocess.run(command, cwd=robolab, check=True, timeout=args.timeout)

    results = (output / "episode_results.jsonl").read_text().splitlines()
    episodes = [json.loads(row) for row in results]
    expected = args.runs * args.envs
    if len(episodes) != expected or {row["episode"] for row in episodes} != set(
        range(expected)
    ):
        raise RuntimeError(
            f"Expected {expected} unique completed episodes, read {len(episodes)}"
        )
    for row in episodes:
        if (
            row["task_name"] != args.task
            or row["policy"] != "cosmos3"
            or not isinstance(row["success"], bool)
            or row["episode_step"] < 1
        ):
            raise RuntimeError(
                f"Unexpected result for {args.task}, episode {row['episode']}"
            )
    successes = sum(row["success"] for row in episodes)
    summary = {
        "task": args.task,
        "model": args.model,
        "episodes": expected,
        "successes": successes,
        "success_rate": successes / expected,
        "simulator_seed": args.seed,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
