# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay a captured Lift episode against another server with observations held fixed."""

import argparse
import hashlib
import json
from pathlib import Path

from openpi_client import msgpack_numpy
from websockets.sync.client import connect

from benchmarks.robotics.droid import droid_actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, required=True, help="Original rollout JSON"
    )
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    chunks = []
    with connect(args.endpoint, compression=None, max_size=16 << 20) as ws:
        metadata = msgpack_numpy.unpackb(ws.recv(timeout=30))
        for expected in reference["chunks"]:
            step = expected["at_step"]
            payload = (args.capture / f"step-{step:04d}.msgpack").read_bytes()
            if hashlib.sha256(payload).hexdigest() != expected["request_sha256"]:
                raise ValueError(f"Capture and reference differ at step {step}")
            ws.send(payload)
            targets = droid_actions(msgpack_numpy.unpackb(ws.recv(timeout=300)))
            digest = hashlib.sha256(targets.tobytes()).hexdigest()
            chunks.append(
                {
                    "at_step": step,
                    "action_sha256": digest,
                    "match": digest == expected["action_sha256"]
                    and list(targets.shape) == expected["shape"],
                }
            )
    passed = (
        metadata == reference["metadata"]
        and bool(chunks)
        and all(c["match"] for c in chunks)
    )
    report = {
        "reference": args.reference.name,
        "endpoint": args.endpoint,
        "metadata": metadata,
        "exact": passed,
        "chunks": chunks,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Identical action chunks: {sum(c['match'] for c in chunks)}/{len(chunks)}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
