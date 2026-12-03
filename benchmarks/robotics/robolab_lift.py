# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the MuJoCo Panda Lift task with RoboLab's Cosmos3Client."""

import argparse
import hashlib
import inspect
import json
import subprocess
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import robosuite
import torch
from policies.cosmos3.client import Cosmos3Client

from benchmarks.robotics.droid import droid_actions
from benchmarks.robotics.robosuite_lift import joint_observation, make_lift, step_droid

CAMERAS = {
    "wrist_cam": "robot0_eye_in_hand",
    "over_shoulder_left_camera": "agentview",
    "over_shoulder_right_camera": "sideview",
}


def observation(env, obs):
    images = {}
    for name, camera in CAMERAS.items():
        rgb = env.sim.render(width=640, height=360, camera_name=camera)
        # RoboLab expects upright images with a leading environment dimension.
        images[name] = torch.from_numpy(rgb[::-1].copy()).unsqueeze(0)
    joints, gripper = joint_observation(env, obs)
    return {
        "image_obs": images,
        "proprio_obs": {
            "arm_joint_pos": torch.from_numpy(joints).unsqueeze(0),
            "gripper_pos": torch.from_numpy(gripper).unsqueeze(0),
        },
    }


def rollout(env, client, steps, *, episode=0, start_barrier=None):
    metadata = client.client.server_metadata
    # Native Cosmos sends {}. Omni advertises its action space explicitly.
    if metadata and metadata.get("action_space") != "joint_position":
        raise ValueError(f"Expected a joint-position DROID policy, got {metadata}")
    instruction = "Pick up the cube."
    client.prepare_episode(episode, instruction)
    obs = env.reset()
    initial_height = float(obs["cube_pos"][2])
    initial_joints = env.robots[0].get_robot_joint_positions().copy()
    max_joint_change = 0.0
    max_height = initial_height
    chunks = []
    for step in range(steps):
        raw = observation(env, obs)
        if step == 0:
            if start_barrier is not None:
                start_barrier.wait()
            started = time.monotonic()
        start = time.monotonic()
        action = client.infer(raw, instruction, env_id=0)["action"]
        latency = time.monotonic() - start
        # Read the pinned client's actual cursor after infer() so short chunks
        # or a changed replan interval are visible in the report.
        if client._counters[0] == 1:
            chunk = droid_actions(client._chunks[0])
            chunks.append(
                {
                    "at_step": step,
                    "shape": list(chunk.shape),
                    "postprocessed_action_sha256": hashlib.sha256(
                        chunk.tobytes()
                    ).hexdigest(),
                    "client_infer_s": latency,
                    "start_s": start,
                }
            )
        obs, reward, done, _ = step_droid(env, action)
        joint_delta = env.robots[0].get_robot_joint_positions() - initial_joints
        max_joint_change = max(max_joint_change, float(np.abs(joint_delta).max()))
        max_height = max(max_height, float(obs["cube_pos"][2]))
        if done or reward > 0:
            break
    return {
        "task": "robosuite/Lift",
        "robosuite_version": robosuite.__version__,
        "metadata": metadata,
        "steps": step + 1,
        "start_s": started,
        "end_s": time.monotonic(),
        "open_loop_horizon": client.open_loop_horizon,
        "success": bool(reward > 0),
        "max_cube_rise_m": max_height - initial_height,
        "max_joint_displacement_rad": max_joint_change,
        "chunks": chunks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="OpenPI WebSocket URI")
    parser.add_argument("--seed", type=int, default=0, help="Simulator seed")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    client_dir = Path(inspect.getfile(Cosmos3Client)).resolve().parent
    revision = subprocess.check_output(
        ["git", "-C", str(client_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    with closing(Cosmos3Client(remote_uri=args.endpoint)) as client:
        with closing(make_lift(args.seed, args.steps)) as env:
            report = rollout(env, client, args.steps)
    report.update(
        endpoint=args.endpoint,
        robolab_commit=revision,
        sim_seed=args.seed,
        policy_seed=None,
        step_limit=args.steps,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Lift success={report['success']}, steps={report['steps']}, chunks={len(report['chunks'])}"
    )


if __name__ == "__main__":
    main()
