# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Short Cosmos3 DROID feedback loop using robosuite's Panda Lift task."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import robosuite
from openpi_client import msgpack_numpy
from robosuite.controllers import (
    load_composite_controller_config,
    load_part_controller_config,
)
from websockets.sync.client import connect

from benchmarks.robotics.droid import droid_actions


def joint_observation(env, obs):
    # Each Panda finger travels 4 cm. DROID reports 1 for a closed gripper.
    closed = np.clip(1 - np.abs(obs["robot0_gripper_qpos"]).sum() / 0.08, 0, 1)
    joints = env.robots[0].get_robot_joint_positions()
    return joints.astype(np.float32), np.array([closed], dtype=np.float32)


def step_droid(env, row):
    command = row.copy()
    command[-1] = 1.0 if row[-1] > 0.5 else -1.0
    return env.step(command)


def observation(env, obs):
    # MuJoCo reads pixels from the bottom left. Compose the three upright RGB
    # views in the same layout as RoboLab's Cosmos3Client.
    def render(camera, width, height):
        return env.sim.render(width=width, height=height, camera_name=camera)[::-1]

    image = np.vstack(
        (
            render("robot0_eye_in_hand", 640, 360),
            np.hstack((render("agentview", 320, 180), render("sideview", 320, 180))),
        )
    )
    joints, gripper = joint_observation(env, obs)
    return {
        "prompt": "Pick up the cube.",
        "observation/image": image,
        "observation/joint_position": joints,
        "observation/gripper_position": gripper,
    }


def make_lift(seed, steps, control_hz=15):
    config = load_composite_controller_config(robot="Panda")
    arm = load_part_controller_config(default_controller="JOINT_POSITION")
    arm.update(input_type="absolute", gripper={"type": "GRIP"})
    config["body_parts"]["right"] = arm
    np.random.seed(seed)
    return robosuite.make(
        "Lift",
        robots="Panda",
        controller_configs=config,
        control_freq=control_hz,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        reward_shaping=False,
        seed=seed,
        horizon=steps,
        hard_reset=False,
    )


def rollout(args):
    if args.capture is not None:
        args.capture.mkdir(parents=True, exist_ok=False)
    env = make_lift(args.seed, args.steps)
    chunks = []
    steps = 0
    success = False
    session = str(uuid4())
    try:
        obs = env.reset()
        initial_height = float(obs["cube_pos"][2])
        initial_joints = env.robots[0].get_robot_joint_positions().copy()
        max_joint_change = 0.0
        max_height = initial_height
        with connect(args.endpoint, compression=None, max_size=16 << 20) as ws:
            metadata = msgpack_numpy.unpackb(ws.recv(timeout=30))
            if metadata.get("action_space") != "joint_position":
                raise ValueError(
                    f"Expected a joint-position DROID policy, got {metadata}"
                )
            while steps < args.steps and not success:
                request = observation(env, obs)
                request.update(session_id=session, seed=args.seed + len(chunks))
                if args.denoising_steps is not None:
                    request["sampling_params"] = {
                        "num_inference_steps": args.denoising_steps
                    }
                payload = msgpack_numpy.packb(request)
                if args.capture is not None:
                    (args.capture / f"step-{steps:04d}.msgpack").write_bytes(payload)
                started = time.monotonic()
                ws.send(payload)
                reply = ws.recv(timeout=300)
                latency = time.monotonic() - started
                actions = droid_actions(msgpack_numpy.unpackb(reply))
                chunks.append(
                    {
                        "at_step": steps,
                        "shape": list(actions.shape),
                        "request_sha256": hashlib.sha256(payload).hexdigest(),
                        "latency_s": latency,
                        "image_sha256": hashlib.sha256(
                            request["observation/image"].tobytes()
                        ).hexdigest(),
                        "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
                    }
                )
                for row in actions[: min(args.replan, args.steps - steps)]:
                    obs, reward, done, _ = step_droid(env, row)
                    joint_delta = (
                        env.robots[0].get_robot_joint_positions() - initial_joints
                    )
                    max_joint_change = max(
                        max_joint_change, float(np.abs(joint_delta).max())
                    )
                    max_height = max(max_height, float(obs["cube_pos"][2]))
                    steps += 1
                    success = bool(reward > 0)
                    if success or done:
                        break
    finally:
        env.close()
    return {
        "task": "robosuite/Lift",
        "endpoint": args.endpoint,
        "seed": args.seed,
        "replan": args.replan,
        "denoising_steps_override": args.denoising_steps,
        "step_limit": args.steps,
        "steps": steps,
        "success": success,
        "max_cube_rise_m": max_height - initial_height,
        "max_joint_displacement_rad": max_joint_change,
        "metadata": metadata,
        "chunks": chunks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint", required=True, help="OpenPI WebSocket URI, including model query"
    )
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--replan", type=int, default=32)
    parser.add_argument(
        "--denoising-steps", type=int, help="Override the policy's diffusion step count"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--capture",
        type=Path,
        help="Save exact OpenPI requests to a fresh directory for replay",
    )
    args = parser.parse_args()
    if min(args.steps, args.replan) < 1:
        parser.error("--steps and --replan must be positive")
    if args.denoising_steps is not None and args.denoising_steps < 1:
        parser.error("--denoising-steps must be positive")
    report = rollout(args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Lift success={report['success']}, steps={report['steps']}, chunks={len(report['chunks'])}"
    )


if __name__ == "__main__":
    main()
