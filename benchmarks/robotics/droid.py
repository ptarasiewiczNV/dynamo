# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DROID action validation shared by the simulator and fixed-input replay."""

import numpy as np


def droid_actions(reply) -> np.ndarray:
    """Extract a finite floating-point chunk of seven joint targets and a gripper command."""
    if isinstance(reply, dict):
        if reply.get("type") == "error":
            raise ValueError(f"OpenPI policy error: {reply.get('message')}")
        reply = reply.get("actions", reply.get("action"))
    if not (
        isinstance(reply, np.ndarray)
        and reply.dtype.kind == "f"
        and reply.ndim == 2
        and reply.shape[0] > 0
        and reply.shape[1] == 8
        and np.isfinite(reply).all()
    ):
        raise ValueError(
            "Expected a finite floating-point DROID [horizon, 8] action chunk"
        )
    return reply
