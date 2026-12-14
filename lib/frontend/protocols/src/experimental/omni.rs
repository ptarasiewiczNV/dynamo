// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frames for a direct, bidirectional inference session.

use bytes::Bytes;

/// Per-model capability published by the direct host.
pub const SESSION_CAPABILITY: &str = "dynamo.omni.sessions";
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum SessionEndpoint {
    Realtime,
    Speech,
}

/// Open is always first. The backend accepts or rejects before the client upgrades.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum OmniFrame {
    Open {
        endpoint: SessionEndpoint,
        query: Option<String>,
    },
    Ready,
    Rejected(u16),
    Text(Bytes),
    Binary(Bytes),
    Close(Option<(u16, String)>),
}
