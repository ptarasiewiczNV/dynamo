// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Routed bidirectional sessions for model servers with native protocols.

use dynamo_frontend_protocols::types::experimental::omni::OmniFrame;
pub type OmniSessionEngine = dynamo_runtime::pipeline::BidirectionalStreamingEngine<
    OmniFrame,
    dynamo_runtime::protocols::annotated::Annotated<OmniFrame>,
>;
