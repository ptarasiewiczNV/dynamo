// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct inference for servers that own preprocessing and session protocols.

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use serde_json::Value;

use crate::{DynamoError, EngineConfig, GenerateContext};
pub use dynamo_frontend_protocols::types::experimental::omni::{OmniFrame, SessionEndpoint};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Chat,
    Completion,
    Speech,
}

pub struct OmniRequest {
    pub operation: Operation,
    pub body: Value,
}

pub enum OmniChunk {
    Json(Value),
    Audio { format: String, bytes: Bytes },
}

pub type OmniStream = BoxStream<'static, Result<OmniChunk, DynamoError>>;
pub type SessionInput = BoxStream<'static, OmniFrame>;
pub type SessionOutput = BoxStream<'static, Result<OmniFrame, DynamoError>>;

/// Both operations share one registration, health check and lifetime. Dropping
/// either output stream must release its upstream request or session.
#[async_trait]
pub trait OmniEngine: Send + Sync + 'static {
    async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>;

    async fn generate(
        &self,
        request: OmniRequest,
        ctx: GenerateContext,
    ) -> Result<OmniStream, DynamoError>;

    /// Route once, before the first client message. The backend may speak first.
    async fn generate_bidirectional(
        &self,
        input: SessionInput,
    ) -> Result<SessionOutput, DynamoError>;

    async fn engine_lost(&self) -> DynamoError {
        std::future::pending().await
    }

    async fn cleanup(&self) -> Result<(), DynamoError>;
}
