// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One ordered inference exchange at a time on a shared, server-first policy socket.

use std::num::NonZeroU16;
use std::sync::{Arc, Weak};
use std::time::Duration;

use anyhow::{Context as _, Result, bail, ensure};
use async_stream::stream;
use bytes::Bytes;
use dynamo_frontend_protocols::types::{ActionFrame, ActionFrameKind};
use dynamo_runtime::engine::{AsyncEngineContextProvider, ResponseStream};
use dynamo_runtime::pipeline::{ManyIn, ManyOut};
use dynamo_runtime::protocols::annotated::Annotated;
use futures::{SinkExt, StreamExt};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::time::{Instant, timeout, timeout_at};
use tokio_tungstenite::tungstenite::Message;

use super::engine::{CLOSE_DRAIN_TIMEOUT, PolicySocket};

mod wire;

const BATCH_TARGET_BYTES: usize = 16 * 1024 * 1024;
const BATCH_QUEUE_CAPACITY: usize = 16;
const BATCH_WINDOW: Duration = Duration::from_millis(1);

struct Observation {
    data: Bytes,
    deadline: Instant,
    result: oneshot::Sender<Bytes>,
}

pub(super) struct BatchConnection {
    metadata: Bytes,
    requests: mpsc::Sender<Observation>,
}

pub(super) struct Batcher {
    max_size: NonZeroU16,
    // Drop the upstream socket when the last client leaves.
    connection: Mutex<Weak<BatchConnection>>,
}

impl Batcher {
    pub(super) fn new(max_size: NonZeroU16) -> Self {
        Self {
            max_size,
            connection: Mutex::default(),
        }
    }

    pub(super) async fn connect(
        &self,
        dial: impl Future<Output = Result<PolicySocket>>,
    ) -> Result<Arc<BatchConnection>> {
        let mut connection = self.connection.lock().await;
        if let Some(active) = connection.upgrade()
            && !active.requests.is_closed()
        {
            return Ok(active);
        }
        let mut socket = dial.await?;
        let metadata = timeout(Duration::from_secs(5), receive(&mut socket)).await??;
        ensure!(
            wire::is_single_map(&metadata),
            "invalid OpenPI policy metadata"
        );
        let (tx, rx) = mpsc::channel(BATCH_QUEUE_CAPACITY);
        let active = Arc::new(BatchConnection {
            metadata,
            requests: tx,
        });
        *connection = Arc::downgrade(&active);
        let max_size = usize::from(self.max_size.get());
        tokio::spawn(async move {
            if let Err(error) = serve(socket, rx, max_size).await {
                tracing::warn!(%error, "OpenPI batch connection ended");
            }
        });
        Ok(active)
    }
}

impl BatchConnection {
    pub(super) fn session(
        self: Arc<Self>,
        input: ManyIn<ActionFrame>,
    ) -> Result<ManyOut<Annotated<ActionFrame>>> {
        let (requests, context) = input.into_parts();
        let mut requests = requests.take().context("missing OpenPI request stream")?;
        let output = stream! {
            yield Annotated::from_data(ActionFrame::binary(self.metadata.clone()));
            loop {
                let frame = tokio::select! {
                    biased;
                    _ = self.requests.closed() => {
                        yield Annotated::from_error("OpenPI batch connection lost");
                        break;
                    }
                    frame = requests.next() => frame,
                };
                let Some(frame) = frame else { break };
                if frame.kind == ActionFrameKind::Close { break; }
                if frame.kind != ActionFrameKind::Binary || !wire::is_single_map(&frame.data) {
                    yield Annotated::from_data(ActionFrame {
                        kind: ActionFrameKind::Close,
                        code: Some(1007),
                        reason: Some("expected one MessagePack observation map".into()),
                        data: Bytes::new(),
                    });
                    break;
                }
                let (result, reply) = oneshot::channel();
                let request = Observation { data: frame.data, deadline: Instant::now() + BATCH_WINDOW, result };
                if self.requests.send(request).await.is_ok() && let Ok(data) = reply.await {
                    yield Annotated::from_data(ActionFrame::binary(data));
                } else {
                    yield Annotated::from_error("OpenPI batch inference failed");
                    break;
                }
            }
        };
        Ok(ResponseStream::new(Box::pin(output), context.context()))
    }
}

async fn receive(socket: &mut PolicySocket) -> Result<Bytes> {
    while let Some(message) = socket.next().await {
        match message? {
            Message::Binary(data) => return Ok(data),
            Message::Ping(_) | Message::Pong(_) => continue,
            Message::Close(_) => break,
            _ => bail!("expected a binary OpenPI policy message"),
        }
    }
    bail!("OpenPI policy closed the connection")
}

async fn serve(
    mut socket: PolicySocket,
    mut rx: mpsc::Receiver<Observation>,
    max_size: usize,
) -> Result<()> {
    let mut batch = Vec::new();
    loop {
        let first = tokio::select! {
            first = rx.recv() => match first {
                Some(first) => first,
                None => break,
            },
            message = receive(&mut socket) => {
                message?;
                bail!("unexpected unsolicited OpenPI policy message");
            }
        };
        let deadline = first.deadline;
        let mut bytes = first.data.len();
        batch.push(first);
        // Stop collecting after 16 MiB. One final observation can take the batch to 32 MiB.
        while batch.len() < max_size && bytes < BATCH_TARGET_BYTES {
            let Ok(Some(next)) = timeout_at(deadline, rx.recv()).await else {
                break;
            };
            bytes += next.data.len();
            batch.push(next);
        }
        batch.retain(|obs| !obs.result.is_closed());
        if batch.is_empty() {
            continue;
        }

        let mut payload = Vec::with_capacity(bytes + 5);
        rmp::encode::write_array_len(&mut payload, batch.len() as u32)?;
        for obs in &mut batch {
            payload.extend_from_slice(&std::mem::take(&mut obs.data));
        }
        let results = timeout(Duration::from_secs(60), async {
            socket.send(Message::Binary(payload.into())).await?;
            wire::split_results(receive(&mut socket).await?, batch.len())
        })
        .await
        .context("OpenPI batch inference timed out")??;
        for (obs, result) in batch.drain(..).zip(results) {
            let _ = obs.result.send(result);
        }
    }
    timeout(CLOSE_DRAIN_TIMEOUT, socket.close(None)).await??;
    Ok(())
}
