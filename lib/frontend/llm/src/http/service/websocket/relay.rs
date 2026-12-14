// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A message relay for an already upgraded client and backend. Each WebSocket
//! implementation answers its own pings and queues replies to incoming Close.

use axum::{
    body::Bytes,
    extract::ws::{CloseFrame, Message, close_code},
};
use futures::{
    SinkExt, StreamExt,
    stream::{SplitSink, SplitStream},
};
use tokio::{net::TcpStream, time::timeout};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream,
    tungstenite::{Message as Upstream, protocol::CloseFrame as UpstreamClose},
};

use super::{CLOSE_DRAIN_TIMEOUT, Reader, SOCKET_WRITE_TIMEOUT, Writer, close_message};

type Backend = WebSocketStream<MaybeTlsStream<TcpStream>>;

enum End {
    ClientClose(Option<UpstreamClose>),
    BackendClose(Option<CloseFrame>),
    ClientGone,
    BackendGone,
}

pub(in crate::http::service) async fn relay(
    writer: &mut Writer,
    reader: &mut Reader,
    upstream: Backend,
) -> Option<Message> {
    let (mut tx, mut rx) = upstream.split();
    // Each direction waits for its write before reading another message. A
    // blocked write leaves the other direction runnable, and cancelling this
    // session drops both halves of the upstream socket together.
    let end = tokio::select! {
        end = upload(reader, &mut tx) => end,
        end = download(writer, &mut rx) => end,
    };
    match end {
        End::ClientClose(frame) => {
            // Flush the client's automatic reply while the backend completes
            // its own closing handshake. Discard in-flight backend output.
            let close = async {
                if tx.send(Upstream::Close(frame)).await.is_ok() {
                    while let Some(Ok(message)) = rx.next().await {
                        if matches!(message, Upstream::Close(_)) {
                            break;
                        }
                    }
                }
            };
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                tokio::join!(writer.flush(), close)
            })
            .await;
            None
        }
        End::BackendClose(frame) => {
            // The common upgrade handler drains the client's reply on return.
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                tokio::join!(tx.flush(), writer.send(Message::Close(frame)))
            })
            .await;
            None
        }
        End::ClientGone => {
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, tx.close()).await;
            None
        }
        End::BackendGone => Some(close_message(close_code::ERROR, "backend connection lost")),
    }
}

// Axum keeps its tungstenite conversions private. Both text wrappers already
// guarantee UTF-8. Revalidate the shared bytes without copying the payload.
fn text<T: TryFrom<Bytes, Error = std::str::Utf8Error>>(value: impl Into<Bytes>) -> T {
    T::try_from(value.into()).expect("WebSocket text is valid UTF-8")
}

async fn upload(reader: &mut Reader, tx: &mut SplitSink<Backend, Upstream>) -> End {
    while let Some(Ok(message)) = reader.next().await {
        let message = match message {
            Message::Text(payload) => Upstream::Text(text(payload)),
            Message::Binary(payload) => Upstream::Binary(payload),
            Message::Ping(_) | Message::Pong(_) => continue,
            Message::Close(frame) => {
                return End::ClientClose(frame.map(|f| UpstreamClose {
                    code: f.code.into(),
                    reason: text(f.reason),
                }));
            }
        };
        if !matches!(
            timeout(SOCKET_WRITE_TIMEOUT, tx.send(message)).await,
            Ok(Ok(()))
        ) {
            return End::BackendGone;
        }
    }
    End::ClientGone
}

async fn download(writer: &mut Writer, rx: &mut SplitStream<Backend>) -> End {
    while let Some(Ok(message)) = rx.next().await {
        let message = match message {
            Upstream::Text(payload) => Message::Text(text(payload)),
            Upstream::Binary(payload) => Message::Binary(payload),
            Upstream::Ping(_) | Upstream::Pong(_) => continue,
            Upstream::Close(frame) => {
                return End::BackendClose(frame.map(|f| CloseFrame {
                    code: f.code.into(),
                    reason: text(f.reason),
                }));
            }
            // Tungstenite never exposes raw frames to the read side.
            Upstream::Frame(_) => return End::BackendGone,
        };
        if !matches!(
            timeout(SOCKET_WRITE_TIMEOUT, writer.send(message)).await,
            Ok(Ok(()))
        ) {
            return End::ClientGone;
        }
    }
    End::BackendGone
}
