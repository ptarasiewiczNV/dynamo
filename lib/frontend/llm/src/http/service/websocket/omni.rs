// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Route a native session before accepting the client upgrade.

use std::{sync::Arc, time::Duration};

use axum::{
    Router,
    extract::{
        RawQuery, State,
        ws::{CloseFrame, Message, WebSocketUpgrade, close_code},
    },
    http::{Method, StatusCode},
    response::Response,
    routing::get,
};
use dynamo_frontend_protocols::types::experimental::omni::{OmniFrame, SessionEndpoint};
use dynamo_model_card::endpoint_type::EndpointType;
use dynamo_runtime::engine::AsyncEngineContextProvider;
use dynamo_runtime::pipeline::{Context, ManyOut, RequestStream};
use dynamo_runtime::protocols::annotated::Annotated;
use futures::{SinkExt, StreamExt};
use tokio::{sync::mpsc, time::timeout};
use tokio_stream::wrappers::ReceiverStream;

use super::{
    CLOSE_DRAIN_TIMEOUT, Reader, SOCKET_WRITE_TIMEOUT, State as ServiceState, Writer,
    close_message, upgrade,
};
use crate::http::service::{RouteDoc, error::proxy_error};

pub(in crate::http::service) fn routes(
    state: &Arc<ServiceState>,
) -> Vec<(EndpointType, Vec<RouteDoc>, Router)> {
    [
        (
            EndpointType::Realtime,
            SessionEndpoint::Realtime,
            "/v1/realtime",
        ),
        (
            EndpointType::Audios,
            SessionEndpoint::Speech,
            "/v1/audio/speech/stream",
        ),
    ]
    .into_iter()
    .map(|(endpoint, kind, path)| {
        let route = Router::new()
            .route(path, get(connect))
            .with_state((state.clone(), kind));
        (endpoint, vec![RouteDoc::new(Method::GET, path)], route)
    })
    .collect()
}

fn refused(code: u16) -> Response {
    let (status, message) = match code {
        404 | 405 | 501 => (code, "Upstream WebSocket route is unavailable"),
        429 | 503 => (code, "Upstream WebSocket server is busy or unavailable"),
        400..=499 => (code, "Upstream rejected the WebSocket request"),
        _ => (502, "Upstream WebSocket handshake failed"),
    };
    proxy_error(
        StatusCode::from_u16(status).expect("known HTTP status"),
        message,
    )
}

#[derive(serde::Deserialize)]
struct SessionQuery {
    model: Option<String>,
}

async fn connect(
    State((state, endpoint)): State<(Arc<ServiceState>, SessionEndpoint)>,
    RawQuery(query): RawQuery,
    axum::extract::Query(params): axum::extract::Query<SessionQuery>,
    client: WebSocketUpgrade,
) -> Response {
    let manager = state.manager();
    let model = match params.model {
        Some(name) => name,
        None => {
            let names = manager.serving_ready_display_names();
            if names.len() > 1 {
                return proxy_error(
                    StatusCode::BAD_REQUEST,
                    "Specify a WebSocket model with ?model=",
                );
            }
            let Some(name) = names.into_iter().next() else {
                return proxy_error(StatusCode::SERVICE_UNAVAILABLE, "No ready WebSocket server");
            };
            name
        }
    };
    let Some(engine) = manager
        .get_committed_model(&model)
        .and_then(|model| model.omni_session_engine())
    else {
        return proxy_error(StatusCode::NOT_FOUND, "WebSocket model unavailable");
    };
    // A single queued frame bounds buffering in the client-to-engine direction.
    let (tx, rx) = mpsc::channel(1);
    let open = futures::stream::once(async move { OmniFrame::Open { endpoint, query } });
    let input = Context::new(RequestStream::new(Box::pin(
        open.chain(ReceiverStream::new(rx)),
    )));
    let stop = super::StopGeneration(input.context());
    let handshake = async {
        let mut output = engine.generate(input).await.ok()?;
        let first = output.next().await?.data?;
        Some((first, output))
    };
    let output = tokio::select! {
        biased;
        _ = state.cancel_token().cancelled() => return refused(503),
        response = timeout(Duration::from_secs(10), handshake) => match response {
            Ok(Some((OmniFrame::Ready, output))) => output,
            Ok(Some((OmniFrame::Rejected(status), _))) => return refused(status),
            Ok(_) => return refused(502),
            Err(_) => return proxy_error(StatusCode::GATEWAY_TIMEOUT, "Upstream WebSocket handshake timed out"),
        }
    };
    upgrade(client, state.clone(), move |writer, reader, _| {
        Box::pin(async move {
            let _stop = stop;
            relay(writer, reader, tx, output).await
        })
    })
}

async fn relay(
    writer: &mut Writer,
    reader: &mut Reader,
    tx: mpsc::Sender<OmniFrame>,
    mut output: ManyOut<Annotated<OmniFrame>>,
) -> Option<Message> {
    let upload = async move {
        while let Some(Ok(message)) = reader.next().await {
            let frame = match message {
                Message::Text(data) => OmniFrame::Text(data.into()),
                Message::Binary(data) => OmniFrame::Binary(data),
                Message::Close(close) => {
                    OmniFrame::Close(close.map(|f| (f.code, f.reason.to_string())))
                }
                Message::Ping(_) | Message::Pong(_) => continue,
            };
            let closing = matches!(frame, OmniFrame::Close(_));
            if tx.send(frame).await.is_err() || closing {
                break;
            }
        }
    };
    tokio::pin!(upload);
    loop {
        let frame = tokio::select! {
            _ = &mut upload => {
                // Poll the engine while it forwards the final client close.
                let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                    while output.next().await.is_some() {}
                }).await;
                return None;
            }
            item = output.next() => item.and_then(|event| event.data),
        };
        let message = match frame {
            Some(OmniFrame::Text(data)) => match data.try_into() {
                Ok(data) => Message::Text(data),
                Err(_) => return Some(close_message(close_code::INVALID, "invalid upstream text")),
            },
            Some(OmniFrame::Binary(data)) => Message::Binary(data),
            Some(OmniFrame::Close(reason)) => {
                return Some(Message::Close(reason.map(|(code, reason)| CloseFrame {
                    code,
                    reason: reason.into(),
                })));
            }
            _ => return Some(close_message(close_code::ERROR, "backend connection lost")),
        };
        if !matches!(
            timeout(SOCKET_WRITE_TIMEOUT, writer.send(message)).await,
            Ok(Ok(()))
        ) {
            return None;
        }
    }
}
