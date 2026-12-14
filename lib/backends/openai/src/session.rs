// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A selected replica owns the WebSocket and its application protocol.

use std::{sync::Arc, time::Duration};

use bytes::Bytes;
use dynamo_backend_common::{
    DynamoError,
    error::{cannot_connect, invalid_argument, stream_incomplete},
    experimental::omni::{OmniFrame, SessionEndpoint, SessionInput, SessionOutput},
};
use futures::{SinkExt, StreamExt};
use reqwest::Url;
use tokio::time::timeout;
use tokio_tungstenite::{
    Connector, connect_async_tls_with_config,
    tungstenite::{Error as WsError, Message, protocol::CloseFrame},
};

pub(super) fn connector(base: &Url) -> Result<Connector, DynamoError> {
    if base.scheme() == "http" {
        return Ok(Connector::Plain);
    }
    // Both ring and aws-lc are linked. Select the provider locally.
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|_| cannot_connect("cannot configure WebSocket TLS"))?
    .with_root_certificates(rustls::RootCertStore::from_iter(
        webpki_roots::TLS_SERVER_ROOTS.iter().cloned(),
    ))
    .with_no_client_auth();
    Ok(Connector::Rustls(Arc::new(tls)))
}

pub(super) async fn connect(
    base: &Url,
    connector: Connector,
    mut input: SessionInput,
) -> Result<SessionOutput, DynamoError> {
    let Some(OmniFrame::Open { endpoint, query }) = input.next().await else {
        return Err(invalid_argument("an Omni session must start with Open"));
    };
    let path = match endpoint {
        SessionEndpoint::Realtime => "realtime",
        SessionEndpoint::Speech => "audio/speech/stream",
    };
    let mut url = base.join(path).expect("static path");
    url.set_query(query.as_deref());
    let scheme = if base.scheme() == "https" {
        "wss"
    } else {
        "ws"
    };
    url.set_scheme(scheme).expect("HTTP(S) to WS(S)");
    let socket = match connect_async_tls_with_config(url.as_str(), None, true, Some(connector))
        .await
    {
        Ok((socket, _)) => socket,
        Err(WsError::Http(response)) => {
            let code = response.status().as_u16();
            return Ok(futures::stream::once(async move { Ok(OmniFrame::Rejected(code)) }).boxed());
        }
        Err(_) => return Err(cannot_connect("upstream WebSocket handshake failed")),
    };
    let (mut writer, mut reader) = socket.split();
    Ok(async_stream::try_stream! {
        yield OmniFrame::Ready;
        let mut upload = Box::pin(upload(&mut writer, input));
        loop {
            let message = tokio::select! {
                sent = &mut upload => sent.map(|_| None),
                received = reader.next() => Ok(Some(received)),
            };
            let Some(message) = message? else { break };
            match message {
                Some(Ok(Message::Text(data))) => yield OmniFrame::Text(Bytes::from(data)),
                Some(Ok(Message::Binary(data))) => yield OmniFrame::Binary(data),
                Some(Ok(Message::Close(frame))) => {
                    // Reading Close queues the protocol acknowledgement.
                    drop(upload);
                    let _ = timeout(Duration::from_secs(5), writer.flush()).await;
                    yield OmniFrame::Close(frame.map(|f| (f.code.into(), f.reason.to_string())));
                    break;
                }
                Some(Ok(_)) => continue,
                _ => Err(stream_incomplete("upstream WebSocket disconnected"))?,
            }
        }
    }
    .boxed())
}

async fn upload(
    writer: &mut (impl futures::Sink<Message> + Unpin),
    mut input: SessionInput,
) -> Result<(), DynamoError> {
    while let Some(frame) = input.next().await {
        let message = match frame {
            OmniFrame::Text(data) => Message::Text(
                data.try_into()
                    .map_err(|_| invalid_argument("invalid UTF-8"))?,
            ),
            OmniFrame::Binary(data) => Message::Binary(data),
            OmniFrame::Close(reason) => Message::Close(reason.map(|(code, reason)| CloseFrame {
                code: code.into(),
                reason: reason.into(),
            })),
            _ => return Err(invalid_argument("unexpected session control frame")),
        };
        let closing = message.is_close();
        timeout(Duration::from_secs(5), writer.send(message))
            .await
            .map_err(|_| stream_incomplete("WebSocket write timed out"))?
            .map_err(|_| stream_incomplete("WebSocket write failed"))?;
        if closing {
            break;
        }
    }
    Ok(())
}
