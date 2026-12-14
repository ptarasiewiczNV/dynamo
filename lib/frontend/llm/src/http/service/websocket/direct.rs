// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in, direct OpenAI WebSockets. The backend owns session setup and all
//! application events, including any greeting sent before the first request.

use std::{sync::Arc, time::Duration};

use axum::{
    Router,
    extract::{RawQuery, State, ws::WebSocketUpgrade},
    http::{Method, StatusCode},
    response::Response,
    routing::get,
};
use reqwest::Url;
use tokio_tungstenite::{Connector, connect_async_tls_with_config};

use super::{State as ServiceState, relay, upgrade};
use crate::http::service::RouteDoc;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

struct Target {
    state: Arc<ServiceState>,
    url: Url,
    connector: Connector,
}

pub(in crate::http::service) fn router(
    state: Arc<ServiceState>,
    api_root: &str,
    path: &'static str,
) -> anyhow::Result<(Vec<RouteDoc>, Router)> {
    // Only the two paths registered by the HTTP service can reach an engine.
    // The incoming Host, path, credentials and upgrade headers stay on this hop.
    let mut url = Url::parse(api_root)?.join(path)?;
    let (scheme, connector) = match url.scheme() {
        "http" => ("ws", Connector::Plain),
        "https" => {
            // The workspace links both ring and aws-lc. Pick a provider locally.
            let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::ring::default_provider(),
            ))
            .with_safe_default_protocol_versions()?
            .with_root_certificates(rustls::RootCertStore::from_iter(
                webpki_roots::TLS_SERVER_ROOTS.iter().cloned(),
            ))
            .with_no_client_auth();
            ("wss", Connector::Rustls(Arc::new(tls)))
        }
        _ => anyhow::bail!("a direct WebSocket requires an HTTP(S) engine URL"),
    };
    url.set_scheme(scheme)
        .map_err(|_| anyhow::anyhow!("invalid WebSocket engine URL"))?;
    let target = Arc::new(Target {
        state,
        url,
        connector,
    });
    let route = Router::new().route(path, get(connect)).with_state(target);
    Ok((vec![RouteDoc::new(Method::GET, path)], route))
}

async fn connect(
    State(target): State<Arc<Target>>,
    RawQuery(query): RawQuery,
    client: WebSocketUpgrade,
) -> Result<Response, StatusCode> {
    let state = &target.state;
    // Direct passthrough requires exactly one configured engine. Its existing
    // model probe withdraws it from the catalog when it becomes unavailable.
    if !state.is_ready() || !state.manager().has_any_ready_model() {
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }
    let mut url = target.url.clone();
    url.set_query(query.as_deref());
    // Complete the upstream handshake first. A failed connection must never
    // be reported to a client as a successful protocol upgrade.
    let handshake =
        connect_async_tls_with_config(url.as_str(), None, true, Some(target.connector.clone()));
    let (upstream, _) = tokio::select! {
        biased;
        _ = state.cancel_token().cancelled() => return Err(StatusCode::SERVICE_UNAVAILABLE),
        result = tokio::time::timeout(HANDSHAKE_TIMEOUT, handshake) => {
            result.map_err(|_| StatusCode::GATEWAY_TIMEOUT)?
                .map_err(|_| StatusCode::BAD_GATEWAY)?
        }
    };
    Ok(upgrade(client, state.clone(), move |writer, reader, _| {
        Box::pin(relay::relay(writer, reader, upstream))
    }))
}
