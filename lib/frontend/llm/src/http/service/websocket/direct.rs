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
use dynamo_model_card::{endpoint_type::EndpointType, frontend_config::DirectWebSockets};
use reqwest::Url;
use tokio_tungstenite::{Connector, connect_async_tls_with_config, tungstenite::Error as WsError};

use super::{State as ServiceState, relay, upgrade};
use crate::http::service::{RouteDoc, error::proxy_error};

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

struct Target {
    state: Arc<ServiceState>,
    url: Url,
    connector: Connector,
}

pub(in crate::http::service) fn routes(
    state: &Arc<ServiceState>,
    config: Option<&DirectWebSockets>,
) -> anyhow::Result<Vec<(EndpointType, Vec<RouteDoc>, Router)>> {
    let Some(config) = config else {
        return Ok(Vec::new());
    };
    let mut root = Url::parse(&config.api_root)?;
    let (scheme, connector) = match root.scheme() {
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
    root.set_scheme(scheme)
        .map_err(|_| anyhow::anyhow!("invalid WebSocket engine URL"))?;
    let mut routes = Vec::new();
    for &(endpoint, path) in config.routes() {
        let target = Arc::new(Target {
            state: state.clone(),
            url: root.join(path)?,
            connector: connector.clone(),
        });
        let route = Router::new().route(path, get(connect)).with_state(target);
        routes.push((endpoint, vec![RouteDoc::new(Method::GET, path)], route));
    }
    Ok(routes)
}

fn handshake_error(error: WsError) -> Response {
    // Upstream headers and diagnostics may contain credentials or request data.
    if let WsError::Http(response) = error {
        let status = response.status();
        match status {
            StatusCode::NOT_FOUND
            | StatusCode::METHOD_NOT_ALLOWED
            | StatusCode::NOT_IMPLEMENTED => {
                return proxy_error(status, "Upstream WebSocket route is unavailable");
            }
            StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => {
                return proxy_error(status, "Upstream WebSocket server is busy or unavailable");
            }
            _ if status.is_client_error() => {
                return proxy_error(status, "Upstream rejected the WebSocket request");
            }
            _ => {}
        }
    }
    proxy_error(
        StatusCode::BAD_GATEWAY,
        "Upstream WebSocket handshake failed",
    )
}

async fn connect(
    State(target): State<Arc<Target>>,
    RawQuery(query): RawQuery,
    client: WebSocketUpgrade,
) -> Response {
    let state = &target.state;
    // Direct passthrough requires exactly one configured engine. Its existing
    // model probe withdraws it from the catalog when it becomes unavailable.
    if !state.is_ready() || !state.manager().has_any_ready_model() {
        return proxy_error(StatusCode::SERVICE_UNAVAILABLE, "No ready WebSocket server");
    }
    let mut url = target.url.clone();
    url.set_query(query.as_deref());
    // Complete the upstream handshake first. A failed connection must never
    // be reported to a client as a successful protocol upgrade.
    let handshake =
        connect_async_tls_with_config(url.as_str(), None, true, Some(target.connector.clone()));
    let (upstream, _) = tokio::select! {
        biased;
        _ = state.cancel_token().cancelled() => {
            return proxy_error(StatusCode::SERVICE_UNAVAILABLE, "Frontend is shutting down");
        }
        result = tokio::time::timeout(HANDSHAKE_TIMEOUT, handshake) => match result {
            Ok(Ok(connection)) => connection,
            Ok(Err(error)) => return handshake_error(error),
            Err(_) => return proxy_error(StatusCode::GATEWAY_TIMEOUT, "Upstream WebSocket handshake timed out"),
        }
    };
    upgrade(client, state.clone(), move |writer, reader, _| {
        Box::pin(relay::relay(writer, reader, upstream))
    })
}
