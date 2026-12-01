/*! Live Client HTTP/WebSocket Transport */
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reqwest::cookie::CookieStore;
use reqwest::header::{COOKIE, HeaderMap, HeaderValue};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

use super::controller::compute_backoff_delay;
use crate::{
    PokerError, PokerResult,
    live::{GuestResponse, JoinRoomPayload},
};

pub(super) type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

const WS_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/** Pre-formatted HTTP endpoints for live room start and action submission. */
pub(super) struct LiveEndpoints {
    pub start_url: String,
    pub act_url: String,
}

impl LiveEndpoints {
    pub(super) fn new(url: &str, room: &str) -> Self {
        let base_url = url.trim_end_matches('/');
        Self {
            start_url: format!("{base_url}/api/game/start?room={room}"),
            act_url: format!("{base_url}/api/game/act?room={room}"),
        }
    }
}

pub(super) async fn open_ws_stream(
    url: &str,
    room: &str,
    jar: &reqwest::cookie::Jar,
) -> PokerResult<WsStream> {
    let ws_scheme = if url.starts_with("https://") {
        "wss"
    } else {
        "ws"
    };
    let domain = url
        .split("://")
        .nth(1)
        .unwrap_or("localhost:8090")
        .trim_end_matches('/');
    let ws_url = format!("{ws_scheme}://{domain}/api/game/ws?room={room}");

    let mut request = ws_url
        .into_client_request()
        .map_err(|e| PokerError::Protocol(e.to_string()))?;
    let cookies_url = reqwest::Url::parse(url).map_err(|e| PokerError::Protocol(e.to_string()))?;
    if let Some(cookie_header) = jar.cookies(&cookies_url)
        && let Ok(val) = HeaderValue::from_bytes(cookie_header.as_bytes())
    {
        let headers: &mut HeaderMap = request.headers_mut();
        headers.insert(COOKIE, val);
    }

    let (ws_stream, _) = tokio::time::timeout(WS_CONNECT_TIMEOUT, connect_async(request))
        .await
        .map_err(|_| {
            PokerError::Timeout(format!("WebSocket handshake timed out for '{room}'"))
        })??;
    tracing::info!(room = %room, "WebSocket connected");
    Ok(ws_stream)
}

pub(super) async fn connect_live_ws(
    url: &str,
    room: &str,
    name: &str,
) -> PokerResult<Option<(Arc<reqwest::cookie::Jar>, reqwest::Client, String, WsStream)>> {
    let jar = Arc::new(reqwest::cookie::Jar::default());
    let client = reqwest::Client::builder()
        .cookie_provider(Arc::clone(&jar))
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(15))
        .build()?;

    let base_url = url.trim_end_matches('/');
    let login_url = format!("{base_url}/api/auth/guest");
    let resp = client
        .post(&login_url)
        .json(&serde_json::json!({ "username": name }))
        .send()
        .await?;

    if !resp.status().is_success() {
        tracing::error!(status = %resp.status(), "Failed guest login");
        return Ok(None);
    }

    let user_info: GuestResponse = resp.json().await?;
    let player_id = user_info.uuid;
    tracing::info!(player_id = %player_id, chips = user_info.chips, "Logged in as guest");

    let join_url = format!("{base_url}/api/game/players?room={room}");
    if let Err(e) = client
        .post(&join_url)
        .json(&JoinRoomPayload {
            uuid: player_id.clone(),
        })
        .send()
        .await
    {
        tracing::warn!(room = %room, error = %e, "Room join request error");
    }
    tracing::info!(room = %room, "Joined room and starting hand");

    /* Trigger initial start in case table is waiting */
    let start_url = format!("{base_url}/api/game/start?room={room}");
    let _ = client.post(&start_url).send().await;

    let ws_stream = open_ws_stream(url, room, &jar).await?;
    Ok(Some((jar, client, player_id, ws_stream)))
}

pub(super) async fn next_ws_stream(
    url: &str,
    room: &str,
    jar: &reqwest::cookie::Jar,
    current_ws: &mut Option<WsStream>,
    attempt: &mut u32,
    shutdown: &AtomicBool,
) -> Option<WsStream> {
    while !shutdown.load(Ordering::Relaxed) {
        if let Some(ws) = current_ws.take() {
            *attempt = 0;
            return Some(ws);
        }
        match open_ws_stream(url, room, jar).await {
            Ok(ws) => {
                *attempt = 0;
                return Some(ws);
            }
            Err(e) => {
                let seed = u64::from(*attempt) ^ (room.len() as u64).wrapping_shl(16);
                let delay = compute_backoff_delay(*attempt, seed);
                tracing::warn!(
                    room = %room,
                    attempt = *attempt,
                    retry_ms = delay.as_millis() as u64,
                    error = %e,
                    "WebSocket reconnect failed; backing off"
                );
                tokio::time::sleep(delay).await;
                *attempt = attempt.saturating_add(1);
            }
        }
    }
    None
}
