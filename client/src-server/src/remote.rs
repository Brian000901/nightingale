use axum::{
    extract::{Request, State},
    http::{header, HeaderValue, StatusCode},
    middleware::Next,
    response::Response,
};

use base64::{engine::general_purpose::STANDARD, Engine as _};

use crate::state::AppState;

/// Optional protected self-hosted room. The host and authorized DJ use HTTP
/// Basic authentication; paired guests may only append songs and read status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoomRole {
    Operator,
    Guest,
}

pub(crate) const GUEST_COMMANDS: &[&str] = &[
    "load_playback_queue",
    "add_playback_queue_entry",
    "load_songs",
    "load_interface_language",
    "load_playback_status",
    "load_playback_progress",
];

pub(crate) async fn protected_room(
    State(state): State<AppState>,
    mut request: Request,
    next: Next,
) -> Response {
    let Ok(password) = std::env::var("NIGHTINGALE_OPERATOR_PASSWORD") else {
        return next.run(request).await;
    };
    if password.is_empty() {
        return Response::builder().status(StatusCode::SERVICE_UNAVAILABLE)
            .body("operator password cannot be empty".into()).unwrap_or_default();
    }
    let operator = request.headers().get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Basic "))
        .and_then(|value| STANDARD.decode(value).ok())
        .and_then(|value| String::from_utf8(value).ok())
        .is_some_and(|value| constant_time_eq(&value, &format!("operator:{password}")));
    if operator {
        // Browser Basic credentials may be sent automatically. Do not accept
        // state-changing cross-site requests or cross-site WebSocket upgrades.
        let sensitive = request.method() != axum::http::Method::GET || request.uri().path() == "/ws";
        let cross_site = request.headers().get("sec-fetch-site")
            .is_some_and(|site| site == "cross-site" || site == "same-site");
        if sensitive && cross_site {
            return Response::builder().status(StatusCode::FORBIDDEN)
                .body("cross-site request rejected".into()).unwrap_or_default();
        }
        request.extensions_mut().insert(RoomRole::Operator);
        return next.run(request).await;
    }
    let path = request.uri().path();
    // The embedded frontend assets contain no room data.
    if path.starts_with("/assets/") || PUBLIC_PATHS.contains(&path) {
        return next.run(request).await;
    }
    let guest_path = matches!(path, "/q" | "/ws" | "/api/asset" | "/api/room-role")
        || path.strip_prefix("/api/cmd/").is_some_and(|name| GUEST_COMMANDS.contains(&name));
    if guest_path {
        request.extensions_mut().insert(RoomRole::Guest);
        return require_token(State(state), request, next).await;
    }
    // A paired guest must not receive an accidental elevation/login prompt
    // when trying a privileged API. Interactive navigation to / does prompt.
    if path.starts_with("/api/") || path.starts_with("/media/") {
        return Response::builder().status(StatusCode::FORBIDDEN)
            .body("operator authentication required".into()).unwrap_or_default();
    }
    Response::builder().status(StatusCode::UNAUTHORIZED)
        .header(header::WWW_AUTHENTICATE, "Basic realm=\"Nightingale operator\"")
        .body("Sign in as operator".into()).unwrap_or_default()
}

/// Cookie the phone receives after a valid `?t=` link, so assets, XHR, and the
/// WebSocket handshake are authorised without repeating the token in URLs.
pub(crate) const COOKIE: &str = "nightingale_remote";

/// Commands the phone surface may dispatch. Everything else in `app-api` stays
/// host-only: the desktop adapter mounts this router without `/api/cmd` for any
/// other command, and the self-hosted server rejects them outright here.
pub(crate) const REMOTE_COMMANDS: &[&str] = &[
    "load_playback_queue",
    "load_remote_backgrounds",
    "select_remote_background",
    "add_playback_queue_entry",
    "move_playback_queue_entry",
    "remove_playback_queue_entry",
    "clear_playback_queue",
    "load_songs",
    "load_profiles",
    "load_interface_language",
    "load_remote_microphones",
    "load_playback_status",
    "load_playback_progress",
    "load_playback_options",
    "request_playback_command",
    "request_playback_control",
    "request_queue_playback",
];

/// Branding the browser fetches on its own, often before the pairing cookie
/// exists (tab icon, iOS home-screen icon). They carry no data, so they stay
/// public instead of rendering the phone link iconless.
const PUBLIC_PATHS: &[&str] = &["/favicon.png", "/favicon.ico", "/apple-touch-icon.png"];

pub(crate) async fn require_token(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    if request.extensions().get::<RoomRole>() == Some(&RoomRole::Operator)
        || PUBLIC_PATHS.contains(&request.uri().path()) {
        return next.run(request).await;
    }

    let token = state.remote_token();
    let from_query = query_token(request.uri().query()).map(str::to_owned);
    // A link's own token wins: the cookie may be left over from an earlier
    // pairing, and a phone that scans a fresh QR code means the new one.
    let presented = from_query
        .as_deref()
        .or_else(|| header_token(request.headers()))
        .or_else(|| cookie_token(request.headers()));

    if token.is_empty() || !presented.is_some_and(|value| constant_time_eq(value, &token)) {
        return Response::builder()
            .status(StatusCode::UNAUTHORIZED)
            .body("remote link is not valid".into())
            .unwrap_or_default();
    }

    let mut response = next.run(request).await;

    if from_query.is_some() {
        if let Ok(value) =
            HeaderValue::from_str(&format!("{COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax"))
        {
            response.headers_mut().append(header::SET_COOKIE, value);
        }
    }

    response
}

fn header_token(headers: &header::HeaderMap) -> Option<&str> {
    headers
        .get("x-nightingale-token")
        .and_then(|value| value.to_str().ok())
}

fn cookie_token(headers: &header::HeaderMap) -> Option<&str> {
    headers
        .get(header::COOKIE)
        .and_then(|value| value.to_str().ok())?
        .split(';')
        .filter_map(|pair| pair.trim().split_once('='))
        .find(|(name, _)| *name == COOKIE)
        .map(|(_, value)| value)
}

fn query_token(query: Option<&str>) -> Option<&str> {
    query?
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(name, _)| *name == "t")
        .map(|(_, value)| value)
}

fn constant_time_eq(left: &str, right: &str) -> bool {
    let (left, right) = (left.as_bytes(), right.as_bytes());
    if left.len() != right.len() {
        return false;
    }

    left.iter()
        .zip(right)
        .fold(0_u8, |acc, (a, b)| acc | (a ^ b))
        == 0
}
