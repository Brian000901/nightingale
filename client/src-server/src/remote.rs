use axum::{
    extract::{Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    middleware::Next,
    response::Response,
};

use crate::state::AppState;

/// Cookie the phone receives after a valid `?t=` link, so assets, XHR, and the
/// WebSocket handshake are authorised without repeating the token in URLs.
pub(crate) const COOKIE: &str = "nightingale_remote";

/// Commands the phone surface may dispatch. Everything else in `app-api` stays
/// host-only: the desktop adapter mounts this router without `/api/cmd` for any
/// other command, and the self-hosted server rejects them outright here.
pub(crate) const REMOTE_COMMANDS: &[&str] = &[
    "load_playback_queue",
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
    if PUBLIC_PATHS.contains(&request.uri().path()) {
        return next.run(request).await;
    }

    let token = state.remote_token();
    let from_query = query_token(request.uri().query()).map(str::to_owned);
    let secure_cookie = is_secure_request(request.headers());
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
        let cookie_header = build_remote_cookie(&token, secure_cookie);
        if let Ok(value) = HeaderValue::from_str(&cookie_header) {
            response.headers_mut().append(header::SET_COOKIE, value);
        }
    }

    response
}

/// Detects whether the client reached this server over HTTPS (via a reverse
/// proxy setting `X-Forwarded-Proto: https` or `Forwarded: ...;proto=https`).
pub(crate) fn is_secure_request(headers: &HeaderMap) -> bool {
    if let Some(proto) = headers
        .get("x-forwarded-proto")
        .and_then(|value| value.to_str().ok())
    {
        if let Some(first) = proto.split(',').next().map(str::trim) {
            return first.eq_ignore_ascii_case("https");
        }
    }

    if let Some(forwarded) = headers
        .get(header::FORWARDED)
        .and_then(|value| value.to_str().ok())
    {
        return forwarded
            .split([',', ';'])
            .map(str::trim)
            .any(|part| part.eq_ignore_ascii_case("proto=https"));
    }

    false
}

/// Formats the pairing `Set-Cookie` value. Omits `Secure` on plain HTTP LAN so
/// mobile browsers store and send the cookie, while adding `Secure` under HTTPS.
pub(crate) fn build_remote_cookie(token: &str, secure: bool) -> String {
    if secure {
        format!("{COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Secure")
    } else {
        format!("{COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax")
    }
}

fn header_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("x-nightingale-token")
        .and_then(|value| value.to_str().ok())
}

fn cookie_token(headers: &HeaderMap) -> Option<&str> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_http_lan_cookie_omits_secure_and_keeps_httponly_samesite_lax() {
        let headers = HeaderMap::new();
        assert!(!is_secure_request(&headers));

        let cookie = build_remote_cookie("abc123", is_secure_request(&headers));
        assert_eq!(
            cookie,
            "nightingale_remote=abc123; Path=/; HttpOnly; SameSite=Lax"
        );
        assert!(!cookie.contains("Secure"));
    }

    #[test]
    fn https_proxied_request_sets_secure_cookie() {
        let mut xfp_headers = HeaderMap::new();
        xfp_headers.insert("x-forwarded-proto", HeaderValue::from_static("https"));
        assert!(is_secure_request(&xfp_headers));
        let cookie = build_remote_cookie("abc123", is_secure_request(&xfp_headers));
        assert_eq!(
            cookie,
            "nightingale_remote=abc123; Path=/; HttpOnly; SameSite=Lax; Secure"
        );

        let mut fwd_headers = HeaderMap::new();
        fwd_headers.insert(
            header::FORWARDED,
            HeaderValue::from_static("for=192.168.1.5;proto=https;host=karaoke.example"),
        );
        assert!(is_secure_request(&fwd_headers));

        let mut http_xfp = HeaderMap::new();
        http_xfp.insert("x-forwarded-proto", HeaderValue::from_static("http"));
        assert!(!is_secure_request(&http_xfp));
    }

    #[test]
    fn remote_allowlist_never_exposes_tool_management_or_path_override_commands() {
        for forbidden in [
            "load_tools_overview",
            "ensure_tool_ready",
            "redownload_tool",
            "check_tool_updates",
            "update_tool",
            "cancel_tool_operation",
            "set_tool_path_override",
        ] {
            assert!(
                !REMOTE_COMMANDS.contains(&forbidden),
                "remote command allowlist must not include host-only tool command: {forbidden}"
            );
        }
    }
}
