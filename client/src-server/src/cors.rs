//! LAN-safe CORS and origin validation for self-hosted HTTP and HTTPS setups.
//!
//! Allows same-origin requests and private/local-network origins (`http://192.168.x.x:*`,
//! `http://10.x.x.x:*`, `http://172.16-31.x.x:*`, `http://localhost:*`, `*.local`, etc.)
//! while echoing the exact matched `Origin` so credentialed requests (`Cookie`) work
//! without ever pairing `Access-Control-Allow-Origin: *` with `Allow-Credentials: true`.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use axum::http::{header, request::Parts, HeaderName, HeaderValue, Method, Uri};
use tower_http::cors::{AllowOrigin, CorsLayer};

pub(crate) fn is_allowed_lan_origin(origin: &str) -> bool {
    let Ok(uri) = origin.parse::<Uri>() else {
        return false;
    };

    let Some(scheme) = uri.scheme_str() else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }

    let Some(host) = uri.host() else {
        return false;
    };

    is_lan_host(host)
}

fn is_lan_host(raw_host: &str) -> bool {
    let host = raw_host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();

    if host.is_empty() {
        return false;
    }

    if host == "localhost" || host.ends_with(".local") || host.ends_with(".localhost") {
        return true;
    }

    if let Ok(ip) = host.parse::<IpAddr>() {
        return is_private_or_local_ip(ip);
    }

    false
}

fn is_private_or_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_or_local_ipv4(v4),
        IpAddr::V6(v6) => is_private_or_local_ipv6(v6),
    }
}

fn is_private_or_local_ipv4(v4: Ipv4Addr) -> bool {
    let [a, b, ..] = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        // Shared address space (RFC 6598, e.g. Tailscale / local CGNAT VPNs)
        || (a == 100 && (64..=127).contains(&b))
}

fn is_private_or_local_ipv6(v6: Ipv6Addr) -> bool {
    let first = v6.segments()[0];
    v6.is_loopback()
        // Unique Local Address (fc00::/7)
        || (first & 0xfe00) == 0xfc00
        // Link-local (fe80::/10)
        || (first & 0xffc0) == 0xfe80
}

fn normalized_authority(scheme: Option<&str>, raw_authority: &str) -> Option<String> {
    let trimmed = raw_authority.trim();
    if trimmed.is_empty() {
        return None;
    }

    let parsed_uri = format!("http://{trimmed}").parse::<Uri>().ok()?;
    let host = parsed_uri.host()?.to_ascii_lowercase();
    let default_port = match scheme.map(str::to_ascii_lowercase).as_deref() {
        Some("https") => Some(443),
        Some("http") => Some(80),
        _ => None,
    };

    match parsed_uri.port_u16() {
        Some(port) if Some(port) != default_port => Some(format!("{host}:{port}")),
        _ => Some(host),
    }
}

/// Checks whether `origin` matches the request's `Host` header after normalizing
/// case and default HTTP/HTTPS ports (`:80` / `:443`).
pub(crate) fn is_same_origin_authority(origin: &str, host: &str) -> bool {
    let Ok(uri) = origin.parse::<Uri>() else {
        return false;
    };
    let Some(origin_auth) = uri.authority() else {
        return false;
    };

    let scheme = uri.scheme_str();
    match (
        normalized_authority(scheme, origin_auth.as_str()),
        normalized_authority(scheme, host),
    ) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

/// Returns true when `origin` is either same-origin with `host` or an allowed
/// LAN/local origin. Public cross-origin domains are rejected.
pub(crate) fn is_origin_allowed_for_request(origin: &str, host: Option<&str>) -> bool {
    if let Some(host) = host {
        if is_same_origin_authority(origin, host) {
            return true;
        }
    }
    is_allowed_lan_origin(origin)
}

pub(crate) fn lan_cors_layer() -> CorsLayer {
    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(
            |origin: &HeaderValue, request_parts: &Parts| {
                let Ok(origin_str) = origin.to_str() else {
                    return false;
                };
                let host = request_parts
                    .headers
                    .get(header::HOST)
                    .and_then(|value| value.to_str().ok());
                is_origin_allowed_for_request(origin_str, host)
            },
        ))
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers([
            header::CONTENT_TYPE,
            header::AUTHORIZATION,
            HeaderName::from_static("x-nightingale-token"),
            HeaderName::from_static("x-upload-token"),
        ])
        .allow_credentials(true)
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::sync::Arc;

    use app_api::CommandState;
    use app_core::RemoteControl;
    use axum::{
        body::Body,
        http::{header, Method, Request, StatusCode},
    };
    use tower::ServiceExt;

    use super::*;
    use crate::{router, AppState, EventBus, RemoteAddress};

    fn test_state() -> AppState {
        let events = Arc::new(EventBus::new());
        let commands = CommandState::new(events.clone());
        let remote = RemoteControl {
            token: "test-token".to_string(),
        };
        let address = RemoteAddress::new(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080),
            None,
        );
        AppState::new(commands, events, remote, address, false, false)
    }

    #[test]
    fn allows_lan_and_local_origins_and_rejects_public_origins() {
        assert!(is_allowed_lan_origin("http://192.168.1.25:8080"));
        assert!(is_allowed_lan_origin("http://10.0.0.5:8080"));
        assert!(is_allowed_lan_origin("http://172.16.0.10:3000"));
        assert!(is_allowed_lan_origin("http://100.64.0.2:8080"));
        assert!(is_allowed_lan_origin("http://localhost:1420"));
        assert!(is_allowed_lan_origin("http://127.0.0.1:8080"));
        assert!(is_allowed_lan_origin("http://nightingale.local"));
        assert!(is_allowed_lan_origin("https://192.168.1.25"));

        assert!(!is_allowed_lan_origin("https://evil.example.com"));
        assert!(!is_allowed_lan_origin("http://8.8.8.8:8080"));
        assert!(!is_allowed_lan_origin("javascript:alert(1)"));
        assert!(!is_allowed_lan_origin("*"));
    }

    #[test]
    fn same_origin_normalizes_default_ports() {
        assert!(is_same_origin_authority(
            "http://192.168.1.10",
            "192.168.1.10:80"
        ));
        assert!(is_same_origin_authority(
            "http://192.168.1.10:80",
            "192.168.1.10"
        ));
        assert!(is_same_origin_authority(
            "https://karaoke.example.com",
            "karaoke.example.com:443"
        ));
        assert!(!is_same_origin_authority(
            "http://192.168.1.10:8080",
            "192.168.1.10:9090"
        ));
    }

    #[tokio::test]
    async fn cors_preflight_allows_lan_origin_with_credentials_and_blocks_public() {
        let app = router(test_state());

        let lan_req = Request::builder()
            .method(Method::OPTIONS)
            .uri("/api/online-auth/cookies/upload")
            .header(header::HOST, "192.168.1.50:8080")
            .header(header::ORIGIN, "http://192.168.1.99:8080")
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
            .header(
                header::ACCESS_CONTROL_REQUEST_HEADERS,
                "content-type,x-upload-token",
            )
            .body(Body::empty())
            .expect("build LAN preflight request");
        let lan_res = app
            .clone()
            .oneshot(lan_req)
            .await
            .expect("dispatch LAN preflight");
        assert_eq!(lan_res.status(), StatusCode::OK);
        assert_eq!(
            lan_res
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://192.168.1.99:8080")
        );
        assert_eq!(
            lan_res
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_CREDENTIALS)
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );

        let evil_req = Request::builder()
            .method(Method::OPTIONS)
            .uri("/api/online-auth/cookies/upload")
            .header(header::HOST, "192.168.1.50:8080")
            .header(header::ORIGIN, "https://evil.example.com")
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
            .body(Body::empty())
            .expect("build public preflight request");
        let evil_res = app
            .oneshot(evil_req)
            .await
            .expect("dispatch public preflight");
        assert!(evil_res
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none());
    }
}
