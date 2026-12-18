use std::{
    net::{IpAddr, SocketAddr},
    sync::{Arc, RwLock},
};

use app_api::CommandState;
use app_core::{RemoteControl, RemoteInfo};
use axum::http::HeaderMap;

use crate::events::EventBus;
use crate::jukebox::JukeboxStore;

/// Resolves the final listener [`SocketAddr`] from `--bind` (`NIGHTINGALE_BIND`)
/// plus optional `--host` (`NIGHTINGALE_HOST`) and `--port` (`NIGHTINGALE_PORT`)
/// overrides.
pub fn resolve_bind_addr(
    bind: SocketAddr,
    host: Option<&str>,
    port: Option<u16>,
) -> Result<SocketAddr, String> {
    let ip = match host.map(str::trim).filter(|raw| !raw.is_empty()) {
        Some(raw) => raw
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<IpAddr>()
            .map_err(|error| format!("invalid bind host '{raw}': {error}"))?,
        None => bind.ip(),
    };
    let port = port.unwrap_or_else(|| bind.port());
    Ok(SocketAddr::new(ip, port))
}

/// Where phones can reach the queue page. Phones resolve plain IP addresses
/// far more reliably than mDNS names (`*.local` is unsupported on many
/// Android devices), so a hostname from the request is not reused as-is.
#[derive(Clone, Debug)]
pub struct RemoteAddress {
    port: u16,
    /// The listener only accepts loopback traffic, so no LAN address can reach
    /// it. Advertising one would hand phones a URL that cannot connect.
    loopback_only: bool,
    /// Operator-pinned base URL (`NIGHTINGALE_REMOTE_URL`). Wins over detection
    /// for deployments a LAN address cannot describe, e.g. a container port
    /// mapping or a reverse proxy forwarding to a loopback bind.
    base: Option<String>,
}

impl RemoteAddress {
    pub fn new(bind: SocketAddr, base: Option<String>) -> Self {
        Self {
            port: bind.port(),
            loopback_only: bind.ip().is_loopback(),
            base: base
                .map(|base| base.trim().trim_end_matches('/').to_string())
                .filter(|base| !base.is_empty()),
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub commands: CommandState,
    pub events: Arc<EventBus>,
    pub(crate) jukebox: Arc<JukeboxStore>,
    remote: Arc<RwLock<RemoteControl>>,
    address: RemoteAddress,
    pub data_path_pinned: bool,
    pub library_pinned: bool,
}

impl AppState {
    /// The caller owns the [`CommandState`] and its runtime so several
    /// transports (e.g. Tauri IPC and this server) can share one playback
    /// queue and one event bus.
    pub fn new(
        commands: CommandState,
        events: Arc<EventBus>,
        remote: RemoteControl,
        address: RemoteAddress,
        data_path_pinned: bool,
        library_pinned: bool,
    ) -> Self {
        Self {
            commands,
            events,
            jukebox: Arc::new(JukeboxStore::new()),
            remote: Arc::new(RwLock::new(remote)),
            address,
            data_path_pinned,
            library_pinned,
        }
    }

    pub fn remote_token(&self) -> String {
        self.remote
            .read()
            .map(|control| control.token.clone())
            .unwrap_or_default()
    }

    pub fn remote_info(&self) -> RemoteInfo {
        self.remote
            .read()
            .map(|control| control.info())
            .unwrap_or(RemoteInfo {
                url: None,
                qr_svg: None,
            })
    }

    /// Builds the QR for the request that asked for it. An IP host is kept
    /// verbatim (that is how the operator reached the server, so a phone on
    /// the same network can use it too). A loopback IP or unfriendly hostname
    /// such as `localhost` / `nightingale.local` is replaced with the machine's
    /// LAN address, and the operator pin wins over both.
    pub fn remote_info_for(&self, headers: &HeaderMap) -> RemoteInfo {
        let Some(base) = self.remote_base(headers) else {
            return RemoteInfo {
                url: None,
                qr_svg: None,
            };
        };

        self.remote
            .read()
            .map(|control| control.info_with_url(Some(control.url_with_base(&base))))
            .unwrap_or(RemoteInfo {
                url: None,
                qr_svg: None,
            })
    }

    /// Fallback LAN base URL using this server's actual listening port (when
    /// bound to a non-loopback address) or the operator-pinned base URL.
    pub(crate) fn fallback_lan_base(&self) -> Option<String> {
        if let Some(base) = self.address.base.clone() {
            return Some(base);
        }
        if self.address.loopback_only {
            return None;
        }
        lan_url(Some(self.address.port))
    }

    pub fn remote_base(&self, headers: &HeaderMap) -> Option<String> {
        self.remote_base_with_lan_ip(headers, app_core::lan_ip())
    }

    fn remote_base_with_lan_ip(
        &self,
        headers: &HeaderMap,
        detected_lan_ip: Option<IpAddr>,
    ) -> Option<String> {
        if let Some(base) = self.address.base.clone() {
            return Some(base);
        }

        let host = header(headers, "host")?;
        let scheme = header(headers, "x-forwarded-proto").unwrap_or_else(|| "http".to_string());
        // A proxy in front means the public scheme and port are the request's,
        // not this listener's (the shipped installer proxies :80/:443 into a
        // loopback-only backend).
        let proxied =
            headers.contains_key("x-forwarded-proto") || headers.contains_key("x-forwarded-for");

        if is_ip_host(&host) {
            if is_loopback_host(&host) {
                // A loopback address (127.0.0.1 / [::1]) is unreachable from
                // phones. Swap it for the LAN IP when reachable, or return None
                // if the listener only accepts loopback traffic.
                if proxied {
                    return lan_url_for_ip(detected_lan_ip, http_port(&scheme, host_port(&host)));
                }
                if self.address.loopback_only {
                    return None;
                }
                return lan_url_for_ip(
                    detected_lan_ip,
                    host_port(&host).or(Some(self.address.port)),
                );
            }
            // Behind a proxy, hand the phone the plain-HTTP door: the TLS one
            // uses a local CA most phones flag as insecure.
            return Some(if proxied {
                plain_http_url(&host, &scheme)
            } else {
                format!("{scheme}://{host}")
            });
        }

        if is_phone_unfriendly_name(&host) {
            // `.local`, single-label, and `localhost` names are exactly the ones
            // phones fail to resolve. Keep the port the client used (that is
            // what a proxy or container publishes) and swap only the name.
            if proxied {
                return lan_url_for_ip(detected_lan_ip, http_port(&scheme, host_port(&host)));
            }
            // No proxy: the LAN address only works when something actually
            // listens on the LAN. Otherwise report nothing instead of handing
            // phones a URL that cannot connect.
            if self.address.loopback_only {
                return None;
            }
            // Prefer the port the client used: a container publishes its own
            // port (e.g. 64448 -> 8080), and that is the one phones must hit.
            return lan_url_for_ip(
                detected_lan_ip,
                host_port(&host).or(Some(self.address.port)),
            );
        }

        Some(format!("{scheme}://{host}"))
    }
}

/// Phone links stay plain HTTP: self-hosted TLS usually comes from a local CA
/// that phones do not trust. Pin `NIGHTINGALE_REMOTE_URL` for a real HTTPS
/// deployment.
fn http_port(scheme: &str, port: Option<u16>) -> Option<u16> {
    if scheme == "http" {
        port
    } else {
        None
    }
}

fn plain_http_url(host: &str, scheme: &str) -> String {
    let name = hostname(host);

    match http_port(scheme, host_port(host)) {
        Some(port) => format!("http://{name}:{port}"),
        None => format!("http://{name}"),
    }
}

/// Swaps the hostname for the machine's LAN address, keeping the given port.
fn lan_url(port: Option<u16>) -> Option<String> {
    lan_url_for_ip(app_core::lan_ip(), port)
}

fn lan_url_for_ip(ip: Option<IpAddr>, port: Option<u16>) -> Option<String> {
    let ip = ip?;
    let host = match ip {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => format!("[{v6}]"),
    };

    Some(match port {
        Some(port) => format!("http://{host}:{port}"),
        None => format!("http://{host}"),
    })
}

fn host_port(host: &str) -> Option<u16> {
    if host.starts_with('[') {
        let (_, rest) = host.split_once(']')?;
        return rest.strip_prefix(':')?.parse::<u16>().ok();
    }
    host.rsplit_once(':')
        .and_then(|(_, port)| port.parse::<u16>().ok())
}

fn header(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

fn parse_ip(host: &str) -> Option<IpAddr> {
    hostname(host)
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<IpAddr>()
        .ok()
}

fn is_ip_host(host: &str) -> bool {
    parse_ip(host).is_some()
}

fn is_loopback_host(host: &str) -> bool {
    parse_ip(host).is_some_and(|ip| ip.is_loopback())
}

/// mDNS and single-label names resolve on desktops but not on many phones, so
/// the QR prefers the LAN address for those. A real DNS name is kept as-is,
/// which is also what makes container deployments work.
fn is_phone_unfriendly_name(host: &str) -> bool {
    let name = hostname(host).to_ascii_lowercase();

    name == "localhost" || !name.contains('.') || name.ends_with(".local")
}

fn hostname(host: &str) -> &str {
    if host.starts_with('[') {
        return host
            .split_once(']')
            .map_or(host, |(bracketed, _)| bracketed.trim_start_matches('['));
    }
    host.rsplit_once(':').map_or(host, |(name, _)| name)
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use axum::http::HeaderValue;

    use super::*;

    fn state_with(bind: SocketAddr, base: Option<&str>) -> AppState {
        let events = Arc::new(EventBus::new());
        let commands = CommandState::new(events.clone());
        AppState::new(
            commands,
            events,
            RemoteControl {
                token: "tok".to_string(),
            },
            RemoteAddress::new(bind, base.map(str::to_string)),
            false,
            false,
        )
    }

    #[test]
    fn resolve_bind_addr_applies_host_and_port_overrides() {
        let default_bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080);

        assert_eq!(
            resolve_bind_addr(default_bind, None, None).expect("default bind"),
            default_bind
        );
        assert_eq!(
            resolve_bind_addr(default_bind, Some("192.168.1.50"), Some(9090))
                .expect("override host and port"),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)), 9090)
        );
        assert_eq!(
            resolve_bind_addr(default_bind, None, Some(3000)).expect("override port only"),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 3000)
        );
        assert!(resolve_bind_addr(default_bind, Some("not-an-ip"), None).is_err());
    }

    #[test]
    fn remote_base_replaces_loopback_ip_with_lan_ip_over_http() {
        let state = state_with(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080),
            None,
        );
        let lan_ip = Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 88)));

        let mut headers = HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("127.0.0.1:8080"));
        assert_eq!(
            state.remote_base_with_lan_ip(&headers, lan_ip),
            Some("http://192.168.1.88:8080".to_string())
        );

        let mut localhost_headers = HeaderMap::new();
        localhost_headers.insert("host", HeaderValue::from_static("localhost:8080"));
        assert_eq!(
            state.remote_base_with_lan_ip(&localhost_headers, lan_ip),
            Some("http://192.168.1.88:8080".to_string())
        );
    }

    #[test]
    fn remote_base_keeps_lan_ip_and_honors_pin_and_loopback_only() {
        let lan_ip = Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 88)));

        // Direct LAN IP host is kept as-is over HTTP
        let state = state_with(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080),
            None,
        );
        let mut headers = HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("192.168.1.50:8080"));
        assert_eq!(
            state.remote_base_with_lan_ip(&headers, lan_ip),
            Some("http://192.168.1.50:8080".to_string())
        );

        // Loopback-only listener without proxy or pin returns None
        let loopback_state =
            state_with(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080), None);
        let mut loopback_headers = HeaderMap::new();
        loopback_headers.insert("host", HeaderValue::from_static("127.0.0.1:8080"));
        assert_eq!(
            loopback_state.remote_base_with_lan_ip(&loopback_headers, lan_ip),
            None
        );

        // Pinned NIGHTINGALE_REMOTE_URL always wins
        let pinned_state = state_with(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080),
            Some("http://192.168.1.99:8080/"),
        );
        assert_eq!(
            pinned_state.remote_base_with_lan_ip(&loopback_headers, lan_ip),
            Some("http://192.168.1.99:8080".to_string())
        );
    }
}
