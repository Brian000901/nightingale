//! LAN queue control: the token phones present and the QR code the host shows.
//!
//! This is transport state, not a user preference, so it lives in its own file
//! next to `config.json` instead of `AppConfig`. The token is stable across
//! restarts on purpose — a QR the host printed earlier keeps working.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, UdpSocket};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Port the phone surface listens on. Fixed so a previously printed QR keeps
/// resolving after a restart.
pub const REMOTE_PORT: u16 = 64449;

const TOKEN_BYTES: usize = 16;
const QR_QUIET_MODULES: i64 = 3;

/// UDP probe targets used only to ask the OS routing table which local
/// interface would reach a LAN or internet peer (no packets are sent).
const LAN_PROBE_TARGETS: &[Ipv4Addr] = &[
    Ipv4Addr::new(192, 168, 1, 1),
    Ipv4Addr::new(10, 0, 0, 1),
    Ipv4Addr::new(172, 16, 0, 1),
    Ipv4Addr::new(8, 8, 8, 8),
    Ipv4Addr::new(1, 1, 1, 1),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteControl {
    #[serde(default)]
    pub token: String,
}

impl Default for RemoteControl {
    fn default() -> Self {
        Self { token: new_token() }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteInfo {
    /// `None` when no LAN address could be detected; the UI then reports that
    /// instead of showing a code that would not resolve.
    pub url: Option<String>,
    pub qr_svg: Option<String>,
}

impl RemoteControl {
    pub fn load() -> Self {
        let stored = std::fs::read_to_string(path())
            .ok()
            .and_then(|raw| serde_json::from_str::<Self>(&raw).ok());

        match stored {
            Some(control) if !control.token.is_empty() => control,
            // Missing, unreadable, or blank: mint one and write it down, so the
            // QR a phone scanned keeps working after the next launch.
            _ => {
                let control = Self::default();
                control.save();
                control
            }
        }
    }

    pub fn save(&self) {
        let path = path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }

        let Ok(json) = serde_json::to_string_pretty(self) else {
            tracing::warn!("failed serialising remote control state");
            return;
        };

        // Write then rename: a crash mid-write must not truncate the token,
        // which would invalidate every QR code already printed.
        let temporary = path.with_extension("json.part");
        let result =
            std::fs::write(&temporary, json).and_then(|()| std::fs::rename(&temporary, &path));
        if let Err(error) = result {
            tracing::warn!("failed writing remote control state: {error}");
            let _ = std::fs::remove_file(&temporary);
        }
    }

    pub fn url(&self) -> Option<String> {
        lan_base(REMOTE_PORT).map(|base| self.url_with_base(&base))
    }

    pub fn url_with_base(&self, base: &str) -> String {
        format!("{base}/q?t={}", self.token)
    }

    pub fn info(&self) -> RemoteInfo {
        self.info_with_url(self.url())
    }

    /// Builds the payload around a caller-supplied base URL. The self-hosted
    /// server knows the real scheme and host from the request, which the LAN
    /// address guess cannot see (reverse proxies, custom ports).
    pub fn info_with_url(&self, url: Option<String>) -> RemoteInfo {
        RemoteInfo {
            qr_svg: url.as_deref().and_then(|url| qr_svg(url).ok()),
            url,
        }
    }
}

fn path() -> PathBuf {
    crate::cache::default_nightingale_dir().join("remote-control.json")
}

fn new_token() -> String {
    rand::random::<[u8; TOKEN_BYTES]>()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// `http://<lan-ip>:<port>` for the queue / remote-upload pages, or `None` when
/// no reachable LAN address is available. Honors `NIGHTINGALE_REMOTE_URL` (full
/// base URL override) and `NIGHTINGALE_LAN_IP` (IP-only override) for multi-NIC
/// or VPN hosts.
pub fn lan_base(port: u16) -> Option<String> {
    let remote_url = std::env::var("NIGHTINGALE_REMOTE_URL").ok();
    let lan_ip_override = std::env::var("NIGHTINGALE_LAN_IP").ok();
    lan_base_with_overrides(
        port,
        remote_url.as_deref(),
        lan_ip_override.as_deref(),
        detect_lan_ip(),
    )
}

fn lan_base_with_overrides(
    port: u16,
    remote_url_override: Option<&str>,
    lan_ip_override: Option<&str>,
    detected_ip: Option<IpAddr>,
) -> Option<String> {
    if let Some(base) = remote_url_override
        .map(|raw| raw.trim().trim_end_matches('/'))
        .filter(|raw| !raw.is_empty())
    {
        return Some(base.to_string());
    }

    let ip = lan_ip_override
        .and_then(parse_usable_lan_ip)
        .or(detected_ip)?;

    Some(format_http_ip_base(ip, port))
}

fn format_http_ip_base(ip: IpAddr, port: u16) -> String {
    match ip {
        IpAddr::V4(v4) => format!("http://{v4}:{port}"),
        IpAddr::V6(v6) => format!("http://[{v6}]:{port}"),
    }
}

fn parse_usable_lan_ip(raw: &str) -> Option<IpAddr> {
    let ip = raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<IpAddr>()
        .ok()?;
    is_usable_lan_ip(ip).then_some(ip)
}

fn is_usable_lan_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => !v4.is_loopback() && !v4.is_unspecified() && !v4.is_link_local(),
        IpAddr::V6(v6) => !v6.is_loopback() && !v6.is_unspecified() && !is_ipv6_link_local(v6),
    }
}

fn is_ipv6_link_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xffc0) == 0xfe80
}

/// Priority rank for candidate LAN IPs (lower is preferred).
/// Prefers RFC 1918 LAN subnets over CGNAT/VPN tunnels (`100.64.0.0/10`) and
/// public addresses so multi-NIC / VPN hosts pick the local Wi-Fi/Ethernet IP.
fn lan_ip_priority(ip: IpAddr) -> u8 {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            if a == 192 && b == 168 {
                0
            } else if a == 172 && (16..=31).contains(&b) {
                1
            } else if a == 10 {
                2
            } else if a == 100 && (64..=127).contains(&b) {
                3
            } else {
                4
            }
        }
        IpAddr::V6(_) => 5,
    }
}

/// Picks the best usable LAN IP from a list of candidates.
fn select_preferred_lan_ip(candidates: &[IpAddr]) -> Option<IpAddr> {
    candidates
        .iter()
        .copied()
        .filter(|ip| is_usable_lan_ip(*ip))
        .min_by_key(|ip| lan_ip_priority(*ip))
}

fn probe_udp_local_ip(target: Ipv4Addr) -> Option<IpAddr> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect((target, 80)).ok()?;
    socket.local_addr().ok().map(|addr| addr.ip())
}

fn detect_lan_ip() -> Option<IpAddr> {
    let mut candidates = Vec::new();
    for &target in LAN_PROBE_TARGETS {
        if let Some(ip) = probe_udp_local_ip(target)
            && !candidates.contains(&ip)
        {
            candidates.push(ip);
        }
    }
    select_preferred_lan_ip(&candidates)
}

/// Best-effort LAN address. Honors `NIGHTINGALE_LAN_IP` when set; otherwise
/// probes private RFC 1918 and public routes without sending packets and
/// prefers a local RFC 1918 subnet address over VPN/CGNAT interfaces.
pub fn lan_ip() -> Option<IpAddr> {
    if let Ok(override_ip) = std::env::var("NIGHTINGALE_LAN_IP")
        && let Some(ip) = parse_usable_lan_ip(&override_ip)
    {
        return Some(ip);
    }
    detect_lan_ip()
}

pub(crate) fn qr_svg_public(data: &str) -> Option<String> {
    qr_svg(data).ok()
}

fn qr_svg(data: &str) -> Result<String, String> {
    let code = qrcode::QrCode::new(data.as_bytes()).map_err(|error| error.to_string())?;
    let colors = code.to_colors();
    let width = code.width() as i64;
    let side = width + QR_QUIET_MODULES * 2;

    let mut path = String::new();
    for (index, color) in colors.iter().enumerate() {
        if *color != qrcode::types::Color::Dark {
            continue;
        }
        let x = (index as i64 % width) + QR_QUIET_MODULES;
        let y = (index as i64 / width) + QR_QUIET_MODULES;
        path.push_str(&format!("M{x} {y}h1v1h-1z"));
    }

    Ok(format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {side} {side}" shape-rendering="crispEdges"><rect width="{side}" height="{side}" fill="#fff"/><path d="{path}" fill="#000"/></svg>"##
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_preferred_lan_ip_prefers_rfc1918_over_vpn_and_filters_loopback() {
        let candidates = [
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::new(169, 254, 10, 20)),
            IpAddr::V4(Ipv4Addr::new(100, 64, 1, 5)),
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 42)),
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 8)),
        ];
        assert_eq!(
            select_preferred_lan_ip(&candidates),
            Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 42)))
        );
    }

    #[test]
    fn select_preferred_lan_ip_rejects_only_loopback_or_link_local() {
        let candidates = [
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            IpAddr::V4(Ipv4Addr::new(169, 254, 1, 2)),
        ];
        assert_eq!(select_preferred_lan_ip(&candidates), None);
    }

    #[test]
    fn lan_base_with_overrides_honors_remote_url_and_lan_ip_and_uses_http() {
        let detected = Some(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 12)));

        assert_eq!(
            lan_base_with_overrides(
                8080,
                Some(" http://192.168.50.10:9000/ "),
                Some("192.168.1.20"),
                detected
            ),
            Some("http://192.168.50.10:9000".to_string())
        );

        assert_eq!(
            lan_base_with_overrides(8080, None, Some("192.168.1.20"), detected),
            Some("http://192.168.1.20:8080".to_string())
        );

        // Loopback override is rejected so phones never get 127.0.0.1
        assert_eq!(
            lan_base_with_overrides(8080, None, Some("127.0.0.1"), detected),
            Some("http://10.0.0.12:8080".to_string())
        );

        assert_eq!(
            lan_base_with_overrides(64449, None, None, detected),
            Some("http://10.0.0.12:64449".to_string())
        );
    }
}
