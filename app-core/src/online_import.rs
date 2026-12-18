//! Safe online video import support for YouTube and Bilibili via `yt-dlp`.
//!
//! Enforces strict URL allowlisting, SSRF IP/DNS validation, cookie-free
//! subprocess execution with zero shell interpolation, wall-clock timeouts,
//! concurrency deduplication, and atomic temporary-directory cleanup.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::{LazyLock, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use ts_rs::TS;
use url::{Host, Url};

use crate::cache::vendor_dir;
use crate::vendor::{ffmpeg_path, silent_command};

const MAX_URL_LENGTH: usize = 2048;
const MAX_B23_REDIRECT_HOPS: usize = 3;
const B23_TIMEOUT_SECS: u64 = 15;
const THUMBNAIL_TIMEOUT_SECS: u64 = 15;
const MAX_THUMBNAIL_BYTES: usize = 10 * 1024 * 1024;
const MAX_SANITIZED_COMPONENT_LEN: usize = 64;
const YT_DLP_SOCKET_TIMEOUT_SECS: &str = "30";
const DEFAULT_MAX_DURATION_SECS: u64 = 1800;
const DEFAULT_MAX_FILESIZE_MB: u64 = 500;
const DEFAULT_DOWNLOAD_TIMEOUT_SECS: u64 = 300;
const DEFAULT_PROBE_TIMEOUT_SECS: u64 = 45;

const YOUTUBE_HOSTS: &[&str] = &[
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
];

const BILIBILI_HOSTS: &[&str] = &["bilibili.com", "www.bilibili.com", "m.bilibili.com"];

const BILIBILI_REDIRECT_HOSTS: &[&str] = &[
    "b23.tv",
    "bilibili.com",
    "www.bilibili.com",
    "m.bilibili.com",
];

// ─── Public Types ────────────────────────────────────────────────────────────

/// Supported online video platforms for import.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum OnlineVideoPlatform {
    #[serde(rename = "youtube")]
    YouTube,
    Bilibili,
}

impl OnlineVideoPlatform {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::YouTube => "youtube",
            Self::Bilibili => "bilibili",
        }
    }
}

impl fmt::Display for OnlineVideoPlatform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validated and canonicalized online video URL.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct ParsedOnlineUrl {
    pub platform: OnlineVideoPlatform,
    pub video_id: String,
    pub canonical_url: String,
    pub page: Option<u32>,
    pub is_short_link: bool,
}

impl ParsedOnlineUrl {
    /// Stable key used to deduplicate concurrent imports of the same media.
    pub fn dedupe_key(&self) -> String {
        match self.page {
            Some(p) if p > 1 => format!("{}:{}:p{p}", self.platform.as_str(), self.video_id),
            _ => format!("{}:{}", self.platform.as_str(), self.video_id),
        }
    }
}

/// Metadata extracted from a video prior to downloading.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, TS)]
#[ts(export)]
pub struct OnlineVideoMetadata {
    pub platform: OnlineVideoPlatform,
    pub video_id: String,
    pub canonical_url: String,
    pub title: String,
    pub artist: String,
    pub duration_secs: f64,
    pub thumbnail_url: Option<String>,
    pub page: Option<u32>,
    pub page_count: Option<u32>,
    pub is_live: bool,
}

/// Progress update emitted during an online video import.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct OnlineImportProgress {
    pub stage: String,
    pub message: String,
    pub url: String,
    pub percent: Option<u8>,
}

/// Result of a completed online import pipeline run.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedImport {
    pub metadata: OnlineVideoMetadata,
    pub final_path: PathBuf,
    pub file_hash: String,
    pub album_art_path: Option<PathBuf>,
}

/// Configurable safety limits for online imports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportLimits {
    pub max_duration_secs: u64,
    pub max_filesize_mb: u64,
    pub download_timeout_secs: u64,
    pub probe_timeout_secs: u64,
}

impl Default for ImportLimits {
    fn default() -> Self {
        Self {
            max_duration_secs: DEFAULT_MAX_DURATION_SECS,
            max_filesize_mb: DEFAULT_MAX_FILESIZE_MB,
            download_timeout_secs: DEFAULT_DOWNLOAD_TIMEOUT_SECS,
            probe_timeout_secs: DEFAULT_PROBE_TIMEOUT_SECS,
        }
    }
}

impl ImportLimits {
    /// Reads import limits from environment variables, falling back to safe defaults.
    pub fn from_env() -> Self {
        Self {
            max_duration_secs: env_u64("NIGHTINGALE_IMPORT_MAX_DURATION_SECS")
                .unwrap_or(DEFAULT_MAX_DURATION_SECS),
            max_filesize_mb: env_u64("NIGHTINGALE_IMPORT_MAX_FILESIZE_MB")
                .unwrap_or(DEFAULT_MAX_FILESIZE_MB),
            download_timeout_secs: env_u64("NIGHTINGALE_IMPORT_TIMEOUT_SECS")
                .unwrap_or(DEFAULT_DOWNLOAD_TIMEOUT_SECS),
            probe_timeout_secs: DEFAULT_PROBE_TIMEOUT_SECS,
        }
    }
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
}

/// Structured error type for online video import operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OnlineImportError {
    InvalidUrl(String),
    UnsupportedHost(String),
    SsrfBlocked(String),
    ToolMissing { tool: &'static str },
    PrivateOrDeleted(String),
    GeoRestricted(String),
    AgeRestricted(String),
    LoginRequired(String),
    LiveStreamUnsupported,
    DurationExceeded { actual_secs: u64, max_secs: u64 },
    FileSizeExceeded { max_mb: u64 },
    FormatUnavailable(String),
    NetworkOrTimeout(String),
    DownloadFailed(String),
    AlreadyImporting(String),
    Io(String),
}

impl OnlineImportError {
    /// Returns whether retrying the operation later may succeed.
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::NetworkOrTimeout(_))
    }

    /// Stable machine-readable error code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidUrl(_) => "invalid_url",
            Self::UnsupportedHost(_) => "unsupported_host",
            Self::SsrfBlocked(_) => "ssrf_blocked",
            Self::ToolMissing { .. } => "tool_missing",
            Self::PrivateOrDeleted(_) => "private_or_deleted",
            Self::GeoRestricted(_) => "geo_restricted",
            Self::AgeRestricted(_) => "age_restricted",
            Self::LoginRequired(_) => "login_required",
            Self::LiveStreamUnsupported => "live_stream_unsupported",
            Self::DurationExceeded { .. } => "duration_exceeded",
            Self::FileSizeExceeded { .. } => "file_size_exceeded",
            Self::FormatUnavailable(_) => "format_unavailable",
            Self::NetworkOrTimeout(_) => "network_or_timeout",
            Self::DownloadFailed(_) => "download_failed",
            Self::AlreadyImporting(_) => "already_importing",
            Self::Io(_) => "io",
        }
    }
}

impl fmt::Display for OnlineImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUrl(msg) => write!(f, "Invalid URL: {msg}"),
            Self::UnsupportedHost(host) => write!(f, "Unsupported video host: {host}"),
            Self::SsrfBlocked(msg) => write!(f, "Blocked non-public network target: {msg}"),
            Self::ToolMissing { tool } => write!(f, "Required tool not found: {tool}"),
            Self::PrivateOrDeleted(msg) => write!(f, "Video is private or unavailable: {msg}"),
            Self::GeoRestricted(msg) => write!(f, "Video is geo-restricted: {msg}"),
            Self::AgeRestricted(msg) => write!(f, "Video is age-restricted: {msg}"),
            Self::LoginRequired(msg) => write!(f, "Video requires login or membership: {msg}"),
            Self::LiveStreamUnsupported => write!(f, "Live streams are not supported for import"),
            Self::DurationExceeded {
                actual_secs,
                max_secs,
            } => write!(
                f,
                "Video duration ({actual_secs}s) exceeds maximum allowed ({max_secs}s)"
            ),
            Self::FileSizeExceeded { max_mb } => {
                write!(f, "Video file size exceeds maximum allowed ({max_mb} MiB)")
            }
            Self::FormatUnavailable(msg) => {
                write!(f, "Requested media format is unavailable: {msg}")
            }
            Self::NetworkOrTimeout(msg) => write!(f, "Network or timeout error: {msg}"),
            Self::DownloadFailed(msg) => write!(f, "Download failed: {msg}"),
            Self::AlreadyImporting(key) => write!(f, "Video is already being imported: {key}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for OnlineImportError {}

impl From<io::Error> for OnlineImportError {
    fn from(err: io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

// ─── SSRF Protection ─────────────────────────────────────────────────────────

/// Returns `true` only if `ip` is a globally routable public IP address.
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => is_public_ipv6(v6),
    }
}

fn is_public_ipv4(v4: Ipv4Addr) -> bool {
    let octets = v4.octets();

    // 0.0.0.0/8 ("this network"), includes unspecified 0.0.0.0
    if octets[0] == 0 {
        return false;
    }
    // 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16
    if v4.is_private() {
        return false;
    }
    // 127.0.0.0/8
    if v4.is_loopback() {
        return false;
    }
    // 169.254.0.0/16
    if v4.is_link_local() {
        return false;
    }
    // 100.64.0.0/10 (Carrier-Grade NAT, RFC 6598)
    if octets[0] == 100 && (octets[1] & 0b1100_0000) == 64 {
        return false;
    }
    // 192.0.0.0/24 (IETF Protocol Assignments)
    if octets[0] == 192 && octets[1] == 0 && octets[2] == 0 {
        return false;
    }
    // 192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24 (TEST-NET documentation)
    if v4.is_documentation() {
        return false;
    }
    // 198.18.0.0/15 (Benchmarking, RFC 2544)
    if octets[0] == 198 && (octets[1] == 18 || octets[1] == 19) {
        return false;
    }
    // 224.0.0.0/4 (Multicast)
    if v4.is_multicast() {
        return false;
    }
    // 240.0.0.0/4 (Reserved for future use) and 255.255.255.255 (Broadcast)
    if octets[0] >= 240 || v4.is_broadcast() {
        return false;
    }

    true
}

fn is_public_ipv6(v6: Ipv6Addr) -> bool {
    // Handle IPv4-mapped IPv6 addresses (::ffff:a.b.c.d)
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return is_public_ipv4(mapped);
    }

    if v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() {
        return false;
    }

    let segments = v6.segments();

    // Deprecated IPv4-compatible IPv6 addresses (::/96)
    if segments[0..6] == [0, 0, 0, 0, 0, 0] {
        return false;
    }
    // Unique Local Addresses (ULA): fc00::/7
    if (segments[0] & 0xfe00) == 0xfc00 {
        return false;
    }
    // Link-local unicast: fe80::/10
    if (segments[0] & 0xffc0) == 0xfe80 {
        return false;
    }
    // Deprecated site-local: fec0::/10
    if (segments[0] & 0xffc0) == 0xfec0 {
        return false;
    }
    // Documentation range: 2001:db8::/32
    if segments[0] == 0x2001 && segments[1] == 0x0db8 {
        return false;
    }
    // Discard-only prefix: 100::/64
    if segments[0..4] == [0x0100, 0, 0, 0] {
        return false;
    }
    // Local-use NAT64 (64:ff9b:1::/48), 6to4 (2002::/16), Teredo (2001:0::/32).
    if segments[0..3] == [0x0064, 0xff9b, 0x0001]
        || segments[0] == 0x2002
        || (segments[0] == 0x2001 && segments[1] == 0x0000)
    {
        return false;
    }
    // Well-known NAT64 prefix: 64:ff9b::/96 (could embed a non-public IPv4)
    if segments[0..6] == [0x0064, 0xff9b, 0, 0, 0, 0] {
        let embedded = Ipv4Addr::new(
            (segments[6] >> 8) as u8,
            (segments[6] & 0xff) as u8,
            (segments[7] >> 8) as u8,
            (segments[7] & 0xff) as u8,
        );
        return is_public_ipv4(embedded);
    }

    true
}

/// Validates that `host` is not a local/internal domain or non-public IP literal,
/// resolves DNS, and verifies every resolved address passes [`is_public_ip`].
pub fn verify_public_host(host: &str, port: u16) -> Result<Vec<SocketAddr>, OnlineImportError> {
    let trimmed = host.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return Err(OnlineImportError::SsrfBlocked(
            "empty or invalid host".to_string(),
        ));
    }

    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);

    if let Ok(ip) = unbracketed.parse::<IpAddr>() {
        if !is_public_ip(ip) {
            return Err(OnlineImportError::SsrfBlocked(format!(
                "IP literal {ip} is not publicly routable"
            )));
        }
        return Ok(vec![SocketAddr::new(ip, port)]);
    }

    let normalized = unbracketed.trim_end_matches('.').to_ascii_lowercase();
    if normalized.is_empty()
        || normalized == "localhost"
        || normalized.ends_with(".localhost")
        || normalized.ends_with(".local")
        || normalized.ends_with(".internal")
        || normalized.ends_with(".localdomain")
    {
        return Err(OnlineImportError::SsrfBlocked(format!(
            "local or internal hostname rejected: {normalized}"
        )));
    }

    let addrs: Vec<SocketAddr> = (normalized.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| OnlineImportError::NetworkOrTimeout(format!("DNS resolution failed: {e}")))?
        .collect();

    if addrs.is_empty() {
        return Err(OnlineImportError::NetworkOrTimeout(format!(
            "DNS resolution returned no addresses for {normalized}"
        )));
    }

    for addr in &addrs {
        if !is_public_ip(addr.ip()) {
            return Err(OnlineImportError::SsrfBlocked(format!(
                "host {normalized} resolved to non-public IP {}",
                addr.ip()
            )));
        }
    }

    Ok(addrs)
}

// ─── URL Parsing & Canonicalization ──────────────────────────────────────────

fn is_valid_youtube_id(id: &str) -> bool {
    id.len() == 11
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn parse_bilibili_video_id(segment: &str) -> Option<String> {
    if let Some(rest) = segment.strip_prefix("BV") {
        if rest.len() == 10 && rest.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Some(segment.to_string());
        }
        return None;
    }

    if let Some(rest) = segment
        .strip_prefix("av")
        .or_else(|| segment.strip_prefix("AV"))
        && !rest.is_empty()
        && rest.len() <= 15
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        let numeric = rest.parse::<u64>().ok()?;
        if numeric > 0 {
            return Some(format!("av{numeric}"));
        }
    }

    None
}

fn parse_bilibili_page(url: &Url) -> Result<Option<u32>, OnlineImportError> {
    for (key, value) in url.query_pairs() {
        if key == "p" {
            let trimmed = value.trim();
            let page = trimmed.parse::<u32>().map_err(|_| {
                OnlineImportError::InvalidUrl(format!("invalid Bilibili page parameter: {trimmed}"))
            })?;
            if !(1..=9999).contains(&page) {
                return Err(OnlineImportError::InvalidUrl(format!(
                    "Bilibili page parameter out of range (1..=9999): {page}"
                )));
            }
            return Ok(Some(page));
        }
    }
    Ok(None)
}

fn non_empty_path_segments(url: &Url) -> Vec<&str> {
    url.path_segments()
        .map(|segments| segments.filter(|s| !s.is_empty()).collect())
        .unwrap_or_default()
}

/// Parses, validates, and canonicalizes a YouTube or Bilibili video URL.
pub fn parse_online_url(raw: &str) -> Result<ParsedOnlineUrl, OnlineImportError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(OnlineImportError::InvalidUrl("URL is empty".to_string()));
    }
    if trimmed.len() > MAX_URL_LENGTH {
        return Err(OnlineImportError::InvalidUrl(format!(
            "URL exceeds maximum length of {MAX_URL_LENGTH} characters"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(OnlineImportError::InvalidUrl(
            "URL contains control characters".to_string(),
        ));
    }

    let parsed = Url::parse(trimmed)
        .map_err(|e| OnlineImportError::InvalidUrl(format!("malformed URL: {e}")))?;

    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(OnlineImportError::InvalidUrl(format!(
                "unsupported URL scheme: {other}"
            )));
        }
    }

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(OnlineImportError::InvalidUrl(
            "embedded URL credentials are not allowed".to_string(),
        ));
    }

    let domain = match parsed.host() {
        Some(Host::Domain(d)) => d.to_ascii_lowercase(),
        Some(Host::Ipv4(_) | Host::Ipv6(_)) => {
            return Err(OnlineImportError::SsrfBlocked(
                "IP literal hosts are not allowed".to_string(),
            ));
        }
        None => {
            return Err(OnlineImportError::InvalidUrl(
                "URL is missing a host".to_string(),
            ));
        }
    };

    if YOUTUBE_HOSTS.contains(&domain.as_str()) {
        return parse_youtube_url(&domain, &parsed);
    }

    if BILIBILI_HOSTS.contains(&domain.as_str()) {
        return parse_bilibili_url(&parsed);
    }

    if domain == "b23.tv" {
        return parse_b23_short_url(&parsed);
    }

    Err(OnlineImportError::UnsupportedHost(domain))
}

fn parse_youtube_url(domain: &str, url: &Url) -> Result<ParsedOnlineUrl, OnlineImportError> {
    let segments = non_empty_path_segments(url);
    let video_id = if domain == "youtu.be" {
        if segments.len() != 1 {
            return Err(OnlineImportError::InvalidUrl(
                "expected youtu.be/<video_id>".to_string(),
            ));
        }
        segments[0].to_string()
    } else {
        match segments.as_slice() {
            ["watch"] => url
                .query_pairs()
                .find(|(k, _)| k == "v")
                .map(|(_, v)| v.into_owned())
                .ok_or_else(|| {
                    OnlineImportError::InvalidUrl("missing 'v' query parameter".to_string())
                })?,
            ["shorts" | "live" | "embed", id] => (*id).to_string(),
            _ => {
                return Err(OnlineImportError::InvalidUrl(
                    "unsupported YouTube URL path".to_string(),
                ));
            }
        }
    };

    if !is_valid_youtube_id(&video_id) {
        return Err(OnlineImportError::InvalidUrl(format!(
            "invalid YouTube video ID: {video_id}"
        )));
    }

    let canonical_url = format!("https://www.youtube.com/watch?v={video_id}");
    Ok(ParsedOnlineUrl {
        platform: OnlineVideoPlatform::YouTube,
        video_id,
        canonical_url,
        page: None,
        is_short_link: false,
    })
}

fn parse_bilibili_url(url: &Url) -> Result<ParsedOnlineUrl, OnlineImportError> {
    let segments = non_empty_path_segments(url);
    let raw_id = match segments.as_slice() {
        ["video", id] => *id,
        _ => {
            return Err(OnlineImportError::InvalidUrl(
                "expected bilibili.com/video/<BV_or_av_id>".to_string(),
            ));
        }
    };

    let video_id = parse_bilibili_video_id(raw_id).ok_or_else(|| {
        OnlineImportError::InvalidUrl(format!("invalid Bilibili video ID: {raw_id}"))
    })?;
    let page = parse_bilibili_page(url)?;

    let canonical_url = match page {
        Some(p) if p > 1 => format!("https://www.bilibili.com/video/{video_id}?p={p}"),
        _ => format!("https://www.bilibili.com/video/{video_id}"),
    };

    Ok(ParsedOnlineUrl {
        platform: OnlineVideoPlatform::Bilibili,
        video_id,
        canonical_url,
        page,
        is_short_link: false,
    })
}

fn parse_b23_short_url(url: &Url) -> Result<ParsedOnlineUrl, OnlineImportError> {
    let segments = non_empty_path_segments(url);
    if segments.len() != 1 {
        return Err(OnlineImportError::InvalidUrl(
            "expected b23.tv/<code>".to_string(),
        ));
    }
    let code = segments[0];
    if code.is_empty()
        || code.len() > 32
        || !code
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(OnlineImportError::InvalidUrl(format!(
            "invalid b23.tv short code: {code}"
        )));
    }

    Ok(ParsedOnlineUrl {
        platform: OnlineVideoPlatform::Bilibili,
        video_id: code.to_string(),
        canonical_url: format!("https://b23.tv/{code}"),
        page: None,
        is_short_link: true,
    })
}

/// Resolves a `b23.tv` short link to a canonical `bilibili.com/video/...` URL,
/// verifying allowlist membership and public DNS resolution on every hop.
pub fn resolve_b23_short_link(
    parsed: &ParsedOnlineUrl,
) -> Result<ParsedOnlineUrl, OnlineImportError> {
    if !parsed.is_short_link {
        return Ok(parsed.clone());
    }

    let config = ureq::Agent::config_builder()
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(B23_TIMEOUT_SECS)))
        .build();
    let agent = ureq::Agent::new_with_config(config);

    let mut current_url = parsed.canonical_url.clone();

    for _ in 0..MAX_B23_REDIRECT_HOPS {
        let url_obj = Url::parse(&current_url)
            .map_err(|e| OnlineImportError::InvalidUrl(format!("invalid redirect URL: {e}")))?;

        match url_obj.scheme() {
            "http" | "https" => {}
            other => {
                return Err(OnlineImportError::InvalidUrl(format!(
                    "disallowed redirect scheme: {other}"
                )));
            }
        }
        if !url_obj.username().is_empty() || url_obj.password().is_some() {
            return Err(OnlineImportError::InvalidUrl(
                "redirect URL contains embedded credentials".to_string(),
            ));
        }

        let host = match url_obj.host() {
            Some(Host::Domain(d)) => d.to_ascii_lowercase(),
            Some(Host::Ipv4(_) | Host::Ipv6(_)) => {
                return Err(OnlineImportError::SsrfBlocked(
                    "redirect target is an IP literal".to_string(),
                ));
            }
            None => {
                return Err(OnlineImportError::InvalidUrl(
                    "redirect URL missing host".to_string(),
                ));
            }
        };

        if !BILIBILI_REDIRECT_HOSTS.contains(&host.as_str()) {
            return Err(OnlineImportError::UnsupportedHost(host));
        }

        let port = url_obj.port_or_known_default().unwrap_or(443);
        verify_public_host(&host, port)?;

        let response = agent
            .get(&current_url)
            .header("User-Agent", "Mozilla/5.0")
            .call()
            .map_err(|e| {
                OnlineImportError::NetworkOrTimeout(format!(
                    "failed to resolve b23.tv short link: {e}"
                ))
            })?;

        if response.status().is_redirection() {
            let location = response
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| {
                    OnlineImportError::InvalidUrl(
                        "redirect response missing Location header".to_string(),
                    )
                })?;

            let next_url = url_obj.join(location).map_err(|e| {
                OnlineImportError::InvalidUrl(format!("invalid redirect Location: {e}"))
            })?;

            let next_host = match next_url.host() {
                Some(Host::Domain(d)) => d.to_ascii_lowercase(),
                Some(Host::Ipv4(_) | Host::Ipv6(_)) => {
                    return Err(OnlineImportError::SsrfBlocked(
                        "redirect target is an IP literal".to_string(),
                    ));
                }
                None => {
                    return Err(OnlineImportError::InvalidUrl(
                        "redirect target missing host".to_string(),
                    ));
                }
            };

            if !BILIBILI_REDIRECT_HOSTS.contains(&next_host.as_str()) {
                return Err(OnlineImportError::UnsupportedHost(next_host));
            }

            if let Ok(resolved) = parse_online_url(next_url.as_str())
                && !resolved.is_short_link
                && resolved.platform == OnlineVideoPlatform::Bilibili
            {
                return Ok(resolved);
            }

            current_url = next_url.to_string();
            continue;
        }

        return Err(OnlineImportError::InvalidUrl(format!(
            "b23.tv link did not redirect to a Bilibili video (HTTP {})",
            response.status().as_u16()
        )));
    }

    Err(OnlineImportError::InvalidUrl(format!(
        "b23.tv link exceeded maximum {MAX_B23_REDIRECT_HOPS} redirect hops"
    )))
}

// ─── Binary Discovery ────────────────────────────────────────────────────────

fn find_in_path(binary_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Locates the `yt-dlp` binary via `NIGHTINGALE_YT_DLP_PATH`, vendor directory, or `PATH`.
pub fn find_yt_dlp() -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os("NIGHTINGALE_YT_DLP_PATH")
        && !env_path.is_empty()
    {
        let path = PathBuf::from(env_path);
        if path.is_file() {
            return Some(path);
        }
    }

    let binary_name = if cfg!(windows) {
        "yt-dlp.exe"
    } else {
        "yt-dlp"
    };

    let vendor_candidate = vendor_dir().join(binary_name);
    if vendor_candidate.is_file() {
        return Some(vendor_candidate);
    }

    find_in_path(binary_name)
}

/// Locates the `ffmpeg` binary via `NIGHTINGALE_FFMPEG_PATH`, vendor directory, or `PATH`.
pub fn find_ffmpeg() -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os("NIGHTINGALE_FFMPEG_PATH")
        && !env_path.is_empty()
    {
        let path = PathBuf::from(env_path);
        if path.is_file() {
            return Some(path);
        }
    }

    let vendor_candidate = ffmpeg_path();
    if vendor_candidate.is_file() {
        return Some(vendor_candidate);
    }

    let binary_name = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };

    find_in_path(binary_name)
}

// ─── yt-dlp Error Classification & Metadata Parsing ──────────────────────────

fn summarize_stderr(stderr: &str) -> String {
    let line = stderr
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("unknown error");
    const MAX_LEN: usize = 240;
    if line.chars().count() > MAX_LEN {
        let truncated: String = line.chars().take(MAX_LEN).collect();
        format!("{truncated}...")
    } else {
        line.to_string()
    }
}

/// Classifies `yt-dlp` stderr output into a structured [`OnlineImportError`].
pub fn classify_yt_dlp_stderr(stderr: &str) -> OnlineImportError {
    let lower = stderr.to_ascii_lowercase();
    let summary = summarize_stderr(stderr);

    if lower.contains("live event")
        || lower.contains("live stream")
        || lower.contains("livestream")
        || lower.contains("premieres in")
        || lower.contains("is_live")
    {
        return OnlineImportError::LiveStreamUnsupported;
    }

    if lower.contains("max-filesize")
        || lower.contains("max_filesize")
        || lower.contains("file is larger than")
    {
        return OnlineImportError::FileSizeExceeded {
            max_mb: DEFAULT_MAX_FILESIZE_MB,
        };
    }

    if lower.contains("private video")
        || lower.contains("video unavailable")
        || lower.contains("has been removed")
        || lower.contains("is no longer available")
        || lower.contains("account associated with this video has been terminated")
        || lower.contains("this video is private")
        || lower.contains("http error 404")
        || lower.contains("deleted")
        || stderr.contains("稿件不存在")
        || stderr.contains("视频不见了")
    {
        return OnlineImportError::PrivateOrDeleted(summary);
    }

    if lower.contains("not available in your country")
        || lower.contains("not made this video available in your country")
        || lower.contains("geo-restricted")
        || lower.contains("geo restricted")
        || lower.contains("blocked it in your country")
        || lower.contains("not available in your region")
        || stderr.contains("版权受限")
        || stderr.contains("地区限制")
    {
        return OnlineImportError::GeoRestricted(summary);
    }

    if lower.contains("confirm your age")
        || lower.contains("age-restricted")
        || lower.contains("age restricted")
        || lower.contains("inappropriate for some users")
    {
        return OnlineImportError::AgeRestricted(summary);
    }

    if lower.contains("confirm you're not a bot")
        || lower.contains("confirm you\u{2019}re not a bot")
        || lower.contains("login required")
        || lower.contains("please log in")
        || lower.contains("members-only")
        || lower.contains("members only")
        || lower.contains("join this channel")
        || lower.contains("requires payment")
        || lower.contains("vip only")
        || lower.contains("use --cookies")
        || stderr.contains("大会员")
        || stderr.contains("需要登录")
    {
        return OnlineImportError::LoginRequired(summary);
    }

    if lower.contains("requested format is not available")
        || lower.contains("no video formats found")
        || lower.contains("unable to find format")
    {
        return OnlineImportError::FormatUnavailable(summary);
    }

    if lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("connection reset")
        || lower.contains("connection refused")
        || lower.contains("name or service not known")
        || lower.contains("temporary failure in name resolution")
        || lower.contains("network is unreachable")
        || lower.contains("unable to download webpage")
        || lower.contains("http error 5")
        || lower.contains("ssl")
        || lower.contains("eof occurred")
    {
        return OnlineImportError::NetworkOrTimeout(summary);
    }

    OnlineImportError::DownloadFailed(summary)
}

/// Parses `yt-dlp --dump-single-json` output into [`OnlineVideoMetadata`].
pub fn parse_yt_dlp_metadata_json(
    parsed: &ParsedOnlineUrl,
    json_str: &str,
) -> Result<OnlineVideoMetadata, OnlineImportError> {
    let value: serde_json::Value = serde_json::from_str(json_str).map_err(|e| {
        OnlineImportError::DownloadFailed(format!("failed to parse yt-dlp metadata JSON: {e}"))
    })?;

    let title = value
        .get("title")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&parsed.video_id)
        .to_string();

    let artist = ["artist", "track_artist", "creator", "uploader", "channel"]
        .into_iter()
        .find_map(|key| {
            value
                .get(key)
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("Unknown Artist")
        .to_string();

    let duration_secs = value
        .get("duration")
        .and_then(serde_json::Value::as_f64)
        .filter(|d| d.is_finite() && *d >= 0.0)
        .unwrap_or(0.0);

    let thumbnail_url = value
        .get("thumbnail")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            value
                .get("thumbnails")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| {
                    arr.iter().rev().find_map(|item| {
                        item.get("url")
                            .and_then(serde_json::Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                    })
                })
        });

    let live_status = value
        .get("live_status")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    let is_live = value
        .get("is_live")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        || matches!(live_status, "is_live" | "is_upcoming");

    let page_count = value
        .get("playlist_count")
        .and_then(serde_json::Value::as_u64)
        .or_else(|| value.get("n_entries").and_then(serde_json::Value::as_u64))
        .or_else(|| {
            value
                .get("entries")
                .and_then(serde_json::Value::as_array)
                .map(|entries| entries.len() as u64)
        })
        .and_then(|count| u32::try_from(count).ok())
        .filter(|&count| count > 0);

    let page = parsed.page.or_else(|| {
        if parsed.platform == OnlineVideoPlatform::Bilibili {
            value
                .get("playlist_index")
                .and_then(serde_json::Value::as_u64)
                .and_then(|idx| u32::try_from(idx).ok())
                .filter(|&idx| idx > 0)
        } else {
            None
        }
    });

    Ok(OnlineVideoMetadata {
        platform: parsed.platform,
        video_id: parsed.video_id.clone(),
        canonical_url: parsed.canonical_url.clone(),
        title,
        artist,
        duration_secs,
        thumbnail_url,
        page,
        page_count,
        is_live,
    })
}

// ─── yt-dlp Runner Trait & Implementation ────────────────────────────────────

/// Abstraction over `yt-dlp` execution so the import pipeline can be tested without network I/O.
pub trait YtDlpRunner: Send + Sync {
    fn probe_metadata(
        &self,
        parsed: &ParsedOnlineUrl,
        timeout: Duration,
    ) -> Result<OnlineVideoMetadata, OnlineImportError>;

    fn download_media(
        &self,
        parsed: &ParsedOnlineUrl,
        dest_dir: &Path,
        max_filesize_mb: u64,
        timeout: Duration,
    ) -> Result<PathBuf, OnlineImportError>;
}

/// Production [`YtDlpRunner`] that invokes `yt-dlp` directly with discrete arguments and no cookies.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealYtDlpRunner;

impl RealYtDlpRunner {
    pub fn new() -> Self {
        Self
    }
}

fn run_command_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
) -> Result<Output, OnlineImportError> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| OnlineImportError::Io(format!("failed to spawn subprocess: {e}")))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let stdout_handle = thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });

    let stderr_handle = thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Err(OnlineImportError::NetworkOrTimeout(format!(
                        "yt-dlp timed out after {}s",
                        timeout.as_secs()
                    )));
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(OnlineImportError::Io(format!(
                    "failed while waiting for subprocess: {e}"
                )));
            }
        }
    };

    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

fn find_downloaded_media_file(dest_dir: &Path) -> Result<PathBuf, OnlineImportError> {
    let preferred = dest_dir.join("media.mp4");
    if preferred.is_file() {
        return Ok(preferred);
    }

    let entries = fs::read_dir(dest_dir)?;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("media.") {
            continue;
        }
        if name.ends_with(".part") || name.ends_with(".ytdl") || name.ends_with(".temp") {
            continue;
        }
        return Ok(path);
    }

    Err(OnlineImportError::DownloadFailed(
        "yt-dlp completed without producing a media file".to_string(),
    ))
}

impl YtDlpRunner for RealYtDlpRunner {
    fn probe_metadata(
        &self,
        parsed: &ParsedOnlineUrl,
        timeout: Duration,
    ) -> Result<OnlineVideoMetadata, OnlineImportError> {
        let yt_dlp = find_yt_dlp().ok_or(OnlineImportError::ToolMissing { tool: "yt-dlp" })?;

        let mut cmd = silent_command(&yt_dlp);
        cmd.arg("--no-playlist")
            .arg("--no-exec")
            .arg("--no-config")
            .arg("--no-cookies")
            .arg("--socket-timeout")
            .arg(YT_DLP_SOCKET_TIMEOUT_SECS)
            .arg("--dump-single-json")
            .arg("--skip-download")
            .arg("--")
            .arg(&parsed.canonical_url);

        let output = run_command_with_timeout(&mut cmd, timeout)?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(classify_yt_dlp_stderr(&stderr));
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_yt_dlp_metadata_json(parsed, &stdout)
    }

    fn download_media(
        &self,
        parsed: &ParsedOnlineUrl,
        dest_dir: &Path,
        max_filesize_mb: u64,
        timeout: Duration,
    ) -> Result<PathBuf, OnlineImportError> {
        let yt_dlp = find_yt_dlp().ok_or(OnlineImportError::ToolMissing { tool: "yt-dlp" })?;
        let ffmpeg = find_ffmpeg().ok_or(OnlineImportError::ToolMissing { tool: "ffmpeg" })?;

        let output_template = dest_dir.join("media.%(ext)s");
        let max_filesize_arg = format!("{max_filesize_mb}M");

        let mut cmd = silent_command(&yt_dlp);
        cmd.arg("--no-playlist")
            .arg("--no-exec")
            .arg("--no-config")
            .arg("--no-cookies")
            .arg("--socket-timeout")
            .arg(YT_DLP_SOCKET_TIMEOUT_SECS)
            .arg("--ffmpeg-location")
            .arg(&ffmpeg)
            .arg("-f")
            .arg("bv*[ext=mp4][vcodec^=avc1]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b")
            .arg("--merge-output-format")
            .arg("mp4")
            .arg("--max-filesize")
            .arg(&max_filesize_arg)
            .arg("-o")
            .arg(&output_template)
            .arg("--")
            .arg(&parsed.canonical_url);

        let output = run_command_with_timeout(&mut cmd, timeout)?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(match classify_yt_dlp_stderr(&stderr) {
                OnlineImportError::FileSizeExceeded { .. } => OnlineImportError::FileSizeExceeded {
                    max_mb: max_filesize_mb,
                },
                other => other,
            });
        }

        find_downloaded_media_file(dest_dir)
    }
}

// ─── Filesystem, Sanitization, Thumbnails & Concurrency Guard ────────────────

/// RAII guard that removes a temporary directory when dropped.
#[derive(Debug)]
pub struct TempDirGuard(PathBuf);

impl TempDirGuard {
    /// Creates a uniquely named temporary directory inside `parent`.
    pub fn new_in(parent: &Path, prefix: &str) -> Result<Self, OnlineImportError> {
        fs::create_dir_all(parent)?;
        let safe_prefix = sanitize_filename_component(prefix);
        for _ in 0..16 {
            let nonce: u64 = rand::random();
            let candidate = parent.join(format!(".{safe_prefix}_{nonce:016x}"));
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(Self(candidate)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(OnlineImportError::Io(e.to_string())),
            }
        }
        Err(OnlineImportError::Io(
            "failed to allocate unique temporary import directory".to_string(),
        ))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Sanitizes an arbitrary string into a safe filename component matching `[A-Za-z0-9_-]{1,64}`.
pub fn sanitize_filename_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len().min(MAX_SANITIZED_COMPONENT_LEN));
    let mut prev_underscore = false;

    for ch in input.chars() {
        if out.len() >= MAX_SANITIZED_COMPONENT_LEN {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
            prev_underscore = ch == '_';
        } else if !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
    }

    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "media".to_string()
    } else {
        trimmed.to_string()
    }
}

fn detect_image_extension(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpg")
    } else if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("png")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("webp")
    } else {
        None
    }
}

/// Safely downloads an HTTPS thumbnail image into `cache_dir` as `<blake3_32>_cover.<ext>`.
///
/// Validates HTTPS, public DNS resolution, a 10 MiB size cap, and JPEG/PNG/WebP magic bytes.
pub fn download_safe_thumbnail(url: &str, cache_dir: &Path) -> Option<PathBuf> {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_URL_LENGTH || trimmed.chars().any(char::is_control)
    {
        return None;
    }

    let parsed = Url::parse(trimmed).ok()?;
    if parsed.scheme() != "https" {
        return None;
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return None;
    }

    let host = match parsed.host()? {
        Host::Domain(d) => d.to_ascii_lowercase(),
        Host::Ipv4(_) | Host::Ipv6(_) => return None,
    };
    let is_allowed_thumb_host = host == "i.ytimg.com"
        || host == "i9.ytimg.com"
        || host == "img.youtube.com"
        || host.ends_with(".ytimg.com")
        || host.ends_with(".ggpht.com")
        || host.ends_with(".googleusercontent.com")
        || host.ends_with(".hdslb.com")
        || host.ends_with(".bilivideo.com")
        || host.ends_with(".bilibili.com");
    if !is_allowed_thumb_host {
        return None;
    }
    let port = parsed.port_or_known_default().unwrap_or(443);
    verify_public_host(&host, port).ok()?;

    let config = ureq::Agent::config_builder()
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(THUMBNAIL_TIMEOUT_SECS)))
        .build();
    let agent = ureq::Agent::new_with_config(config);

    let response = agent
        .get(trimmed)
        .header("User-Agent", "Mozilla/5.0")
        .call()
        .ok()?;
    if !response.status().is_success() {
        return None;
    }

    let mut bytes = Vec::new();
    let mut reader = response
        .into_body()
        .into_reader()
        .take((MAX_THUMBNAIL_BYTES + 1) as u64);
    reader.read_to_end(&mut bytes).ok()?;

    if bytes.is_empty() || bytes.len() > MAX_THUMBNAIL_BYTES {
        return None;
    }

    let ext = detect_image_extension(&bytes)?;
    let hash = blake3::hash(&bytes).to_hex()[..32].to_string();

    fs::create_dir_all(cache_dir).ok()?;
    let dest = cache_dir.join(format!("{hash}_cover.{ext}"));
    if !dest.is_file() {
        let tmp = cache_dir.join(format!(".{hash}_{:016x}.tmp", rand::random::<u64>()));
        fs::write(&tmp, &bytes).ok()?;
        if fs::rename(&tmp, &dest).is_err() {
            let _ = fs::remove_file(&tmp);
            return None;
        }
    }

    Some(dest)
}

static INFLIGHT_IMPORTS: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Concurrency guard preventing simultaneous duplicate imports of the same video key.
#[derive(Debug)]
pub struct InflightImportGuard {
    key: String,
}

impl InflightImportGuard {
    /// Acquires an exclusive in-flight slot for `key`, or returns [`OnlineImportError::AlreadyImporting`].
    pub fn acquire(key: impl Into<String>) -> Result<Self, OnlineImportError> {
        let key = key.into();
        let mut guard = INFLIGHT_IMPORTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.insert(key.clone()) {
            return Err(OnlineImportError::AlreadyImporting(key));
        }
        Ok(Self { key })
    }
}

impl Drop for InflightImportGuard {
    fn drop(&mut self) {
        let mut guard = INFLIGHT_IMPORTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(&self.key);
    }
}

// ─── End-to-End Import Pipeline ──────────────────────────────────────────────

fn hash_file_blake3_32(path: &Path) -> Result<String, OnlineImportError> {
    let mut file = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 8192];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hasher.finalize().to_hex()[..32].to_string())
}

fn move_file_atomic_or_copy(src: &Path, dst: &Path) -> Result<(), OnlineImportError> {
    if fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    fs::copy(src, dst)?;
    let _ = fs::remove_file(src);
    Ok(())
}

/// Runs the full online video import pipeline using any [`YtDlpRunner`] implementation.
///
/// Acquires an in-flight deduplication guard, probes metadata, enforces live-stream and
/// duration/size limits, downloads into an auto-cleaned temporary directory, computes a
/// 32-character BLAKE3 file hash, moves the media file into `imports_dir`, and optionally
/// caches the thumbnail into `cache_dir`.
pub fn execute_import_pipeline<R: YtDlpRunner>(
    runner: &R,
    parsed: &ParsedOnlineUrl,
    limits: &ImportLimits,
    imports_dir: &Path,
    cache_dir: &Path,
    on_progress: impl Fn(OnlineImportProgress),
) -> Result<CompletedImport, OnlineImportError> {
    let _inflight = InflightImportGuard::acquire(parsed.dedupe_key())?;

    on_progress(OnlineImportProgress {
        stage: "probing".to_string(),
        message: "Fetching video metadata...".to_string(),
        url: parsed.canonical_url.clone(),
        percent: Some(5),
    });

    let metadata = runner.probe_metadata(parsed, Duration::from_secs(limits.probe_timeout_secs))?;

    if metadata.is_live {
        return Err(OnlineImportError::LiveStreamUnsupported);
    }

    if metadata.duration_secs.is_finite()
        && metadata.duration_secs > limits.max_duration_secs as f64
    {
        return Err(OnlineImportError::DurationExceeded {
            actual_secs: metadata.duration_secs.ceil() as u64,
            max_secs: limits.max_duration_secs,
        });
    }

    fs::create_dir_all(imports_dir)?;
    let temp_dir = TempDirGuard::new_in(imports_dir, "online_import")?;

    on_progress(OnlineImportProgress {
        stage: "downloading".to_string(),
        message: format!("Downloading \"{}\"...", metadata.title),
        url: parsed.canonical_url.clone(),
        percent: Some(25),
    });

    let downloaded_path = runner.download_media(
        parsed,
        temp_dir.path(),
        limits.max_filesize_mb,
        Duration::from_secs(limits.download_timeout_secs),
    )?;

    let file_meta = fs::metadata(&downloaded_path)?;
    let max_bytes = limits.max_filesize_mb.saturating_mul(1024 * 1024);
    if file_meta.len() > max_bytes {
        return Err(OnlineImportError::FileSizeExceeded {
            max_mb: limits.max_filesize_mb,
        });
    }

    on_progress(OnlineImportProgress {
        stage: "finalizing".to_string(),
        message: "Verifying and hashing downloaded media...".to_string(),
        url: parsed.canonical_url.clone(),
        percent: Some(80),
    });

    let file_hash = hash_file_blake3_32(&downloaded_path)?;

    let ext = downloaded_path
        .extension()
        .and_then(|e| e.to_str())
        .map(sanitize_filename_component)
        .filter(|e| !e.is_empty() && e != "media")
        .unwrap_or_else(|| "mp4".to_string());

    let safe_id = sanitize_filename_component(&parsed.video_id);
    let short_hash = &file_hash[..8];
    let final_filename = format!(
        "{}_{}_{}.{}",
        parsed.platform.as_str(),
        safe_id,
        short_hash,
        ext
    );
    let final_path = imports_dir.join(final_filename);

    move_file_atomic_or_copy(&downloaded_path, &final_path)?;

    let album_art_path = metadata
        .thumbnail_url
        .as_deref()
        .and_then(|thumb_url| download_safe_thumbnail(thumb_url, cache_dir));

    on_progress(OnlineImportProgress {
        stage: "completed".to_string(),
        message: "Import complete".to_string(),
        url: parsed.canonical_url.clone(),
        percent: Some(100),
    });

    tracing::info!(
        platform = %parsed.platform,
        video_id = %parsed.video_id,
        file_hash = %file_hash,
        "[online_import] Completed import"
    );

    Ok(CompletedImport {
        metadata,
        final_path,
        file_hash,
        album_art_path,
    })
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    // ── URL Parsing Tests ────────────────────────────────────────────────────

    #[test]
    fn parse_valid_youtube_urls() {
        let cases = [
            (
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "dQw4w9WgXcQ",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
            (
                "https://youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
                "dQw4w9WgXcQ",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
            (
                "https://m.youtube.com/watch?v=abc_DEF-012",
                "abc_DEF-012",
                "https://www.youtube.com/watch?v=abc_DEF-012",
            ),
            (
                "https://music.youtube.com/watch?v=9bZkp7q19f0&feature=share",
                "9bZkp7q19f0",
                "https://www.youtube.com/watch?v=9bZkp7q19f0",
            ),
            (
                "https://youtu.be/dQw4w9WgXcQ?si=xyz",
                "dQw4w9WgXcQ",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
            (
                "https://www.youtube.com/shorts/dQw4w9WgXcQ",
                "dQw4w9WgXcQ",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
            (
                "https://www.youtube.com/live/dQw4w9WgXcQ?feature=share",
                "dQw4w9WgXcQ",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
            (
                "https://www.youtube.com/embed/dQw4w9WgXcQ",
                "dQw4w9WgXcQ",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
        ];

        for (raw, expected_id, expected_canonical) in cases {
            let parsed = parse_online_url(raw).expect("valid YouTube URL should parse");
            assert_eq!(parsed.platform, OnlineVideoPlatform::YouTube);
            assert_eq!(parsed.video_id, expected_id);
            assert_eq!(parsed.canonical_url, expected_canonical);
            assert_eq!(parsed.page, None);
            assert!(!parsed.is_short_link);
        }
    }

    #[test]
    fn parse_valid_bilibili_urls() {
        let bv = parse_online_url("https://www.bilibili.com/video/BV1xx411c7mD/?spm_id_from=333")
            .expect("valid BV URL should parse");
        assert_eq!(bv.platform, OnlineVideoPlatform::Bilibili);
        assert_eq!(bv.video_id, "BV1xx411c7mD");
        assert_eq!(
            bv.canonical_url,
            "https://www.bilibili.com/video/BV1xx411c7mD"
        );
        assert_eq!(bv.page, None);
        assert!(!bv.is_short_link);

        let bv_p1 = parse_online_url("https://bilibili.com/video/BV1xx411c7mD?p=1")
            .expect("valid BV p=1 URL should parse");
        assert_eq!(bv_p1.page, Some(1));
        assert_eq!(
            bv_p1.canonical_url,
            "https://www.bilibili.com/video/BV1xx411c7mD"
        );

        let bv_p3 = parse_online_url("https://m.bilibili.com/video/BV1xx411c7mD?p=3")
            .expect("valid BV multi-P URL should parse");
        assert_eq!(bv_p3.page, Some(3));
        assert_eq!(
            bv_p3.canonical_url,
            "https://www.bilibili.com/video/BV1xx411c7mD?p=3"
        );

        let av = parse_online_url("https://www.bilibili.com/video/av170001?p=2")
            .expect("valid av URL should parse");
        assert_eq!(av.platform, OnlineVideoPlatform::Bilibili);
        assert_eq!(av.video_id, "av170001");
        assert_eq!(av.page, Some(2));
        assert_eq!(
            av.canonical_url,
            "https://www.bilibili.com/video/av170001?p=2"
        );

        let short =
            parse_online_url("https://b23.tv/abc123_XYZ").expect("valid b23.tv URL should parse");
        assert_eq!(short.platform, OnlineVideoPlatform::Bilibili);
        assert_eq!(short.video_id, "abc123_XYZ");
        assert_eq!(short.canonical_url, "https://b23.tv/abc123_XYZ");
        assert!(short.is_short_link);
    }

    #[test]
    fn reject_invalid_malicious_and_ssrf_urls() {
        let too_long = format!("https://www.youtube.com/watch?v={}", "a".repeat(2050));
        let invalid_cases = [
            "",
            "   ",
            too_long.as_str(),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ\n--exec=rm",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ\0",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://user:pass@www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=short",
            "https://www.youtube.com/watch?v=$(whoami)12",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ;id",
            "--exec=touch /tmp/pwned",
            "https://www.youtube.com/playlist?list=PL12345",
            "https://www.bilibili.com/video/BVshort",
            "https://www.bilibili.com/video/av0",
            "https://www.bilibili.com/video/BV1xx411c7mD?p=0",
            "https://www.bilibili.com/video/BV1xx411c7mD?p=10000",
            "https://b23.tv/a/b/c",
            "https://evil.example.com/watch?v=dQw4w9WgXcQ",
            "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
            "http://127.0.0.1/watch?v=dQw4w9WgXcQ",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/watch?v=dQw4w9WgXcQ",
        ];

        for raw in invalid_cases {
            assert!(
                parse_online_url(raw).is_err(),
                "expected URL to be rejected: {raw}"
            );
        }

        assert!(matches!(
            parse_online_url("https://evil.example.com/video"),
            Err(OnlineImportError::UnsupportedHost(_))
        ));
        assert!(matches!(
            parse_online_url("http://127.0.0.1/video"),
            Err(OnlineImportError::SsrfBlocked(_))
        ));
    }

    // ── SSRF IP Tests ────────────────────────────────────────────────────────

    #[test]
    fn ssrf_is_public_ip_checks() {
        let non_public = [
            "0.0.0.0",
            "0.1.2.3",
            "127.0.0.1",
            "127.255.255.254",
            "10.0.0.1",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.127.255.254",
            "192.0.2.1",
            "198.51.100.1",
            "203.0.113.1",
            "198.18.0.1",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "fc00::1",
            "fd12:3456:789a::1",
            "fe80::1",
            "fec0::1",
            "ff02::1",
            "2001:db8::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:192.168.0.1",
            "64:ff9b::10.0.0.1",
        ];

        for ip_str in non_public {
            let ip: IpAddr = ip_str.parse().expect("test IP should parse");
            assert!(!is_public_ip(ip), "expected {ip_str} to be non-public");
        }

        let public = [
            "1.1.1.1",
            "8.8.8.8",
            "93.184.216.34",
            "100.63.255.255",
            "100.128.0.1",
            "172.15.255.255",
            "172.32.0.1",
            "2606:4700:4700::1111",
            "2001:4860:4860::8888",
            "::ffff:8.8.8.8",
        ];

        for ip_str in public {
            let ip: IpAddr = ip_str.parse().expect("test IP should parse");
            assert!(is_public_ip(ip), "expected {ip_str} to be public");
        }
    }

    #[test]
    fn verify_public_host_rejects_local_names_and_private_literals() {
        assert!(matches!(
            verify_public_host("localhost", 443),
            Err(OnlineImportError::SsrfBlocked(_))
        ));
        assert!(matches!(
            verify_public_host("printer.local", 443),
            Err(OnlineImportError::SsrfBlocked(_))
        ));
        assert!(matches!(
            verify_public_host("metadata.google.internal", 80),
            Err(OnlineImportError::SsrfBlocked(_))
        ));
        assert!(matches!(
            verify_public_host("127.0.0.1", 443),
            Err(OnlineImportError::SsrfBlocked(_))
        ));
        assert!(matches!(
            verify_public_host("[::1]", 443),
            Err(OnlineImportError::SsrfBlocked(_))
        ));
        let ok = verify_public_host("1.1.1.1", 443).expect("public IP literal should pass");
        assert_eq!(ok.len(), 1);
    }

    // ── yt-dlp Error Classification Tests ────────────────────────────────────

    #[test]
    fn classify_all_yt_dlp_stderr_categories() {
        assert_eq!(
            classify_yt_dlp_stderr("ERROR: [youtube] This video is private. Private video").code(),
            "private_or_deleted"
        );
        assert_eq!(
            classify_yt_dlp_stderr("ERROR: Video unavailable. This video has been removed").code(),
            "private_or_deleted"
        );
        assert_eq!(
            classify_yt_dlp_stderr(
                "ERROR: The uploader has not made this video available in your country"
            )
            .code(),
            "geo_restricted"
        );
        assert_eq!(
            classify_yt_dlp_stderr(
                "ERROR: Sign in to confirm your age. This video may be inappropriate for some users"
            )
            .code(),
            "age_restricted"
        );
        assert_eq!(
            classify_yt_dlp_stderr("ERROR: Sign in to confirm you're not a bot. Use --cookies")
                .code(),
            "login_required"
        );
        assert_eq!(
            classify_yt_dlp_stderr("ERROR: 本视频为大会员专享").code(),
            "login_required"
        );
        assert_eq!(
            classify_yt_dlp_stderr("ERROR: This live event will begin in 2 hours").code(),
            "live_stream_unsupported"
        );
        assert_eq!(
            classify_yt_dlp_stderr("ERROR: Requested format is not available").code(),
            "format_unavailable"
        );
        assert_eq!(
            classify_yt_dlp_stderr("ERROR: File is larger than max-filesize (500M)").code(),
            "file_size_exceeded"
        );
        let net_err = classify_yt_dlp_stderr("ERROR: Unable to download webpage: timed out");
        assert_eq!(net_err.code(), "network_or_timeout");
        assert!(net_err.is_retryable());

        let generic = classify_yt_dlp_stderr("ERROR: Something unexpected happened");
        assert_eq!(generic.code(), "download_failed");
        assert!(!generic.is_retryable());
    }

    // ── Metadata JSON Parsing Tests ──────────────────────────────────────────

    #[test]
    fn parse_yt_dlp_metadata_youtube_bilibili_and_live() {
        let yt_parsed =
            parse_online_url("https://youtu.be/dQw4w9WgXcQ").expect("YouTube URL should parse");
        let yt_json = r#"{
            "title": "Never Gonna Give You Up",
            "uploader": "Rick Astley",
            "duration": 213.5,
            "thumbnail": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
            "is_live": false
        }"#;
        let yt_meta =
            parse_yt_dlp_metadata_json(&yt_parsed, yt_json).expect("YouTube metadata should parse");
        assert_eq!(yt_meta.title, "Never Gonna Give You Up");
        assert_eq!(yt_meta.artist, "Rick Astley");
        assert!((yt_meta.duration_secs - 213.5).abs() < f64::EPSILON);
        assert_eq!(
            yt_meta.thumbnail_url.as_deref(),
            Some("https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg")
        );
        assert!(!yt_meta.is_live);

        let bili_parsed = parse_online_url("https://www.bilibili.com/video/BV1xx411c7mD?p=2")
            .expect("Bilibili URL should parse");
        let bili_json = r#"{
            "title": "Multi-Part Concert",
            "channel": "BiliMusic",
            "duration": 420,
            "playlist_count": 5,
            "is_live": false
        }"#;
        let bili_meta = parse_yt_dlp_metadata_json(&bili_parsed, bili_json)
            .expect("Bilibili metadata should parse");
        assert_eq!(bili_meta.page, Some(2));
        assert_eq!(bili_meta.page_count, Some(5));
        assert_eq!(bili_meta.artist, "BiliMusic");

        let live_json = r#"{
            "title": "24/7 Lo-fi Radio",
            "uploader": "LoFi",
            "duration": 0,
            "live_status": "is_live"
        }"#;
        let live_meta =
            parse_yt_dlp_metadata_json(&yt_parsed, live_json).expect("Live metadata should parse");
        assert!(live_meta.is_live);
    }

    // ── Pipeline Tests with MockYtDlpRunner ──────────────────────────────────

    struct MockYtDlpRunner {
        metadata: OnlineVideoMetadata,
        payload: Result<Vec<u8>, OnlineImportError>,
        entered_barrier: Option<Arc<Barrier>>,
        release_barrier: Option<Arc<Barrier>>,
    }

    impl YtDlpRunner for MockYtDlpRunner {
        fn probe_metadata(
            &self,
            _parsed: &ParsedOnlineUrl,
            _timeout: Duration,
        ) -> Result<OnlineVideoMetadata, OnlineImportError> {
            if let Some(barrier) = &self.entered_barrier {
                barrier.wait();
            }
            if let Some(barrier) = &self.release_barrier {
                barrier.wait();
            }
            Ok(self.metadata.clone())
        }

        fn download_media(
            &self,
            _parsed: &ParsedOnlineUrl,
            dest_dir: &Path,
            _max_filesize_mb: u64,
            _timeout: Duration,
        ) -> Result<PathBuf, OnlineImportError> {
            match &self.payload {
                Ok(bytes) => {
                    let path = dest_dir.join("media.mp4");
                    fs::write(&path, bytes)?;
                    Ok(path)
                }
                Err(err) => {
                    // Simulate a half-baked partial file left in temp dir before failure
                    let _ = fs::write(dest_dir.join("media.mp4.part"), b"partial-data");
                    Err(err.clone())
                }
            }
        }
    }

    fn make_test_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nightingale_online_import_{label}_{:016x}",
            rand::random::<u64>()
        ));
        fs::create_dir_all(&dir).expect("should create test temp dir");
        dir
    }

    fn sample_parsed(id: &str) -> ParsedOnlineUrl {
        ParsedOnlineUrl {
            platform: OnlineVideoPlatform::YouTube,
            video_id: id.to_string(),
            canonical_url: format!("https://www.youtube.com/watch?v={id}"),
            page: None,
            is_short_link: false,
        }
    }

    fn sample_metadata(parsed: &ParsedOnlineUrl, duration_secs: f64) -> OnlineVideoMetadata {
        OnlineVideoMetadata {
            platform: parsed.platform,
            video_id: parsed.video_id.clone(),
            canonical_url: parsed.canonical_url.clone(),
            title: "Test Track".to_string(),
            artist: "Test Artist".to_string(),
            duration_secs,
            thumbnail_url: None,
            page: None,
            page_count: None,
            is_live: false,
        }
    }

    #[test]
    fn pipeline_happy_path_hashes_moves_and_cleans_temp_dir() {
        let root = make_test_dir("happy");
        let imports_dir = root.join("imports");
        let cache_dir = root.join("cache");
        let parsed = sample_parsed("happyTest01");
        let payload = b"fake-mp4-video-bytes-for-blake3-verification".to_vec();
        let expected_hash = blake3::hash(&payload).to_hex()[..32].to_string();

        let runner = MockYtDlpRunner {
            metadata: sample_metadata(&parsed, 180.0),
            payload: Ok(payload),
            entered_barrier: None,
            release_barrier: None,
        };

        let stages = Mutex::new(Vec::new());
        let completed = execute_import_pipeline(
            &runner,
            &parsed,
            &ImportLimits::default(),
            &imports_dir,
            &cache_dir,
            |progress| {
                stages
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(progress.stage);
            },
        )
        .expect("pipeline should succeed");

        assert_eq!(completed.file_hash, expected_hash);
        assert!(completed.final_path.is_file());
        assert_eq!(completed.album_art_path, None);

        // Verify no leftover temp directories remain in imports_dir
        let entries: Vec<_> = fs::read_dir(&imports_dir)
            .expect("read imports_dir")
            .flatten()
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].path(), completed.final_path);

        let recorded_stages = stages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            recorded_stages,
            vec!["probing", "downloading", "finalizing", "completed"]
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pipeline_rejects_duration_exceeded() {
        let root = make_test_dir("duration");
        let imports_dir = root.join("imports");
        let cache_dir = root.join("cache");
        let parsed = sample_parsed("tooLong0001");

        let runner = MockYtDlpRunner {
            metadata: sample_metadata(&parsed, 3600.0),
            payload: Ok(b"never-downloaded".to_vec()),
            entered_barrier: None,
            release_barrier: None,
        };

        let limits = ImportLimits {
            max_duration_secs: 1800,
            ..ImportLimits::default()
        };

        let err =
            execute_import_pipeline(&runner, &parsed, &limits, &imports_dir, &cache_dir, |_| {})
                .expect_err("duration limit should be enforced");
        assert_eq!(
            err,
            OnlineImportError::DurationExceeded {
                actual_secs: 3600,
                max_secs: 1800,
            }
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pipeline_download_error_cleans_up_temp_dir() {
        let root = make_test_dir("cleanup");
        let imports_dir = root.join("imports");
        let cache_dir = root.join("cache");
        let parsed = sample_parsed("failClean01");

        let runner = MockYtDlpRunner {
            metadata: sample_metadata(&parsed, 120.0),
            payload: Err(OnlineImportError::NetworkOrTimeout("reset".to_string())),
            entered_barrier: None,
            release_barrier: None,
        };

        let err = execute_import_pipeline(
            &runner,
            &parsed,
            &ImportLimits::default(),
            &imports_dir,
            &cache_dir,
            |_| {},
        )
        .expect_err("download failure should propagate");
        assert!(matches!(err, OnlineImportError::NetworkOrTimeout(_)));

        // imports_dir must contain zero leftover temp directories or partial files
        let entries: Vec<_> = fs::read_dir(&imports_dir)
            .expect("read imports_dir")
            .flatten()
            .collect();
        assert!(
            entries.is_empty(),
            "expected zero leftover files/dirs after failed import"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pipeline_inflight_dedupe_guard_blocks_concurrent_duplicate() {
        let root = make_test_dir("dedupe");
        let imports_dir = root.join("imports");
        let cache_dir = root.join("cache");
        let parsed = sample_parsed("dedupeVid01");
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let runner1 = MockYtDlpRunner {
            metadata: sample_metadata(&parsed, 60.0),
            payload: Ok(b"media-content".to_vec()),
            entered_barrier: Some(Arc::clone(&entered)),
            release_barrier: Some(Arc::clone(&release)),
        };

        let parsed_bg = parsed.clone();
        let imports_bg = imports_dir.clone();
        let cache_bg = cache_dir.clone();

        let handle = thread::spawn(move || {
            execute_import_pipeline(
                &runner1,
                &parsed_bg,
                &ImportLimits::default(),
                &imports_bg,
                &cache_bg,
                |_| {},
            )
        });

        // Wait until thread 1 has acquired the inflight guard and is paused inside probe_metadata
        entered.wait();

        let runner2 = MockYtDlpRunner {
            metadata: sample_metadata(&parsed, 60.0),
            payload: Ok(b"media-content".to_vec()),
            entered_barrier: None,
            release_barrier: None,
        };

        let dup_err = execute_import_pipeline(
            &runner2,
            &parsed,
            &ImportLimits::default(),
            &imports_dir,
            &cache_dir,
            |_| {},
        )
        .expect_err("concurrent duplicate import should be rejected");
        assert!(matches!(dup_err, OnlineImportError::AlreadyImporting(_)));

        // Release thread 1 so it can finish and drop its guard
        release.wait();

        let first_res = handle
            .join()
            .expect("worker thread should not panic")
            .expect("first import should succeed");
        assert!(first_res.final_path.is_file());

        // After first import completes and drops guard, a subsequent import can proceed
        let _reacquired = InflightImportGuard::acquire(parsed.dedupe_key())
            .expect("guard should be released after completion");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sanitize_filename_component_enforces_charset_and_length() {
        assert_eq!(sanitize_filename_component("hello world!@#"), "hello_world");
        assert_eq!(
            sanitize_filename_component("../../../etc/passwd"),
            "etc_passwd"
        );
        assert_eq!(sanitize_filename_component("   !!!   "), "media");
        let long = "a".repeat(100);
        assert_eq!(sanitize_filename_component(&long).len(), 64);
    }
}
