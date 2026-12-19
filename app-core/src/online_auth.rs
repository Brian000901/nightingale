//! Per-platform authentication for YouTube and Bilibili `yt-dlp` imports.
//!
//! Supports isolated Netscape `cookies.txt` import, local browser cookie
//! delegation (`--cookies-from-browser`), and official Bilibili Web QR login.
//! Cookie values are never stored in `state.json` and never written to logs.

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use ts_rs::TS;
use url::Url;

use crate::online_import::{
    JsRuntimeStatus, OnlineImportError, OnlineVideoPlatform, apply_yt_dlp_js_runtime_args,
    browser_cookie_decryption_failed, classify_yt_dlp_stderr, detect_js_runtime, detect_yt_dlp_js_runtime_stderr_warning,
    youtube_account_cookies_expired,
    run_command_with_timeout, verify_public_host,
};
use crate::vendor::silent_command;

/// Maximum accepted size for an uploaded or pasted Netscape `cookies.txt` file (2 MiB).
pub const MAX_COOKIE_FILE_BYTES: usize = 2 * 1024 * 1024;

const QR_SESSION_TTL_SECS: u64 = 180;
const BILIBILI_HTTP_TIMEOUT_SECS: u64 = 15;
const AUTH_PROBE_TIMEOUT_SECS: u64 = 35;
const YOUTUBE_PROBE_URL: &str = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
const BILIBILI_PROBE_URL: &str = "https://www.bilibili.com/video/BV1GJ411x7h7";
const BROWSER_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const ALLOWED_BROWSERS: &[&str] = &[
    "firefox", "chrome", "chromium", "edge", "brave", "vivaldi", "opera", "safari",
];

const YOUTUBE_ESSENTIAL_COOKIES: &[&str] = &[
    "SAPISID",
    "__Secure-3PAPISID",
    "__Secure-1PAPISID",
    "SID",
    "LOGIN_INFO",
    "HSID",
    "SSID",
    "PSID",
    "__Secure-1PSID",
    "__Secure-3PSID",
];

const BILIBILI_ESSENTIAL_COOKIES: &[&str] = &["SESSDATA"];

const YOUTUBE_OAUTH_NOTE: &str = "YouTube OAuth2 is unavailable because yt-dlp removed built-in YouTube OAuth2 support after November 2024 YouTube API restrictions. Use browser cookies or an exported cookies.txt file instead.";

static STATE_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
static QR_SESSIONS: LazyLock<Mutex<HashMap<String, QrSession>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

// ─── Public API Types ────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum OnlineAuthMethod {
    #[default]
    None,
    BrowserCookies,
    CookiesFile,
    BilibiliQr,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum OnlineAuthStatus {
    #[default]
    NotConfigured,
    SignedIn,
    Expired,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct PlatformAuthRecord {
    pub platform: OnlineVideoPlatform,
    pub method: OnlineAuthMethod,
    pub browser: Option<String>,
    pub profile: Option<String>,
    pub status: OnlineAuthStatus,
    pub account_label: Option<String>,
    #[ts(type = "number | null")]
    pub verified_at_unix: Option<u64>,
    #[ts(type = "number | null")]
    pub updated_at_unix: Option<u64>,
    pub last_error_code: Option<String>,
    pub last_error_message: Option<String>,
    pub cookie_count: Option<u32>,
    #[ts(type = "number | null")]
    pub cookie_earliest_expiry_unix: Option<u64>,
}

impl PlatformAuthRecord {
    pub fn empty(platform: OnlineVideoPlatform) -> Self {
        Self {
            platform,
            method: OnlineAuthMethod::None,
            browser: None,
            profile: None,
            status: OnlineAuthStatus::NotConfigured,
            account_label: None,
            verified_at_unix: None,
            updated_at_unix: None,
            last_error_code: None,
            last_error_message: None,
            cookie_count: None,
            cookie_earliest_expiry_unix: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct OnlineAuthCapabilities {
    pub browser_cookies_supported: bool,
    pub youtube_oauth_supported: bool,
    pub youtube_oauth_note: String,
    pub bilibili_qr_supported: bool,
    pub js_runtime: JsRuntimeStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct OnlineAuthOverview {
    pub youtube: PlatformAuthRecord,
    pub bilibili: PlatformAuthRecord,
    pub capabilities: OnlineAuthCapabilities,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct DetectedBrowserProfile {
    pub id: String,
    pub display_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct DetectedBrowser {
    pub id: String,
    pub display_name: String,
    pub profiles: Vec<DetectedBrowserProfile>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct OnlineAuthTestResult {
    pub record: PlatformAuthRecord,
    pub ok: bool,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct BilibiliQrStart {
    pub session_id: String,
    pub qr_svg: Option<String>,
    pub qr_url: String,
    #[ts(type = "number")]
    pub expires_at_unix: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum BilibiliQrPollStatus {
    WaitingScan,
    ScannedWaitingConfirm,
    Confirmed,
    Expired,
    Cancelled,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, TS)]
#[ts(export)]
pub struct BilibiliQrPollResult {
    pub session_id: String,
    pub status: BilibiliQrPollStatus,
    pub message: String,
    pub record: Option<PlatformAuthRecord>,
}

/// Resolved authentication arguments passed to `yt-dlp` for a single platform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YtDlpAuthArgs {
    NoCookies,
    CookiesFromBrowser(String),
    CookiesFile(PathBuf),
}

// ─── Internal Storage Types ──────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredAuthState {
    youtube: PlatformAuthRecord,
    bilibili: PlatformAuthRecord,
}

impl Default for StoredAuthState {
    fn default() -> Self {
        Self {
            youtube: PlatformAuthRecord::empty(OnlineVideoPlatform::YouTube),
            bilibili: PlatformAuthRecord::empty(OnlineVideoPlatform::Bilibili),
        }
    }
}

impl StoredAuthState {
    fn get(&self, platform: OnlineVideoPlatform) -> &PlatformAuthRecord {
        match platform {
            OnlineVideoPlatform::YouTube => &self.youtube,
            OnlineVideoPlatform::Bilibili => &self.bilibili,
        }
    }

    fn get_mut(&mut self, platform: OnlineVideoPlatform) -> &mut PlatformAuthRecord {
        match platform {
            OnlineVideoPlatform::YouTube => &mut self.youtube,
            OnlineVideoPlatform::Bilibili => &mut self.bilibili,
        }
    }
}

#[derive(Debug, Clone)]
struct QrSession {
    qrcode_key: String,
    expires_at_unix: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedCookie {
    http_only: bool,
    domain: String,
    include_subdomains: bool,
    path: String,
    secure: bool,
    expiration: u64,
    name: String,
    value: String,
}

impl ParsedCookie {
    fn to_netscape_line(&self) -> String {
        let prefix = if self.http_only { "#HttpOnly_" } else { "" };
        let subdomains = if self.include_subdomains {
            "TRUE"
        } else {
            "FALSE"
        };
        let secure = if self.secure { "TRUE" } else { "FALSE" };
        format!(
            "{prefix}{}\t{subdomains}\t{}\t{secure}\t{}\t{}\t{}",
            self.domain, self.path, self.expiration, self.name, self.value
        )
    }
}

// ─── Time & Path Helpers ─────────────────────────────────────────────────────

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn auth_dir() -> PathBuf {
    crate::cache::nightingale_dir().join("online_auth")
}

fn state_path_in(dir: &Path) -> PathBuf {
    dir.join("state.json")
}

fn cookie_file_path_in(dir: &Path, platform: OnlineVideoPlatform) -> PathBuf {
    match platform {
        OnlineVideoPlatform::YouTube => dir.join("youtube.cookies.txt"),
        OnlineVideoPlatform::Bilibili => dir.join("bilibili.cookies.txt"),
    }
}

fn ensure_auth_dir(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

/// Applies restrictive owner-only permissions to a sensitive auth file.
///
/// On Unix, sets mode `0o600`. On Windows, runs `icacls` on a best-effort basis
/// to remove inherited ACLs and grant `(R,W)` to `%USERNAME%`; note that Windows
/// ACL tightening depends on NTFS support and the current user environment and
/// cannot guarantee Unix-equivalent atomic permission creation.
fn restrict_file_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }

    #[cfg(windows)]
    {
        if let Ok(username) = std::env::var("USERNAME") {
            let trimmed = username.trim();
            if !trimmed.is_empty() {
                let grant = format!("{trimmed}:(R,W)");
                let _ = silent_command("icacls")
                    .arg(path)
                    .arg("/inheritance:r")
                    .arg("/grant:r")
                    .arg(grant)
                    .output();
            }
        }
    }
}

fn atomic_write_restricted(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::other("auth file path has no parent directory"))?;
    ensure_auth_dir(parent)?;

    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("auth");
    let nonce: u64 = rand::random();
    let temp_path = parent.join(format!(".{file_name}.{nonce:016x}.tmp"));

    let write_result = (|| -> io::Result<()> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }

    restrict_file_permissions(&temp_path);
    if let Err(err) = fs::rename(&temp_path, path) {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }
    restrict_file_permissions(path);
    Ok(())
}

fn load_state_unlocked(dir: &Path) -> StoredAuthState {
    let path = state_path_in(dir);
    let Ok(raw) = fs::read_to_string(&path) else {
        return StoredAuthState::default();
    };
    let mut state: StoredAuthState = serde_json::from_str(&raw).unwrap_or_default();
    state.youtube.platform = OnlineVideoPlatform::YouTube;
    state.bilibili.platform = OnlineVideoPlatform::Bilibili;
    state
}

fn save_state_unlocked(dir: &Path, state: &StoredAuthState) -> Result<(), OnlineImportError> {
    let json = serde_json::to_vec_pretty(state)
        .map_err(|e| OnlineImportError::Io(format!("failed to serialize auth state: {e}")))?;
    atomic_write_restricted(&state_path_in(dir), &json)
        .map_err(|e| OnlineImportError::Io(format!("failed to save auth state: {e}")))
}

// ─── Secret Redaction ────────────────────────────────────────────────────────

/// Redacts sensitive cookie tokens and Cookie/Set-Cookie headers from error messages.
pub fn redact_sensitive_text(input: &str) -> String {
    const SENSITIVE_KEYS: &[&str] = &[
        "SESSDATA",
        "bili_jct",
        "DedeUserID__ckMd5",
        "SAPISID",
        "__Secure-3PAPISID",
        "__Secure-1PAPISID",
        "__Secure-3PSID",
        "__Secure-1PSID",
        "LOGIN_INFO",
        "HSID",
        "SSID",
        "PSID",
        "SID",
    ];

    let mut out = String::with_capacity(input.len());
    for (idx, line) in input.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&redact_line(line, SENSITIVE_KEYS));
    }
    out
}

fn redact_line(line: &str, sensitive_keys: &[&str]) -> String {
    let lower = line.to_ascii_lowercase();
    for header in ["set-cookie:", "cookie:"] {
        if let Some(pos) = lower.find(header) {
            let prefix_end = pos + header.len();
            let prefix = &line[..prefix_end];
            return format!("{prefix} [REDACTED]");
        }
    }

    let mut current = line.to_string();
    for &key in sensitive_keys {
        current = redact_key_value_pairs(&current, key);
    }
    current
}

fn redact_key_value_pairs(input: &str, key: &str) -> String {
    let lower_input = input.to_ascii_lowercase();
    let lower_key = format!("{}=", key.to_ascii_lowercase());
    let mut result = String::with_capacity(input.len());
    let mut cursor = 0;

    while let Some(rel_idx) = lower_input[cursor..].find(&lower_key) {
        let start = cursor + rel_idx;
        let boundary_ok = if start == 0 {
            true
        } else {
            input[..start]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
        };

        if !boundary_ok {
            let advance = start + lower_key.len();
            result.push_str(&input[cursor..advance]);
            cursor = advance;
            continue;
        }

        let val_start = start + lower_key.len();
        result.push_str(&input[cursor..val_start]);
        result.push_str("[REDACTED]");

        let mut val_end = val_start;
        for (offset, ch) in input[val_start..].char_indices() {
            if matches!(
                ch,
                ';' | '&' | ' ' | '\t' | '\r' | '\n' | '"' | '\'' | ')' | ']' | '}' | ','
            ) {
                break;
            }
            val_end = val_start + offset + ch.len_utf8();
        }
        cursor = val_end;
    }

    result.push_str(&input[cursor..]);
    result
}

// ─── Netscape Cookie Parsing & Isolation ─────────────────────────────────────

fn is_allowed_cookie_domain(platform: OnlineVideoPlatform, raw_domain: &str) -> bool {
    let host = raw_domain
        .trim()
        .trim_start_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() || host.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return false;
    }

    match platform {
        OnlineVideoPlatform::YouTube => {
            host == "youtube.com"
                || host.ends_with(".youtube.com")
                || host == "google.com"
                || host.ends_with(".google.com")
                || host == "youtu.be"
                || host.ends_with(".youtu.be")
        }
        OnlineVideoPlatform::Bilibili => {
            host == "bilibili.com"
                || host.ends_with(".bilibili.com")
                || host == "biligame.com"
                || host.ends_with(".biligame.com")
        }
    }
}

fn parse_bool_token(token: &str) -> Option<bool> {
    if token.eq_ignore_ascii_case("TRUE") {
        Some(true)
    } else if token.eq_ignore_ascii_case("FALSE") {
        Some(false)
    } else {
        None
    }
}

fn parse_expiration_token(token: &str) -> Option<u64> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Some(0);
    }
    if let Ok(secs) = trimmed.parse::<u64>() {
        return Some(secs);
    }
    if let Some((whole, frac)) = trimmed.split_once('.')
        && !whole.is_empty()
        && whole.bytes().all(|b| b.is_ascii_digit())
        && frac.bytes().all(|b| b.is_ascii_digit())
    {
        return whole.parse::<u64>().ok();
    }
    None
}

fn parse_netscape_cookies(
    platform: OnlineVideoPlatform,
    content: &str,
) -> Result<Vec<ParsedCookie>, OnlineImportError> {
    if content.len() > MAX_COOKIE_FILE_BYTES {
        return Err(OnlineImportError::CookieInvalid(format!(
            "Cookie file exceeds maximum allowed size of {} MiB",
            MAX_COOKIE_FILE_BYTES / (1024 * 1024)
        )));
    }

    let cleaned = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut parsed_any_line = false;
    let mut cookies = Vec::new();

    for (line_idx, raw_line) in cleaned.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let (http_only, body) = if let Some(rest) = line.strip_prefix("#HttpOnly_") {
            (true, rest)
        } else if trimmed.starts_with('#') {
            continue;
        } else {
            (false, line)
        };

        let cols: Vec<&str> = body.split('\t').collect();
        if cols.len() != 7 {
            return Err(OnlineImportError::CookieInvalid(format!(
                "Invalid Netscape cookies.txt format on line {} (expected 7 tab-separated columns)",
                line_idx + 1
            )));
        }

        let domain = cols[0].trim();
        let include_subdomains = parse_bool_token(cols[1].trim()).ok_or_else(|| {
            OnlineImportError::CookieInvalid(format!(
                "Invalid include_subdomains flag on line {}",
                line_idx + 1
            ))
        })?;
        let path = cols[2].trim();
        let secure = parse_bool_token(cols[3].trim()).ok_or_else(|| {
            OnlineImportError::CookieInvalid(format!(
                "Invalid secure flag on line {}",
                line_idx + 1
            ))
        })?;
        let expiration = parse_expiration_token(cols[4]).ok_or_else(|| {
            OnlineImportError::CookieInvalid(format!(
                "Invalid expiration timestamp on line {}",
                line_idx + 1
            ))
        })?;
        let name = cols[5].trim();
        let value = cols[6];

        if domain.is_empty()
            || !path.starts_with('/')
            || name.is_empty()
            || name.chars().any(|c| c.is_control() || c.is_whitespace())
            || value.chars().any(char::is_control)
        {
            return Err(OnlineImportError::CookieInvalid(format!(
                "Malformed cookie entry on line {}",
                line_idx + 1
            )));
        }

        parsed_any_line = true;

        if is_allowed_cookie_domain(platform, domain) {
            cookies.push(ParsedCookie {
                http_only,
                domain: domain.to_string(),
                include_subdomains,
                path: path.to_string(),
                secure,
                expiration,
                name: name.to_string(),
                value: value.to_string(),
            });
        }
    }

    if !parsed_any_line {
        return Err(OnlineImportError::CookieInvalid(
            "No valid Netscape cookie entries found in file".to_string(),
        ));
    }

    if cookies.is_empty() {
        return Err(OnlineImportError::CookieInvalid(format!(
            "No {} cookies found in the provided cookies.txt file",
            platform.as_str()
        )));
    }

    Ok(cookies)
}

fn essential_cookie_names(platform: OnlineVideoPlatform) -> &'static [&'static str] {
    match platform {
        OnlineVideoPlatform::YouTube => YOUTUBE_ESSENTIAL_COOKIES,
        OnlineVideoPlatform::Bilibili => BILIBILI_ESSENTIAL_COOKIES,
    }
}

fn validate_essential_cookies(
    platform: OnlineVideoPlatform,
    cookies: &[ParsedCookie],
    now: u64,
) -> Result<(u32, Option<u64>), OnlineImportError> {
    let required = essential_cookie_names(platform);
    let matching: Vec<&ParsedCookie> = cookies
        .iter()
        .filter(|c| !c.value.is_empty() && required.contains(&c.name.as_str()))
        .collect();

    if matching.is_empty() {
        let hint = match platform {
            OnlineVideoPlatform::YouTube => {
                "Missing required YouTube session cookies (SAPISID, SID, or LOGIN_INFO)"
            }
            OnlineVideoPlatform::Bilibili => "Missing required Bilibili session cookie (SESSDATA)",
        };
        return Err(OnlineImportError::CookieInvalid(hint.to_string()));
    }

    let has_non_expired = matching
        .iter()
        .any(|c| c.expiration == 0 || c.expiration > now);
    if !has_non_expired {
        return Err(OnlineImportError::AuthExpired(format!(
            "cookie_expired: {} session cookies have already expired",
            platform.as_str()
        )));
    }

    let earliest_expiry = matching
        .iter()
        .filter(|c| c.expiration > 0)
        .map(|c| c.expiration)
        .min()
        .or_else(|| {
            cookies
                .iter()
                .filter(|c| c.expiration > 0)
                .map(|c| c.expiration)
                .min()
        });

    let count = u32::try_from(cookies.len()).unwrap_or(u32::MAX);
    Ok((count, earliest_expiry))
}

fn serialize_netscape_cookies(cookies: &[ParsedCookie]) -> String {
    let mut out = String::from(
        "# Netscape HTTP Cookie File\n# Managed by Nightingale (isolated per platform)\n\n",
    );
    for cookie in cookies {
        out.push_str(&cookie.to_netscape_line());
        out.push('\n');
    }
    out
}

fn extract_bilibili_uid_label(cookies: &[ParsedCookie]) -> Option<String> {
    cookies.iter().find_map(|c| {
        if c.name == "DedeUserID"
            && !c.value.is_empty()
            && c.value.bytes().all(|b| b.is_ascii_digit())
        {
            Some(format!("UID: {}", c.value))
        } else {
            None
        }
    })
}

// ─── Browser Validation & Detection ──────────────────────────────────────────

fn validate_browser_id(browser: &str) -> Result<String, OnlineImportError> {
    let normalized = browser.trim().to_ascii_lowercase();
    if ALLOWED_BROWSERS.contains(&normalized.as_str()) {
        Ok(normalized)
    } else {
        Err(OnlineImportError::CookieInvalid(format!(
            "Unsupported browser: {normalized}"
        )))
    }
}

fn validate_browser_profile(profile: Option<&str>) -> Result<Option<String>, OnlineImportError> {
    let Some(raw) = profile else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() > 128
        || trimmed.chars().any(|c| {
            c.is_control() || matches!(c, ':' | '/' | '\\' | '\0' | ';' | '|' | '&' | '$' | '`')
        })
    {
        return Err(OnlineImportError::CookieInvalid(
            "Invalid browser profile name".to_string(),
        ));
    }
    Ok(Some(trimmed.to_string()))
}

fn read_chromium_profiles(user_data_dir: &Path) -> Vec<DetectedBrowserProfile> {
    let mut profiles = Vec::new();
    let mut seen = HashSet::new();

    let local_state_path = user_data_dir.join("Local State");
    if let Ok(raw) = fs::read_to_string(&local_state_path)
        && let Ok(json) = serde_json::from_str::<serde_json::Value>(&raw)
        && let Some(info_cache) = json
            .get("profile")
            .and_then(|p| p.get("info_cache"))
            .and_then(serde_json::Value::as_object)
    {
        for (id, entry) in info_cache {
            if validate_browser_profile(Some(id)).ok().flatten().is_none() {
                continue;
            }
            let display_name = entry
                .get("name")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(id)
                .to_string();
            if seen.insert(id.clone()) {
                profiles.push(DetectedBrowserProfile {
                    id: id.clone(),
                    display_name,
                });
            }
        }
    }

    if profiles.is_empty()
        && let Ok(entries) = fs::read_dir(user_data_dir)
    {
        for entry in entries.flatten() {
            if !entry.path().is_dir() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if (name == "Default" || name.starts_with("Profile "))
                && validate_browser_profile(Some(&name))
                    .ok()
                    .flatten()
                    .is_some()
                && seen.insert(name.clone())
            {
                profiles.push(DetectedBrowserProfile {
                    display_name: name.clone(),
                    id: name,
                });
            }
        }
    }

    profiles.sort_by(|a, b| {
        let a_default = a.id == "Default";
        let b_default = b.id == "Default";
        b_default.cmp(&a_default).then_with(|| a.id.cmp(&b.id))
    });
    profiles
}

fn parse_firefox_profiles_ini(content: &str) -> Vec<DetectedBrowserProfile> {
    let mut profiles = Vec::new();
    let mut seen = HashSet::new();
    let mut in_profile_section = false;
    let mut current_name: Option<String> = None;
    let mut current_path: Option<String> = None;
    let mut current_default = false;

    let flush = |profiles: &mut Vec<(bool, DetectedBrowserProfile)>,
                 seen: &mut HashSet<String>,
                 name: &mut Option<String>,
                 path: &mut Option<String>,
                 is_default: &mut bool| {
        if let Some(raw_path) = path.take() {
            let id = raw_path
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(&raw_path)
                .trim()
                .to_string();
            if validate_browser_profile(Some(&id)).ok().flatten().is_some()
                && seen.insert(id.clone())
            {
                let display_name = name
                    .take()
                    .filter(|n| !n.trim().is_empty())
                    .unwrap_or_else(|| id.clone());
                profiles.push((*is_default, DetectedBrowserProfile { id, display_name }));
            }
        }
        *name = None;
        *is_default = false;
    };

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if in_profile_section {
                flush(
                    &mut profiles,
                    &mut seen,
                    &mut current_name,
                    &mut current_path,
                    &mut current_default,
                );
            }
            let section = &line[1..line.len() - 1];
            in_profile_section = section.starts_with("Profile");
            continue;
        }
        if !in_profile_section {
            continue;
        }
        if let Some((key, val)) = line.split_once('=') {
            match key.trim() {
                "Name" => current_name = Some(val.trim().to_string()),
                "Path" => current_path = Some(val.trim().to_string()),
                "Default" => current_default = val.trim() == "1",
                _ => {}
            }
        }
    }

    if in_profile_section {
        flush(
            &mut profiles,
            &mut seen,
            &mut current_name,
            &mut current_path,
            &mut current_default,
        );
    }

    profiles.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    profiles.into_iter().map(|(_, p)| p).collect()
}

fn firefox_config_dirs() -> Vec<PathBuf> {
    let mut dirs_list = Vec::new();
    #[cfg(target_os = "linux")]
    if let Some(home) = dirs::home_dir() {
        dirs_list.push(home.join(".mozilla/firefox"));
        dirs_list.push(home.join(".var/app/org.mozilla.firefox/.mozilla/firefox"));
        dirs_list.push(home.join("snap/firefox/common/.mozilla/firefox"));
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = dirs::home_dir() {
        dirs_list.push(home.join("Library/Application Support/Firefox"));
    }
    #[cfg(target_os = "windows")]
    if let Some(roaming) = dirs::config_dir() {
        dirs_list.push(roaming.join("Mozilla/Firefox"));
    }
    dirs_list
}

fn chromium_browser_specs() -> Vec<(&'static str, &'static str, Vec<PathBuf>, Option<String>)> {
    let mut specs = Vec::new();

    let windows_note = if cfg!(target_os = "windows") {
        Some(
            "Windows Chromium browsers may lock their cookie database or use App-Bound Encryption. Closing the browser only helps a database lock; choose a supported browser profile if decryption fails."
                .to_string(),
        )
    } else {
        None
    };

    #[cfg(target_os = "linux")]
    if let Some(cfg) = dirs::config_dir() {
        specs.push((
            "chrome",
            "Google Chrome",
            vec![cfg.join("google-chrome")],
            windows_note.clone(),
        ));
        specs.push((
            "chromium",
            "Chromium",
            vec![cfg.join("chromium")],
            windows_note.clone(),
        ));
        specs.push((
            "edge",
            "Microsoft Edge",
            vec![cfg.join("microsoft-edge")],
            windows_note.clone(),
        ));
        specs.push((
            "brave",
            "Brave",
            vec![cfg.join("BraveSoftware/Brave-Browser")],
            windows_note.clone(),
        ));
        specs.push((
            "vivaldi",
            "Vivaldi",
            vec![cfg.join("vivaldi")],
            windows_note.clone(),
        ));
        specs.push((
            "opera",
            "Opera",
            vec![cfg.join("opera")],
            windows_note.clone(),
        ));
    }

    #[cfg(target_os = "macos")]
    if let Some(home) = dirs::home_dir() {
        let app_support = home.join("Library/Application Support");
        specs.push((
            "chrome",
            "Google Chrome",
            vec![app_support.join("Google/Chrome")],
            windows_note.clone(),
        ));
        specs.push((
            "chromium",
            "Chromium",
            vec![app_support.join("Chromium")],
            windows_note.clone(),
        ));
        specs.push((
            "edge",
            "Microsoft Edge",
            vec![app_support.join("Microsoft Edge")],
            windows_note.clone(),
        ));
        specs.push((
            "brave",
            "Brave",
            vec![app_support.join("BraveSoftware/Brave-Browser")],
            windows_note.clone(),
        ));
        specs.push((
            "vivaldi",
            "Vivaldi",
            vec![app_support.join("Vivaldi")],
            windows_note.clone(),
        ));
        specs.push((
            "opera",
            "Opera",
            vec![app_support.join("com.operasoftware.Opera")],
            windows_note.clone(),
        ));
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(local) = dirs::data_local_dir() {
            specs.push((
                "chrome",
                "Google Chrome",
                vec![local.join("Google/Chrome/User Data")],
                windows_note.clone(),
            ));
            specs.push((
                "chromium",
                "Chromium",
                vec![local.join("Chromium/User Data")],
                windows_note.clone(),
            ));
            specs.push((
                "edge",
                "Microsoft Edge",
                vec![local.join("Microsoft/Edge/User Data")],
                windows_note.clone(),
            ));
            specs.push((
                "brave",
                "Brave",
                vec![local.join("BraveSoftware/Brave-Browser/User Data")],
                windows_note.clone(),
            ));
            specs.push((
                "vivaldi",
                "Vivaldi",
                vec![local.join("Vivaldi/User Data")],
                windows_note.clone(),
            ));
        }
        if let Some(roaming) = dirs::config_dir() {
            specs.push((
                "opera",
                "Opera",
                vec![roaming.join("Opera Software/Opera Stable")],
                windows_note,
            ));
        }
    }

    specs
}

/// Detects locally installed browsers and their profile metadata without reading cookie databases.
pub fn detect_browsers() -> Vec<DetectedBrowser> {
    let mut detected = Vec::new();

    // Firefox first (no App-Bound Encryption issues on Windows/Linux/macOS)
    let mut firefox_profiles = Vec::new();
    let mut firefox_found = false;
    let mut seen_ff = HashSet::new();
    for dir in firefox_config_dirs() {
        let ini_path = dir.join("profiles.ini");
        if ini_path.is_file() {
            firefox_found = true;
            if let Ok(content) = fs::read_to_string(&ini_path) {
                for profile in parse_firefox_profiles_ini(&content) {
                    if seen_ff.insert(profile.id.clone()) {
                        firefox_profiles.push(profile);
                    }
                }
            }
        }
    }
    if firefox_found {
        detected.push(DetectedBrowser {
            id: "firefox".to_string(),
            display_name: "Firefox".to_string(),
            profiles: firefox_profiles,
            note: None,
        });
    }

    // Chromium-based browsers
    for (id, display_name, dirs_list, note) in chromium_browser_specs() {
        for dir in dirs_list {
            if dir.is_dir() {
                let profiles = read_chromium_profiles(&dir);
                detected.push(DetectedBrowser {
                    id: id.to_string(),
                    display_name: display_name.to_string(),
                    profiles,
                    note,
                });
                break;
            }
        }
    }

    // Safari on macOS
    #[cfg(target_os = "macos")]
    {
        let safari_app = Path::new("/Applications/Safari.app");
        let safari_lib = dirs::home_dir().map(|h| h.join("Library/Safari"));
        if safari_app.exists() || safari_lib.as_deref().is_some_and(Path::exists) {
            detected.push(DetectedBrowser {
                id: "safari".to_string(),
                display_name: "Safari".to_string(),
                profiles: Vec::new(),
                note: Some(
                    "macOS Safari requires Full Disk Access permission in System Settings -> Privacy & Security."
                        .to_string(),
                ),
            });
        }
    }

    detected
}

// ─── Public Overview, Config, Import, Clear, Resolve ─────────────────────────

pub fn get_overview(browser_cookies_supported: bool) -> OnlineAuthOverview {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let state = load_state_unlocked(&auth_dir());
    OnlineAuthOverview {
        youtube: state.youtube,
        bilibili: state.bilibili,
        capabilities: OnlineAuthCapabilities {
            browser_cookies_supported,
            youtube_oauth_supported: false,
            youtube_oauth_note: YOUTUBE_OAUTH_NOTE.to_string(),
            bilibili_qr_supported: true,
            js_runtime: detect_js_runtime(),
        },
    }
}

pub fn set_browser_cookies(
    platform: OnlineVideoPlatform,
    browser: &str,
    profile: Option<&str>,
) -> Result<PlatformAuthRecord, OnlineImportError> {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set_browser_cookies_in(&auth_dir(), platform, browser, profile, now_unix())
}

fn set_browser_cookies_in(
    dir: &Path,
    platform: OnlineVideoPlatform,
    browser: &str,
    profile: Option<&str>,
    now: u64,
) -> Result<PlatformAuthRecord, OnlineImportError> {
    let valid_browser = validate_browser_id(browser)?;
    let valid_profile = validate_browser_profile(profile)?;

    let cookie_file = cookie_file_path_in(dir, platform);
    if cookie_file.exists() {
        let _ = fs::remove_file(&cookie_file);
    }

    let mut state = load_state_unlocked(dir);
    let record = state.get_mut(platform);
    *record = PlatformAuthRecord {
        platform,
        method: OnlineAuthMethod::BrowserCookies,
        browser: Some(valid_browser),
        profile: valid_profile,
        status: OnlineAuthStatus::SignedIn,
        account_label: None,
        verified_at_unix: None,
        updated_at_unix: Some(now),
        last_error_code: None,
        last_error_message: None,
        cookie_count: None,
        cookie_earliest_expiry_unix: None,
    };
    let cloned = record.clone();
    save_state_unlocked(dir, &state)?;
    Ok(cloned)
}

pub fn import_cookies_text(
    platform: OnlineVideoPlatform,
    content: &str,
) -> Result<PlatformAuthRecord, OnlineImportError> {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    import_cookies_text_in(&auth_dir(), platform, content, now_unix())
}

fn import_cookies_text_in(
    dir: &Path,
    platform: OnlineVideoPlatform,
    content: &str,
    now: u64,
) -> Result<PlatformAuthRecord, OnlineImportError> {
    let cookies = parse_netscape_cookies(platform, content)?;
    let (cookie_count, earliest_expiry) = validate_essential_cookies(platform, &cookies, now)?;
    let canonical = serialize_netscape_cookies(&cookies);

    let cookie_path = cookie_file_path_in(dir, platform);
    atomic_write_restricted(&cookie_path, canonical.as_bytes())
        .map_err(|e| OnlineImportError::Io(format!("failed to write cookies file: {e}")))?;

    let account_label = match platform {
        OnlineVideoPlatform::Bilibili => extract_bilibili_uid_label(&cookies),
        OnlineVideoPlatform::YouTube => None,
    };

    let mut state = load_state_unlocked(dir);
    let record = state.get_mut(platform);
    *record = PlatformAuthRecord {
        platform,
        method: OnlineAuthMethod::CookiesFile,
        browser: None,
        profile: None,
        status: OnlineAuthStatus::SignedIn,
        account_label,
        verified_at_unix: None,
        updated_at_unix: Some(now),
        last_error_code: None,
        last_error_message: None,
        cookie_count: Some(cookie_count),
        cookie_earliest_expiry_unix: earliest_expiry,
    };
    let cloned = record.clone();
    save_state_unlocked(dir, &state)?;
    tracing::info!(
        platform = %platform,
        cookie_count,
        "[online_auth] Imported isolated Netscape cookies file"
    );
    Ok(cloned)
}

pub fn clear_platform_auth(
    platform: OnlineVideoPlatform,
) -> Result<PlatformAuthRecord, OnlineImportError> {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    clear_platform_auth_in(&auth_dir(), platform, now_unix())
}

fn clear_platform_auth_in(
    dir: &Path,
    platform: OnlineVideoPlatform,
    now: u64,
) -> Result<PlatformAuthRecord, OnlineImportError> {
    let cookie_path = cookie_file_path_in(dir, platform);
    if cookie_path.exists() {
        fs::remove_file(&cookie_path)
            .map_err(|e| OnlineImportError::Io(format!("failed to delete cookies file: {e}")))?;
    }

    let mut state = load_state_unlocked(dir);
    let record = state.get_mut(platform);
    *record = PlatformAuthRecord::empty(platform);
    record.updated_at_unix = Some(now);
    let cloned = record.clone();
    save_state_unlocked(dir, &state)?;
    tracing::info!(platform = %platform, "[online_auth] Cleared platform authentication");
    Ok(cloned)
}

/// Resolves the exact `yt-dlp` cookie arguments for `platform`, enforcing strict
/// per-platform isolation and local expiry detection.
pub fn resolve_yt_dlp_auth_args(
    platform: OnlineVideoPlatform,
) -> Result<YtDlpAuthArgs, OnlineImportError> {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    resolve_yt_dlp_auth_args_in(&auth_dir(), platform, now_unix())
}

/// Snapshot the configured method alongside the resolved arguments so a slow
/// download cannot mark a newly imported session expired after it completes.
pub(crate) fn resolve_yt_dlp_auth_with_record(
    platform: OnlineVideoPlatform,
) -> Result<(YtDlpAuthArgs, PlatformAuthRecord), OnlineImportError> {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = auth_dir();
    let args = resolve_yt_dlp_auth_args_in(&dir, platform, now_unix())?;
    let record = load_state_unlocked(&dir).get(platform).clone();
    Ok((args, record))
}

pub(crate) fn mark_yt_dlp_session_expired(expected: &PlatformAuthRecord, message: &str) {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = auth_dir();
    mark_yt_dlp_session_expired_in(&dir, expected, message, now_unix());
}

fn mark_yt_dlp_session_expired_in(dir: &Path, expected: &PlatformAuthRecord, message: &str, now: u64) {
    let mut state = load_state_unlocked(dir);
    let record = state.get_mut(expected.platform);
    if *record == *expected && record.method != OnlineAuthMethod::None {
        record.status = OnlineAuthStatus::Expired;
        record.last_error_code = Some("auth_expired".to_string());
        record.last_error_message = Some(redact_sensitive_text(message));
        record.updated_at_unix = Some(now);
        let _ = save_state_unlocked(dir, &state);
    }
}

fn resolve_yt_dlp_auth_args_in(
    dir: &Path,
    platform: OnlineVideoPlatform,
    now: u64,
) -> Result<YtDlpAuthArgs, OnlineImportError> {
    let mut state = load_state_unlocked(dir);
    let record = state.get(platform).clone();

    if record.method == OnlineAuthMethod::None
        || (record.status == OnlineAuthStatus::Expired && record.method != OnlineAuthMethod::BrowserCookies)
    {
        return Ok(YtDlpAuthArgs::NoCookies);
    }

    match record.method {
        OnlineAuthMethod::None => Ok(YtDlpAuthArgs::NoCookies),
        OnlineAuthMethod::BrowserCookies => {
            let browser = record.browser.as_deref().ok_or_else(|| {
                OnlineImportError::CookieInvalid(
                    "Browser authentication is missing a browser name".to_string(),
                )
            })?;
            let valid_browser = validate_browser_id(browser)?;
            let valid_profile = validate_browser_profile(record.profile.as_deref())?;
            let spec = match valid_profile {
                Some(prof) => format!("{valid_browser}:{prof}"),
                None => valid_browser,
            };
            Ok(YtDlpAuthArgs::CookiesFromBrowser(spec))
        }
        OnlineAuthMethod::CookiesFile | OnlineAuthMethod::BilibiliQr => {
            let cookie_path = cookie_file_path_in(dir, platform);
            let Ok(content) = fs::read_to_string(&cookie_path) else {
                let rec = state.get_mut(platform);
                rec.status = OnlineAuthStatus::Expired;
                rec.last_error_code = Some("auth_expired".to_string());
                rec.last_error_message =
                    Some("Saved cookies file is missing — please sign in again".to_string());
                rec.updated_at_unix = Some(now);
                let _ = save_state_unlocked(dir, &state);
                return Err(OnlineImportError::AuthExpired(
                    "Saved cookies file is missing — please sign in again".to_string(),
                ));
            };

            let cookies = parse_netscape_cookies(platform, &content)?;
            if let Err(err) = validate_essential_cookies(platform, &cookies, now) {
                let rec = state.get_mut(platform);
                rec.status = OnlineAuthStatus::Expired;
                rec.last_error_code = Some(err.code().to_string());
                rec.last_error_message = Some(redact_sensitive_text(&err.to_string()));
                rec.updated_at_unix = Some(now);
                let _ = save_state_unlocked(dir, &state);
                return Err(err);
            }

            Ok(YtDlpAuthArgs::CookiesFile(cookie_path))
        }
    }
}

/// Marks `platform` as `Expired` in `state.json` if authentication is currently configured.
/// Returns `true` if authentication was configured and marked expired.
pub fn mark_platform_expired_if_configured(
    platform: OnlineVideoPlatform,
    error_code: &str,
    error_message: &str,
) -> bool {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    mark_platform_expired_if_configured_in(
        &auth_dir(),
        platform,
        error_code,
        error_message,
        now_unix(),
    )
}

fn mark_platform_expired_if_configured_in(
    dir: &Path,
    platform: OnlineVideoPlatform,
    error_code: &str,
    error_message: &str,
    now: u64,
) -> bool {
    let mut state = load_state_unlocked(dir);
    let record = state.get_mut(platform);
    if record.method == OnlineAuthMethod::None {
        return false;
    }
    record.status = OnlineAuthStatus::Expired;
    record.last_error_code = Some(error_code.to_string());
    record.last_error_message = Some(redact_sensitive_text(error_message));
    record.updated_at_unix = Some(now);
    let _ = save_state_unlocked(dir, &state);
    true
}

// ─── Bilibili Official Web QR Login ──────────────────────────────────────────

fn bilibili_http_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(BILIBILI_HTTP_TIMEOUT_SECS)))
        .build();
    ureq::Agent::new_with_config(config)
}

fn new_qr_session_id() -> String {
    rand::random::<[u8; 16]>()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub fn start_bilibili_qr_login() -> Result<BilibiliQrStart, OnlineImportError> {
    verify_public_host("passport.bilibili.com", 443)?;

    let agent = bilibili_http_agent();
    let mut response = agent
        .get("https://passport.bilibili.com/x/passport-login/web/qrcode/generate")
        .header("User-Agent", BROWSER_USER_AGENT)
        .header("Referer", "https://www.bilibili.com/")
        .call()
        .map_err(|e| {
            OnlineImportError::NetworkOrTimeout(format!(
                "Failed to contact Bilibili QR login service: {}",
                redact_sensitive_text(&e.to_string())
            ))
        })?;

    if !response.status().is_success() {
        return Err(OnlineImportError::NetworkOrTimeout(format!(
            "Bilibili QR login service returned HTTP {}",
            response.status().as_u16()
        )));
    }

    let body: serde_json::Value = response.body_mut().read_json().map_err(|e| {
        OnlineImportError::DownloadFailed(format!("Invalid Bilibili QR response: {e}"))
    })?;

    let code = body
        .get("code")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(-1);
    if code != 0 {
        let msg = body
            .get("message")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown error");
        return Err(OnlineImportError::DownloadFailed(format!(
            "Bilibili QR generation failed (code {code}): {}",
            redact_sensitive_text(msg)
        )));
    }

    let data = body.get("data").ok_or_else(|| {
        OnlineImportError::DownloadFailed("Bilibili QR response missing data".to_string())
    })?;
    let qr_url = data
        .get("url")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            OnlineImportError::DownloadFailed("Bilibili QR response missing url".to_string())
        })?
        .to_string();
    let qrcode_key = data
        .get("qrcode_key")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            OnlineImportError::DownloadFailed("Bilibili QR response missing qrcode_key".to_string())
        })?
        .to_string();

    let qr_svg = crate::remote_control::qr_svg_public(&qr_url);
    let now = now_unix();
    let expires_at_unix = now.saturating_add(QR_SESSION_TTL_SECS);
    let session_id = new_qr_session_id();

    let mut sessions = QR_SESSIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sessions.retain(|_, s| s.expires_at_unix > now);
    sessions.insert(
        session_id.clone(),
        QrSession {
            qrcode_key,
            expires_at_unix,
        },
    );

    Ok(BilibiliQrStart {
        session_id,
        qr_svg,
        qr_url,
        expires_at_unix,
    })
}

fn parse_set_cookie_to_netscape(set_cookie: &str, default_expiry: u64) -> Option<ParsedCookie> {
    let mut parts = set_cookie.split(';');
    let first = parts.next()?.trim();
    let (name, value) = first.split_once('=')?;
    let name = name.trim();
    let value = value.trim();
    if name.is_empty()
        || name.chars().any(|c| c.is_control() || c.is_whitespace())
        || value.chars().any(char::is_control)
    {
        return None;
    }

    let mut domain = ".bilibili.com".to_string();
    let mut path = "/".to_string();
    let mut secure = false;
    let mut http_only = false;
    let mut expiration = default_expiry;

    for attr in parts {
        let attr = attr.trim();
        if attr.eq_ignore_ascii_case("secure") {
            secure = true;
        } else if attr.eq_ignore_ascii_case("httponly") {
            http_only = true;
        } else if let Some((k, v)) = attr.split_once('=') {
            let k = k.trim();
            let v = v.trim();
            if k.eq_ignore_ascii_case("domain")
                && is_allowed_cookie_domain(OnlineVideoPlatform::Bilibili, v)
            {
                domain = if v.starts_with('.') {
                    v.to_ascii_lowercase()
                } else {
                    format!(".{}", v.to_ascii_lowercase())
                };
            } else if k.eq_ignore_ascii_case("path") && v.starts_with('/') {
                path = v.to_string();
            } else if k.eq_ignore_ascii_case("max-age")
                && let Ok(secs) = v.parse::<u64>()
            {
                expiration = now_unix().saturating_add(secs);
            }
        }
    }

    Some(ParsedCookie {
        http_only,
        domain,
        include_subdomains: true,
        path,
        secure,
        expiration,
        name: name.to_string(),
        value: value.to_string(),
    })
}

fn extract_bilibili_qr_cookies(
    set_cookie_headers: &[String],
    callback_url: Option<&str>,
    now: u64,
) -> Vec<ParsedCookie> {
    let default_expiry = now.saturating_add(180 * 24 * 3600);
    let mut by_name: HashMap<String, ParsedCookie> = HashMap::new();

    for header in set_cookie_headers {
        if let Some(cookie) = parse_set_cookie_to_netscape(header, default_expiry) {
            by_name.insert(cookie.name.clone(), cookie);
        }
    }

    if let Some(raw_url) = callback_url
        && let Ok(parsed_url) = Url::parse(raw_url)
    {
        let mut query_expiry = default_expiry;
        for (k, v) in parsed_url.query_pairs() {
            if k == "Expires"
                && let Ok(exp) = v.trim().parse::<u64>()
                && exp > 0
            {
                query_expiry = exp;
            }
        }

        for (k, v) in parsed_url.query_pairs() {
            let key = k.as_ref();
            if matches!(
                key,
                "DedeUserID" | "DedeUserID__ckMd5" | "SESSDATA" | "bili_jct"
            ) && !v.is_empty()
                && !v.chars().any(char::is_control)
            {
                let http_only = key == "SESSDATA";
                by_name
                    .entry(key.to_string())
                    .or_insert_with(|| ParsedCookie {
                        http_only,
                        domain: ".bilibili.com".to_string(),
                        include_subdomains: true,
                        path: "/".to_string(),
                        secure: true,
                        expiration: query_expiry,
                        name: key.to_string(),
                        value: v.into_owned(),
                    });
            }
        }
    }

    let mut list: Vec<ParsedCookie> = by_name.into_values().collect();
    list.sort_by(|a, b| a.name.cmp(&b.name));
    list
}

fn build_cookie_header_for_bilibili(cookies: &[ParsedCookie]) -> String {
    cookies
        .iter()
        .filter(|c| is_allowed_cookie_domain(OnlineVideoPlatform::Bilibili, &c.domain))
        .map(|c| format!("{}={}", c.name, c.value))
        .collect::<Vec<_>>()
        .join("; ")
}

#[derive(Debug)]
enum BilibiliNavCheck {
    LoggedIn { uname: String, mid: u64 },
    NotLoggedIn,
    Error(String),
}

fn check_bilibili_nav(cookie_header: &str) -> BilibiliNavCheck {
    if let Err(err) = verify_public_host("api.bilibili.com", 443) {
        return BilibiliNavCheck::Error(err.to_string());
    }

    let agent = bilibili_http_agent();
    let response = agent
        .get("https://api.bilibili.com/x/web-interface/nav")
        .header("User-Agent", BROWSER_USER_AGENT)
        .header("Referer", "https://www.bilibili.com/")
        .header("Cookie", cookie_header)
        .call();

    let mut response = match response {
        Ok(resp) => resp,
        Err(e) => {
            return BilibiliNavCheck::Error(redact_sensitive_text(&format!(
                "Failed to verify Bilibili session: {e}"
            )));
        }
    };

    if !response.status().is_success() {
        return BilibiliNavCheck::Error(format!(
            "Bilibili nav API returned HTTP {}",
            response.status().as_u16()
        ));
    }

    let body: serde_json::Value = match response.body_mut().read_json() {
        Ok(v) => v,
        Err(e) => return BilibiliNavCheck::Error(format!("Invalid Bilibili nav JSON: {e}")),
    };

    let code = body
        .get("code")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(-1);
    if code == -101 {
        return BilibiliNavCheck::NotLoggedIn;
    }

    let is_login = body
        .get("data")
        .and_then(|d| d.get("isLogin"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if code != 0 || !is_login {
        return BilibiliNavCheck::NotLoggedIn;
    }

    let uname = body
        .get("data")
        .and_then(|d| d.get("uname"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Bilibili User")
        .to_string();
    let mid = body
        .get("data")
        .and_then(|d| d.get("mid"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);

    BilibiliNavCheck::LoggedIn { uname, mid }
}

pub fn poll_bilibili_qr_login(session_id: &str) -> Result<BilibiliQrPollResult, OnlineImportError> {
    let now = now_unix();
    let session = {
        let mut sessions = QR_SESSIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match sessions.get(session_id) {
            Some(s) if s.expires_at_unix > now => s.clone(),
            Some(_) => {
                sessions.remove(session_id);
                return Ok(BilibiliQrPollResult {
                    session_id: session_id.to_string(),
                    status: BilibiliQrPollStatus::Expired,
                    message: "QR code expired — please generate a new one".to_string(),
                    record: None,
                });
            }
            None => {
                return Ok(BilibiliQrPollResult {
                    session_id: session_id.to_string(),
                    status: BilibiliQrPollStatus::Expired,
                    message: "QR login session not found or expired".to_string(),
                    record: None,
                });
            }
        }
    };

    verify_public_host("passport.bilibili.com", 443)?;

    let encoded_key = urlencoding::encode(&session.qrcode_key);
    let poll_url = format!(
        "https://passport.bilibili.com/x/passport-login/web/qrcode/poll?qrcode_key={encoded_key}"
    );
    let agent = bilibili_http_agent();
    let mut response = agent
        .get(&poll_url)
        .header("User-Agent", BROWSER_USER_AGENT)
        .header("Referer", "https://www.bilibili.com/")
        .call()
        .map_err(|e| {
            OnlineImportError::NetworkOrTimeout(format!(
                "Failed to poll Bilibili QR login: {}",
                redact_sensitive_text(&e.to_string())
            ))
        })?;

    if !response.status().is_success() {
        return Ok(BilibiliQrPollResult {
            session_id: session_id.to_string(),
            status: BilibiliQrPollStatus::Error,
            message: format!(
                "Bilibili QR poll returned HTTP {}",
                response.status().as_u16()
            ),
            record: None,
        });
    }

    let set_cookie_headers: Vec<String> = response
        .headers()
        .get_all("set-cookie")
        .iter()
        .filter_map(|v| v.to_str().ok().map(str::to_string))
        .collect();

    let body: serde_json::Value = response.body_mut().read_json().map_err(|e| {
        OnlineImportError::DownloadFailed(format!("Invalid Bilibili QR poll JSON: {e}"))
    })?;

    let data = body.get("data").unwrap_or(&serde_json::Value::Null);
    let data_code = data
        .get("code")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(-1);

    match data_code {
        86101 => Ok(BilibiliQrPollResult {
            session_id: session_id.to_string(),
            status: BilibiliQrPollStatus::WaitingScan,
            message: "Waiting for scan in the Bilibili app...".to_string(),
            record: None,
        }),
        86090 => Ok(BilibiliQrPollResult {
            session_id: session_id.to_string(),
            status: BilibiliQrPollStatus::ScannedWaitingConfirm,
            message: "QR code scanned — please confirm login in the Bilibili app".to_string(),
            record: None,
        }),
        86038 => {
            let mut sessions = QR_SESSIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            sessions.remove(session_id);
            Ok(BilibiliQrPollResult {
                session_id: session_id.to_string(),
                status: BilibiliQrPollStatus::Expired,
                message: "QR code expired — please generate a new one".to_string(),
                record: None,
            })
        }
        0 => {
            {
                let mut sessions = QR_SESSIONS
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                sessions.remove(session_id);
            }

            let callback_url = data.get("url").and_then(serde_json::Value::as_str);
            let cookies = extract_bilibili_qr_cookies(&set_cookie_headers, callback_url, now);
            let (cookie_count, earliest_expiry) =
                validate_essential_cookies(OnlineVideoPlatform::Bilibili, &cookies, now)?;

            let cookie_header = build_cookie_header_for_bilibili(&cookies);
            let (account_label, verified_at_unix) = match check_bilibili_nav(&cookie_header) {
                BilibiliNavCheck::LoggedIn { uname, mid } => {
                    let label = if mid > 0 {
                        format!("{uname} (UID: {mid})")
                    } else {
                        uname
                    };
                    (Some(label), Some(now))
                }
                BilibiliNavCheck::NotLoggedIn | BilibiliNavCheck::Error(_) => {
                    (extract_bilibili_uid_label(&cookies), None)
                }
            };

            let canonical = serialize_netscape_cookies(&cookies);
            let dir = auth_dir();
            let _guard = STATE_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            atomic_write_restricted(
                &cookie_file_path_in(&dir, OnlineVideoPlatform::Bilibili),
                canonical.as_bytes(),
            )
            .map_err(|e| OnlineImportError::Io(format!("failed to save Bilibili cookies: {e}")))?;

            let mut state = load_state_unlocked(&dir);
            let record = PlatformAuthRecord {
                platform: OnlineVideoPlatform::Bilibili,
                method: OnlineAuthMethod::BilibiliQr,
                browser: None,
                profile: None,
                status: OnlineAuthStatus::SignedIn,
                account_label,
                verified_at_unix,
                updated_at_unix: Some(now),
                last_error_code: None,
                last_error_message: None,
                cookie_count: Some(cookie_count),
                cookie_earliest_expiry_unix: earliest_expiry,
            };
            state.bilibili = record.clone();
            save_state_unlocked(&dir, &state)?;

            tracing::info!(
                cookie_count,
                "[online_auth] Bilibili QR login confirmed and cookies saved"
            );

            Ok(BilibiliQrPollResult {
                session_id: session_id.to_string(),
                status: BilibiliQrPollStatus::Confirmed,
                message: "Signed in to Bilibili".to_string(),
                record: Some(record),
            })
        }
        other => {
            let msg = data
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("Unexpected Bilibili QR login status");
            Ok(BilibiliQrPollResult {
                session_id: session_id.to_string(),
                status: BilibiliQrPollStatus::Error,
                message: format!(
                    "Bilibili QR error ({other}): {}",
                    redact_sensitive_text(msg)
                ),
                record: None,
            })
        }
    }
}

pub fn cancel_bilibili_qr_login(session_id: &str) -> bool {
    let mut sessions = QR_SESSIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sessions.remove(session_id);
    true
}

// ─── Test Authentication ─────────────────────────────────────────────────────

pub fn test_platform_auth(
    platform: OnlineVideoPlatform,
) -> Result<OnlineAuthTestResult, OnlineImportError> {
    let now = now_unix();
    let dir = auth_dir();

    let current = {
        let _guard = STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        load_state_unlocked(&dir).get(platform).clone()
    };

    if current.method == OnlineAuthMethod::None {
        return Ok(OnlineAuthTestResult {
            record: current,
            ok: false,
            error_code: Some("not_configured".to_string()),
            error_message: Some("No authentication configured for this platform".to_string()),
            warnings: Vec::new(),
        });
    }

    let (auth_args, attempted_record) = match resolve_yt_dlp_auth_with_record(platform) {
        Ok((YtDlpAuthArgs::NoCookies, record)) => {
            // A public video probe can succeed as a guest. In particular,
            // never turn an expired imported cookie file back into SignedIn.
            let configured = record.method != OnlineAuthMethod::None;
            return Ok(OnlineAuthTestResult {
                record,
                ok: false,
                error_code: Some(if configured { "auth_expired" } else { "not_configured" }.to_string()),
                error_message: Some(if configured {
                    "Saved cookies have expired — import fresh cookies or select a signed-in browser profile"
                } else {
                    "No authentication configured for this platform"
                }.to_string()),
                warnings: Vec::new(),
            });
        }
        Ok(resolved) => resolved,
        Err(err) => {
            let updated = {
                let _guard = STATE_LOCK
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                load_state_unlocked(&dir).get(platform).clone()
            };
            return Ok(OnlineAuthTestResult {
                record: updated,
                ok: false,
                error_code: Some(err.code().to_string()),
                error_message: Some(redact_sensitive_text(&err.to_string())),
                warnings: Vec::new(),
            });
        }
    };

    // Fast, authoritative Bilibili session verification via /x/web-interface/nav
    if platform == OnlineVideoPlatform::Bilibili
        && let YtDlpAuthArgs::CookiesFile(cookie_path) = &auth_args
    {
        let content = fs::read_to_string(cookie_path).map_err(|e| {
            OnlineImportError::Io(format!("failed to read Bilibili cookies file: {e}"))
        })?;
        let cookies = parse_netscape_cookies(OnlineVideoPlatform::Bilibili, &content)?;
        let cookie_header = build_cookie_header_for_bilibili(&cookies);

        let _guard = STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut state = load_state_unlocked(&dir);
        let record = state.get_mut(OnlineVideoPlatform::Bilibili);

        return match check_bilibili_nav(&cookie_header) {
            BilibiliNavCheck::LoggedIn { uname, mid } => {
                record.status = OnlineAuthStatus::SignedIn;
                record.account_label = Some(if mid > 0 {
                    format!("{uname} (UID: {mid})")
                } else {
                    uname
                });
                record.verified_at_unix = Some(now);
                record.updated_at_unix = Some(now);
                record.last_error_code = None;
                record.last_error_message = None;
                let cloned = record.clone();
                save_state_unlocked(&dir, &state)?;
                Ok(OnlineAuthTestResult {
                    record: cloned,
                    ok: true,
                    error_code: None,
                    error_message: None,
                    warnings: Vec::new(),
                })
            }
            BilibiliNavCheck::NotLoggedIn => {
                let msg = "Bilibili session has expired — please sign in again".to_string();
                record.status = OnlineAuthStatus::Expired;
                record.updated_at_unix = Some(now);
                record.last_error_code = Some("auth_expired".to_string());
                record.last_error_message = Some(msg.clone());
                let cloned = record.clone();
                save_state_unlocked(&dir, &state)?;
                Ok(OnlineAuthTestResult {
                    record: cloned,
                    ok: false,
                    error_code: Some("auth_expired".to_string()),
                    error_message: Some(msg),
                    warnings: Vec::new(),
                })
            }
            BilibiliNavCheck::Error(msg) => {
                record.status = OnlineAuthStatus::Error;
                record.updated_at_unix = Some(now);
                record.last_error_code = Some("network_or_timeout".to_string());
                record.last_error_message = Some(msg.clone());
                let cloned = record.clone();
                save_state_unlocked(&dir, &state)?;
                Ok(OnlineAuthTestResult {
                    record: cloned,
                    ok: false,
                    error_code: Some("network_or_timeout".to_string()),
                    error_message: Some(msg),
                    warnings: Vec::new(),
                })
            }
        };
    }

    // YouTube (cookies file or browser) or Bilibili (browser cookies): probe via yt-dlp.
    // Lazily bootstrap yt-dlp (and Deno for YouTube) if missing so first-run works automatically.
    let yt_dlp_res = crate::tools::ensure_tool(crate::tools::ToolKind::YtDlp, true);
    if platform == OnlineVideoPlatform::YouTube && !detect_js_runtime().available {
        let _ = crate::tools::ensure_tool(crate::tools::ToolKind::Deno, true);
    }
    let yt_dlp = match yt_dlp_res {
        Ok(resolved) => resolved.path,
        Err(err) => {
            let msg = format!("Required tool unavailable (yt-dlp): {}", err.message);
            let _guard = STATE_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut state = load_state_unlocked(&dir);
            let record = state.get_mut(platform);
            record.status = OnlineAuthStatus::Error;
            record.updated_at_unix = Some(now);
            record.last_error_code = Some("tool_missing".to_string());
            record.last_error_message = Some(msg.clone());
            let cloned = record.clone();
            save_state_unlocked(&dir, &state)?;
            return Ok(OnlineAuthTestResult {
                record: cloned,
                ok: false,
                error_code: Some("tool_missing".to_string()),
                error_message: Some(msg),
                warnings: Vec::new(),
            });
        }
    };

    let probe_url = match platform {
        OnlineVideoPlatform::YouTube => YOUTUBE_PROBE_URL,
        OnlineVideoPlatform::Bilibili => BILIBILI_PROBE_URL,
    };

    let mut cmd = silent_command(&yt_dlp);
    cmd.arg("--no-playlist").arg("--no-exec").arg("--no-config").arg("--age-limit").arg("0");
    apply_yt_dlp_auth_args(&mut cmd, &auth_args);
    let js_status = apply_yt_dlp_js_runtime_args(&mut cmd, platform);
    cmd.arg("--socket-timeout")
        .arg("20")
        .arg("--dump-single-json")
        .arg("--skip-download")
        .arg("--")
        .arg(probe_url);

    let mut warnings = Vec::new();
    if platform == OnlineVideoPlatform::YouTube
        && let Some(warning) = js_status.warning
    {
        warnings.push(warning);
    }

    let probe_result =
        run_command_with_timeout(&mut cmd, Duration::from_secs(AUTH_PROBE_TIMEOUT_SECS));

    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut state = load_state_unlocked(&dir);
    let record = state.get_mut(platform);

    if *record != attempted_record {
        return Ok(OnlineAuthTestResult {
            record: record.clone(),
            ok: false,
            error_code: Some("auth_changed".to_string()),
            error_message: Some("Authentication changed during the test. Test the current session again.".to_string()),
            warnings,
        });
    }

    match probe_result {
        Ok(output) if output.status.success()
            && !browser_cookie_decryption_failed(&String::from_utf8_lossy(&output.stderr))
            && !youtube_account_cookies_expired(&String::from_utf8_lossy(&output.stderr)) =>
        {
            // Public video metadata may be returned even if yt-dlp was
            // unable to decrypt the configured cookies. Never mark that as
            // a successful authenticated probe.
            if platform == OnlineVideoPlatform::YouTube {
                let stderr = String::from_utf8_lossy(&output.stderr);
                if let Some(stderr_warning) = detect_yt_dlp_js_runtime_stderr_warning(&stderr)
                    && !warnings.iter().any(|w| w == &stderr_warning)
                {
                    warnings.push(stderr_warning);
                }
            }
            record.status = OnlineAuthStatus::SignedIn;
            record.verified_at_unix = Some(now);
            record.updated_at_unix = Some(now);
            record.last_error_code = None;
            record.last_error_message = None;
            let cloned = record.clone();
            save_state_unlocked(&dir, &state)?;
            Ok(OnlineAuthTestResult {
                record: cloned,
                ok: true,
                error_code: None,
                error_message: None,
                warnings,
            })
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if platform == OnlineVideoPlatform::YouTube
                && let Some(stderr_warning) = detect_yt_dlp_js_runtime_stderr_warning(&stderr)
                && !warnings.iter().any(|w| w == &stderr_warning)
            {
                warnings.push(stderr_warning);
            }
            let err = classify_yt_dlp_stderr(&stderr);
            let is_expired = matches!(
                err,
                OnlineImportError::LoginRequired(_)
                    | OnlineImportError::AuthExpired(_)
                    | OnlineImportError::AgeRestricted(_)
            );
            let code = if is_expired {
                "auth_expired".to_string()
            } else {
                err.code().to_string()
            };
            let msg = redact_sensitive_text(&err.to_string());
            record.status = if is_expired {
                OnlineAuthStatus::Expired
            } else {
                OnlineAuthStatus::Error
            };
            record.updated_at_unix = Some(now);
            record.last_error_code = Some(code.clone());
            record.last_error_message = Some(msg.clone());
            let cloned = record.clone();
            save_state_unlocked(&dir, &state)?;
            Ok(OnlineAuthTestResult {
                record: cloned,
                ok: false,
                error_code: Some(code),
                error_message: Some(msg),
                warnings,
            })
        }
        Err(err) => {
            let code = err.code().to_string();
            let msg = redact_sensitive_text(&err.to_string());
            record.status = OnlineAuthStatus::Error;
            record.updated_at_unix = Some(now);
            record.last_error_code = Some(code.clone());
            record.last_error_message = Some(msg.clone());
            let cloned = record.clone();
            save_state_unlocked(&dir, &state)?;
            Ok(OnlineAuthTestResult {
                record: cloned,
                ok: false,
                error_code: Some(code),
                error_message: Some(msg),
                warnings,
            })
        }
    }
}

/// Applies resolved [`YtDlpAuthArgs`] to a `yt-dlp` [`std::process::Command`].
pub fn apply_yt_dlp_auth_args(cmd: &mut std::process::Command, auth: &YtDlpAuthArgs) {
    match auth {
        YtDlpAuthArgs::NoCookies => {
            cmd.arg("--no-cookies");
        }
        YtDlpAuthArgs::CookiesFromBrowser(spec) => {
            cmd.arg("--cookies-from-browser").arg(spec);
        }
        YtDlpAuthArgs::CookiesFile(path) => {
            cmd.arg("--cookies").arg(path);
        }
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_auth_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nightingale_online_auth_{label}_{:016x}",
            rand::random::<u64>()
        ));
        fs::create_dir_all(&dir).expect("create temp auth dir");
        dir
    }

    #[test]
    fn netscape_import_isolates_youtube_and_discards_foreign_domains() {
        let dir = make_temp_auth_dir("yt_isolation");
        let now = 1_800_000_000_u64;
        let future = now + 86_400;
        let raw = format!(
            "# Netscape HTTP Cookie File\n\
             #HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t{future}\tSAPISID\tyt_secret_1\n\
             .google.com\tTRUE\t/\tTRUE\t{future}\tSID\tgoogle_secret_2\n\
             .bilibili.com\tTRUE\t/\tTRUE\t{future}\tSESSDATA\tbili_should_be_dropped\n\
             .evil.example.com\tTRUE\t/\tTRUE\t{future}\tSESSION\tevil_dropped\n"
        );

        let record = import_cookies_text_in(&dir, OnlineVideoPlatform::YouTube, &raw, now)
            .expect("valid YouTube cookies should import");
        assert_eq!(record.platform, OnlineVideoPlatform::YouTube);
        assert_eq!(record.method, OnlineAuthMethod::CookiesFile);
        assert_eq!(record.status, OnlineAuthStatus::SignedIn);
        assert_eq!(record.cookie_count, Some(2));
        assert_eq!(record.cookie_earliest_expiry_unix, Some(future));

        let saved_cookies =
            fs::read_to_string(cookie_file_path_in(&dir, OnlineVideoPlatform::YouTube))
                .expect("read saved youtube cookies");
        assert!(saved_cookies.contains("#HttpOnly_.youtube.com"));
        assert!(saved_cookies.contains("SAPISID\tyt_secret_1"));
        assert!(saved_cookies.contains(".google.com"));
        assert!(!saved_cookies.contains("bilibili.com"));
        assert!(!saved_cookies.contains("evil.example.com"));

        // state.json must NEVER contain raw cookie values
        let state_json = fs::read_to_string(state_path_in(&dir)).expect("read state.json");
        assert!(!state_json.contains("yt_secret_1"));
        assert!(!state_json.contains("google_secret_2"));

        // Bilibili remains completely untouched
        let bili_args =
            resolve_yt_dlp_auth_args_in(&dir, OnlineVideoPlatform::Bilibili, now).expect("bili");
        assert_eq!(bili_args, YtDlpAuthArgs::NoCookies);

        let yt_args =
            resolve_yt_dlp_auth_args_in(&dir, OnlineVideoPlatform::YouTube, now).expect("yt");
        assert_eq!(
            yt_args,
            YtDlpAuthArgs::CookiesFile(cookie_file_path_in(&dir, OnlineVideoPlatform::YouTube))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn netscape_import_isolates_bilibili_and_extracts_uid() {
        let dir = make_temp_auth_dir("bili_isolation");
        let now = 1_800_000_000_u64;
        let future = now + 86_400;
        let raw = format!(
            "# Netscape HTTP Cookie File\n\
             #HttpOnly_.bilibili.com\tTRUE\t/\tTRUE\t{future}\tSESSDATA\tbili_secret_token\n\
             .bilibili.com\tTRUE\t/\tFALSE\t{future}\tDedeUserID\t123456\n\
             .bilibili.com\tTRUE\t/\tFALSE\t{future}\tbili_jct\tcsrf_tok\n\
             .youtube.com\tTRUE\t/\tTRUE\t{future}\tSAPISID\tyt_dropped\n"
        );

        let record = import_cookies_text_in(&dir, OnlineVideoPlatform::Bilibili, &raw, now)
            .expect("valid Bilibili cookies should import");
        assert_eq!(record.method, OnlineAuthMethod::CookiesFile);
        assert_eq!(record.cookie_count, Some(3));
        assert_eq!(record.account_label.as_deref(), Some("UID: 123456"));

        let saved_cookies =
            fs::read_to_string(cookie_file_path_in(&dir, OnlineVideoPlatform::Bilibili))
                .expect("read saved bilibili cookies");
        assert!(saved_cookies.contains("SESSDATA"));
        assert!(!saved_cookies.contains("youtube.com"));

        let state_json = fs::read_to_string(state_path_in(&dir)).expect("read state.json");
        assert!(!state_json.contains("bili_secret_token"));
        assert!(!state_json.contains("csrf_tok"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn netscape_import_rejects_expired_missing_required_and_malformed() {
        let dir = make_temp_auth_dir("invalid_cookies");
        let now = 1_800_000_000_u64;
        let past = now - 100;

        let expired_bili =
            format!(".bilibili.com\tTRUE\t/\tTRUE\t{past}\tSESSDATA\told_secret_value\n");
        let err = import_cookies_text_in(&dir, OnlineVideoPlatform::Bilibili, &expired_bili, now)
            .expect_err("expired cookie should be rejected");
        assert_eq!(err.code(), "auth_expired");
        assert!(!err.to_string().contains("old_secret_value"));

        let missing_sessdata = format!(
            ".bilibili.com\tTRUE\t/\tFALSE\t{}\tbuvid3\tabc\n",
            now + 1000
        );
        let err =
            import_cookies_text_in(&dir, OnlineVideoPlatform::Bilibili, &missing_sessdata, now)
                .expect_err("missing SESSDATA should be rejected");
        assert_eq!(err.code(), "cookie_invalid");

        let malformed = "not-a-valid-netscape-line\twith-secret-val";
        let err = import_cookies_text_in(&dir, OnlineVideoPlatform::YouTube, malformed, now)
            .expect_err("malformed file should be rejected");
        assert_eq!(err.code(), "cookie_invalid");
        assert!(!err.to_string().contains("with-secret-val"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_marks_locally_expired_cookie_file_as_expired() {
        let dir = make_temp_auth_dir("local_expiry");
        let t0 = 1_800_000_000_u64;
        let exp = t0 + 60;
        let raw = format!(".youtube.com\tTRUE\t/\tTRUE\t{exp}\tSAPISID\tsecret123\n");
        import_cookies_text_in(&dir, OnlineVideoPlatform::YouTube, &raw, t0).expect("import");

        // After expiry, resolve returns AuthExpired and marks state.json as Expired
        let err = resolve_yt_dlp_auth_args_in(&dir, OnlineVideoPlatform::YouTube, exp + 10)
            .expect_err("expired cookies must not be passed to yt-dlp");
        assert_eq!(err.code(), "auth_expired");

        let state = load_state_unlocked(&dir);
        assert_eq!(state.youtube.status, OnlineAuthStatus::Expired);

        // Subsequent resolve sees Expired status and returns NoCookies (no infinite retry)
        let next = resolve_yt_dlp_auth_args_in(&dir, OnlineVideoPlatform::YouTube, exp + 20)
            .expect("expired status should fall back to NoCookies");
        assert_eq!(next, YtDlpAuthArgs::NoCookies);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn expired_browser_session_can_read_fresh_cookies() {
        let dir = make_temp_auth_dir("browser_session_refresh");
        let now = 1_800_000_000;
        set_browser_cookies_in(&dir, OnlineVideoPlatform::YouTube, "firefox", Some("profile"), now)
            .expect("configure browser");
        assert!(mark_platform_expired_if_configured_in(&dir, OnlineVideoPlatform::YouTube,
            "auth_expired", "old browser session", now + 1));
        assert_eq!(resolve_yt_dlp_auth_args_in(&dir, OnlineVideoPlatform::YouTube, now + 2).unwrap(),
            YtDlpAuthArgs::CookiesFromBrowser("firefox:profile".to_owned()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn outdated_probe_does_not_expire_newly_imported_cookies() {
        let dir = make_temp_auth_dir("stale_import_warning");
        let now = 1_800_000_000;
        let raw = format!(".youtube.com\tTRUE\t/\tTRUE\t{}\tSAPISID\tsynthetic\n", now + 3600);
        let old = import_cookies_text_in(&dir, OnlineVideoPlatform::YouTube, &raw, now).unwrap();
        let new = import_cookies_text_in(&dir, OnlineVideoPlatform::YouTube, &raw, now + 1).unwrap();
        mark_yt_dlp_session_expired_in(&dir, &old, "old cookie warning", now + 2);
        assert_eq!(load_state_unlocked(&dir).youtube, new);
        mark_yt_dlp_session_expired_in(&dir, &new, "current cookie warning", now + 3);
        assert_eq!(load_state_unlocked(&dir).youtube.status, OnlineAuthStatus::Expired);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn browser_cookies_validation_and_clear_isolation() {
        let dir = make_temp_auth_dir("browser_isolation");
        let now = 1_800_000_000_u64;

        let yt_rec = set_browser_cookies_in(
            &dir,
            OnlineVideoPlatform::YouTube,
            "Firefox",
            Some("abcd1234.default-release"),
            now,
        )
        .expect("firefox browser should be accepted");
        assert_eq!(yt_rec.browser.as_deref(), Some("firefox"));
        assert_eq!(yt_rec.profile.as_deref(), Some("abcd1234.default-release"));

        let yt_args =
            resolve_yt_dlp_auth_args_in(&dir, OnlineVideoPlatform::YouTube, now).expect("resolve");
        assert_eq!(
            yt_args,
            YtDlpAuthArgs::CookiesFromBrowser("firefox:abcd1234.default-release".to_string())
        );

        // Set Bilibili separately
        let bili_raw = format!(
            ".bilibili.com\tTRUE\t/\tTRUE\t{}\tSESSDATA\tbili_tok\n",
            now + 3600
        );
        import_cookies_text_in(&dir, OnlineVideoPlatform::Bilibili, &bili_raw, now)
            .expect("import bilibili");

        // Reject invalid browser and unsafe profile chars
        assert!(
            set_browser_cookies_in(&dir, OnlineVideoPlatform::YouTube, "netscape", None, now)
                .is_err()
        );
        assert!(
            set_browser_cookies_in(
                &dir,
                OnlineVideoPlatform::YouTube,
                "chrome",
                Some("Default:../evil"),
                now
            )
            .is_err()
        );

        // Clearing YouTube must NOT affect Bilibili
        let cleared =
            clear_platform_auth_in(&dir, OnlineVideoPlatform::YouTube, now + 1).expect("clear yt");
        assert_eq!(cleared.method, OnlineAuthMethod::None);
        assert_eq!(cleared.status, OnlineAuthStatus::NotConfigured);

        let state = load_state_unlocked(&dir);
        assert_eq!(state.bilibili.method, OnlineAuthMethod::CookiesFile);
        assert_eq!(state.bilibili.status, OnlineAuthStatus::SignedIn);
        assert!(cookie_file_path_in(&dir, OnlineVideoPlatform::Bilibili).is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn redact_sensitive_text_masks_cookies_and_headers() {
        let input = "Cookie: SESSDATA=abc123%2Cxyz; bili_jct=deadbeef\n\
                     ERROR: failed with SAPISID=12345/abcdef and SID=secret_sid_val;\n\
                     Set-Cookie: LOGIN_INFO=supersecret; Path=/; HttpOnly";
        let redacted = redact_sensitive_text(input);
        assert!(!redacted.contains("abc123"));
        assert!(!redacted.contains("deadbeef"));
        assert!(!redacted.contains("12345/abcdef"));
        assert!(!redacted.contains("secret_sid_val"));
        assert!(!redacted.contains("supersecret"));
        assert!(redacted.contains("Cookie: [REDACTED]"));
        assert!(redacted.contains("Set-Cookie: [REDACTED]"));
        assert!(redacted.contains("SAPISID=[REDACTED]"));
        assert!(redacted.contains("SID=[REDACTED]"));
    }

    #[test]
    fn parse_firefox_profiles_ini_extracts_profiles() {
        let ini = "[General]\nStartWithLastProfile=1\n\n\
                   [Profile0]\nName=default-release\nIsRelative=1\nPath=Profiles/abcd1234.default-release\nDefault=1\n\n\
                   [Profile1]\nName=Work\nIsRelative=1\nPath=Profiles/efgh5678.work\n";
        let profiles = parse_firefox_profiles_ini(ini);
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].id, "abcd1234.default-release");
        assert_eq!(profiles[0].display_name, "default-release");
        assert_eq!(profiles[1].id, "efgh5678.work");
        assert_eq!(profiles[1].display_name, "Work");
    }

    #[test]
    fn extract_bilibili_qr_cookies_combines_headers_and_callback_url() {
        let now = 1_800_000_000_u64;
        let headers = vec![
            "SESSDATA=hdr_sess_val; Domain=.bilibili.com; Path=/; HttpOnly; Secure".to_string(),
            "bili_jct=hdr_jct_val; Domain=.bilibili.com; Path=/".to_string(),
        ];
        let url = "https://passport.biligame.com/x/passport-login/web/crossDomain?DedeUserID=987654&DedeUserID__ckMd5=md5val&Expires=1810000000&SESSDATA=url_sess&bili_jct=url_jct";
        let cookies = extract_bilibili_qr_cookies(&headers, Some(url), now);

        let sess = cookies
            .iter()
            .find(|c| c.name == "SESSDATA")
            .expect("SESSDATA");
        assert_eq!(sess.value, "hdr_sess_val");
        assert!(sess.http_only);

        let uid = cookies
            .iter()
            .find(|c| c.name == "DedeUserID")
            .expect("DedeUserID");
        assert_eq!(uid.value, "987654");
        assert_eq!(uid.expiration, 1_810_000_000);
    }

    #[test]
    fn mark_platform_expired_only_when_configured() {
        let dir = make_temp_auth_dir("mark_expired");
        let now = 1_800_000_000_u64;

        // Not configured -> returns false
        assert!(!mark_platform_expired_if_configured_in(
            &dir,
            OnlineVideoPlatform::YouTube,
            "login_required",
            "Sign in required",
            now
        ));

        // Configure browser cookies -> returns true and marks expired
        set_browser_cookies_in(&dir, OnlineVideoPlatform::YouTube, "firefox", None, now)
            .expect("set browser");
        assert!(mark_platform_expired_if_configured_in(
            &dir,
            OnlineVideoPlatform::YouTube,
            "auth_expired",
            "Session expired with SAPISID=leakme",
            now + 5
        ));

        let state = load_state_unlocked(&dir);
        assert_eq!(state.youtube.status, OnlineAuthStatus::Expired);
        assert_eq!(
            state.youtube.last_error_code.as_deref(),
            Some("auth_expired")
        );
        assert!(
            !state
                .youtube
                .last_error_message
                .as_deref()
                .unwrap_or_default()
                .contains("leakme")
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
