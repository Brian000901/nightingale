use std::{
    collections::{HashMap, VecDeque},
    fmt,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Maximum accepted raw image payload size for remote background uploads (15 MiB).
pub const MAX_REMOTE_IMAGE_BYTES: u64 = 15 * 1024 * 1024;
/// Maximum allowed width or height in pixels for an uploaded image.
pub const MAX_IMAGE_DIMENSION: u32 = 8192;
/// Maximum allowed total pixel count (`width * height`) to guard against decompression bombs (33 MP).
pub const MAX_IMAGE_PIXELS: u64 = 33_554_432;
/// Default upload token time-to-live in seconds (15 minutes).
pub const DEFAULT_TOKEN_TTL_SECS: u64 = 15 * 60;
/// Minimum allowed upload token TTL in seconds.
pub const MIN_TOKEN_TTL_SECS: u64 = 60;
/// Maximum allowed upload token TTL in seconds.
pub const MAX_TOKEN_TTL_SECS: u64 = 3600;
/// Default number of uploads permitted per issued token.
pub const DEFAULT_TOKEN_MAX_USES: u32 = 5;
/// Maximum number of custom backgrounds allowed in the library quota.
pub const MAX_CUSTOM_BACKGROUNDS_QUOTA: usize = 100;

const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(60);
const MAX_UPLOADS_PER_WINDOW: usize = 10;
const MAX_FAILED_AUTH_PER_WINDOW: usize = 10;
const EXPIRED_TOKEN_RETENTION: Duration = Duration::from_secs(3600);
const MAX_RETAINED_TOKENS: usize = 1024;

/// Returns the configured upload token TTL from `NIGHTINGALE_BG_UPLOAD_TOKEN_TTL_SECS`,
/// clamped to `60..=3600` seconds (defaulting to `DEFAULT_TOKEN_TTL_SECS`).
pub fn configured_token_ttl() -> Duration {
    let secs = std::env::var("NIGHTINGALE_BG_UPLOAD_TOKEN_TTL_SECS")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .map(|val| val.clamp(MIN_TOKEN_TTL_SECS, MAX_TOKEN_TTL_SECS))
        .unwrap_or(DEFAULT_TOKEN_TTL_SECS);
    Duration::from_secs(secs)
}

// ─── Image Validation & Sanitization ──────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "lowercase")]
pub enum ValidatedImageFormat {
    Jpeg,
    Png,
    Webp,
}

impl ValidatedImageFormat {
    pub fn extension(&self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Png => "png",
            Self::Webp => "webp",
        }
    }

    pub fn mime_type(&self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Png => "image/png",
            Self::Webp => "image/webp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct ImageDimensions {
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageValidationError {
    FileTooLarge,
    EmptyFile,
    UnsupportedOrDisguisedFormat,
    SvgOrActiveContentRejected,
    InvalidDimensions,
    DecompressionBomb { width: u32, height: u32 },
    DecodeOrReencodeFailed(String),
    FfmpegUnavailable,
    Io(String),
}

impl fmt::Display for ImageValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileTooLarge => write!(
                f,
                "image exceeds maximum allowed size of {} bytes",
                MAX_REMOTE_IMAGE_BYTES
            ),
            Self::EmptyFile => write!(f, "image file is empty"),
            Self::UnsupportedOrDisguisedFormat => {
                write!(f, "unsupported or disguised image format")
            }
            Self::SvgOrActiveContentRejected => {
                write!(f, "SVG, XML, HTML, or active script content is not allowed")
            }
            Self::InvalidDimensions => write!(f, "could not parse valid image dimensions"),
            Self::DecompressionBomb { width, height } => write!(
                f,
                "image dimensions {width}x{height} exceed safety limits ({MAX_IMAGE_DIMENSION}px max edge, {MAX_IMAGE_PIXELS} max pixels)"
            ),
            Self::DecodeOrReencodeFailed(detail) => {
                write!(f, "failed to decode or re-encode image: {detail}")
            }
            Self::FfmpegUnavailable => write!(f, "ffmpeg binary is unavailable"),
            Self::Io(detail) => write!(f, "I/O error while processing image: {detail}"),
        }
    }
}

impl std::error::Error for ImageValidationError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedImage {
    pub id: String,
    pub file_name: String,
    pub path: PathBuf,
    pub format: ValidatedImageFormat,
    pub dimensions: ImageDimensions,
    pub size_bytes: u64,
}

fn has_active_content_prefix(bytes: &[u8]) -> bool {
    let without_bom = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let trimmed = without_bom
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C))
        .map(|idx| &without_bom[idx..])
        .unwrap_or(&[]);

    let prefix_len = trimmed.len().min(16);
    let lower: Vec<u8> = trimmed[..prefix_len]
        .iter()
        .map(u8::to_ascii_lowercase)
        .collect();

    lower.starts_with(b"<svg")
        || lower.starts_with(b"<?xml")
        || lower.starts_with(b"<html")
        || lower.starts_with(b"<!doctype")
        || lower.starts_with(b"<script")
}

fn parse_png_dimensions(bytes: &[u8]) -> Result<ImageDimensions, ImageValidationError> {
    if bytes.len() < 24 {
        return Err(ImageValidationError::InvalidDimensions);
    }
    let ihdr_len = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if &bytes[12..16] != b"IHDR" || ihdr_len < 13 {
        return Err(ImageValidationError::InvalidDimensions);
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Ok(ImageDimensions { width, height })
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> Result<ImageDimensions, ImageValidationError> {
    let mut pos = 2usize;
    while pos < bytes.len() {
        if bytes[pos] != 0xFF {
            return Err(ImageValidationError::InvalidDimensions);
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        match marker {
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            0xD9 | 0xDA => break,
            _ => {}
        }

        if pos + 2 > bytes.len() {
            return Err(ImageValidationError::InvalidDimensions);
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
        if seg_len < 2 || pos.saturating_add(seg_len) > bytes.len() {
            return Err(ImageValidationError::InvalidDimensions);
        }

        if matches!(
            marker,
            0xC0 | 0xC1
                | 0xC2
                | 0xC3
                | 0xC5
                | 0xC6
                | 0xC7
                | 0xC9
                | 0xCA
                | 0xCB
                | 0xCD
                | 0xCE
                | 0xCF
        ) {
            if seg_len < 7 {
                return Err(ImageValidationError::InvalidDimensions);
            }
            let height = u32::from(u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]));
            let width = u32::from(u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]));
            return Ok(ImageDimensions { width, height });
        }

        pos += seg_len;
    }

    Err(ImageValidationError::InvalidDimensions)
}

fn parse_webp_dimensions(bytes: &[u8]) -> Result<ImageDimensions, ImageValidationError> {
    let mut pos = 12usize;
    while pos.saturating_add(8) <= bytes.len() {
        let fourcc = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let data_start = pos + 8;

        match fourcc {
            b"VP8 " => {
                if chunk_size < 10 || data_start.saturating_add(10) > bytes.len() {
                    return Err(ImageValidationError::InvalidDimensions);
                }
                // Keyframe bit (bit 0 of byte 0) must be 0, and VP8 start code must match.
                if (bytes[data_start] & 0x01) != 0
                    || bytes[data_start + 3..data_start + 6] != [0x9D, 0x01, 0x2A]
                {
                    return Err(ImageValidationError::InvalidDimensions);
                }
                let raw_w = u16::from_le_bytes([bytes[data_start + 6], bytes[data_start + 7]]);
                let raw_h = u16::from_le_bytes([bytes[data_start + 8], bytes[data_start + 9]]);
                let width = u32::from(raw_w & 0x3FFF);
                let height = u32::from(raw_h & 0x3FFF);
                return Ok(ImageDimensions { width, height });
            }
            b"VP8L" => {
                if chunk_size < 5 || data_start.saturating_add(5) > bytes.len() {
                    return Err(ImageValidationError::InvalidDimensions);
                }
                if bytes[data_start] != 0x2F {
                    return Err(ImageValidationError::InvalidDimensions);
                }
                let bits = u32::from_le_bytes([
                    bytes[data_start + 1],
                    bytes[data_start + 2],
                    bytes[data_start + 3],
                    bytes[data_start + 4],
                ]);
                let width = (bits & 0x3FFF) + 1;
                let height = ((bits >> 14) & 0x3FFF) + 1;
                return Ok(ImageDimensions { width, height });
            }
            b"VP8X" => {
                if chunk_size < 10 || data_start.saturating_add(10) > bytes.len() {
                    return Err(ImageValidationError::InvalidDimensions);
                }
                let width = (u32::from(bytes[data_start + 4])
                    | (u32::from(bytes[data_start + 5]) << 8)
                    | (u32::from(bytes[data_start + 6]) << 16))
                    + 1;
                let height = (u32::from(bytes[data_start + 7])
                    | (u32::from(bytes[data_start + 8]) << 8)
                    | (u32::from(bytes[data_start + 9]) << 16))
                    + 1;
                return Ok(ImageDimensions { width, height });
            }
            _ => {
                let padded = chunk_size.saturating_add(chunk_size & 1);
                let Some(next_pos) = data_start.checked_add(padded) else {
                    break;
                };
                if next_pos <= pos {
                    break;
                }
                pos = next_pos;
            }
        }
    }

    Err(ImageValidationError::InvalidDimensions)
}

/// Validates magic bytes, rejects SVG/HTML/XML/script content, parses real image dimensions,
/// and enforces size and decompression-bomb limits.
pub fn detect_and_validate_image_bytes(
    bytes: &[u8],
) -> Result<(ValidatedImageFormat, ImageDimensions), ImageValidationError> {
    if bytes.is_empty() {
        return Err(ImageValidationError::EmptyFile);
    }
    if (bytes.len() as u64) > MAX_REMOTE_IMAGE_BYTES {
        return Err(ImageValidationError::FileTooLarge);
    }
    if has_active_content_prefix(bytes) {
        return Err(ImageValidationError::SvgOrActiveContentRejected);
    }

    let (format, dimensions) =
        if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
            (ValidatedImageFormat::Png, parse_png_dimensions(bytes)?)
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            (ValidatedImageFormat::Jpeg, parse_jpeg_dimensions(bytes)?)
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            (ValidatedImageFormat::Webp, parse_webp_dimensions(bytes)?)
        } else {
            return Err(ImageValidationError::UnsupportedOrDisguisedFormat);
        };

    if dimensions.width == 0 || dimensions.height == 0 {
        return Err(ImageValidationError::InvalidDimensions);
    }

    let pixels = u64::from(dimensions.width).saturating_mul(u64::from(dimensions.height));
    if dimensions.width > MAX_IMAGE_DIMENSION
        || dimensions.height > MAX_IMAGE_DIMENSION
        || pixels > MAX_IMAGE_PIXELS
    {
        return Err(ImageValidationError::DecompressionBomb {
            width: dimensions.width,
            height: dimensions.height,
        });
    }

    Ok((format, dimensions))
}

fn read_bounded_file(path: &Path) -> Result<Vec<u8>, ImageValidationError> {
    let meta = fs::metadata(path).map_err(|e| ImageValidationError::Io(e.to_string()))?;
    if meta.len() == 0 {
        return Err(ImageValidationError::EmptyFile);
    }
    if meta.len() > MAX_REMOTE_IMAGE_BYTES {
        return Err(ImageValidationError::FileTooLarge);
    }

    let file = File::open(path).map_err(|e| ImageValidationError::Io(e.to_string()))?;
    let mut buf = Vec::with_capacity(meta.len().min(MAX_REMOTE_IMAGE_BYTES) as usize);
    file.take(MAX_REMOTE_IMAGE_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| ImageValidationError::Io(e.to_string()))?;

    if buf.is_empty() {
        return Err(ImageValidationError::EmptyFile);
    }
    if (buf.len() as u64) > MAX_REMOTE_IMAGE_BYTES {
        return Err(ImageValidationError::FileTooLarge);
    }

    Ok(buf)
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Validates an uploaded image file, strips metadata and re-encodes it with `ffmpeg`
/// (capping dimensions to 3840x2160 while preserving aspect ratio), verifies the output,
/// and atomically moves it into `output_dir`.
pub fn sanitize_and_reencode_image(
    input_path: &Path,
    output_dir: &Path,
    ffmpeg_bin: &Path,
) -> Result<SanitizedImage, ImageValidationError> {
    if !ffmpeg_bin.is_file() {
        return Err(ImageValidationError::FfmpegUnavailable);
    }

    let input_bytes = read_bounded_file(input_path)?;
    let (format, _) = detect_and_validate_image_bytes(&input_bytes)?;

    fs::create_dir_all(output_dir).map_err(|e| ImageValidationError::Io(e.to_string()))?;

    let id = format!("{:032x}", rand::random::<u128>());
    let ext = format.extension();
    let tmp_path = output_dir.join(format!("{id}.tmp.{ext}"));
    let final_name = format!("{id}.{ext}");
    let final_path = output_dir.join(&final_name);

    let mut guard = TempFileGuard::new(tmp_path.clone());

    let output = crate::vendor::silent_command(ffmpeg_bin)
        .arg("-y")
        .arg("-v")
        .arg("error")
        .arg("-i")
        .arg(input_path)
        .arg("-map_metadata")
        .arg("-1")
        .arg("-frames:v")
        .arg("1")
        .arg("-vf")
        .arg("scale='min(3840,iw)':'min(2160,ih)':force_original_aspect_ratio=decrease")
        .arg(&tmp_path)
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                ImageValidationError::FfmpegUnavailable
            } else {
                ImageValidationError::DecodeOrReencodeFailed(e.to_string())
            }
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let reason = if stderr.is_empty() {
            format!("ffmpeg exited with status {}", output.status)
        } else {
            stderr
        };
        return Err(ImageValidationError::DecodeOrReencodeFailed(reason));
    }

    if !tmp_path.is_file() {
        return Err(ImageValidationError::DecodeOrReencodeFailed(
            "ffmpeg produced no output file".to_string(),
        ));
    }

    let reencoded_bytes = read_bounded_file(&tmp_path).map_err(|err| match err {
        ImageValidationError::EmptyFile => ImageValidationError::DecodeOrReencodeFailed(
            "ffmpeg produced an empty file".to_string(),
        ),
        other => other,
    })?;
    let (out_format, out_dimensions) = detect_and_validate_image_bytes(&reencoded_bytes)?;

    fs::rename(&tmp_path, &final_path).map_err(|e| ImageValidationError::Io(e.to_string()))?;
    guard.disarm();

    Ok(SanitizedImage {
        id,
        file_name: final_name,
        path: final_path,
        format: out_format,
        dimensions: out_dimensions,
        size_bytes: reencoded_bytes.len() as u64,
    })
}

// ─── Scoped Upload Token Manager & Rate Limiter ───────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UploadScope {
    Song { file_hash: String },
    Library,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct UploadTokenSessionInfo {
    pub session_id: String,
    pub scope: UploadScope,
    pub song_title: Option<String>,
    pub expires_at_unix: u64,
    pub remaining_uses: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct CreatedUploadToken {
    pub session_id: String,
    pub token: String,
    pub scope: UploadScope,
    pub song_title: Option<String>,
    pub expires_at_unix: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenAuthError {
    Missing,
    Invalid,
    Expired,
    Exhausted,
    Revoked,
    RateLimited { retry_after_secs: u64 },
}

impl TokenAuthError {
    pub fn http_status(&self) -> u16 {
        match self {
            Self::Missing | Self::Invalid => 401,
            Self::Revoked => 403,
            Self::Expired | Self::Exhausted => 410,
            Self::RateLimited { .. } => 429,
        }
    }
}

impl fmt::Display for TokenAuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => write!(f, "upload token is missing"),
            Self::Invalid => write!(f, "upload token is invalid"),
            Self::Expired => write!(f, "upload token has expired"),
            Self::Exhausted => write!(f, "upload token has no remaining uses"),
            Self::Revoked => write!(f, "upload session has been revoked"),
            Self::RateLimited { retry_after_secs } => {
                write!(f, "too many requests; retry after {retry_after_secs}s")
            }
        }
    }
}

impl std::error::Error for TokenAuthError {}

struct TokenEntry {
    session_id: String,
    scope: UploadScope,
    song_title: Option<String>,
    expires_at: Instant,
    expires_at_unix: u64,
    remaining_uses: u32,
    revoked: bool,
}

impl TokenEntry {
    fn to_info(&self) -> UploadTokenSessionInfo {
        UploadTokenSessionInfo {
            session_id: self.session_id.clone(),
            scope: self.scope.clone(),
            song_title: self.song_title.clone(),
            expires_at_unix: self.expires_at_unix,
            remaining_uses: self.remaining_uses,
        }
    }
}

#[derive(Default)]
struct UploadTokenState {
    tokens: HashMap<[u8; 32], TokenEntry>,
    upload_windows: HashMap<String, VecDeque<Instant>>,
    failed_auth_windows: HashMap<String, VecDeque<Instant>>,
}

pub struct UploadTokenManager {
    state: Mutex<UploadTokenState>,
}

impl Default for UploadTokenManager {
    fn default() -> Self {
        Self::new()
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn hash_token(raw_token: &str) -> [u8; 32] {
    *blake3::hash(raw_token.as_bytes()).as_bytes()
}

fn prune_window(window: &mut VecDeque<Instant>, now: Instant) {
    while let Some(&front) = window.front() {
        if now.saturating_duration_since(front) >= RATE_LIMIT_WINDOW {
            window.pop_front();
        } else {
            break;
        }
    }
}

fn check_window_limit(
    windows: &mut HashMap<String, VecDeque<Instant>>,
    client_ip: &str,
    max_events: usize,
    now: Instant,
) -> Result<(), TokenAuthError> {
    if let Some(window) = windows.get_mut(client_ip) {
        prune_window(window, now);
        if window.len() >= max_events {
            let retry_after_secs = window
                .front()
                .map(|&oldest| {
                    let elapsed = now.saturating_duration_since(oldest);
                    RATE_LIMIT_WINDOW.saturating_sub(elapsed).as_secs().max(1)
                })
                .unwrap_or(1);
            return Err(TokenAuthError::RateLimited { retry_after_secs });
        }
        if window.is_empty() {
            windows.remove(client_ip);
        }
    }
    Ok(())
}

fn record_window_event(
    windows: &mut HashMap<String, VecDeque<Instant>>,
    client_ip: &str,
    now: Instant,
) {
    if windows.len() > 1024 {
        windows.retain(|_, q| {
            prune_window(q, now);
            !q.is_empty()
        });
        if windows.len() > 2048 && !windows.contains_key(client_ip) {
            return;
        }
    }
    let window = windows.entry(client_ip.to_string()).or_default();
    prune_window(window, now);
    window.push_back(now);
}

impl UploadTokenManager {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(UploadTokenState::default()),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, UploadTokenState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn prune_stale_tokens(tokens: &mut HashMap<[u8; 32], TokenEntry>, now: Instant) {
        tokens.retain(|_, entry| {
            now.saturating_duration_since(entry.expires_at) < EXPIRED_TOKEN_RETENTION
        });
        if tokens.len() > MAX_RETAINED_TOKENS {
            tokens.retain(|_, entry| {
                !entry.revoked && entry.remaining_uses > 0 && now < entry.expires_at
            });
        }
    }

    fn insert_token(
        &self,
        scope: UploadScope,
        song_title: Option<String>,
        expires_at: Instant,
        expires_at_unix: u64,
        max_uses: u32,
    ) -> CreatedUploadToken {
        let mut raw_bytes = [0u8; 32];
        for byte in &mut raw_bytes {
            *byte = rand::random::<u8>();
        }
        let token = URL_SAFE_NO_PAD.encode(raw_bytes);
        let session_id = format!("{:016x}", rand::random::<u64>());
        let key = hash_token(&token);

        let entry = TokenEntry {
            session_id: session_id.clone(),
            scope: scope.clone(),
            song_title: song_title.clone(),
            expires_at,
            expires_at_unix,
            remaining_uses: max_uses,
            revoked: false,
        };

        let mut state = self.lock_state();
        Self::prune_stale_tokens(&mut state.tokens, Instant::now());
        state.tokens.insert(key, entry);

        CreatedUploadToken {
            session_id,
            token,
            scope,
            song_title,
            expires_at_unix,
        }
    }

    /// Creates a new 256-bit CSPRNG upload token scoped to either a song or the background library.
    pub fn create_token(
        &self,
        scope: UploadScope,
        song_title: Option<String>,
        ttl: Duration,
        max_uses: u32,
    ) -> CreatedUploadToken {
        let now = Instant::now();
        let expires_at = now + ttl;
        let expires_at_unix = unix_now_secs().saturating_add(ttl.as_secs());
        self.insert_token(scope, song_title, expires_at, expires_at_unix, max_uses)
    }

    #[cfg(test)]
    fn create_token_with_instant(
        &self,
        scope: UploadScope,
        song_title: Option<String>,
        expires_at: Instant,
        expires_at_unix: u64,
        max_uses: u32,
    ) -> CreatedUploadToken {
        self.insert_token(scope, song_title, expires_at, expires_at_unix, max_uses)
    }

    /// Checks both failed-auth and upload rate limits for `client_ip`.
    pub fn check_upload_rate_limit(&self, client_ip: &str) -> Result<(), TokenAuthError> {
        let now = Instant::now();
        let mut state = self.lock_state();
        check_window_limit(
            &mut state.failed_auth_windows,
            client_ip,
            MAX_FAILED_AUTH_PER_WINDOW,
            now,
        )?;
        check_window_limit(
            &mut state.upload_windows,
            client_ip,
            MAX_UPLOADS_PER_WINDOW,
            now,
        )?;
        Ok(())
    }

    /// Validates a token without consuming a use (intended for `GET /api/remote-bg/session`).
    pub fn peek_token(
        &self,
        raw_token: &str,
        client_ip: &str,
    ) -> Result<UploadTokenSessionInfo, TokenAuthError> {
        let now = Instant::now();
        let mut state = self.lock_state();
        check_window_limit(
            &mut state.failed_auth_windows,
            client_ip,
            MAX_FAILED_AUTH_PER_WINDOW,
            now,
        )?;

        if raw_token.trim().is_empty() {
            record_window_event(&mut state.failed_auth_windows, client_ip, now);
            return Err(TokenAuthError::Missing);
        }

        let key = hash_token(raw_token);
        let Some(entry) = state.tokens.get(&key) else {
            record_window_event(&mut state.failed_auth_windows, client_ip, now);
            return Err(TokenAuthError::Invalid);
        };

        if entry.revoked {
            return Err(TokenAuthError::Revoked);
        }
        if now >= entry.expires_at {
            return Err(TokenAuthError::Expired);
        }
        if entry.remaining_uses == 0 {
            return Err(TokenAuthError::Exhausted);
        }

        Ok(entry.to_info())
    }

    /// Validates a token, enforces per-IP rate limits, and decrements `remaining_uses`
    /// (intended for `POST /api/remote-bg/upload`).
    pub fn consume_token(
        &self,
        raw_token: &str,
        client_ip: &str,
    ) -> Result<UploadTokenSessionInfo, TokenAuthError> {
        let now = Instant::now();
        let mut state = self.lock_state();
        check_window_limit(
            &mut state.failed_auth_windows,
            client_ip,
            MAX_FAILED_AUTH_PER_WINDOW,
            now,
        )?;
        check_window_limit(
            &mut state.upload_windows,
            client_ip,
            MAX_UPLOADS_PER_WINDOW,
            now,
        )?;

        if raw_token.trim().is_empty() {
            record_window_event(&mut state.failed_auth_windows, client_ip, now);
            return Err(TokenAuthError::Missing);
        }

        let key = hash_token(raw_token);
        let Some(entry) = state.tokens.get_mut(&key) else {
            record_window_event(&mut state.failed_auth_windows, client_ip, now);
            return Err(TokenAuthError::Invalid);
        };

        if entry.revoked {
            return Err(TokenAuthError::Revoked);
        }
        if now >= entry.expires_at {
            return Err(TokenAuthError::Expired);
        }
        if entry.remaining_uses == 0 {
            return Err(TokenAuthError::Exhausted);
        }

        entry.remaining_uses -= 1;
        let info = entry.to_info();
        record_window_event(&mut state.upload_windows, client_ip, now);
        Ok(info)
    }

    /// Revokes a single upload session by its opaque `session_id`.
    pub fn revoke_session(&self, session_id: &str) -> bool {
        let mut state = self.lock_state();
        for entry in state.tokens.values_mut() {
            if entry.session_id == session_id && !entry.revoked {
                entry.revoked = true;
                return true;
            }
        }
        false
    }

    /// Revokes all active upload sessions scoped to a specific song `file_hash`.
    pub fn revoke_all_for_song(&self, file_hash: &str) -> usize {
        let mut state = self.lock_state();
        let mut count = 0usize;
        for entry in state.tokens.values_mut() {
            if !entry.revoked
                && matches!(&entry.scope, UploadScope::Song { file_hash: h } if h == file_hash)
            {
                entry.revoked = true;
                count += 1;
            }
        }
        count
    }
}

static GLOBAL_UPLOAD_TOKEN_MANAGER: OnceLock<UploadTokenManager> = OnceLock::new();

pub fn global_upload_token_manager() -> &'static UploadTokenManager {
    GLOBAL_UPLOAD_TOKEN_MANAGER.get_or_init(UploadTokenManager::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_png_header(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::with_capacity(33);
        data.extend_from_slice(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        data.extend_from_slice(&13u32.to_be_bytes());
        data.extend_from_slice(b"IHDR");
        data.extend_from_slice(&width.to_be_bytes());
        data.extend_from_slice(&height.to_be_bytes());
        data.extend_from_slice(&[8, 2, 0, 0, 0]);
        data.extend_from_slice(&[0, 0, 0, 0]);
        data
    }

    fn synthetic_jpeg_sof0(width: u16, height: u16) -> Vec<u8> {
        let mut data = Vec::new();
        // SOI
        data.extend_from_slice(&[0xFF, 0xD8]);
        // APP0 segment (length = 6, 4 payload bytes)
        data.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x06, 0x4A, 0x46, 0x49, 0x46]);
        // SOF0 segment (length = 11: 2 len + 1 precision + 2 height + 2 width + 1 components + 3 comp)
        data.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        data.extend_from_slice(&height.to_be_bytes());
        data.extend_from_slice(&width.to_be_bytes());
        data.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
        // EOI
        data.extend_from_slice(&[0xFF, 0xD9]);
        data
    }

    fn synthetic_webp_vp8(width: u16, height: u16) -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&22u32.to_le_bytes());
        data.extend_from_slice(b"WEBP");
        data.extend_from_slice(b"VP8 ");
        data.extend_from_slice(&10u32.to_le_bytes());
        // 3-byte frame tag (bit 0 = 0 => keyframe)
        data.extend_from_slice(&[0x00, 0x00, 0x00]);
        // VP8 start code
        data.extend_from_slice(&[0x9D, 0x01, 0x2A]);
        data.extend_from_slice(&(width & 0x3FFF).to_le_bytes());
        data.extend_from_slice(&(height & 0x3FFF).to_le_bytes());
        data
    }

    fn synthetic_webp_vp8l(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&18u32.to_le_bytes());
        data.extend_from_slice(b"WEBP");
        data.extend_from_slice(b"VP8L");
        data.extend_from_slice(&5u32.to_le_bytes());
        data.push(0x2F);
        let bits = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14);
        data.extend_from_slice(&bits.to_le_bytes());
        data.push(0x00); // even-byte padding
        data
    }

    fn synthetic_webp_vp8x(width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&22u32.to_le_bytes());
        data.extend_from_slice(b"WEBP");
        data.extend_from_slice(b"VP8X");
        data.extend_from_slice(&10u32.to_le_bytes());
        data.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]); // flags + reserved
        let w_m1 = width - 1;
        let h_m1 = height - 1;
        data.extend_from_slice(&[
            (w_m1 & 0xFF) as u8,
            ((w_m1 >> 8) & 0xFF) as u8,
            ((w_m1 >> 16) & 0xFF) as u8,
        ]);
        data.extend_from_slice(&[
            (h_m1 & 0xFF) as u8,
            ((h_m1 >> 8) & 0xFF) as u8,
            ((h_m1 >> 16) & 0xFF) as u8,
        ]);
        data
    }

    fn find_system_ffmpeg() -> Option<PathBuf> {
        let standard = PathBuf::from("/usr/bin/ffmpeg");
        if standard.is_file() {
            return Some(standard);
        }
        let path_var = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(if cfg!(windows) {
                "ffmpeg.exe"
            } else {
                "ffmpeg"
            });
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    fn crc32_png(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn inject_png_text_chunk(png_bytes: &[u8], keyword: &str, value: &str) -> Vec<u8> {
        // Insert a tEXt chunk right before IEND (the last 12 bytes of a standard PNG).
        assert!(
            png_bytes.len() > 12,
            "valid PNG must be larger than 12 bytes"
        );
        let iend_pos = png_bytes.len() - 12;
        assert_eq!(&png_bytes[iend_pos + 4..iend_pos + 8], b"IEND");

        let mut payload = Vec::new();
        payload.extend_from_slice(keyword.as_bytes());
        payload.push(0);
        payload.extend_from_slice(value.as_bytes());

        let mut crc_input = Vec::with_capacity(4 + payload.len());
        crc_input.extend_from_slice(b"tEXt");
        crc_input.extend_from_slice(&payload);
        let crc = crc32_png(&crc_input);

        let mut out = Vec::with_capacity(png_bytes.len() + 12 + payload.len());
        out.extend_from_slice(&png_bytes[..iend_pos]);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(b"tEXt");
        out.extend_from_slice(&payload);
        out.extend_from_slice(&crc.to_be_bytes());
        out.extend_from_slice(&png_bytes[iend_pos..]);
        out
    }

    #[test]
    fn validates_png_jpeg_and_webp_magic_bytes_and_dimensions() {
        let png = synthetic_png_header(1920, 1080);
        let (fmt, dims) =
            detect_and_validate_image_bytes(&png).expect("synthetic PNG header should validate");
        assert_eq!(fmt, ValidatedImageFormat::Png);
        assert_eq!(fmt.extension(), "png");
        assert_eq!(fmt.mime_type(), "image/png");
        assert_eq!(
            dims,
            ImageDimensions {
                width: 1920,
                height: 1080
            }
        );

        let jpeg = synthetic_jpeg_sof0(1280, 720);
        let (fmt, dims) =
            detect_and_validate_image_bytes(&jpeg).expect("synthetic JPEG should validate");
        assert_eq!(fmt, ValidatedImageFormat::Jpeg);
        assert_eq!(fmt.extension(), "jpg");
        assert_eq!(fmt.mime_type(), "image/jpeg");
        assert_eq!(
            dims,
            ImageDimensions {
                width: 1280,
                height: 720
            }
        );

        let vp8 = synthetic_webp_vp8(640, 480);
        let (fmt, dims) =
            detect_and_validate_image_bytes(&vp8).expect("synthetic VP8 WebP should validate");
        assert_eq!(fmt, ValidatedImageFormat::Webp);
        assert_eq!(fmt.extension(), "webp");
        assert_eq!(fmt.mime_type(), "image/webp");
        assert_eq!(
            dims,
            ImageDimensions {
                width: 640,
                height: 480
            }
        );

        let vp8l = synthetic_webp_vp8l(800, 600);
        let (fmt, dims) =
            detect_and_validate_image_bytes(&vp8l).expect("synthetic VP8L WebP should validate");
        assert_eq!(fmt, ValidatedImageFormat::Webp);
        assert_eq!(
            dims,
            ImageDimensions {
                width: 800,
                height: 600
            }
        );

        let vp8x = synthetic_webp_vp8x(2560, 1440);
        let (fmt, dims) =
            detect_and_validate_image_bytes(&vp8x).expect("synthetic VP8X WebP should validate");
        assert_eq!(fmt, ValidatedImageFormat::Webp);
        assert_eq!(
            dims,
            ImageDimensions {
                width: 2560,
                height: 1440
            }
        );
    }

    #[test]
    fn rejects_disguised_active_content_garbage_empty_and_oversized() {
        assert_eq!(
            detect_and_validate_image_bytes(&[]),
            Err(ImageValidationError::EmptyFile)
        );

        let svg_with_bom = b"\xEF\xBB\xBF  \n<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>";
        assert_eq!(
            detect_and_validate_image_bytes(svg_with_bom),
            Err(ImageValidationError::SvgOrActiveContentRejected)
        );

        let html_disguised = b"  <!DOCTYPE html><html><body>hi</body></html>";
        assert_eq!(
            detect_and_validate_image_bytes(html_disguised),
            Err(ImageValidationError::SvgOrActiveContentRejected)
        );

        let script_disguised = b"<script>alert(1)</script>";
        assert_eq!(
            detect_and_validate_image_bytes(script_disguised),
            Err(ImageValidationError::SvgOrActiveContentRejected)
        );

        let garbage = b"not an image at all 1234567890";
        assert_eq!(
            detect_and_validate_image_bytes(garbage),
            Err(ImageValidationError::UnsupportedOrDisguisedFormat)
        );

        let oversized = vec![0u8; (MAX_REMOTE_IMAGE_BYTES as usize) + 1];
        assert_eq!(
            detect_and_validate_image_bytes(&oversized),
            Err(ImageValidationError::FileTooLarge)
        );
    }

    #[test]
    fn rejects_decompression_bomb_dimensions() {
        let bomb_png = synthetic_png_header(20_000, 20_000);
        assert_eq!(
            detect_and_validate_image_bytes(&bomb_png),
            Err(ImageValidationError::DecompressionBomb {
                width: 20_000,
                height: 20_000,
            })
        );
    }

    #[test]
    fn sanitize_and_reencode_strips_metadata_and_cleans_up_on_corrupted_input() {
        let ffmpeg = find_system_ffmpeg().expect("system ffmpeg should be available for test");

        let test_root = std::env::temp_dir().join(format!(
            "nightingale_remote_bg_test_{:016x}",
            rand::random::<u64>()
        ));
        let out_dir = test_root.join("out");
        fs::create_dir_all(&test_root).expect("create temp test root");

        // 1. Generate a real 64x64 PNG via ffmpeg, then inject a tEXt metadata chunk.
        let clean_src = test_root.join("clean.png");
        let gen_status = crate::vendor::silent_command(&ffmpeg)
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=64x64:d=0.04",
                "-frames:v",
                "1",
            ])
            .arg(&clean_src)
            .status()
            .expect("spawn ffmpeg to generate test png");
        assert!(
            gen_status.success(),
            "ffmpeg should generate valid test png"
        );

        let original_png = fs::read(&clean_src).expect("read generated png");
        let secret_marker = "NIGHTINGALE_SECRET_EXIF_MARKER_9999";
        let with_meta_png = inject_png_text_chunk(&original_png, "Comment", secret_marker);
        assert!(
            with_meta_png
                .windows(secret_marker.len())
                .any(|w| w == secret_marker.as_bytes()),
            "injected metadata marker should exist before sanitization"
        );

        let meta_input = test_root.join("with_meta.png");
        fs::write(&meta_input, &with_meta_png).expect("write png with metadata");

        let sanitized = sanitize_and_reencode_image(&meta_input, &out_dir, &ffmpeg)
            .expect("sanitization should succeed on valid png");
        assert_eq!(sanitized.format, ValidatedImageFormat::Png);
        assert_eq!(
            sanitized.dimensions,
            ImageDimensions {
                width: 64,
                height: 64
            }
        );
        assert!(sanitized.path.is_file());
        assert!(sanitized.size_bytes > 0);

        let sanitized_bytes = fs::read(&sanitized.path).expect("read sanitized output");
        assert!(
            !sanitized_bytes
                .windows(secret_marker.len())
                .any(|w| w == secret_marker.as_bytes()),
            "re-encoded png must strip injected metadata"
        );

        // 2. Corrupted PNG (valid header + garbage body) must fail and leave zero .tmp files.
        let mut corrupt_png = synthetic_png_header(64, 64);
        corrupt_png.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11, 0x22, 0x33]);
        let corrupt_input = test_root.join("corrupt.png");
        fs::write(&corrupt_input, &corrupt_png).expect("write corrupt png");

        let err = sanitize_and_reencode_image(&corrupt_input, &out_dir, &ffmpeg)
            .expect_err("corrupted png must be rejected");
        assert!(
            matches!(err, ImageValidationError::DecodeOrReencodeFailed(_)),
            "expected DecodeOrReencodeFailed, got {err:?}"
        );

        let leftover_tmp: Vec<_> = fs::read_dir(&out_dir)
            .expect("read out_dir")
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(
            leftover_tmp.is_empty(),
            "zero temporary files should remain after error"
        );

        let _ = fs::remove_dir_all(&test_root);
    }

    #[test]
    fn token_lifecycle_peek_consume_expiry_revocation_and_rate_limiting() {
        let mgr = UploadTokenManager::new();

        // Create, peek, and consume
        let created = mgr.create_token(
            UploadScope::Song {
                file_hash: "abc123".to_string(),
            },
            Some("Test Song".to_string()),
            Duration::from_secs(300),
            2,
        );
        assert!(!created.token.is_empty());
        assert!(!created.session_id.is_empty());

        let peeked = mgr
            .peek_token(&created.token, "192.168.1.10")
            .expect("peek should succeed");
        assert_eq!(peeked.remaining_uses, 2);
        assert_eq!(peeked.song_title.as_deref(), Some("Test Song"));

        let after_first = mgr
            .consume_token(&created.token, "192.168.1.10")
            .expect("first consume should succeed");
        assert_eq!(after_first.remaining_uses, 1);

        let after_second = mgr
            .consume_token(&created.token, "192.168.1.10")
            .expect("second consume should succeed");
        assert_eq!(after_second.remaining_uses, 0);

        let exhausted = mgr
            .consume_token(&created.token, "192.168.1.10")
            .expect_err("third consume should fail as exhausted");
        assert_eq!(exhausted, TokenAuthError::Exhausted);
        assert_eq!(exhausted.http_status(), 410);

        // Wrong token rejected
        let invalid = mgr
            .peek_token("not-a-valid-token", "192.168.1.11")
            .expect_err("wrong token should be rejected");
        assert_eq!(invalid, TokenAuthError::Invalid);
        assert_eq!(invalid.http_status(), 401);

        // Missing token rejected
        let missing = mgr
            .peek_token("   ", "192.168.1.11")
            .expect_err("blank token should be rejected");
        assert_eq!(missing, TokenAuthError::Missing);
        assert_eq!(missing.http_status(), 401);

        // Deterministic expiry without sleeping
        let past = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);
        let expired_tok = mgr.create_token_with_instant(
            UploadScope::Library,
            None,
            past,
            unix_now_secs().saturating_sub(1),
            5,
        );
        let expired_err = mgr
            .peek_token(&expired_tok.token, "192.168.1.12")
            .expect_err("expired token should be rejected");
        assert_eq!(expired_err, TokenAuthError::Expired);
        assert_eq!(expired_err.http_status(), 410);

        // Session revocation
        let revokable = mgr.create_token(UploadScope::Library, None, Duration::from_secs(300), 5);
        assert!(mgr.revoke_session(&revokable.session_id));
        assert!(!mgr.revoke_session(&revokable.session_id));
        let revoked_err = mgr
            .consume_token(&revokable.token, "192.168.1.13")
            .expect_err("revoked session should be rejected");
        assert_eq!(revoked_err, TokenAuthError::Revoked);
        assert_eq!(revoked_err.http_status(), 403);

        // Revoke all for song
        let s1 = mgr.create_token(
            UploadScope::Song {
                file_hash: "song_xyz".to_string(),
            },
            None,
            Duration::from_secs(300),
            5,
        );
        let s2 = mgr.create_token(
            UploadScope::Song {
                file_hash: "song_xyz".to_string(),
            },
            None,
            Duration::from_secs(300),
            5,
        );
        assert_eq!(mgr.revoke_all_for_song("song_xyz"), 2);
        assert_eq!(
            mgr.peek_token(&s1.token, "192.168.1.14"),
            Err(TokenAuthError::Revoked)
        );
        assert_eq!(
            mgr.peek_token(&s2.token, "192.168.1.14"),
            Err(TokenAuthError::Revoked)
        );

        // Per-IP failed-auth rate limiting
        let bad_ip = "192.168.1.200";
        for _ in 0..MAX_FAILED_AUTH_PER_WINDOW {
            let err = mgr
                .peek_token("bad-token", bad_ip)
                .expect_err("bad token must fail");
            assert_eq!(err, TokenAuthError::Invalid);
        }
        let limited = mgr
            .peek_token("bad-token", bad_ip)
            .expect_err("excess failed attempts must rate-limit");
        assert!(matches!(
            limited,
            TokenAuthError::RateLimited {
                retry_after_secs: 1..=60
            }
        ));
        assert_eq!(limited.http_status(), 429);

        // Per-IP upload rate limiting
        let upload_ip = "192.168.1.201";
        let bulk = mgr.create_token(
            UploadScope::Library,
            None,
            Duration::from_secs(300),
            (MAX_UPLOADS_PER_WINDOW as u32) + 5,
        );
        for _ in 0..MAX_UPLOADS_PER_WINDOW {
            mgr.consume_token(&bulk.token, upload_ip)
                .expect("within upload rate limit");
        }
        let upload_limited = mgr
            .consume_token(&bulk.token, upload_ip)
            .expect_err("exceeding upload limit must return RateLimited");
        assert!(matches!(
            upload_limited,
            TokenAuthError::RateLimited {
                retry_after_secs: 1..=60
            }
        ));
        assert_eq!(mgr.check_upload_rate_limit(upload_ip), Err(upload_limited));
    }
}
