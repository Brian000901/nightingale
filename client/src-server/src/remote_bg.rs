use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use app_core::{TokenAuthError, UploadScope, UploadTokenSessionInfo, MAX_REMOTE_IMAGE_BYTES};
use axum::{
    extract::{
        multipart::Field, DefaultBodyLimit, FromRequest, Multipart, Path as AxumPath, Query,
        Request, State,
    },
    http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::io::AsyncWriteExt;

use crate::state::AppState;

const MAX_TEXT_FIELD_BYTES: usize = 512;
const UPLOAD_BODY_OVERHEAD_BYTES: usize = 64 * 1024;
const UPLOAD_TOKEN_HEADER: &str = "x-upload-token";
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

const UPLOAD_PAGE_CSP: &str = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src blob: data:; connect-src 'self'; form-action 'self'; frame-ancestors 'none'";
const IMAGE_CSP: &str = "default-src 'none'; sandbox";

pub(crate) struct RemoteBgError {
    status: StatusCode,
    message: String,
    retry_after_secs: Option<u64>,
}

impl RemoteBgError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            retry_after_secs: None,
        }
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
            retry_after_secs: None,
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            retry_after_secs: None,
        }
    }

    fn from_token_error(error: TokenAuthError) -> Self {
        let status = StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::UNAUTHORIZED);
        let retry_after_secs = match error {
            TokenAuthError::RateLimited { retry_after_secs } => Some(retry_after_secs),
            _ => None,
        };
        Self {
            status,
            message: error.to_string(),
            retry_after_secs,
        }
    }
}

impl IntoResponse for RemoteBgError {
    fn into_response(self) -> Response {
        let body = match self.retry_after_secs {
            Some(secs) => json!({
                "error": self.message,
                "retry_after_secs": secs,
            }),
            None => json!({
                "error": self.message,
            }),
        };
        let mut response = (self.status, Json(body)).into_response();
        if let Some(secs) = self.retry_after_secs {
            if let Ok(value) = HeaderValue::from_str(&secs.to_string()) {
                response.headers_mut().insert(header::RETRY_AFTER, value);
            }
        }
        response
    }
}

struct TemporaryUploadFile {
    path: PathBuf,
}

impl TemporaryUploadFile {
    fn new() -> Self {
        Self {
            path: std::env::temp_dir()
                .join(format!("nightingale-rbg-{:032x}.upload", csprng_u128())),
        }
    }
}

impl Drop for TemporaryUploadFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn csprng_u128() -> u128 {
    let mut bytes = [0u8; 16];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        if file.read_exact(&mut bytes).is_ok() {
            return u128::from_be_bytes(bytes);
        }
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let seq = u128::from(TEMP_COUNTER.fetch_add(1, Ordering::Relaxed));
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u128(nanos ^ seq);
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u32(std::process::id());
    h2.write_u128(seq.rotate_left(37));
    ((u128::from(h1.finish()) << 64) | u128::from(h2.finish())) ^ nanos
}

fn extract_client_ip(headers: &HeaderMap) -> String {
    headers
        .get("x-forwarded-for")
        .and_then(|value| value.to_str().ok())
        .and_then(|raw| raw.split(',').next())
        .map(str::trim)
        .filter(|ip| !ip.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| "local".to_string())
}

fn header_upload_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(UPLOAD_TOKEN_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|token| !token.is_empty())
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct CreateSessionRequest {
    #[serde(default, alias = "fileHash")]
    file_hash: Option<String>,
    #[serde(default, alias = "songTitle")]
    song_title: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct CreateSessionResponse {
    session_id: String,
    upload_url: String,
    qr_svg: Option<String>,
    expires_at_unix: u64,
    song_file_hash: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct SessionQuery {
    #[serde(default)]
    token: Option<String>,
}

#[derive(Debug, Serialize)]
struct UploadResponse {
    background_id: String,
    name: String,
    applied_to_song: bool,
    remaining_uses: u32,
}

/// Host-only endpoint mounted on the main router to mint a short-lived scoped
/// background upload session and QR code.
pub(crate) async fn handle_create_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Option<Json<CreateSessionRequest>>,
) -> Result<Json<CreateSessionResponse>, RemoteBgError> {
    let req = body.map(|Json(payload)| payload).unwrap_or_default();
    let base = state
        .remote_base(&headers)
        .or_else(|| state.fallback_lan_base())
        .ok_or_else(|| {
            RemoteBgError::bad_request("no reachable LAN address available for background upload")
        })?;

    let song_file_hash = req
        .file_hash
        .map(|hash| hash.trim().to_string())
        .filter(|hash| !hash.is_empty());
    let scope = match &song_file_hash {
        Some(file_hash) => UploadScope::Song {
            file_hash: file_hash.clone(),
        },
        None => UploadScope::Library,
    };
    let song_title = req
        .song_title
        .map(|title| title.trim().to_string())
        .filter(|title| !title.is_empty());

    let created = app_core::global_upload_token_manager().create_token(
        scope,
        song_title,
        app_core::configured_token_ttl(),
        app_core::remote_bg_upload::DEFAULT_TOKEN_MAX_USES,
    );
    let upload_url = format!("{base}/bg-upload?token={}", created.token);
    let qr_svg = app_core::qr_svg_for_url(&upload_url);

    Ok(Json(CreateSessionResponse {
        session_id: created.session_id,
        upload_url,
        qr_svg,
        expires_at_unix: created.expires_at_unix,
        song_file_hash,
    }))
}

/// Public routes accessible with only the short-lived scoped upload token.
/// Merged into both `router` and `remote_router` (after `remote::require_token`
/// on `remote_router`).
pub(crate) fn public_upload_router(state: AppState) -> Router {
    let body_limit = MAX_REMOTE_IMAGE_BYTES as usize + UPLOAD_BODY_OVERHEAD_BYTES;

    Router::new()
        .route("/bg-upload", get(handle_upload_page))
        .route("/api/remote-bg/session", get(handle_session_info))
        .route(
            "/api/remote-bg/upload",
            post(handle_upload).layer(DefaultBodyLimit::max(body_limit)),
        )
        .with_state(state)
}

async fn handle_upload_page() -> Response {
    let mut response = (StatusCode::OK, UPLOAD_PAGE_HTML).into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(UPLOAD_PAGE_CSP),
    );
    response
}

async fn handle_session_info(
    headers: HeaderMap,
    Query(query): Query<SessionQuery>,
) -> Result<Json<UploadTokenSessionInfo>, RemoteBgError> {
    let client_ip = extract_client_ip(&headers);
    let token = header_upload_token(&headers)
        .or_else(|| query.token.as_deref().map(str::trim))
        .unwrap_or("");
    let info = app_core::global_upload_token_manager()
        .peek_token(token, &client_ip)
        .map_err(RemoteBgError::from_token_error)?;
    Ok(Json(info))
}

async fn read_small_text(mut field: Field<'_>) -> Result<String, RemoteBgError> {
    let mut bytes = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|error| RemoteBgError::bad_request(format!("invalid form field: {error}")))?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_TEXT_FIELD_BYTES {
            return Err(RemoteBgError::bad_request("form field is too long"));
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8(bytes)
        .map_err(|_| RemoteBgError::bad_request("form field must be valid UTF-8"))
}

fn default_display_name(explicit_name: Option<String>, file_name: Option<&str>) -> String {
    if let Some(name) = explicit_name {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Some(raw_name) = file_name {
        if let Some(stem) = Path::new(raw_name).file_stem().and_then(|s| s.to_str()) {
            let trimmed = stem.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    "Remote Background".to_string()
}

async fn handle_upload(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: Request,
) -> Result<Json<UploadResponse>, RemoteBgError> {
    let client_ip = extract_client_ip(&headers);
    let token = header_upload_token(&headers).unwrap_or("");
    let manager = app_core::global_upload_token_manager();

    manager
        .check_upload_rate_limit(&client_ip)
        .map_err(RemoteBgError::from_token_error)?;
    let session = manager
        .peek_token(token, &client_ip)
        .map_err(RemoteBgError::from_token_error)?;

    let mut multipart = Multipart::from_request(request, &state)
        .await
        .map_err(|error| {
            RemoteBgError::bad_request(format!("invalid multipart upload: {error}"))
        })?;

    let mut label: Option<String> = None;
    let mut original_name: Option<String> = None;
    let mut temporary: Option<TemporaryUploadFile> = None;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|error| RemoteBgError::bad_request(format!("invalid upload field: {error}")))?
    {
        match field.name() {
            Some("name") => {
                label = Some(read_small_text(field).await?);
            }
            Some("file") => {
                if temporary.is_some() {
                    return Err(RemoteBgError::bad_request(
                        "upload must contain only one file",
                    ));
                }
                original_name = field.file_name().map(str::to_string);
                let upload = TemporaryUploadFile::new();
                let mut output = tokio::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&upload.path)
                    .await
                    .map_err(|error| {
                        RemoteBgError::internal(format!("failed creating temporary file: {error}"))
                    })?;

                let mut written = 0u64;
                while let Some(chunk) = field.chunk().await.map_err(|error| {
                    RemoteBgError::bad_request(format!("invalid upload data: {error}"))
                })? {
                    written = written.saturating_add(chunk.len() as u64);
                    if written > MAX_REMOTE_IMAGE_BYTES {
                        return Err(RemoteBgError::bad_request(format!(
                            "image exceeds maximum allowed size of {} MiB",
                            MAX_REMOTE_IMAGE_BYTES / (1024 * 1024)
                        )));
                    }
                    output.write_all(&chunk).await.map_err(|error| {
                        RemoteBgError::internal(format!("failed writing upload: {error}"))
                    })?;
                }
                output.flush().await.map_err(|error| {
                    RemoteBgError::internal(format!("failed finishing upload: {error}"))
                })?;

                if written == 0 {
                    return Err(RemoteBgError::bad_request("uploaded image file is empty"));
                }
                temporary = Some(upload);
            }
            _ => {}
        }
    }

    let upload = temporary
        .ok_or_else(|| RemoteBgError::bad_request("upload must include a 'file' field"))?;
    let display_name = default_display_name(label, original_name.as_deref());
    let temp_path = upload.path.clone();
    let scope_for_import = session.scope.clone();

    let result = tokio::task::spawn_blocking(move || {
        let bytes = std::fs::read(&temp_path)
            .map_err(|error| format!("failed reading uploaded image: {error}"))?;
        app_core::remote_bg_upload::detect_and_validate_image_bytes(&bytes)
            .map_err(|error| error.to_string())?;
        app_core::import_sanitized_remote_background(&temp_path, &display_name, &scope_for_import)
    })
    .await
    .map_err(|error| RemoteBgError::internal(format!("image processing task failed: {error}")))?
    .map_err(RemoteBgError::bad_request)?;

    let file_hash = match &session.scope {
        UploadScope::Song { file_hash } => Some(file_hash.clone()),
        UploadScope::Library => None,
    };

    let consumed = manager.consume_token(token, &client_ip).unwrap_or(session);

    state.commands.emit_event(
        "song-background-updated",
        json!({
            "file_hash": file_hash,
            "background_id": result.background.id,
            "config": result.config,
            "song": result.song,
        }),
    );

    Ok(Json(UploadResponse {
        background_id: result.background.id,
        name: result.background.name,
        applied_to_song: result.song.is_some(),
        remaining_uses: consumed.remaining_uses,
    }))
}

pub(crate) async fn handle_serve_image(
    AxumPath(id): AxumPath<String>,
) -> Result<Response, RemoteBgError> {
    let (path, mime) =
        tokio::task::spawn_blocking(move || app_core::resolve_managed_image_file(&id))
            .await
            .map_err(|error| RemoteBgError::internal(format!("image lookup task failed: {error}")))?
            .map_err(|error| {
                if error.contains("not found") || error.contains("missing") {
                    RemoteBgError::not_found(error)
                } else {
                    RemoteBgError::bad_request(error)
                }
            })?;

    let bytes = tokio::fs::read(&path).await.map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            RemoteBgError::not_found("managed background file is missing")
        } else {
            RemoteBgError::internal(format!("failed reading background image: {error}"))
        }
    })?;

    let mut response = (StatusCode::OK, bytes).into_response();
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(IMAGE_CSP),
    );
    headers.insert(
        HeaderName::from_static("cross-origin-resource-policy"),
        HeaderValue::from_static("same-origin"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, max-age=3600"),
    );
    Ok(response)
}

const UPLOAD_PAGE_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Nightingale Background Upload</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0d12;
    --card: #141824;
    --border: #262d40;
    --text: #f3f5fa;
    --muted: #98a2b8;
    --accent: #6c8cff;
    --accent-hover: #839eff;
    --danger: #ff6b7a;
    --success: #46d39a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100dvh;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top, #171d2e 0%, var(--bg) 65%);
    color: var(--text);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px 16px;
  }
  main {
    width: 100%;
    max-width: 440px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px 20px;
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.45);
  }
  h1 {
    margin: 0 0 6px;
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  .subtitle {
    margin: 0 0 16px;
    font-size: 0.9rem;
    color: var(--muted);
  }
  .session-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 16px;
    font-size: 0.88rem;
  }
  .session-target {
    font-weight: 600;
    color: var(--text);
    word-break: break-word;
  }
  .session-meta {
    margin-top: 4px;
    color: var(--muted);
    font-size: 0.8rem;
  }
  .picker {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
    border: 1.5px dashed var(--border);
    border-radius: 14px;
    padding: 20px 14px;
    cursor: pointer;
    text-align: center;
    background: rgba(108, 140, 255, 0.05);
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .picker:hover {
    border-color: var(--accent);
    background: rgba(108, 140, 255, 0.1);
  }
  .picker input { display: none; }
  .picker-title { font-weight: 600; font-size: 0.95rem; }
  .picker-hint { font-size: 0.78rem; color: var(--muted); }
  .preview-wrap {
    margin-top: 14px;
    display: none;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--border);
    background: #090b10;
  }
  .preview-wrap img {
    display: block;
    width: 100%;
    max-height: 240px;
    object-fit: cover;
  }
  label.field-label {
    display: block;
    margin: 14px 0 6px;
    font-size: 0.82rem;
    color: var(--muted);
  }
  input[type="text"] {
    width: 100%;
    padding: 11px 12px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #0e121c;
    color: var(--text);
    font-size: 0.95rem;
    outline: none;
  }
  input[type="text"]:focus { border-color: var(--accent); }
  button {
    width: 100%;
    margin-top: 16px;
    padding: 12px 16px;
    border: 0;
    border-radius: 12px;
    background: var(--accent);
    color: #0b0d12;
    font-weight: 700;
    font-size: 0.96rem;
    cursor: pointer;
    transition: opacity 0.15s ease, background 0.15s ease;
  }
  button:hover:not(:disabled) { background: var(--accent-hover); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .progress {
    display: none;
    margin-top: 14px;
    height: 8px;
    border-radius: 999px;
    background: #1d2335;
    overflow: hidden;
  }
  .progress-bar {
    height: 100%;
    width: 0%;
    background: var(--accent);
    transition: width 0.12s linear;
  }
  .status {
    margin-top: 14px;
    padding: 11px 12px;
    border-radius: 10px;
    font-size: 0.86rem;
    line-height: 1.4;
    display: none;
    word-break: break-word;
  }
  .status.error {
    display: block;
    background: rgba(255, 107, 122, 0.12);
    border: 1px solid rgba(255, 107, 122, 0.35);
    color: var(--danger);
  }
  .status.success {
    display: block;
    background: rgba(70, 211, 154, 0.12);
    border: 1px solid rgba(70, 211, 154, 0.35);
    color: var(--success);
  }
  .hidden { display: none !important; }
</style>
</head>
<body>
<main>
  <h1>Upload Background</h1>
  <p class="subtitle">Send a photo from your phone straight to Nightingale.</p>

  <div id="sessionBox" class="session-box">
    <div id="sessionTarget" class="session-target">Checking upload session…</div>
    <div id="sessionMeta" class="session-meta"></div>
  </div>

  <form id="uploadForm" class="hidden" novalidate>
    <label class="picker" for="fileInput">
      <input id="fileInput" type="file" accept="image/jpeg,image/png,image/webp">
      <span class="picker-title" id="pickerTitle">Choose JPEG, PNG, or WebP image</span>
      <span class="picker-hint">Up to 15 MiB · EXIF metadata is stripped automatically</span>
    </label>

    <div id="previewWrap" class="preview-wrap">
      <img id="previewImg" alt="Selected background preview">
    </div>

    <label class="field-label" for="nameInput">Label (optional)</label>
    <input id="nameInput" type="text" maxlength="80" placeholder="e.g. Neon stage photo">

    <button id="submitBtn" type="submit" disabled>Upload Background</button>

    <div id="progress" class="progress"><div id="progressBar" class="progress-bar"></div></div>
  </form>

  <div id="statusBox" class="status" role="status" aria-live="polite"></div>
  <button id="retryBtn" type="button" class="hidden">Try Again</button>
</main>
<script>
(function () {
  var params = new URLSearchParams(window.location.search);
  var token = (params.get("token") || "").trim();
  if (window.location.search) {
    try {
      window.history.replaceState(null, "", window.location.pathname);
    } catch (_) {}
  }

  var sessionTarget = document.getElementById("sessionTarget");
  var sessionMeta = document.getElementById("sessionMeta");
  var uploadForm = document.getElementById("uploadForm");
  var fileInput = document.getElementById("fileInput");
  var pickerTitle = document.getElementById("pickerTitle");
  var previewWrap = document.getElementById("previewWrap");
  var previewImg = document.getElementById("previewImg");
  var nameInput = document.getElementById("nameInput");
  var submitBtn = document.getElementById("submitBtn");
  var progress = document.getElementById("progress");
  var progressBar = document.getElementById("progressBar");
  var statusBox = document.getElementById("statusBox");
  var retryBtn = document.getElementById("retryBtn");

  var previewUrl = null;
  var expiryTimer = null;
  var expiresAtUnix = 0;
  var remainingUses = 0;

  function showStatus(kind, text) {
    statusBox.className = "status " + kind;
    statusBox.textContent = text;
  }

  function clearStatus() {
    statusBox.className = "status";
    statusBox.textContent = "";
  }

  function formatRemaining(unixSecs) {
    var diff = Math.max(0, unixSecs - Math.floor(Date.now() / 1000));
    var mins = Math.floor(diff / 60);
    var secs = diff % 60;
    return mins > 0 ? mins + "m " + String(secs).padStart(2, "0") + "s" : secs + "s";
  }

  function updateMeta() {
    if (!expiresAtUnix) return;
    var left = formatRemaining(expiresAtUnix);
    sessionMeta.textContent = "Expires in " + left + " · " + remainingUses + " upload(s) left";
    if (expiresAtUnix <= Math.floor(Date.now() / 1000)) {
      uploadForm.classList.add("hidden");
      showStatus("error", "This upload link has expired. Scan a new QR code on the host.");
      if (expiryTimer) clearInterval(expiryTimer);
    }
  }

  function loadSession() {
    clearStatus();
    retryBtn.classList.add("hidden");
    if (!token) {
      sessionTarget.textContent = "Missing upload token";
      sessionMeta.textContent = "";
      showStatus("error", "Open this page by scanning the QR code from Nightingale.");
      return;
    }
    fetch("/api/remote-bg/session", {
      method: "GET",
      headers: { "X-Upload-Token": token }
    })
      .then(function (res) {
        return res.json().catch(function () { return {}; }).then(function (data) {
          if (!res.ok) {
            throw new Error(data.error || ("Session error (" + res.status + ")"));
          }
          return data;
        });
      })
      .then(function (info) {
        var target = info.song_title
          ? "Song: " + info.song_title
          : (info.scope && info.scope.kind === "song" ? "Selected song" : "Background Library");
        sessionTarget.textContent = target;
        expiresAtUnix = Number(info.expires_at_unix || 0);
        remainingUses = Number(info.remaining_uses || 0);
        updateMeta();
        if (expiryTimer) clearInterval(expiryTimer);
        expiryTimer = setInterval(updateMeta, 1000);
        uploadForm.classList.remove("hidden");
      })
      .catch(function (err) {
        sessionTarget.textContent = "Session unavailable";
        sessionMeta.textContent = "";
        uploadForm.classList.add("hidden");
        showStatus("error", err.message || "Could not verify upload session.");
      });
  }

  fileInput.addEventListener("change", function () {
    clearStatus();
    retryBtn.classList.add("hidden");
    var file = fileInput.files && fileInput.files[0];
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    if (!file) {
      previewWrap.style.display = "none";
      pickerTitle.textContent = "Choose JPEG, PNG, or WebP image";
      submitBtn.disabled = true;
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      previewWrap.style.display = "none";
      submitBtn.disabled = true;
      showStatus("error", "File is larger than the 15 MiB limit.");
      return;
    }
    pickerTitle.textContent = file.name;
    if (typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
      previewUrl = URL.createObjectURL(file);
      previewImg.src = previewUrl;
      previewWrap.style.display = "block";
    } else if (typeof FileReader !== "undefined") {
      var reader = new FileReader();
      reader.onload = function () {
        if (typeof reader.result === "string") {
          previewImg.src = reader.result;
          previewWrap.style.display = "block";
        }
      };
      reader.readAsDataURL(file);
    }
    submitBtn.disabled = false;
  });

  uploadForm.addEventListener("submit", function (event) {
    event.preventDefault();
    var file = fileInput.files && fileInput.files[0];
    if (!file || !token) return;

    clearStatus();
    retryBtn.classList.add("hidden");
    submitBtn.disabled = true;
    progress.style.display = "block";
    progressBar.style.width = "0%";

    var formData = new FormData();
    formData.append("file", file, file.name);
    var label = nameInput.value.trim();
    if (label) formData.append("name", label);

    var xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/remote-bg/upload");
    xhr.setRequestHeader("X-Upload-Token", token);

    xhr.upload.onprogress = function (ev) {
      if (ev.lengthComputable && ev.total > 0) {
        var pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
        progressBar.style.width = pct + "%";
      }
    };

    xhr.onload = function () {
      progress.style.display = "none";
      var data = {};
      try { data = JSON.parse(xhr.responseText || "{}"); } catch (_) {}
      if (xhr.status >= 200 && xhr.status < 300) {
        remainingUses = Number(data.remaining_uses || 0);
        updateMeta();
        var applied = data.applied_to_song ? " and applied to the song" : " to the library";
        showStatus("success", "Uploaded \"" + (data.name || "Background") + "\"" + applied + ".");
        fileInput.value = "";
        nameInput.value = "";
        previewWrap.style.display = "none";
        pickerTitle.textContent = "Choose another JPEG, PNG, or WebP image";
        submitBtn.disabled = true;
        if (remainingUses <= 0) {
          uploadForm.classList.add("hidden");
        }
      } else {
        submitBtn.disabled = false;
        showStatus("error", data.error || ("Upload failed (" + xhr.status + ")"));
        retryBtn.classList.remove("hidden");
      }
    };

    xhr.onerror = function () {
      progress.style.display = "none";
      submitBtn.disabled = false;
      showStatus("error", "Network error while uploading. Check your Wi-Fi connection.");
      retryBtn.classList.remove("hidden");
    };

    xhr.send(formData);
  });

  retryBtn.addEventListener("click", function () {
    retryBtn.classList.add("hidden");
    clearStatus();
    if (fileInput.files && fileInput.files[0]) {
      submitBtn.disabled = false;
    } else {
      loadSession();
    }
  });

  loadSession();
})();
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::sync::Arc;
    use std::time::Duration;

    use app_api::CommandState;
    use app_core::{RemoteControl, UploadScope};
    use axum::{
        body::Body,
        http::{header, Method, Request, StatusCode},
    };
    use tower::ServiceExt;

    use crate::{router, AppState, EventBus, RemoteAddress};

    fn test_state() -> AppState {
        let events = Arc::new(EventBus::new());
        let commands = CommandState::new(events.clone());
        let remote = RemoteControl {
            token: "test-pairing-token".to_string(),
        };
        let address = RemoteAddress::new(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 1421),
            Some("http://192.168.1.50:1421".to_string()),
        );
        AppState::new(commands, events, remote, address, false, false)
    }

    fn build_multipart_body(
        boundary: &str,
        filename: &str,
        content_type: &str,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(payload);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        body
    }

    #[tokio::test]
    async fn session_rejects_missing_and_invalid_token() {
        let app = router(test_state());

        let missing_req = Request::builder()
            .method(Method::GET)
            .uri("/api/remote-bg/session")
            .header("x-forwarded-for", "198.51.100.11")
            .body(Body::empty())
            .expect("build missing-token request");
        let missing_res = app
            .clone()
            .oneshot(missing_req)
            .await
            .expect("dispatch missing-token request");
        assert_eq!(missing_res.status(), StatusCode::UNAUTHORIZED);

        let invalid_req = Request::builder()
            .method(Method::GET)
            .uri("/api/remote-bg/session")
            .header("x-forwarded-for", "198.51.100.12")
            .header("x-upload-token", "not-a-valid-token")
            .body(Body::empty())
            .expect("build invalid-token request");
        let invalid_res = app
            .oneshot(invalid_req)
            .await
            .expect("dispatch invalid-token request");
        assert_eq!(invalid_res.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn upload_rejects_missing_invalid_and_expired_token() {
        let app = router(test_state());

        let missing_req = Request::builder()
            .method(Method::POST)
            .uri("/api/remote-bg/upload")
            .header("x-forwarded-for", "198.51.100.21")
            .body(Body::empty())
            .expect("build missing-token upload request");
        let missing_res = app
            .clone()
            .oneshot(missing_req)
            .await
            .expect("dispatch missing-token upload request");
        assert_eq!(missing_res.status(), StatusCode::UNAUTHORIZED);

        let invalid_req = Request::builder()
            .method(Method::POST)
            .uri("/api/remote-bg/upload")
            .header("x-forwarded-for", "198.51.100.22")
            .header("x-upload-token", "bogus-token-value")
            .body(Body::empty())
            .expect("build invalid-token upload request");
        let invalid_res = app
            .clone()
            .oneshot(invalid_req)
            .await
            .expect("dispatch invalid-token upload request");
        assert_eq!(invalid_res.status(), StatusCode::UNAUTHORIZED);

        let expired = app_core::global_upload_token_manager().create_token(
            UploadScope::Library,
            None,
            Duration::ZERO,
            1,
        );
        tokio::time::sleep(Duration::from_millis(5)).await;

        let expired_req = Request::builder()
            .method(Method::POST)
            .uri("/api/remote-bg/upload")
            .header("x-forwarded-for", "198.51.100.23")
            .header("x-upload-token", expired.token)
            .body(Body::empty())
            .expect("build expired-token upload request");
        let expired_res = app
            .oneshot(expired_req)
            .await
            .expect("dispatch expired-token upload request");
        assert_eq!(expired_res.status(), StatusCode::GONE);
    }

    #[tokio::test]
    async fn upload_rejects_disguised_svg_named_png() {
        let app = router(test_state());
        let created = app_core::global_upload_token_manager().create_token(
            UploadScope::Library,
            None,
            Duration::from_secs(120),
            2,
        );

        let boundary = "nightingale-test-boundary-svg";
        let svg_payload =
            br#"<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>"#;
        let body = build_multipart_body(boundary, "evil.png", "image/png", svg_payload);

        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/remote-bg/upload")
            .header("x-forwarded-for", "198.51.100.31")
            .header("x-upload-token", created.token)
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .expect("build disguised svg upload request");

        let res = app
            .oneshot(req)
            .await
            .expect("dispatch disguised svg upload request");
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn serve_image_rejects_path_traversal() {
        let app = router(test_state());

        let req = Request::builder()
            .method(Method::GET)
            .uri("/api/backgrounds/image/..%2Fsecret")
            .body(Body::empty())
            .expect("build traversal request");

        let res = app.oneshot(req).await.expect("dispatch traversal request");
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }
}
