pub mod archive;
pub mod manifest;

use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use ts_rs::TS;

use crate::{
    cache::{tools_dir, vendor_dir},
    config::AppConfig,
    online_import::run_command_with_timeout,
    vendor::silent_command,
};

pub use manifest::{
    ArchiveFormat, PINNED_DENO_VERSION, PINNED_FFMPEG_MACOS_VERSION,
    PINNED_FFMPEG_WIN_LINUX_VERSION, PINNED_YT_DLP_VERSION, ToolAssetSpec, ToolKind,
    is_valid_sha256_hex, parse_github_release_asset, pinned_asset_for,
    pinned_asset_for_current_platform, validate_download_url,
};

const DAILY_UPDATE_INTERVAL_SECS: u64 = 24 * 60 * 60;
const STALE_STAGING_AGE_SECS: u64 = 24 * 60 * 60;
const SMOKE_TEST_TIMEOUT_SECS: u64 = 10;
const DOWNLOAD_CHUNK_BYTES: usize = 64 * 1024;
const PROGRESS_EMIT_INTERVAL_MS: u64 = 120;
const MAX_RETRY_ATTEMPTS: usize = 3;
const USER_AGENT: &str = concat!("Nightingale-ToolManager/", env!("CARGO_PKG_VERSION"));

/// Resolution tier that provided a tool binary.
/// Strict precedence: `Configured` > `Bundled` > `Managed` > `Path`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum ToolSource {
    Configured,
    Bundled,
    Managed,
    Path,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum ToolState {
    Checking,
    Downloading,
    Verifying,
    Installing,
    Ready,
    Failed,
    Cancelled,
    Missing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum ToolErrorKind {
    Offline,
    DnsOrTls,
    HttpError,
    ChecksumMismatch,
    UnverifiedManifest,
    UnsupportedPlatform,
    DiskFullOrPermission,
    ArchiveCorrupt,
    SmokeTestFailed,
    Cancelled,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "camelCase")]
pub struct ToolError {
    pub kind: ToolErrorKind,
    pub message: String,
    pub fallback_note: String,
}

impl ToolError {
    pub fn new(kind: ToolErrorKind, tool: ToolKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            fallback_note: tool.offline_fallback_note().to_string(),
        }
    }
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ToolError {}

/// Live progress event streamed to desktop (Tauri) and web (WebSocket) clients.
#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "camelCase")]
pub struct ToolProgressEvent {
    pub tool: ToolKind,
    pub state: ToolState,
    pub bytes_downloaded: u64,
    pub total_bytes: Option<u64>,
    pub percent: Option<u8>,
    pub message: String,
    pub error: Option<ToolError>,
    pub blocking: bool,
}

/// Per-tool status snapshot shown in Settings and Online Import UI.
#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "camelCase")]
pub struct ToolStatusInfo {
    pub tool: ToolKind,
    pub display_name: String,
    pub state: ToolState,
    pub resolved_source: Option<ToolSource>,
    pub resolved_path: Option<String>,
    pub configured_path: Option<String>,
    pub installed_version: Option<String>,
    pub pinned_version: Option<String>,
    pub available_update: Option<String>,
    pub last_checked_unix: Option<u64>,
    pub source_label: Option<String>,
    pub release_page: Option<String>,
    pub error: Option<ToolError>,
    pub offline_fallback_note: String,
}

/// Complete tools overview returned by `get_tools_status`.
#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "camelCase")]
pub struct ToolsOverview {
    pub tools: Vec<ToolStatusInfo>,
    pub last_checked_unix: Option<u64>,
    pub any_active: bool,
}

/// Optional user-configured binary path overrides persisted in `config.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub struct ToolPathOverrides {
    #[serde(default)]
    pub yt_dlp: Option<PathBuf>,
    #[serde(default)]
    pub ffmpeg: Option<PathBuf>,
    #[serde(default)]
    pub ffprobe: Option<PathBuf>,
    #[serde(default)]
    pub deno: Option<PathBuf>,
}

impl ToolPathOverrides {
    pub fn get(&self, kind: ToolKind) -> Option<&PathBuf> {
        match kind {
            ToolKind::YtDlp => self.yt_dlp.as_ref(),
            ToolKind::Ffmpeg => self.ffmpeg.as_ref(),
            ToolKind::Ffprobe => self.ffprobe.as_ref(),
            ToolKind::Deno => self.deno.as_ref(),
        }
    }

    pub fn set(&mut self, kind: ToolKind, path: Option<PathBuf>) {
        match kind {
            ToolKind::YtDlp => self.yt_dlp = path,
            ToolKind::Ffmpeg => self.ffmpeg = path,
            ToolKind::Ffprobe => self.ffprobe = path,
            ToolKind::Deno => self.deno = path,
        }
    }
}

/// Resolved executable binary and its provenance tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTool {
    pub tool: ToolKind,
    pub path: PathBuf,
    pub source: ToolSource,
    pub managed_version: Option<String>,
}

/// On-disk atomic pointer file `<tools_dir>/<pkg>/current.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PackageCurrentPointer {
    active_version: String,
    #[serde(default)]
    previous_version: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    installed_unix: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AvailableUpdateRecord {
    version: String,
    url: String,
    sha256: String,
    archive_format: ArchiveFormat,
}

/// Persisted tool manager metadata `<tools_dir>/state.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolManagerStateFile {
    #[serde(default)]
    last_checked_unix: Option<u64>,
    #[serde(default)]
    available_updates: HashMap<String, AvailableUpdateRecord>,
}

// ─── Resolver ────────────────────────────────────────────────────────────────

/// Search environment for deterministic tool resolution (injectable in tests).
#[derive(Debug, Clone)]
pub struct ToolSearchEnv {
    pub os: &'static str,
    pub overrides: ToolPathOverrides,
    pub env_overrides: HashMap<ToolKind, PathBuf>,
    pub exe_dir: Option<PathBuf>,
    pub tools_root: PathBuf,
    pub legacy_vendor_dir: PathBuf,
    pub path_dirs: Vec<PathBuf>,
    pub home_dir: Option<PathBuf>,
}

impl ToolSearchEnv {
    pub fn from_system() -> Self {
        let cfg = AppConfig::load();
        let mut env_overrides = HashMap::new();
        for kind in ToolKind::ALL {
            if let Some(raw) = std::env::var_os(kind.env_var_name())
                && !raw.is_empty()
            {
                env_overrides.insert(kind, PathBuf::from(raw));
            }
        }
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        let path_dirs = std::env::var_os("PATH")
            .map(|v| std::env::split_paths(&v).collect())
            .unwrap_or_default();

        Self {
            os: std::env::consts::OS,
            overrides: cfg.tool_paths.unwrap_or_default(),
            env_overrides,
            exe_dir,
            tools_root: tools_dir(),
            legacy_vendor_dir: vendor_dir(),
            path_dirs,
            home_dir: dirs::home_dir(),
        }
    }
}

fn bundled_candidate_dirs(exe_dir: &Path, os: &str) -> Vec<PathBuf> {
    let mut dirs = vec![exe_dir.to_path_buf(), exe_dir.join("resources")];
    if os == "macos"
        && let Some(parent) = exe_dir.parent()
    {
        dirs.push(parent.join("Resources"));
    }
    dirs
}

/// Resolves `kind` following the strict 4-tier precedence:
/// (a) Configured path (settings override or env var) if set and valid file
/// (b) Bundled/sidecar binary shipped alongside the app executable
/// (c) Managed downloaded copy in `<app-data>/tools/<pkg>/<version>/` (or legacy vendor fallback)
/// (d) System `PATH` (plus `~/.deno/bin/deno` for Deno)
pub fn resolve_tool_in(kind: ToolKind, env: &ToolSearchEnv) -> Option<ResolvedTool> {
    let bin_name = kind.binary_name_for(env.os);

    // (a) Explicit user-configured path in settings (takes priority), then env override.
    if let Some(cfg_path) = env.overrides.get(kind)
        && cfg_path.is_file()
    {
        return Some(ResolvedTool {
            tool: kind,
            path: cfg_path.clone(),
            source: ToolSource::Configured,
            managed_version: None,
        });
    }
    if let Some(env_path) = env.env_overrides.get(&kind)
        && env_path.is_file()
    {
        return Some(ResolvedTool {
            tool: kind,
            path: env_path.clone(),
            source: ToolSource::Configured,
            managed_version: None,
        });
    }

    // (b) Bundled / sidecar binary shipped with the app.
    if let Some(exe_dir) = &env.exe_dir {
        for dir in bundled_candidate_dirs(exe_dir, env.os) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Some(ResolvedTool {
                    tool: kind,
                    path: candidate,
                    source: ToolSource::Bundled,
                    managed_version: None,
                });
            }
        }
    }

    // (c) Managed downloaded copy in `<tools_root>/<pkg>/<active_version>/<bin>`.
    let pkg = kind.storage_package_for(env.os);
    let pkg_dir = env.tools_root.join(pkg);
    if let Some(pointer) = read_current_pointer(&pkg_dir) {
        let candidate = pkg_dir.join(&pointer.active_version).join(bin_name);
        if candidate.is_file() {
            return Some(ResolvedTool {
                tool: kind,
                path: candidate,
                source: ToolSource::Managed,
                managed_version: Some(pointer.active_version),
            });
        }
    }
    // Legacy vendor fallback for existing installations before migration.
    let legacy = env.legacy_vendor_dir.join(bin_name);
    if legacy.is_file() {
        return Some(ResolvedTool {
            tool: kind,
            path: legacy,
            source: ToolSource::Managed,
            managed_version: None,
        });
    }

    // (d) System PATH.
    for dir in &env.path_dirs {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(ResolvedTool {
                tool: kind,
                path: candidate,
                source: ToolSource::Path,
                managed_version: None,
            });
        }
    }

    if kind == ToolKind::Deno
        && let Some(home) = &env.home_dir
    {
        let user_deno = home.join(".deno").join("bin").join(bin_name);
        if user_deno.is_file() {
            return Some(ResolvedTool {
                tool: kind,
                path: user_deno,
                source: ToolSource::Path,
                managed_version: None,
            });
        }
    }

    None
}

/// Resolves `kind` using the live system/config environment.
pub fn resolve_tool(kind: ToolKind) -> Option<ResolvedTool> {
    let env = ToolSearchEnv::from_system();
    resolve_tool_in(kind, &env)
}

/// Convenience helper returning just the resolved path for `kind`.
pub fn resolve_tool_path(kind: ToolKind) -> Option<PathBuf> {
    resolve_tool(kind).map(|r| r.path)
}

// ─── Version Probing & Parsing ───────────────────────────────────────────────

/// Parses a human-readable version string from tool `--version` / `-version` output.
pub fn parse_tool_version_output(kind: ToolKind, raw: &str) -> Option<String> {
    let first_line = raw.lines().map(str::trim).find(|l| !l.is_empty())?;
    match kind {
        ToolKind::YtDlp => {
            // Example: "2026.12.12"
            let token = first_line.split_whitespace().next()?;
            if token.chars().any(|c| c.is_ascii_digit()) {
                Some(token.to_string())
            } else {
                None
            }
        }
        ToolKind::Deno => {
            // Example: "deno 2.9.9 (stable, release, ...)"
            for token in first_line.split_whitespace() {
                let cleaned = token.trim_start_matches(['v', 'V']);
                let mut parts = cleaned.split('.');
                if let (Some(a), Some(b), Some(c)) = (parts.next(), parts.next(), parts.next())
                    && a.chars().all(|ch| ch.is_ascii_digit())
                    && !a.is_empty()
                    && b.chars().all(|ch| ch.is_ascii_digit())
                    && !b.is_empty()
                    && c.split(['-', '+'])
                        .next()
                        .is_some_and(|p| !p.is_empty() && p.chars().all(|ch| ch.is_ascii_digit()))
                {
                    return Some(cleaned.to_string());
                }
            }
            None
        }
        ToolKind::Ffmpeg | ToolKind::Ffprobe => {
            // Example: "ffmpeg version N-130113-g19ca7cf527-20261217 Copyright ..."
            // or "ffmpeg version 9.1 Copyright ..."
            let lower = first_line.to_ascii_lowercase();
            if let Some(idx) = lower.find("version ") {
                let rest = &first_line[idx + "version ".len()..];
                let token = rest.split_whitespace().next()?;
                if !token.is_empty() {
                    return Some(token.to_string());
                }
            }
            first_line.split_whitespace().next().map(str::to_string)
        }
    }
}

/// Runs `<path> --version` (or `-version` for ffmpeg/ffprobe) with a bounded
/// timeout and returns the parsed version string on exit code 0.
pub fn smoke_test_binary(kind: ToolKind, path: &Path) -> Result<String, ToolError> {
    let mut cmd = silent_command(path);
    cmd.arg(kind.version_arg());
    let output = run_command_with_timeout(&mut cmd, Duration::from_secs(SMOKE_TEST_TIMEOUT_SECS))
        .map_err(|e| {
        ToolError::new(
            ToolErrorKind::SmokeTestFailed,
            kind,
            format!(
                "Failed executing {} smoke test at {}: {e}",
                kind.display_name(),
                path.display()
            ),
        )
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(ToolError::new(
            ToolErrorKind::SmokeTestFailed,
            kind,
            format!(
                "{} exited with {} during smoke test: {}",
                kind.display_name(),
                output.status,
                stderr.trim()
            ),
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = if stdout.trim().is_empty() {
        stderr.as_ref()
    } else {
        stdout.as_ref()
    };

    Ok(parse_tool_version_output(kind, combined)
        .unwrap_or_else(|| combined.lines().next().unwrap_or("ok").trim().to_string()))
}

// ─── Coordinator (Locking, Dedup, Progress Broadcasting, Cancellation) ───────

type ProgressSink = Arc<dyn Fn(ToolProgressEvent) + Send + Sync + 'static>;

#[derive(Debug, Clone)]
enum InFlightOutcome {
    Running,
    Finished(Result<PathBuf, ToolError>),
}

struct InFlightOp {
    cancelled: AtomicBool,
    status: Mutex<InFlightOutcome>,
    condvar: Condvar,
}

impl InFlightOp {
    fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            status: Mutex::new(InFlightOutcome::Running),
            condvar: Condvar::new(),
        }
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    fn complete(&self, res: Result<PathBuf, ToolError>) {
        let mut guard = self
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = InFlightOutcome::Finished(res);
        self.condvar.notify_all();
    }

    fn wait(&self) -> Result<PathBuf, ToolError> {
        let mut guard = self
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            match &*guard {
                InFlightOutcome::Running => {
                    guard = self
                        .condvar
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                InFlightOutcome::Finished(res) => return res.clone(),
            }
        }
    }
}

struct ToolCoordinator {
    in_flight: Mutex<HashMap<&'static str, Arc<InFlightOp>>>,
    last_progress: Mutex<HashMap<ToolKind, ToolProgressEvent>>,
    sinks: Mutex<Vec<ProgressSink>>,
}

impl ToolCoordinator {
    fn new() -> Self {
        Self {
            in_flight: Mutex::new(HashMap::new()),
            last_progress: Mutex::new(HashMap::new()),
            sinks: Mutex::new(Vec::new()),
        }
    }

    fn register_sink(&self, sink: ProgressSink) {
        let mut sinks = self
            .sinks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        sinks.push(sink);
    }

    fn emit(&self, event: ToolProgressEvent) {
        {
            let mut last = self
                .last_progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            last.insert(event.tool, event.clone());
        }
        let sinks = self
            .sinks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        for sink in sinks {
            sink(event.clone());
        }
    }

    fn latest_progress(&self, kind: ToolKind) -> Option<ToolProgressEvent> {
        self.last_progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&kind)
            .cloned()
    }

    fn any_active(&self) -> bool {
        !self
            .in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
    }

    fn cancel(&self, kind: ToolKind) -> bool {
        let pkg = kind.storage_package_for(std::env::consts::OS);
        let guard = self
            .in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(op) = guard.get(pkg) {
            op.cancel();
            true
        } else {
            false
        }
    }
}

static COORDINATOR: OnceLock<ToolCoordinator> = OnceLock::new();

fn coordinator() -> &'static ToolCoordinator {
    COORDINATOR.get_or_init(ToolCoordinator::new)
}

/// Registers a global listener invoked on every tool progress transition.
/// Called once at Tauri / self-hosted server startup to bridge events to UI/WS.
pub fn register_progress_listener(listener: impl Fn(ToolProgressEvent) + Send + Sync + 'static) {
    coordinator().register_sink(Arc::new(listener));
}

/// Requests cancellation of an in-flight download for `kind`.
pub fn cancel_tool_download(kind: ToolKind) -> bool {
    coordinator().cancel(kind)
}

// ─── Download & Atomic Install Engine ────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct DownloadOptions {
    pub allow_loopback_http: bool,
    pub retry_base_delay_ms: u64,
    pub blocking: bool,
    pub force_redownload: bool,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            allow_loopback_http: false,
            retry_base_delay_ms: 500,
            blocking: false,
            force_redownload: false,
        }
    }
}

/// Ensures `kind` is available, downloading and verifying it if missing.
/// Concurrent callers for the same tool (or `ffmpeg` + `ffprobe` on Win/Linux)
/// share a single in-flight download.
pub fn ensure_tool(kind: ToolKind, blocking: bool) -> Result<ResolvedTool, ToolError> {
    if let Some(resolved) = resolve_tool(kind) {
        return Ok(resolved);
    }
    let spec = pinned_asset_for_current_platform(kind).ok_or_else(|| {
        ToolError::new(
            ToolErrorKind::UnsupportedPlatform,
            kind,
            format!(
                "No managed {} build is available for {}-{}.",
                kind.display_name(),
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        )
    })?;

    let opts = DownloadOptions {
        blocking,
        ..DownloadOptions::default()
    };
    install_spec_coordinated(kind, &spec, &tools_dir(), &opts)?;

    resolve_tool(kind).ok_or_else(|| {
        ToolError::new(
            ToolErrorKind::Unknown,
            kind,
            format!(
                "{} installation completed, but binary could not be resolved.",
                kind.display_name()
            ),
        )
    })
}

/// Forces a fresh re-download of the pinned (or available-update) managed copy
/// of `kind`, keeping the previous working version until the new one verifies
/// and passes its `--version` smoke test.
pub fn redownload_tool(kind: ToolKind) -> Result<ToolStatusInfo, ToolError> {
    let spec = best_target_spec_for(kind)?;
    let opts = DownloadOptions {
        blocking: true,
        force_redownload: true,
        ..DownloadOptions::default()
    };
    install_spec_coordinated(kind, &spec, &tools_dir(), &opts)?;
    Ok(get_tool_status(kind))
}

/// Downloads and atomically swaps in an available update for `kind` (or installs
/// the pinned version if not yet installed), rolling back on any failure.
pub fn update_tool(kind: ToolKind) -> Result<ToolStatusInfo, ToolError> {
    let spec = best_target_spec_for(kind)?;
    let opts = DownloadOptions {
        blocking: true,
        force_redownload: false,
        ..DownloadOptions::default()
    };
    install_spec_coordinated(kind, &spec, &tools_dir(), &opts)?;
    // Clear available_update entry if we just installed it.
    let mut state = read_state_file(&tools_dir());
    if state
        .available_updates
        .get(kind.storage_package_for(std::env::consts::OS))
        .is_some_and(|u| u.version == spec.version)
    {
        state
            .available_updates
            .remove(kind.storage_package_for(std::env::consts::OS));
        let _ = write_state_file(&tools_dir(), &state);
    }
    Ok(get_tool_status(kind))
}

fn best_target_spec_for(kind: ToolKind) -> Result<ToolAssetSpec, ToolError> {
    let pinned = pinned_asset_for_current_platform(kind).ok_or_else(|| {
        ToolError::new(
            ToolErrorKind::UnsupportedPlatform,
            kind,
            format!(
                "No managed {} build is available for {}-{}.",
                kind.display_name(),
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        )
    })?;

    let state = read_state_file(&tools_dir());
    let pkg = kind.storage_package_for(std::env::consts::OS);
    if let Some(upd) = state.available_updates.get(pkg) {
        return Ok(ToolAssetSpec {
            tool: kind,
            package_name: pinned.package_name,
            version: upd.version.clone(),
            url: upd.url.clone(),
            sha256: Some(upd.sha256.clone()),
            archive_format: upd.archive_format,
            extract_binaries: pinned.extract_binaries,
            source_name: pinned.source_name,
            release_page: pinned.release_page,
        });
    }
    Ok(pinned)
}

fn install_spec_coordinated(
    requested_tool: ToolKind,
    spec: &ToolAssetSpec,
    tools_root: &Path,
    opts: &DownloadOptions,
) -> Result<PathBuf, ToolError> {
    let pkg = spec.package_name;
    let coord = coordinator();

    // Acquire or join an existing in-flight operation for `pkg`.
    let (op, is_owner) = {
        let mut map = coord
            .in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = map.get(pkg) {
            (Arc::clone(existing), false)
        } else {
            let created = Arc::new(InFlightOp::new());
            map.insert(pkg, Arc::clone(&created));
            (created, true)
        }
    };

    if !is_owner {
        return op.wait();
    }

    let result = install_spec_direct(
        requested_tool,
        spec,
        tools_root,
        opts,
        &op.cancelled,
        |ev| coord.emit(ev),
    );

    op.complete(result.clone());
    coord
        .in_flight
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(pkg);

    result
}

/// Core download -> verify -> extract -> smoke-test -> atomic swap pipeline.
/// Exposed as `pub` for deterministic integration tests against a local mock server.
pub fn install_spec_direct<F>(
    requested_tool: ToolKind,
    spec: &ToolAssetSpec,
    tools_root: &Path,
    opts: &DownloadOptions,
    cancel_flag: &AtomicBool,
    mut on_progress: F,
) -> Result<PathBuf, ToolError>
where
    F: FnMut(ToolProgressEvent),
{
    let emit = |on_progress: &mut F,
                state: ToolState,
                bytes_downloaded: u64,
                total_bytes: Option<u64>,
                message: String,
                error: Option<ToolError>| {
        let percent = total_bytes.and_then(|total| {
            if total == 0 {
                None
            } else {
                let pct = ((bytes_downloaded.saturating_mul(100)) / total).min(100);
                u8::try_from(pct).ok()
            }
        });
        on_progress(ToolProgressEvent {
            tool: requested_tool,
            state,
            bytes_downloaded,
            total_bytes,
            percent,
            message,
            error,
            blocking: opts.blocking,
        });
    };

    emit(
        &mut on_progress,
        ToolState::Checking,
        0,
        None,
        format!(
            "Checking {} {}...",
            requested_tool.display_name(),
            spec.version
        ),
        None,
    );

    // 1. Validate HTTPS (or loopback HTTP in test mode).
    if let Err(reason) = validate_download_url(&spec.url, opts.allow_loopback_http) {
        let err = ToolError::new(ToolErrorKind::HttpError, requested_tool, reason);
        emit(
            &mut on_progress,
            ToolState::Failed,
            0,
            None,
            err.message.clone(),
            Some(err.clone()),
        );
        return Err(err);
    }

    // 2. Require a valid pinned SHA-256 checksum; NEVER download/execute unverified binaries.
    let expected_sha256 = match spec.sha256.as_deref() {
        Some(hex) if is_valid_sha256_hex(hex) => hex.to_ascii_lowercase(),
        _ => {
            let err = ToolError::new(
                ToolErrorKind::UnverifiedManifest,
                requested_tool,
                format!(
                    "{} {} does not have a verified SHA-256 checksum in the manifest; refusing unverified install. You can configure a local override path in Settings.",
                    requested_tool.display_name(),
                    spec.version
                ),
            );
            emit(
                &mut on_progress,
                ToolState::Failed,
                0,
                None,
                err.message.clone(),
                Some(err.clone()),
            );
            return Err(err);
        }
    };

    let staging_root = tools_root.join(".staging");
    if let Err(e) = fs::create_dir_all(&staging_root) {
        let err = classify_io_error(requested_tool, "create staging directory", &e);
        emit(
            &mut on_progress,
            ToolState::Failed,
            0,
            None,
            err.message.clone(),
            Some(err.clone()),
        );
        return Err(err);
    }

    let safe_ver = sanitize_version_component(&spec.version);
    let part_path = staging_root.join(format!("{}-{safe_ver}.part", spec.package_name));
    if opts.force_redownload {
        let _ = fs::remove_file(&part_path);
    }

    // 3. Download with HTTP Range resume & exponential backoff retry.
    download_with_resume_and_retry(
        requested_tool,
        &spec.url,
        &part_path,
        opts,
        cancel_flag,
        &mut |bytes, total| {
            emit(
                &mut on_progress,
                ToolState::Downloading,
                bytes,
                total,
                format!(
                    "Downloading {} {}...",
                    requested_tool.display_name(),
                    spec.version
                ),
                None,
            );
        },
    )
    .inspect_err(|err| {
        let state = if err.kind == ToolErrorKind::Cancelled {
            ToolState::Cancelled
        } else {
            ToolState::Failed
        };
        emit(
            &mut on_progress,
            state,
            0,
            None,
            err.message.clone(),
            Some(err.clone()),
        );
    })?;

    if cancel_flag.load(Ordering::SeqCst) {
        let err = ToolError::new(
            ToolErrorKind::Cancelled,
            requested_tool,
            format!("{} download cancelled.", requested_tool.display_name()),
        );
        emit(
            &mut on_progress,
            ToolState::Cancelled,
            0,
            None,
            err.message.clone(),
            Some(err.clone()),
        );
        return Err(err);
    }

    // 4. Verify SHA-256 checksum BEFORE extraction or execution.
    let part_size = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    emit(
        &mut on_progress,
        ToolState::Verifying,
        part_size,
        Some(part_size),
        format!("Verifying {} checksum...", requested_tool.display_name()),
        None,
    );

    let actual_sha256 = compute_file_sha256(&part_path)
        .map_err(|e| classify_io_error(requested_tool, "hash downloaded file", &e))?;

    if actual_sha256 != expected_sha256 {
        // Delete corrupt/tampered download immediately!
        let _ = fs::remove_file(&part_path);
        let err = ToolError::new(
            ToolErrorKind::ChecksumMismatch,
            requested_tool,
            format!(
                "SHA-256 checksum mismatch for {} {} (expected {}, got {}). Bad download was deleted.",
                requested_tool.display_name(),
                spec.version,
                &expected_sha256[..12],
                &actual_sha256[..12]
            ),
        );
        emit(
            &mut on_progress,
            ToolState::Failed,
            0,
            None,
            err.message.clone(),
            Some(err.clone()),
        );
        return Err(err);
    }

    // 5. Extract into private staging directory inside `<app-data>/tools/.staging/`.
    emit(
        &mut on_progress,
        ToolState::Installing,
        part_size,
        Some(part_size),
        format!(
            "Installing {} {}...",
            requested_tool.display_name(),
            spec.version
        ),
        None,
    );

    let nonce: u64 = rand::random();
    let extract_dir = staging_root.join(format!(
        "{}-{safe_ver}-{nonce:016x}-extract",
        spec.package_name
    ));

    let install_result: Result<PathBuf, ToolError> = (|| {
        archive::extract_expected_binaries(
            &part_path,
            spec.archive_format,
            &spec.extract_binaries,
            &extract_dir,
        )
        .map_err(|msg| ToolError::new(ToolErrorKind::ArchiveCorrupt, requested_tool, msg))?;

        // 6. Smoke-test every extracted binary before atomic swap.
        for bin_name in &spec.extract_binaries {
            let staged_bin = extract_dir.join(bin_name);
            let test_kind = kind_for_binary_name(bin_name).unwrap_or(requested_tool);
            smoke_test_binary(test_kind, &staged_bin)?;
        }

        // 7. Atomic swap into `<tools_root>/<pkg>/<version>/` + atomic `current.json`.
        let pkg_dir = tools_root.join(spec.package_name);
        fs::create_dir_all(&pkg_dir)
            .map_err(|e| classify_io_error(requested_tool, "create package directory", &e))?;

        let prev_pointer = read_current_pointer(&pkg_dir);
        let version_dir = pkg_dir.join(&safe_ver);

        if version_dir.exists() {
            // Preserve previous working version backup while replacing same-version dir.
            let backup_dir = pkg_dir.join(format!(".{safe_ver}.bak-{nonce:016x}"));
            fs::rename(&version_dir, &backup_dir)
                .map_err(|e| classify_io_error(requested_tool, "backup existing version", &e))?;
            if let Err(e) = fs::rename(&extract_dir, &version_dir) {
                // Rollback backup
                let _ = fs::rename(&backup_dir, &version_dir);
                return Err(classify_io_error(requested_tool, "install new version", &e));
            }
            let _ = fs::remove_dir_all(&backup_dir);
        } else {
            fs::rename(&extract_dir, &version_dir).map_err(|e| {
                classify_io_error(requested_tool, "move staged version into place", &e)
            })?;
        }

        let previous_version = prev_pointer
            .as_ref()
            .map(|p| p.active_version.clone())
            .filter(|v| v != &safe_ver);

        let new_pointer = PackageCurrentPointer {
            active_version: safe_ver.clone(),
            previous_version: previous_version.clone(),
            sha256: Some(expected_sha256.clone()),
            installed_unix: now_unix(),
        };
        write_current_pointer_atomic(&pkg_dir, &new_pointer)
            .map_err(|e| classify_io_error(requested_tool, "write active version pointer", &e))?;

        // Clean up older versions beyond active + previous (keep previous for rollback).
        prune_old_versions(&pkg_dir, &safe_ver, previous_version.as_deref());

        let os = std::env::consts::OS;
        let resolved_bin = version_dir.join(requested_tool.binary_name_for(os));
        Ok(resolved_bin)
    })();

    // Always clean up temporary extract dir if it still exists (e.g. on failure/rollback).
    if extract_dir.exists() {
        let _ = fs::remove_dir_all(&extract_dir);
    }

    match install_result {
        Ok(bin_path) => {
            let _ = fs::remove_file(&part_path);
            emit(
                &mut on_progress,
                ToolState::Ready,
                part_size,
                Some(part_size),
                format!("{} {} ready", requested_tool.display_name(), spec.version),
                None,
            );
            Ok(bin_path)
        }
        Err(err) => {
            emit(
                &mut on_progress,
                ToolState::Failed,
                0,
                None,
                err.message.clone(),
                Some(err.clone()),
            );
            Err(err)
        }
    }
}

fn download_with_resume_and_retry<F>(
    tool: ToolKind,
    url: &str,
    part_path: &Path,
    opts: &DownloadOptions,
    cancel_flag: &AtomicBool,
    on_bytes: &mut F,
) -> Result<(), ToolError>
where
    F: FnMut(u64, Option<u64>),
{
    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .user_agent(USER_AGENT)
        .build()
        .new_agent();

    let mut last_err: Option<ToolError> = None;

    for attempt in 0..MAX_RETRY_ATTEMPTS {
        if cancel_flag.load(Ordering::SeqCst) {
            return Err(ToolError::new(
                ToolErrorKind::Cancelled,
                tool,
                format!("{} download cancelled.", tool.display_name()),
            ));
        }

        if attempt > 0 {
            let delay_ms = opts
                .retry_base_delay_ms
                .saturating_mul(1u64 << (attempt - 1).min(4));
            sleep_cancellable(Duration::from_millis(delay_ms), cancel_flag);
            if cancel_flag.load(Ordering::SeqCst) {
                return Err(ToolError::new(
                    ToolErrorKind::Cancelled,
                    tool,
                    format!("{} download cancelled.", tool.display_name()),
                ));
            }
        }

        let existing_len = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
        let mut req = agent.get(url);
        if existing_len > 0 {
            req = req.header("Range", &format!("bytes={existing_len}-"));
        }

        let resp = match req.call() {
            Ok(r) => r,
            Err(e) => {
                let err = classify_ureq_error(tool, &e);
                last_err = Some(err);
                continue;
            }
        };

        let status = resp.status().as_u16();
        if status == 416 && existing_len > 0 {
            // Range not satisfiable: reset partial file and retry from 0.
            let _ = fs::remove_file(part_path);
            last_err = Some(ToolError::new(
                ToolErrorKind::HttpError,
                tool,
                "Server rejected resume range (HTTP 416); restarting download.",
            ));
            continue;
        }

        if status == 429 || status >= 500 {
            last_err = Some(ToolError::new(
                ToolErrorKind::HttpError,
                tool,
                format!(
                    "Download server returned HTTP {status} for {}.",
                    tool.display_name()
                ),
            ));
            continue;
        }

        if status != 200 && status != 206 {
            return Err(ToolError::new(
                ToolErrorKind::HttpError,
                tool,
                format!(
                    "Download failed with HTTP {status} for {}.",
                    tool.display_name()
                ),
            ));
        }

        let (mut file, mut downloaded, total_bytes) = if status == 206 && existing_len > 0 {
            let content_len = resp
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            let total = resp
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range_total)
                .or_else(|| content_len.map(|c| existing_len.saturating_add(c)));
            let f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(part_path)
                .map_err(|e| classify_io_error(tool, "open partial download", &e))?;
            (f, existing_len, total)
        } else {
            let total = resp
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            let f = File::create(part_path)
                .map_err(|e| classify_io_error(tool, "create partial download", &e))?;
            (f, 0u64, total)
        };

        on_bytes(downloaded, total_bytes);

        let mut body = resp.into_body();
        let mut reader = body.as_reader();
        let mut buf = vec![0u8; DOWNLOAD_CHUNK_BYTES];
        let mut last_emit = Instant::now();
        let mut stream_err: Option<ToolError> = None;

        loop {
            if cancel_flag.load(Ordering::SeqCst) {
                return Err(ToolError::new(
                    ToolErrorKind::Cancelled,
                    tool,
                    format!("{} download cancelled.", tool.display_name()),
                ));
            }
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Err(e) = file.write_all(&buf[..n]) {
                        return Err(classify_io_error(tool, "write downloaded chunk", &e));
                    }
                    downloaded = downloaded.saturating_add(n as u64);
                    if last_emit.elapsed() >= Duration::from_millis(PROGRESS_EMIT_INTERVAL_MS) {
                        on_bytes(downloaded, total_bytes);
                        last_emit = Instant::now();
                    }
                }
                Err(e) => {
                    stream_err = Some(ToolError::new(
                        ToolErrorKind::Offline,
                        tool,
                        format!(
                            "Connection interrupted while downloading {}: {e}",
                            tool.display_name()
                        ),
                    ));
                    break;
                }
            }
        }

        if let Some(err) = stream_err {
            let _ = file.flush();
            last_err = Some(err);
            continue;
        }

        file.sync_all()
            .map_err(|e| classify_io_error(tool, "flush downloaded file", &e))?;
        on_bytes(downloaded, total_bytes.or(Some(downloaded)));
        return Ok(());
    }

    Err(last_err.unwrap_or_else(|| {
        ToolError::new(
            ToolErrorKind::Offline,
            tool,
            format!(
                "Unable to download {} after {MAX_RETRY_ATTEMPTS} attempts.",
                tool.display_name()
            ),
        )
    }))
}

fn sleep_cancellable(duration: Duration, cancel_flag: &AtomicBool) {
    let start = Instant::now();
    while start.elapsed() < duration {
        if cancel_flag.load(Ordering::SeqCst) {
            return;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn parse_content_range_total(header: &str) -> Option<u64> {
    let (_, total_str) = header.split_once('/')?;
    total_str.trim().parse::<u64>().ok()
}

fn compute_file_sha256(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; DOWNLOAD_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(bytes_to_lower_hex(&digest))
}

pub fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn classify_ureq_error(tool: ToolKind, err: &ureq::Error) -> ToolError {
    let raw = err.to_string();
    let lower = raw.to_ascii_lowercase();
    let kind = if lower.contains("dns")
        || lower.contains("resolve")
        || lower.contains("tls")
        || lower.contains("ssl")
        || lower.contains("certificate")
        || lower.contains("handshake")
    {
        ToolErrorKind::DnsOrTls
    } else if lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("connection refused")
        || lower.contains("network is unreachable")
        || lower.contains("no route to host")
        || lower.contains("reset by peer")
        || lower.contains("broken pipe")
        || lower.contains("offline")
        || lower.contains("io:")
    {
        ToolErrorKind::Offline
    } else if lower.contains("http") || lower.contains("status") {
        ToolErrorKind::HttpError
    } else {
        ToolErrorKind::Offline
    };

    let message = match kind {
        ToolErrorKind::DnsOrTls => format!(
            "DNS or TLS error while fetching {} (check your network, proxy, or system clock): {raw}",
            tool.display_name()
        ),
        ToolErrorKind::Offline => format!(
            "Network unavailable while fetching {} (check your internet connection): {raw}",
            tool.display_name()
        ),
        _ => format!("Failed downloading {}: {raw}", tool.display_name()),
    };
    ToolError::new(kind, tool, message)
}

fn classify_io_error(tool: ToolKind, action: &str, err: &io::Error) -> ToolError {
    let kind = match err.kind() {
        io::ErrorKind::PermissionDenied | io::ErrorKind::StorageFull => {
            ToolErrorKind::DiskFullOrPermission
        }
        _ => {
            let lower = err.to_string().to_ascii_lowercase();
            if lower.contains("no space")
                || lower.contains("disk full")
                || lower.contains("permission denied")
                || lower.contains("access is denied")
            {
                ToolErrorKind::DiskFullOrPermission
            } else {
                ToolErrorKind::Unknown
            }
        }
    };
    ToolError::new(
        kind,
        tool,
        format!("Failed to {action} for {}: {err}", tool.display_name()),
    )
}

fn kind_for_binary_name(name: &str) -> Option<ToolKind> {
    match name {
        "yt-dlp" | "yt-dlp.exe" => Some(ToolKind::YtDlp),
        "ffmpeg" | "ffmpeg.exe" => Some(ToolKind::Ffmpeg),
        "ffprobe" | "ffprobe.exe" => Some(ToolKind::Ffprobe),
        "deno" | "deno.exe" => Some(ToolKind::Deno),
        _ => None,
    }
}

fn sanitize_version_component(version: &str) -> String {
    let cleaned: String = version
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('.');
    if trimmed.is_empty() {
        "unknown".to_string()
    } else {
        trimmed.to_string()
    }
}

// ─── Persistence Helpers ─────────────────────────────────────────────────────

fn read_current_pointer(pkg_dir: &Path) -> Option<PackageCurrentPointer> {
    let text = fs::read_to_string(pkg_dir.join("current.json")).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_current_pointer_atomic(pkg_dir: &Path, ptr: &PackageCurrentPointer) -> io::Result<()> {
    let nonce: u64 = rand::random();
    let tmp = pkg_dir.join(format!(".current.{nonce:016x}.tmp"));
    let target = pkg_dir.join("current.json");
    let json = serde_json::to_string_pretty(ptr)
        .map_err(|e| io::Error::other(format!("serialize pointer: {e}")))?;
    {
        let mut f = File::create(&tmp)?;
        f.write_all(json.as_bytes())?;
        f.sync_all()?;
    }
    if target.exists() {
        #[cfg(windows)]
        let _ = fs::remove_file(&target);
    }
    fs::rename(&tmp, &target)?;
    Ok(())
}

fn prune_old_versions(pkg_dir: &Path, active: &str, previous: Option<&str>) {
    let Ok(entries) = fs::read_dir(pkg_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "current.json"
            || name_str == active
            || previous.is_some_and(|p| p == name_str)
        {
            continue;
        }
        if entry.path().is_dir() {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn read_state_file(tools_root: &Path) -> ToolManagerStateFile {
    fs::read_to_string(tools_root.join("state.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn write_state_file(tools_root: &Path, state: &ToolManagerStateFile) -> io::Result<()> {
    fs::create_dir_all(tools_root)?;
    let nonce: u64 = rand::random();
    let tmp = tools_root.join(format!(".state.{nonce:016x}.tmp"));
    let target = tools_root.join("state.json");
    let json = serde_json::to_string_pretty(state)
        .map_err(|e| io::Error::other(format!("serialize state: {e}")))?;
    {
        let mut f = File::create(&tmp)?;
        f.write_all(json.as_bytes())?;
        f.sync_all()?;
    }
    if target.exists() {
        #[cfg(windows)]
        let _ = fs::remove_file(&target);
    }
    fs::rename(&tmp, &target)?;
    Ok(())
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Cleans up orphaned extraction directories and stale `.part` files left behind
/// by interrupted/crashed runs.
pub fn cleanup_stale_staging(tools_root: &Path) {
    let staging = tools_root.join(".staging");
    let Ok(entries) = fs::read_dir(&staging) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() && name_str.ends_with("-extract") {
            let _ = fs::remove_dir_all(&path);
        } else if path.is_file()
            && name_str.ends_with(".part")
            && let Ok(meta) = entry.metadata()
            && let Ok(modified) = meta.modified()
            && let Ok(age) = now.duration_since(modified)
            && age.as_secs() > STALE_STAGING_AGE_SECS
        {
            let _ = fs::remove_file(&path);
        }
    }
}

// ─── Status, Update Check & Background Bootstrap ─────────────────────────────

pub fn get_tool_status(kind: ToolKind) -> ToolStatusInfo {
    let env = ToolSearchEnv::from_system();
    let resolved = resolve_tool_in(kind, &env);
    let pinned = pinned_asset_for_current_platform(kind);
    let state_file = read_state_file(&env.tools_root);
    let pkg = kind.storage_package_for(env.os);
    let available_update = state_file
        .available_updates
        .get(pkg)
        .map(|u| u.version.clone());

    let latest_ev = coordinator().latest_progress(kind);
    let installed_version = resolved.as_ref().and_then(|r| {
        r.managed_version
            .clone()
            .or_else(|| smoke_test_binary(kind, &r.path).ok())
    });

    let (state, error) = match (&latest_ev, &resolved) {
        (Some(ev), _)
            if matches!(
                ev.state,
                ToolState::Checking
                    | ToolState::Downloading
                    | ToolState::Verifying
                    | ToolState::Installing
            ) =>
        {
            (ev.state, None)
        }
        (Some(ev), None) if ev.state == ToolState::Failed => (ToolState::Failed, ev.error.clone()),
        (_, Some(_)) => (ToolState::Ready, None),
        (_, None) => (ToolState::Missing, None),
    };

    // Only show available_update if it differs from currently installed managed version.
    let available_update = available_update.filter(|avail| {
        installed_version
            .as_deref()
            .is_none_or(|cur| cur != avail.as_str())
    });

    ToolStatusInfo {
        tool: kind,
        display_name: kind.display_name().to_string(),
        state,
        resolved_source: resolved.as_ref().map(|r| r.source),
        resolved_path: resolved
            .as_ref()
            .map(|r| r.path.to_string_lossy().into_owned()),
        configured_path: env
            .overrides
            .get(kind)
            .map(|p| p.to_string_lossy().into_owned()),
        installed_version,
        pinned_version: pinned.as_ref().map(|p| p.version.clone()),
        available_update,
        last_checked_unix: state_file.last_checked_unix,
        source_label: pinned.as_ref().map(|p| p.source_name.to_string()),
        release_page: pinned.as_ref().map(|p| p.release_page.to_string()),
        error,
        offline_fallback_note: kind.offline_fallback_note().to_string(),
    }
}

pub fn get_tools_overview() -> ToolsOverview {
    let tools_root = tools_dir();
    let state_file = read_state_file(&tools_root);
    let tools = ToolKind::ALL.into_iter().map(get_tool_status).collect();
    ToolsOverview {
        tools,
        last_checked_unix: state_file.last_checked_unix,
        any_active: coordinator().any_active(),
    }
}

/// Persists (or clears when `None` / empty) a user-configured override path
/// for `kind` in `config.json`, validating that non-empty paths point to an
/// existing regular file.
pub fn set_tool_override_path(
    kind: ToolKind,
    raw_path: Option<&str>,
) -> Result<ToolStatusInfo, String> {
    let cleaned = raw_path
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    if let Some(ref p) = cleaned
        && !p.is_file()
    {
        return Err(format!(
            "Configured path for {} does not exist or is not a file: {}",
            kind.display_name(),
            p.display()
        ));
    }

    let mut cfg = AppConfig::load();
    let mut overrides = cfg.tool_paths.unwrap_or_default();
    overrides.set(kind, cleaned);
    cfg.tool_paths = Some(overrides);
    cfg.save();

    Ok(get_tool_status(kind))
}

/// Checks GitHub Releases API for newer verified tool versions.
/// When `force == false`, skips if checked within the last 24 hours.
pub fn check_tool_updates(force: bool) -> Result<ToolsOverview, String> {
    let tools_root = tools_dir();
    let mut state = read_state_file(&tools_root);
    let now = now_unix();

    if !force
        && let Some(last) = state.last_checked_unix
        && now.saturating_sub(last) < DAILY_UPDATE_INTERVAL_SECS
    {
        return Ok(get_tools_overview());
    }

    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_recv_response(Some(Duration::from_secs(15)))
        .user_agent(USER_AGENT)
        .build()
        .new_agent();

    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;

    let checks: [(&str, ToolKind, bool); 3] = [
        (
            "https://api.github.com/repos/yt-dlp/yt-dlp/releases/latest",
            ToolKind::YtDlp,
            false,
        ),
        (
            "https://api.github.com/repos/denoland/deno/releases/latest",
            ToolKind::Deno,
            false,
        ),
        (
            "https://api.github.com/repos/yt-dlp/FFmpeg-Builds/releases?per_page=2",
            ToolKind::Ffmpeg,
            true,
        ),
    ];

    let mut any_succeeded = false;
    for (api_url, kind, is_list) in checks {
        let resp = agent
            .get(api_url)
            .header("Accept", "application/vnd.github+json")
            .call();
        let Ok(resp) = resp else {
            continue;
        };
        let Ok(json_val) = resp.into_body().read_json::<serde_json::Value>() else {
            continue;
        };
        any_succeeded = true;

        let release_obj = if is_list {
            json_val
                .as_array()
                .and_then(|arr| {
                    arr.iter()
                        .find(|r| r.get("tag_name").and_then(|t| t.as_str()) != Some("latest"))
                })
                .cloned()
        } else {
            Some(json_val)
        };

        if let Some(rel) = release_obj
            && let Some(spec) = parse_github_release_asset(kind, os, arch, &rel)
            && let Some(sha) = spec.sha256
        {
            let pkg = kind.storage_package_for(os);
            let current_ver = read_current_pointer(&tools_root.join(pkg))
                .map(|p| p.active_version)
                .or_else(|| pinned_asset_for(kind, os, arch).map(|p| p.version));
            if current_ver.as_deref() != Some(spec.version.as_str()) {
                state.available_updates.insert(
                    pkg.to_string(),
                    AvailableUpdateRecord {
                        version: spec.version,
                        url: spec.url,
                        sha256: sha,
                        archive_format: spec.archive_format,
                    },
                );
            } else {
                state.available_updates.remove(pkg);
            }
        }
    }

    if any_succeeded {
        state.last_checked_unix = Some(now);
        let _ = write_state_file(&tools_root, &state);
    }

    Ok(get_tools_overview())
}

/// Non-blocking startup bootstrap: cleans up stale staging files, proactively
/// downloads any missing managed tools (`yt-dlp`, `ffmpeg`/`ffprobe`, `deno`),
/// and runs the daily update check. Failures are logged and surfaced via tool
/// status events without ever blocking or crashing app startup.
pub fn run_background_bootstrap() {
    cleanup_stale_staging(&tools_dir());

    for kind in [ToolKind::YtDlp, ToolKind::Ffmpeg, ToolKind::Deno] {
        if resolve_tool(kind).is_none()
            && let Err(err) = ensure_tool(kind, false)
        {
            tracing::warn!(
                tool = kind.id(),
                error_kind = ?err.kind,
                "[tools] background bootstrap skipped/failed: {}",
                err.message
            );
        }
    }

    if let Err(err) = check_tool_updates(false) {
        tracing::debug!("[tools] daily update check skipped: {err}");
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    fn temp_test_dir(prefix: &str) -> PathBuf {
        let nonce: u64 = rand::random();
        let dir = std::env::temp_dir().join(format!("nightingale_tools_{prefix}_{nonce:016x}"));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    fn write_fake_executable(path: &Path, version_line: &str) {
        #[cfg(unix)]
        {
            let script = format!("#!/bin/sh\necho \"{version_line}\"\n");
            fs::write(path, script).ok();
            let _ = archive::mark_executable(path);
        }
        #[cfg(windows)]
        {
            let script = format!("@echo off\r\necho {version_line}\r\n");
            fs::write(path, script).ok();
        }
    }

    #[test]
    fn manifest_covers_all_supported_platforms_and_rejects_unknown() {
        for (os, arch) in [
            ("windows", "x86_64"),
            ("windows", "aarch64"),
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("macos", "x86_64"),
            ("macos", "aarch64"),
        ] {
            let yt = pinned_asset_for(ToolKind::YtDlp, os, arch);
            assert!(yt.is_some(), "yt-dlp missing for {os}-{arch}");
            let yt = yt.as_ref();
            assert!(yt.is_some_and(|s| s.url.starts_with("https://github.com/yt-dlp/yt-dlp/")));
            assert!(yt.is_some_and(|s| s.sha256.as_deref().is_some_and(is_valid_sha256_hex)));

            let deno = pinned_asset_for(ToolKind::Deno, os, arch);
            assert!(deno.is_some(), "deno missing for {os}-{arch}");
            let deno = deno.as_ref();
            assert!(deno.is_some_and(|s| s.url.starts_with("https://github.com/denoland/deno/")));
            assert!(deno.is_some_and(|s| s.sha256.as_deref().is_some_and(is_valid_sha256_hex)));

            let ff = pinned_asset_for(ToolKind::Ffmpeg, os, arch);
            assert!(ff.is_some(), "ffmpeg missing for {os}-{arch}");
            if os != "macos" {
                assert!(
                    ff.as_ref()
                        .is_some_and(|s| s.sha256.as_deref().is_some_and(is_valid_sha256_hex))
                );
                assert!(ff.as_ref().is_some_and(|s| s.extract_binaries.len() == 2));
            } else {
                // macOS evermeet.cx has no upstream SHA-256 metadata -> explicitly None, never invented.
                assert!(ff.as_ref().is_some_and(|s| s.sha256.is_none()));
            }
        }

        assert!(pinned_asset_for(ToolKind::YtDlp, "freebsd", "x86_64").is_none());
        assert!(pinned_asset_for(ToolKind::Deno, "linux", "riscv64").is_none());
    }

    #[test]
    fn url_validation_enforces_https_in_production() {
        assert!(validate_download_url("https://github.com/yt-dlp/yt-dlp/releases", false).is_ok());
        assert!(validate_download_url("http://github.com/yt-dlp/yt-dlp/releases", false).is_err());
        assert!(validate_download_url("http://127.0.0.1:8080/yt-dlp", false).is_err());
        assert!(validate_download_url("http://127.0.0.1:8080/yt-dlp", true).is_ok());
        assert!(validate_download_url("http://example.com/yt-dlp", true).is_err());
        assert!(validate_download_url("file:///tmp/yt-dlp", true).is_err());
    }

    #[test]
    fn resolution_order_strictly_follows_configured_bundled_managed_path() {
        let root = temp_test_dir("res_order");
        let os = std::env::consts::OS;
        let bin = ToolKind::YtDlp.binary_name_for(os);

        let cfg_dir = root.join("cfg");
        let bundled_dir = root.join("bundled");
        let tools_root = root.join("tools");
        let managed_ver = tools_root.join("yt-dlp").join("2026.12.12");
        let path_dir = root.join("syspath");
        for d in [&cfg_dir, &bundled_dir, &managed_ver, &path_dir] {
            let _ = fs::create_dir_all(d);
        }

        let cfg_bin = cfg_dir.join(bin);
        let bundled_bin = bundled_dir.join(bin);
        let managed_bin = managed_ver.join(bin);
        let path_bin = path_dir.join(bin);
        for p in [&cfg_bin, &bundled_bin, &managed_bin, &path_bin] {
            let _ = fs::write(p, b"bin");
        }
        let _ = write_current_pointer_atomic(
            &tools_root.join("yt-dlp"),
            &PackageCurrentPointer {
                active_version: "2026.12.12".to_string(),
                previous_version: None,
                sha256: None,
                installed_unix: 1,
            },
        );

        // 1. Configured wins over all.
        let mut overrides = ToolPathOverrides::default();
        overrides.set(ToolKind::YtDlp, Some(cfg_bin.clone()));
        let mut env = ToolSearchEnv {
            os,
            overrides,
            env_overrides: HashMap::new(),
            exe_dir: Some(bundled_dir.clone()),
            tools_root: tools_root.clone(),
            legacy_vendor_dir: root.join("vendor"),
            path_dirs: vec![path_dir.clone()],
            home_dir: None,
        };
        let r1 = resolve_tool_in(ToolKind::YtDlp, &env);
        assert_eq!(r1.as_ref().map(|r| r.source), Some(ToolSource::Configured));
        assert_eq!(r1.as_ref().map(|r| r.path.clone()), Some(cfg_bin));

        // 2. Remove configured -> Bundled wins over Managed and PATH.
        env.overrides.set(ToolKind::YtDlp, None);
        let r2 = resolve_tool_in(ToolKind::YtDlp, &env);
        assert_eq!(r2.as_ref().map(|r| r.source), Some(ToolSource::Bundled));
        assert_eq!(r2.as_ref().map(|r| r.path.clone()), Some(bundled_bin));

        // 3. Remove bundled -> Managed wins over PATH.
        env.exe_dir = None;
        let r3 = resolve_tool_in(ToolKind::YtDlp, &env);
        assert_eq!(r3.as_ref().map(|r| r.source), Some(ToolSource::Managed));
        assert_eq!(r3.as_ref().map(|r| r.path.clone()), Some(managed_bin));

        // 4. Remove managed -> PATH is used.
        env.tools_root = root.join("empty_tools");
        let r4 = resolve_tool_in(ToolKind::YtDlp, &env);
        assert_eq!(r4.as_ref().map(|r| r.source), Some(ToolSource::Path));
        assert_eq!(r4.as_ref().map(|r| r.path.clone()), Some(path_bin));

        // 5. Remove PATH -> None.
        env.path_dirs.clear();
        assert!(resolve_tool_in(ToolKind::YtDlp, &env).is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn version_parsing_handles_all_four_tools() {
        assert_eq!(
            parse_tool_version_output(ToolKind::YtDlp, "2026.12.12\n"),
            Some("2026.12.12".to_string())
        );
        assert_eq!(
            parse_tool_version_output(
                ToolKind::Deno,
                "deno 2.9.9 (stable, release, x86_64-unknown-linux-gnu)\nv8 13.0"
            ),
            Some("2.9.9".to_string())
        );
        assert_eq!(
            parse_tool_version_output(
                ToolKind::Ffmpeg,
                "ffmpeg version N-130113-g19ca7cf527-20261217 Copyright (c) 2000-2026"
            ),
            Some("N-130113-g19ca7cf527-20261217".to_string())
        );
        assert_eq!(
            parse_tool_version_output(
                ToolKind::Ffprobe,
                "ffprobe version 9.1 Copyright (c) 2007-2026"
            ),
            Some("9.1".to_string())
        );
    }

    #[test]
    fn zip_slip_path_traversal_is_rejected() {
        assert!(archive::validate_archive_entry_path(Path::new("../evil.exe")).is_err());
        assert!(archive::validate_archive_entry_path(Path::new("bin/../../evil")).is_err());
        assert!(archive::validate_archive_entry_path(Path::new("/etc/passwd")).is_err());
        assert_eq!(
            archive::validate_archive_entry_path(Path::new("ffmpeg-build/bin/ffmpeg")).ok(),
            Some("ffmpeg".to_string())
        );
    }

    /// Starts a minimal local HTTP/1.1 server supporting Range requests,
    /// simulated transient 503 failures, and request counting.
    fn spawn_mock_server(
        routes: HashMap<String, Vec<u8>>,
        fail_first_n: usize,
    ) -> (String, Arc<AtomicUsize>) {
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            return (
                "http://127.0.0.1:0".to_string(),
                Arc::new(AtomicUsize::new(0)),
            );
        };
        let Ok(addr) = listener.local_addr() else {
            return (
                "http://127.0.0.1:0".to_string(),
                Arc::new(AtomicUsize::new(0)),
            );
        };
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);

        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut req_buf = [0u8; 4096];
                let Ok(n) = stream.read(&mut req_buf) else {
                    continue;
                };
                if n == 0 {
                    continue;
                }
                let req_text = String::from_utf8_lossy(&req_buf[..n]);
                let first_line = req_text.lines().next().unwrap_or("");
                let path = first_line.split_whitespace().nth(1).unwrap_or("/");

                let hit_num = hits_clone.fetch_add(1, Ordering::SeqCst);
                if hit_num < fail_first_n {
                    let _ = stream.write_all(
                        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy",
                    );
                    continue;
                }

                let Some(payload) = routes.get(path) else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    continue;
                };

                // Parse optional Range: bytes=<start>-
                let range_start = req_text.lines().find_map(|line| {
                    let lower = line.to_ascii_lowercase();
                    let rest = lower.strip_prefix("range:")?.trim();
                    let bytes_spec = rest.strip_prefix("bytes=")?;
                    let start_str = bytes_spec.split('-').next()?;
                    start_str.parse::<usize>().ok()
                });

                if let Some(start) = range_start {
                    if start >= payload.len() {
                        let _ = stream.write_all(
                            b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    } else {
                        let slice = &payload[start..];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                            slice.len(),
                            start,
                            payload.len() - 1,
                            payload.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(slice);
                    }
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(payload);
                }
            }
        });

        (format!("http://{addr}"), hits)
    }

    #[cfg(unix)]
    #[test]
    fn integration_resume_retry_checksum_reject_and_atomic_rollback() {
        let root = temp_test_dir("integration");
        let os = std::env::consts::OS;
        let yt_bin = ToolKind::YtDlp.binary_name_for(os);

        // Prepare valid v1 and v2 scripts + broken v3 script.
        let v1_bytes = b"#!/bin/sh\necho \"2026.12.01\"\n".to_vec();
        let v1_sha = bytes_to_lower_hex(&Sha256::digest(&v1_bytes));

        let v2_bytes = b"#!/bin/sh\necho \"2026.12.12\"\n".to_vec();
        let v2_sha = bytes_to_lower_hex(&Sha256::digest(&v2_bytes));

        let broken_bytes = b"#!/bin/sh\necho \"boom\" >&2\nexit 1\n".to_vec();
        let broken_sha = bytes_to_lower_hex(&Sha256::digest(&broken_bytes));

        let mut routes = HashMap::new();
        routes.insert("/v1".to_string(), v1_bytes.clone());
        routes.insert("/v2".to_string(), v2_bytes.clone());
        routes.insert("/broken".to_string(), broken_bytes.clone());

        // First request returns 503 -> must retry and succeed!
        let (base_url, hits) = spawn_mock_server(routes, 1);

        // Pre-seed partial file for HTTP Range resume test.
        let staging = root.join(".staging");
        let _ = fs::create_dir_all(&staging);
        let part = staging.join("yt-dlp-2026.12.01.part");
        let _ = fs::write(&part, &v1_bytes[..8]);

        let opts = DownloadOptions {
            allow_loopback_http: true,
            retry_base_delay_ms: 15,
            blocking: true,
            force_redownload: false,
        };
        let cancel = AtomicBool::new(false);
        let mut states = Vec::new();

        let spec_v1 = ToolAssetSpec {
            tool: ToolKind::YtDlp,
            package_name: "yt-dlp",
            version: "2026.12.01".to_string(),
            url: format!("{base_url}/v1"),
            sha256: Some(v1_sha),
            archive_format: ArchiveFormat::RawBinary,
            extract_binaries: vec![yt_bin],
            source_name: "mock",
            release_page: "https://example.invalid",
        };

        let installed_v1 =
            install_spec_direct(ToolKind::YtDlp, &spec_v1, &root, &opts, &cancel, |ev| {
                states.push(ev.state);
            });
        assert!(installed_v1.is_ok(), "v1 install failed: {installed_v1:?}");
        assert!(hits.load(Ordering::SeqCst) >= 2, "expected retry after 503");
        assert!(states.contains(&ToolState::Checking));
        assert!(states.contains(&ToolState::Downloading));
        assert!(states.contains(&ToolState::Verifying));
        assert!(states.contains(&ToolState::Installing));
        assert!(states.contains(&ToolState::Ready));

        // Corrupt checksum must fail and delete bad download.
        let spec_bad_sha = ToolAssetSpec {
            version: "2026.12.99".to_string(),
            sha256: Some("0".repeat(64)),
            ..spec_v1.clone()
        };
        let bad_res = install_spec_direct(
            ToolKind::YtDlp,
            &spec_bad_sha,
            &root,
            &opts,
            &cancel,
            |_| {},
        );
        assert_eq!(
            bad_res.as_ref().err().map(|e| e.kind),
            Some(ToolErrorKind::ChecksumMismatch)
        );
        assert!(
            !staging.join("yt-dlp-2026.12.99.part").exists(),
            "corrupt .part file must be deleted"
        );

        // Atomic swap to v2 succeeds and records v1 as previous_version.
        let spec_v2 = ToolAssetSpec {
            version: "2026.12.12".to_string(),
            url: format!("{base_url}/v2"),
            sha256: Some(v2_sha),
            ..spec_v1.clone()
        };
        assert!(
            install_spec_direct(ToolKind::YtDlp, &spec_v2, &root, &opts, &cancel, |_| {}).is_ok()
        );
        let ptr = read_current_pointer(&root.join("yt-dlp"));
        assert_eq!(
            ptr.as_ref().map(|p| p.active_version.as_str()),
            Some("2026.12.12")
        );
        assert_eq!(
            ptr.as_ref().and_then(|p| p.previous_version.as_deref()),
            Some("2026.12.01")
        );

        // Update to broken v3 fails smoke test -> rolls back / keeps v2 active!
        let spec_broken = ToolAssetSpec {
            version: "2026.12.13".to_string(),
            url: format!("{base_url}/broken"),
            sha256: Some(broken_sha),
            ..spec_v1
        };
        let broken_res =
            install_spec_direct(ToolKind::YtDlp, &spec_broken, &root, &opts, &cancel, |_| {});
        assert_eq!(
            broken_res.as_ref().err().map(|e| e.kind),
            Some(ToolErrorKind::SmokeTestFailed)
        );
        let ptr_after = read_current_pointer(&root.join("yt-dlp"));
        assert_eq!(
            ptr_after.as_ref().map(|p| p.active_version.as_str()),
            Some("2026.12.12"),
            "previous working version must remain active after failed update"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn e2e_smoke_fresh_profile_empty_path_downloads_and_runs_all_four_tools() {
        let root = temp_test_dir("e2e_fresh");
        let tools_root = root.join("tools");
        let os = std::env::consts::OS;

        // Build a real zip archive containing both ffmpeg and ffprobe (like Windows/Linux FFmpeg-Builds)
        // and a zip archive containing deno, plus raw yt-dlp binary.
        let yt_bytes = b"#!/bin/sh\necho \"2026.12.12\"\n".to_vec();
        let yt_sha = bytes_to_lower_hex(&Sha256::digest(&yt_bytes));

        let build_zip = |files: &[(&str, &[u8])]| -> Vec<u8> {
            let mut cursor = io::Cursor::new(Vec::new());
            {
                let mut writer = zip::ZipWriter::new(&mut cursor);
                let opts = zip::write::SimpleFileOptions::default();
                for (name, data) in files {
                    let _ = writer.start_file(*name, opts);
                    let _ = writer.write_all(data);
                }
                let _ = writer.finish();
            }
            cursor.into_inner()
        };

        let ffmpeg_zip = build_zip(&[
            (
                "ffmpeg-build/bin/ffmpeg",
                b"#!/bin/sh\necho \"ffmpeg version N-130113-g19ca7cf527\"\n",
            ),
            (
                "ffmpeg-build/bin/ffprobe",
                b"#!/bin/sh\necho \"ffprobe version N-130113-g19ca7cf527\"\n",
            ),
        ]);
        let ffmpeg_sha = bytes_to_lower_hex(&Sha256::digest(&ffmpeg_zip));

        let deno_zip = build_zip(&[("deno", b"#!/bin/sh\necho \"deno 2.9.9 (stable)\"\n")]);
        let deno_sha = bytes_to_lower_hex(&Sha256::digest(&deno_zip));

        let mut routes = HashMap::new();
        routes.insert("/yt-dlp".to_string(), yt_bytes);
        routes.insert("/ffmpeg.zip".to_string(), ffmpeg_zip);
        routes.insert("/deno.zip".to_string(), deno_zip);
        let (base_url, _) = spawn_mock_server(routes, 0);

        // Fresh profile with EMPTY PATH, NO overrides, NO bundled binaries.
        let env = ToolSearchEnv {
            os,
            overrides: ToolPathOverrides::default(),
            env_overrides: HashMap::new(),
            exe_dir: None,
            tools_root: tools_root.clone(),
            legacy_vendor_dir: root.join("vendor"),
            path_dirs: Vec::new(),
            home_dir: None,
        };
        for kind in ToolKind::ALL {
            assert!(resolve_tool_in(kind, &env).is_none());
        }

        let opts = DownloadOptions {
            allow_loopback_http: true,
            retry_base_delay_ms: 10,
            blocking: true,
            force_redownload: false,
        };
        let cancel = AtomicBool::new(false);

        let specs = [
            ToolAssetSpec {
                tool: ToolKind::YtDlp,
                package_name: "yt-dlp",
                version: "2026.12.12".to_string(),
                url: format!("{base_url}/yt-dlp"),
                sha256: Some(yt_sha),
                archive_format: ArchiveFormat::RawBinary,
                extract_binaries: vec!["yt-dlp"],
                source_name: "mock",
                release_page: "https://example.invalid",
            },
            ToolAssetSpec {
                tool: ToolKind::Ffmpeg,
                package_name: "ffmpeg",
                version: "autobuild-2026-12-17-19-04".to_string(),
                url: format!("{base_url}/ffmpeg.zip"),
                sha256: Some(ffmpeg_sha),
                archive_format: ArchiveFormat::Zip,
                extract_binaries: vec!["ffmpeg", "ffprobe"],
                source_name: "mock",
                release_page: "https://example.invalid",
            },
            ToolAssetSpec {
                tool: ToolKind::Deno,
                package_name: "deno",
                version: "v2.9.9".to_string(),
                url: format!("{base_url}/deno.zip"),
                sha256: Some(deno_sha),
                archive_format: ArchiveFormat::Zip,
                extract_binaries: vec!["deno"],
                source_name: "mock",
                release_page: "https://example.invalid",
            },
        ];

        for spec in &specs {
            let res = install_spec_direct(spec.tool, spec, &tools_root, &opts, &cancel, |_| {});
            assert!(res.is_ok(), "failed installing {:?}: {res:?}", spec.tool);
        }

        // Now resolve all 4 tools through the single resolver and execute --version / -version!
        for kind in ToolKind::ALL {
            let resolved = resolve_tool_in(kind, &env);
            assert!(resolved.is_some(), "{kind:?} not resolved after bootstrap");
            if let Some(r) = resolved {
                assert_eq!(r.source, ToolSource::Managed);
                let ver = smoke_test_binary(kind, &r.path);
                assert!(ver.is_ok(), "smoke test failed for {kind:?}: {ver:?}");
            }
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn integration_concurrent_triggers_share_single_download() {
        let root = temp_test_dir("dedup");
        let bytes = b"#!/bin/sh\necho \"2026.12.12\"\n".to_vec();
        let sha = bytes_to_lower_hex(&Sha256::digest(&bytes));
        let mut routes = HashMap::new();
        routes.insert("/yt".to_string(), bytes);
        let (base_url, hits) = spawn_mock_server(routes, 0);

        let spec = ToolAssetSpec {
            tool: ToolKind::YtDlp,
            package_name: "yt-dlp-dedup-test",
            version: "2026.12.12".to_string(),
            url: format!("{base_url}/yt"),
            sha256: Some(sha),
            archive_format: ArchiveFormat::RawBinary,
            extract_binaries: vec!["yt-dlp"],
            source_name: "mock",
            release_page: "https://example.invalid",
        };
        let opts = DownloadOptions {
            allow_loopback_http: true,
            retry_base_delay_ms: 10,
            blocking: true,
            force_redownload: false,
        };

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let b = Arc::clone(&barrier);
            let s = spec.clone();
            let r = root.clone();
            let o = opts.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                install_spec_coordinated(ToolKind::YtDlp, &s, &r, &o)
            }));
        }
        for h in handles {
            let res = h.join();
            assert!(res.is_ok(), "thread panicked");
            if let Ok(inner) = res {
                assert!(inner.is_ok(), "coordinated install failed: {inner:?}");
            }
        }
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "concurrent triggers must share a single HTTP download"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn write_fake_executable_helper_smoke() {
        let dir = temp_test_dir("helper");
        let p = dir.join("fake");
        write_fake_executable(&p, "1.0.0");
        assert!(p.is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}
