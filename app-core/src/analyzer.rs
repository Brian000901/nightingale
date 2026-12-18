use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{LazyLock, Mutex, MutexGuard, Once, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tracing::{info, warn};
use ts_rs::TS;

use crate::cache::{CacheDir, models_dir};
use crate::config::AppConfig;
use crate::error::NightingaleError;
use crate::library_db;
use crate::library_model::{LibraryMenuFilters, SongTarget};
use crate::lyrics::{fetch_automatic_lyrics, write_lyrics_file};
use crate::song::{Song, SongOrigin, TranscriptSource, compute_file_hash, read_transcript_meta};
use crate::source::{remote_media_path, source_for_song};

// ─── Analysis queue (persisted to disk) ──────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
pub enum QueuedStatus {
    Queued,
    Analyzing(usize),
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisJobState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct AnalysisProgressSnapshot {
    pub file_hash: String,
    pub status: AnalysisJobState,
    pub overall_pct: Option<u32>,
    pub stage: Option<String>,
    pub stage_label: Option<String>,
    pub stage_status: Option<String>,
    pub stage_pct: Option<f64>,
    pub indeterminate: bool,
    #[ts(type = "number | null")]
    pub items_done: Option<u64>,
    #[ts(type = "number | null")]
    pub items_total: Option<u64>,
    pub substage: Option<String>,
    pub model_id: Option<String>,
    pub model_name: Option<String>,
    #[ts(type = "number | null")]
    pub downloaded_bytes: Option<u64>,
    #[ts(type = "number | null")]
    pub total_bytes: Option<u64>,
    pub speed_bps: Option<f64>,
    pub eta_seconds: Option<f64>,
    pub message: String,
    #[ts(type = "number | null")]
    pub started_at_ms: Option<u64>,
    #[ts(type = "number")]
    pub updated_at_ms: u64,
    #[ts(type = "number")]
    pub elapsed_ms: u64,
    pub heartbeat: bool,
    pub error: Option<String>,
    pub error_stage: Option<String>,
    pub error_model: Option<String>,
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl AnalysisProgressSnapshot {
    pub fn queued(file_hash: &str) -> Self {
        let now = now_epoch_ms();
        Self {
            file_hash: file_hash.to_string(),
            status: AnalysisJobState::Queued,
            overall_pct: None,
            stage: None,
            stage_label: None,
            stage_status: Some("queued".to_string()),
            stage_pct: None,
            indeterminate: false,
            items_done: None,
            items_total: None,
            substage: None,
            model_id: None,
            model_name: None,
            downloaded_bytes: None,
            total_bytes: None,
            speed_bps: None,
            eta_seconds: None,
            message: String::new(),
            started_at_ms: None,
            updated_at_ms: now,
            elapsed_ms: 0,
            heartbeat: false,
            error: None,
            error_stage: None,
            error_model: None,
        }
    }

    pub fn running_initial(file_hash: &str) -> Self {
        let now = now_epoch_ms();
        Self {
            file_hash: file_hash.to_string(),
            status: AnalysisJobState::Running,
            overall_pct: None,
            stage: Some("initializing".to_string()),
            stage_label: Some("Initializing".to_string()),
            stage_status: Some("running".to_string()),
            stage_pct: None,
            indeterminate: true,
            items_done: None,
            items_total: None,
            substage: Some("processing".to_string()),
            model_id: None,
            model_name: None,
            downloaded_bytes: None,
            total_bytes: None,
            speed_bps: None,
            eta_seconds: None,
            message: "Starting analysis...".to_string(),
            started_at_ms: Some(now),
            updated_at_ms: now,
            elapsed_ms: 0,
            heartbeat: false,
            error: None,
            error_stage: None,
            error_model: None,
        }
    }

    pub fn failed(
        file_hash: &str,
        error: String,
        error_stage: Option<String>,
        error_model: Option<String>,
        previous: Option<&AnalysisProgressSnapshot>,
    ) -> Self {
        let now = now_epoch_ms();
        let started_at_ms = previous.and_then(|p| p.started_at_ms);
        let elapsed_ms = started_at_ms.map(|s| now.saturating_sub(s)).unwrap_or(0);
        let stage = error_stage.clone().or_else(|| previous.and_then(|p| p.stage.clone()));
        let stage_label = previous.and_then(|p| p.stage_label.clone()).or_else(|| stage.clone());
        let model_name = error_model.clone().or_else(|| previous.and_then(|p| p.model_name.clone()));
        Self {
            file_hash: file_hash.to_string(),
            status: AnalysisJobState::Failed,
            overall_pct: previous.and_then(|p| p.overall_pct),
            stage,
            stage_label,
            stage_status: Some("failed".to_string()),
            stage_pct: previous.and_then(|p| p.stage_pct),
            indeterminate: false,
            items_done: previous.and_then(|p| p.items_done),
            items_total: previous.and_then(|p| p.items_total),
            substage: previous.and_then(|p| p.substage.clone()),
            model_id: previous.and_then(|p| p.model_id.clone()),
            model_name: model_name.clone(),
            downloaded_bytes: previous.and_then(|p| p.downloaded_bytes),
            total_bytes: previous.and_then(|p| p.total_bytes),
            speed_bps: None,
            eta_seconds: None,
            message: error.clone(),
            started_at_ms,
            updated_at_ms: now,
            elapsed_ms,
            heartbeat: false,
            error: Some(error),
            error_stage: error_stage.or_else(|| previous.and_then(|p| p.stage.clone())),
            error_model: model_name,
        }
    }

    pub fn cancelled(file_hash: &str, previous: Option<&AnalysisProgressSnapshot>) -> Self {
        let now = now_epoch_ms();
        let started_at_ms = previous.and_then(|p| p.started_at_ms);
        let elapsed_ms = started_at_ms.map(|s| now.saturating_sub(s)).unwrap_or(0);
        Self {
            file_hash: file_hash.to_string(),
            status: AnalysisJobState::Cancelled,
            overall_pct: previous.and_then(|p| p.overall_pct),
            stage: previous.and_then(|p| p.stage.clone()),
            stage_label: previous.and_then(|p| p.stage_label.clone()),
            stage_status: Some("cancelled".to_string()),
            stage_pct: previous.and_then(|p| p.stage_pct),
            indeterminate: false,
            items_done: previous.and_then(|p| p.items_done),
            items_total: previous.and_then(|p| p.items_total),
            substage: previous.and_then(|p| p.substage.clone()),
            model_id: previous.and_then(|p| p.model_id.clone()),
            model_name: previous.and_then(|p| p.model_name.clone()),
            downloaded_bytes: previous.and_then(|p| p.downloaded_bytes),
            total_bytes: previous.and_then(|p| p.total_bytes),
            speed_bps: None,
            eta_seconds: None,
            message: "Analysis cancelled".to_string(),
            started_at_ms,
            updated_at_ms: now,
            elapsed_ms,
            heartbeat: false,
            error: None,
            error_stage: None,
            error_model: None,
        }
    }

    pub fn completed(file_hash: &str, previous: Option<&AnalysisProgressSnapshot>) -> Self {
        let now = now_epoch_ms();
        let started_at_ms = previous.and_then(|p| p.started_at_ms);
        let elapsed_ms = started_at_ms.map(|s| now.saturating_sub(s)).unwrap_or(0);
        Self {
            file_hash: file_hash.to_string(),
            status: AnalysisJobState::Completed,
            overall_pct: Some(100),
            stage: Some("finalizing".to_string()),
            stage_label: Some("Finalizing".to_string()),
            stage_status: Some("completed".to_string()),
            stage_pct: Some(100.0),
            indeterminate: false,
            items_done: None,
            items_total: None,
            substage: None,
            model_id: None,
            model_name: None,
            downloaded_bytes: None,
            total_bytes: None,
            speed_bps: None,
            eta_seconds: None,
            message: "Analysis complete".to_string(),
            started_at_ms,
            updated_at_ms: now,
            elapsed_ms,
            heartbeat: false,
            error: None,
            error_stage: None,
            error_model: None,
        }
    }
}

type AnalysisProgressListener = Box<dyn Fn(AnalysisProgressSnapshot) + Send + Sync>;

static ANALYSIS_PROGRESS: LazyLock<Mutex<HashMap<String, AnalysisProgressSnapshot>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static ANALYSIS_PROGRESS_LISTENERS: LazyLock<Mutex<Vec<AnalysisProgressListener>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

pub fn register_analysis_progress_listener(
    listener: impl Fn(AnalysisProgressSnapshot) + Send + Sync + 'static,
) {
    lock_unpoisoned(&ANALYSIS_PROGRESS_LISTENERS).push(Box::new(listener));
}

pub fn get_analysis_progress() -> HashMap<String, AnalysisProgressSnapshot> {
    lock_unpoisoned(&ANALYSIS_PROGRESS).clone()
}

fn publish_progress_snapshot(snapshot: AnalysisProgressSnapshot) {
    {
        let mut map = lock_unpoisoned(&ANALYSIS_PROGRESS);
        map.insert(snapshot.file_hash.clone(), snapshot.clone());
    }
    let listeners = lock_unpoisoned(&ANALYSIS_PROGRESS_LISTENERS);
    for listener in listeners.iter() {
        listener(snapshot.clone());
    }
}

fn previous_progress_snapshot(file_hash: &str) -> Option<AnalysisProgressSnapshot> {
    lock_unpoisoned(&ANALYSIS_PROGRESS).get(file_hash).cloned()
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, TS)]
#[ts(export)]
pub struct AnalysisQueue {
    pub entries: HashMap<String, QueuedStatus>,
    #[serde(default)]
    pub progress: HashMap<String, AnalysisProgressSnapshot>,
}

impl AnalysisQueue {
    pub fn load() -> Self {
        let entries: HashMap<String, QueuedStatus> = library_db::analysis_queue_load_rows()
            .map(|rows| {
                rows.into_iter()
                    .map(|(h, st, pct, msg)| {
                        let status = match st.as_str() {
                            "queued" => QueuedStatus::Queued,
                            "analyzing" => QueuedStatus::Analyzing(pct.unwrap_or(0) as usize),
                            "failed" => QueuedStatus::Failed(msg.unwrap_or_default()),
                            _ => QueuedStatus::Queued,
                        };
                        (h, status)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut progress = get_analysis_progress();
        // Ensure any DB-persisted entry (e.g. after server restart) also has a snapshot.
        for (hash, status) in &entries {
            progress.entry(hash.clone()).or_insert_with(|| match status {
                QueuedStatus::Queued => AnalysisProgressSnapshot::queued(hash),
                QueuedStatus::Analyzing(pct) => {
                    let mut snap = AnalysisProgressSnapshot::running_initial(hash);
                    snap.overall_pct = Some(*pct as u32);
                    snap.indeterminate = *pct == 0;
                    snap
                }
                QueuedStatus::Failed(msg) => {
                    AnalysisProgressSnapshot::failed(hash, msg.clone(), None, None, None)
                }
            });
        }
        Self { entries, progress }
    }

    pub fn save(&self) {
        let rows: Vec<_> = self
            .entries
            .iter()
            .map(|(k, v)| match v {
                QueuedStatus::Queued => (k.clone(), "queued".to_string(), None, None),
                QueuedStatus::Analyzing(p) => {
                    (k.clone(), "analyzing".to_string(), Some(*p as i64), None)
                }
                QueuedStatus::Failed(s) => (k.clone(), "failed".to_string(), None, Some(s.clone())),
            })
            .collect();
        let _ = library_db::analysis_queue_save_rows(&rows);
    }

    pub fn clear() {
        let _ = library_db::analysis_queue_clear();
    }
}
use crate::vendor::{analyzer_dir, ffmpeg_path, ffprobe_path, python_path, silent_command};

// ─── Server process ──────────────────────────────────────────────────

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(60);

/// How long the analyzer server may sit unused before it is stopped, so an idle
/// Python process (and its CUDA context) does not stay resident all session.
const SERVER_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const SERVER_IDLE_POLL: Duration = Duration::from_secs(30);

/// Longest silence from the analyzer before the current request is treated as
/// stalled.
const SERVER_EVENT_TIMEOUT: Duration = Duration::from_secs(3600);

struct ServerProcess {
    child: Child,
    reader: BufReader<TcpStream>,
    writer: BufWriter<TcpStream>,
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        let pid = self.child.id();
        info!("[analyzer] Killing server process (pid={pid})");
        lock_unpoisoned(&SERVER_INTERRUPT).take();
        if let Ok(stream) = self.writer.get_ref().try_clone() {
            let _ = stream.shutdown(Shutdown::Both);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

static ANALYZER_SERVER: LazyLock<Mutex<Option<ServerProcess>>> = LazyLock::new(|| Mutex::new(None));
static SERVER_INTERRUPT: LazyLock<Mutex<Option<TcpStream>>> = LazyLock::new(|| Mutex::new(None));

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Debug, Deserialize)]
struct ReadyHandshake {
    port: u16,
    token: String,
    #[serde(default)]
    device: Option<String>,
}

fn drain_lines_to_log<R: BufRead + Send + 'static>(mut reader: R, label: &'static str) {
    std::thread::spawn(move || {
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => return,
                Ok(_) => {
                    let trimmed = line.trim_end();
                    if !trimmed.is_empty() {
                        info!("[analyzer {label}] {trimmed}");
                    }
                }
            }
        }
    });
}

fn read_ready_handshake<R: BufRead>(reader: &mut R) -> Result<ReadyHandshake, NightingaleError> {
    let mut line = String::new();
    loop {
        line.clear();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            return Err(NightingaleError::Other(
                "Analyzer server exited before handshake".into(),
            ));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(value) if value.get("event").and_then(|v| v.as_str()) == Some("ready") => {
                return serde_json::from_value::<ReadyHandshake>(value).map_err(|e| {
                    NightingaleError::Other(format!("Malformed ready handshake: {e}"))
                });
            }
            _ => {
                info!("[analyzer stdout] {trimmed}");
            }
        }
    }
}

fn connect_and_authenticate(
    port: u16,
    token: &str,
) -> Result<(BufReader<TcpStream>, BufWriter<TcpStream>), NightingaleError> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let stream = TcpStream::connect_timeout(&addr, HANDSHAKE_TIMEOUT).map_err(|e| {
        NightingaleError::Other(format!("Failed to connect to analyzer server: {e}"))
    })?;
    stream.set_nodelay(true).ok();
    stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT))?;
    stream.set_write_timeout(Some(HANDSHAKE_TIMEOUT))?;

    let writer_stream = stream
        .try_clone()
        .map_err(|e| NightingaleError::Other(format!("Failed to clone analyzer socket: {e}")))?;
    let mut reader = BufReader::new(stream);
    let mut writer = BufWriter::new(writer_stream);

    let hello = serde_json::json!({"type": "hello", "token": token});
    serde_json::to_writer(&mut writer, &hello)?;
    writer.write_all(b"\n")?;
    writer.flush()?;

    let mut line = String::new();
    let bytes = reader.read_line(&mut line)?;
    if bytes == 0 {
        return Err(NightingaleError::Other(
            "Analyzer server closed connection during handshake".into(),
        ));
    }
    let value: serde_json::Value = serde_json::from_str(line.trim())?;
    if value.get("type").and_then(|v| v.as_str()) != Some("hello_ack") {
        return Err(NightingaleError::Other(format!(
            "Analyzer auth failed: {}",
            line.trim()
        )));
    }

    reader
        .get_ref()
        .set_read_timeout(Some(SERVER_EVENT_TIMEOUT))?;
    reader
        .get_ref()
        .set_write_timeout(Some(SERVER_EVENT_TIMEOUT))?;

    Ok((reader, writer))
}

fn spawn_server() -> Result<ServerProcess, NightingaleError> {
    let python = python_path();
    let script = analyzer_dir().join("server.py");
    let models = models_dir();
    let ffmpeg = crate::tools::ensure_tool(crate::tools::ToolKind::Ffmpeg, true)
        .map(|r| r.path)
        .unwrap_or_else(|_| ffmpeg_path());
    let ffprobe = crate::tools::resolve_tool_path(crate::tools::ToolKind::Ffprobe)
        .unwrap_or_else(ffprobe_path);
    let ffmpeg_dir = ffmpeg.parent().unwrap_or(Path::new("."));
    let path_env = if let Some(existing) = std::env::var_os("PATH") {
        let mut paths = std::env::split_paths(&existing).collect::<Vec<_>>();
        paths.insert(0, ffmpeg_dir.to_path_buf());
        std::env::join_paths(paths).unwrap_or(existing)
    } else {
        ffmpeg_dir.as_os_str().to_os_string()
    };

    let mut cmd = silent_command(&python);
    cmd.env("PATH", &path_env)
        .env("TORCH_HOME", models.join("torch"))
        .env("HF_HOME", models.join("huggingface"))
        .env("FFMPEG_PATH", &ffmpeg)
        .env("FFPROBE_PATH", &ffprobe)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONWARNINGS", "ignore")
        .env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        .env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        .env("NLTK_DATA", models.join("nltk_data"))
        .env("NEMO_CACHE_DIR", models.join("nemo"))
        .env("ONNX_ASR_CACHE_DIR", models.join("onnx_asr"))
        .arg(&script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| NightingaleError::Other(format!("Failed to start analyzer server: {e}")))?;
    let pid = child.id();
    info!("[analyzer] Server process spawned (pid={pid})");

    let stdout = match child.stdout.take() {
        Some(s) => s,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(NightingaleError::Other(
                "Failed to capture server stdout".into(),
            ));
        }
    };
    let mut stdout_reader = BufReader::new(stdout);

    let handshake = match read_ready_handshake(&mut stdout_reader) {
        Ok(h) => h,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    };
    if let Some(device) = handshake.device.as_deref() {
        info!(
            "[analyzer] Handshake ok: device={device} port={}",
            handshake.port
        );
    } else {
        info!("[analyzer] Handshake ok: port={}", handshake.port);
    }

    let (reader, writer) = match connect_and_authenticate(handshake.port, &handshake.token) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    };

    let interrupt = match writer.get_ref().try_clone() {
        Ok(stream) => stream,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error.into());
        }
    };
    *lock_unpoisoned(&SERVER_INTERRUPT) = Some(interrupt);

    drain_lines_to_log(stdout_reader, "stdout");
    if let Some(stderr) = child.stderr.take() {
        drain_lines_to_log(BufReader::new(stderr), "stderr");
    }

    Ok(ServerProcess {
        child,
        reader,
        writer,
    })
}

fn ensure_server(
    guard: &mut MutexGuard<'_, Option<ServerProcess>>,
) -> Result<(), NightingaleError> {
    spawn_idle_watchdog();
    if guard.is_some() {
        return Ok(());
    }
    let server = spawn_server()?;
    **guard = Some(server);
    Ok(())
}

fn spawn_idle_watchdog() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        std::thread::spawn(|| {
            let mut idle_since: Option<Instant> = None;

            loop {
                std::thread::sleep(SERVER_IDLE_POLL);

                let busy = {
                    let state = lock_unpoisoned(&ANALYZER);
                    state.worker_running || state.active_hash.is_some()
                };
                if busy {
                    idle_since = None;
                    continue;
                }

                let idle = idle_since.get_or_insert_with(Instant::now);
                if idle.elapsed() < SERVER_IDLE_TIMEOUT {
                    continue;
                }
                idle_since = None;

                if let Some(pid) = stop_idle_server() {
                    info!("[analyzer] Stopped idle server (pid={pid})");
                }
            }
        });
    });
}

fn stop_idle_server() -> Option<u32> {
    // Both analysis paths hold this lock while talking to the server, so a
    // failed `try_lock` means real work is in flight.
    let mut guard = ANALYZER_SERVER.try_lock().ok()?;
    let pid = {
        let state = lock_unpoisoned(&ANALYZER);
        if state.worker_running || state.active_hash.is_some() {
            return None;
        }
        guard.as_ref()?.child.id()
    };

    guard.take();
    Some(pid)
}

// ─── Queue state ─────────────────────────────────────────────────────

struct AnalyzerState {
    queue: VecDeque<String>,
    active_hash: Option<String>,
    cancelled: HashSet<String>,
    worker_running: bool,
}

static ANALYZER: LazyLock<Mutex<AnalyzerState>> = LazyLock::new(|| {
    Mutex::new(AnalyzerState {
        queue: VecDeque::new(),
        active_hash: None,
        cancelled: HashSet::new(),
        worker_running: false,
    })
});

static FORCE_TRANSCRIBE: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Hashes whose queued job should only run stem separation (key detect +
/// separation) and keep the already-written LRC-provided transcript.
static STEMS_ONLY: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// Mark a hash so its next analysis pass separates stems without transcribing,
/// preserving the transcript built from provided LRC.
pub(crate) fn mark_stems_only(file_hash: &str) {
    lock_unpoisoned(&STEMS_ONLY).insert(file_hash.to_string());
}

/// Prevent deletion while this hash is queued or actively being analyzed.
pub(crate) fn with_idle_song<T>(hash: &str, action: impl FnOnce() -> T) -> Option<T> {
    let state = lock_unpoisoned(&ANALYZER);
    if state.active_hash.as_deref() == Some(hash) || state.queue.iter().any(|queued| queued == hash) {
        return None;
    }
    Some(action())
}

// ─── Helpers ─────────────────────────────────────────────────────────

fn update_queue_status(file_hash: &str, status: QueuedStatus) {
    let (st, pct, msg) = match &status {
        QueuedStatus::Queued => ("queued", None, None::<String>),
        QueuedStatus::Analyzing(p) => ("analyzing", Some(*p as i64), None::<String>),
        QueuedStatus::Failed(s) => ("failed", None, Some(s.clone())),
    };
    let _ = library_db::analysis_queue_upsert_row(file_hash, st, pct, msg.as_deref());
}

fn remove_from_queue(file_hash: &str) {
    let _ = library_db::analysis_queue_delete(file_hash);
}

fn take_cancelled(initial_hash: &str, file_hash: &str) -> bool {
    let mut state = lock_unpoisoned(&ANALYZER);
    state.cancelled.remove(initial_hash) | state.cancelled.remove(file_hash)
}

fn discard_cancelled_job(initial_hash: &str, file_hash: &str) -> bool {
    if !take_cancelled(initial_hash, file_hash) {
        return false;
    }

    remove_from_queue(initial_hash);
    remove_from_queue(file_hash);
    lock_unpoisoned(&FORCE_TRANSCRIBE).remove(initial_hash);
    lock_unpoisoned(&FORCE_TRANSCRIBE).remove(file_hash);
    lock_unpoisoned(&STEMS_ONLY).remove(initial_hash);
    lock_unpoisoned(&STEMS_ONLY).remove(file_hash);
    info!("[analyzer] Analysis cancelled for {file_hash}");
    true
}

/// Returns whether a library row was written; `false` when the song is gone.
pub(crate) fn update_song_analyzed(
    file_hash: &str,
    is_analyzed: bool,
    language: Option<String>,
    transcript_source: Option<TranscriptSource>,
    key: Option<String>,
    tempo: Option<f64>,
) -> bool {
    let Some(mut song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return false;
    };
    song.is_analyzed = is_analyzed;
    song.language = language;
    song.transcript_source = transcript_source;
    if is_analyzed {
        song.key = key;
        if let Some(value) = tempo {
            song.tempo = value;
        }
        // LRC-provided songs without stem separation are flagged in the
        // transcript; mirror that onto the song so playback hides the guide.
        song.no_stems = read_transcript_meta(&CacheDir::new(), file_hash).no_stems;
    } else {
        song.key = None;
        song.override_key = None;
        song.tempo = 1.0;
        song.key_offset = 0;
        song.no_stems = false;
    }
    library_db::update_song_fields(file_hash, &song).is_ok()
}

// ─── Public API ──────────────────────────────────────────────────────

pub(crate) fn is_usdx_song(file_hash: &str) -> bool {
    library_db::load_song_by_hash(file_hash)
        .ok()
        .flatten()
        .map(|s| s.usdx.is_some())
        .unwrap_or(false)
}

fn resolve_target<F>(target: SongTarget, filtered: F) -> Result<Vec<String>, String>
where
    F: FnOnce(&LibraryMenuFilters) -> Result<Vec<String>, NightingaleError>,
{
    let mut hashes = match target {
        SongTarget::Hashes { hashes } => hashes,
        SongTarget::Filter { filters } => filtered(&filters).map_err(|e| e.to_string())?,
    };
    let mut seen = HashSet::new();
    hashes.retain(|hash| seen.insert(hash.clone()));
    Ok(hashes)
}

fn run_for_target<Q, A>(target: SongTarget, filtered: Q, mut action: A) -> Result<usize, String>
where
    Q: FnOnce(&LibraryMenuFilters) -> Result<Vec<String>, NightingaleError>,
    A: FnMut(&str) -> Result<bool, String>,
{
    let hashes = resolve_target(target, filtered)?;
    let mut affected = 0;
    let mut failures = Vec::new();

    for hash in &hashes {
        match action(hash) {
            Ok(true) => affected += 1,
            Ok(false) => {}
            Err(error) => failures.push(format!("{hash}: {error}")),
        }
    }

    if failures.is_empty() {
        Ok(affected)
    } else {
        Err(format!(
            "Updated {affected} song(s); {} failed: {}",
            failures.len(),
            failures.join("; ")
        ))
    }
}

fn enqueue_hashes(mut hashes: Vec<String>, skip_persisted: bool) -> usize {
    hashes.retain(|hash| !is_usdx_song(hash));
    let persisted = skip_persisted.then(AnalysisQueue::load);
    let mut state = lock_unpoisoned(&ANALYZER);
    let mut newly_queued = Vec::new();

    for file_hash in hashes {
        if persisted
            .as_ref()
            .is_some_and(|queue| queue.entries.contains_key(&file_hash))
        {
            continue;
        }
        if state.active_hash.as_deref() != Some(&file_hash)
            && !state.queue.iter().any(|hash| hash == &file_hash)
        {
            state.queue.push_back(file_hash.clone());
            newly_queued.push(file_hash);
        }
    }

    let should_start = !state.worker_running && !state.queue.is_empty();
    if should_start {
        state.worker_running = true;
    }
    drop(state);

    for hash in &newly_queued {
        let _ = library_db::analysis_queue_upsert_row(hash, "queued", None, None);
        publish_progress_snapshot(AnalysisProgressSnapshot::queued(hash));
    }

    if should_start {
        spawn_worker();
    }

    newly_queued.len()
}

pub(crate) fn enqueue_one(file_hash: &str) {
    enqueue_hashes(vec![file_hash.to_string()], false);
}

pub fn enqueue(target: SongTarget) -> Result<usize, String> {
    let (hashes, skip_persisted) = match target {
        SongTarget::Hashes { hashes } => (hashes, false),
        SongTarget::Filter { filters } => (
            library_db::iter_file_hashes_filtered_not_analyzed(&filters)
                .map_err(|e| e.to_string())?,
            true,
        ),
    };
    Ok(enqueue_hashes(hashes, skip_persisted))
}

pub fn cancel_analysis(target: SongTarget) -> Result<usize, String> {
    let hashes = resolve_target(target, library_db::iter_file_hashes_filtered_analysis_busy)?;
    let persisted = AnalysisQueue::load();
    let has_active_row = persisted
        .entries
        .values()
        .any(|status| matches!(status, QueuedStatus::Analyzing(_)));
    let mut state = lock_unpoisoned(&ANALYZER);
    let mut affected = Vec::new();
    let mut interrupt = false;

    for hash in hashes {
        let persisted_busy = persisted.entries.get(&hash).is_some_and(|status| {
            matches!(status, QueuedStatus::Queued | QueuedStatus::Analyzing(_))
        });
        let active =
            state.active_hash.as_deref() == Some(&hash) && (persisted_busy || has_active_row);
        let queued = state.queue.iter().any(|queued_hash| queued_hash == &hash);

        if !persisted_busy && !active && !queued {
            continue;
        }

        state.queue.retain(|queued_hash| queued_hash != &hash);
        let persisted_analyzing = matches!(
            persisted.entries.get(&hash),
            Some(QueuedStatus::Analyzing(_))
        );
        if active || persisted_analyzing {
            state.cancelled.insert(hash.clone());
        }
        if persisted_analyzing || (active && has_active_row) {
            interrupt = true;
        }
        affected.push(hash);
    }
    drop(state);

    for hash in &affected {
        remove_from_queue(hash);
        lock_unpoisoned(&FORCE_TRANSCRIBE).remove(hash);
        lock_unpoisoned(&STEMS_ONLY).remove(hash);
        let prev = previous_progress_snapshot(hash);
        publish_progress_snapshot(AnalysisProgressSnapshot::cancelled(hash, prev.as_ref()));
    }

    if interrupt && let Some(mut stream) = lock_unpoisoned(&SERVER_INTERRUPT).as_ref().and_then(|s| s.try_clone().ok()) {
        for hash in &affected {
            let cancel_cmd = serde_json::json!({ "type": "cancel", "hash": hash });
            if let Ok(line) = serde_json::to_string(&cancel_cmd) {
                let _ = stream.write_all(line.as_bytes());
                let _ = stream.write_all(b"\n");
                let _ = stream.flush();
            }
        }
        // Give the Python worker a brief window to abort cleanly and unlink .part files
        // before shutting down the socket if it is blocked inside native C/CUDA code.
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(350));
            let still_cancelled = !lock_unpoisoned(&ANALYZER).cancelled.is_empty();
            if still_cancelled {
                let _ = stream.shutdown(Shutdown::Both);
            }
        });
    }

    Ok(affected.len())
}

/// Clear previous error/cancelled state and re-enqueue the targeted song(s) for analysis.
pub fn retry_analysis(target: SongTarget) -> Result<usize, String> {
    let hashes = resolve_target(target, library_db::iter_file_hashes_filtered_not_analyzed)?;
    for hash in &hashes {
        remove_from_queue(hash);
        lock_unpoisoned(&ANALYZER).cancelled.remove(hash);
        lock_unpoisoned(&ANALYSIS_PROGRESS).remove(hash);
    }
    Ok(enqueue_hashes(hashes, false))
}

pub fn shutdown_server() {
    // `ServerProcess::drop` kills the child on every platform, which the old
    // Unix-only `kill` shell-out could not do on Windows.
    let Ok(mut guard) = ANALYZER_SERVER.try_lock() else {
        warn!("[analyzer] Server busy during shutdown; child will exit with the app");
        return;
    };
    if let Some(pid) = guard.take().map(|server| server.child.id()) {
        info!("[analyzer] Stopped server (pid={pid})");
    }
}

fn delete_cache_one(file_hash: &str) -> bool {
    if is_usdx_song(file_hash) {
        return false;
    }
    let cache = CacheDir::new();
    cache.delete_song_cache(file_hash);
    update_song_analyzed(file_hash, false, None, None, None, None);
    true
}

pub fn delete_cache(target: SongTarget) -> Result<usize, String> {
    run_for_target(
        target,
        library_db::iter_file_hashes_filtered_full_reanalyzable,
        |hash| Ok(delete_cache_one(hash)),
    )
}

fn reanalyze_transcript_one(file_hash: &str, language: Option<String>) -> bool {
    if is_usdx_song(file_hash) {
        return false;
    }

    if let Some(lang) = language
        && !lang.is_empty()
    {
        let mut config = AppConfig::load();
        config.set_language_override(file_hash.to_string(), lang);
        config.save();
    }
    reanalyze(file_hash, false);
    true
}

pub fn reanalyze_transcript(target: SongTarget, language: Option<String>) -> Result<usize, String> {
    run_for_target(
        target,
        library_db::iter_file_hashes_filtered_realignable,
        |hash| Ok(reanalyze_transcript_one(hash, language.clone())),
    )
}

fn reanalyze_full_one(file_hash: &str) -> bool {
    if is_usdx_song(file_hash) {
        return false;
    }

    reanalyze(file_hash, true);
    true
}

pub fn reanalyze_full(target: SongTarget) -> Result<usize, String> {
    run_for_target(
        target,
        library_db::iter_file_hashes_filtered_full_reanalyzable,
        |hash| Ok(reanalyze_full_one(hash)),
    )
}

fn realign_one(file_hash: &str, language: Option<String>) -> bool {
    if is_usdx_song(file_hash) {
        return false;
    }

    if let Some(lang) = language.as_ref().filter(|lang| !lang.is_empty()) {
        let mut config = AppConfig::load();
        config.set_language_override(file_hash.to_string(), lang.clone());
        config.save();
    }

    let cache = CacheDir::new();
    let previous_language = library_db::load_song_by_hash(file_hash)
        .ok()
        .flatten()
        .and_then(|song| song.language);
    materialize_lyrics_from_transcript(&cache, file_hash);
    let _ = std::fs::remove_file(cache.transcript_path(file_hash));
    cache.delete_transcript_variants(file_hash);
    update_song_analyzed(
        file_hash,
        false,
        language.or(previous_language),
        None,
        None,
        None,
    );
    enqueue_one(file_hash);
    true
}

pub fn realign(target: SongTarget, language: Option<String>) -> Result<usize, String> {
    run_for_target(
        target,
        library_db::iter_file_hashes_filtered_realignable,
        |hash| Ok(realign_one(hash, language.clone())),
    )
}

fn reanalyze_force_transcribe_one(file_hash: &str) -> bool {
    if is_usdx_song(file_hash) {
        return false;
    }

    lock_unpoisoned(&FORCE_TRANSCRIBE).insert(file_hash.to_string());

    reanalyze(file_hash, false);
    true
}

pub fn reanalyze_force_transcribe(target: SongTarget) -> Result<usize, String> {
    run_for_target(
        target,
        library_db::iter_file_hashes_filtered_realignable,
        |hash| Ok(reanalyze_force_transcribe_one(hash)),
    )
}

// Refresh metadata such as artist and cover art without touching analysis-derived fields.
fn refresh_metadata_one(file_hash: &str, cache: &CacheDir) -> Result<bool, String> {
    let Some(mut song) = library_db::load_song_by_hash(file_hash).map_err(|e| e.to_string())?
    else {
        return Ok(false);
    };
    if song.usdx.is_some() || crate::playback::song_is_nge(&song) {
        return Ok(false);
    }
    let source = source_for_song(&song).map_err(|e| e.to_string())?;
    source
        .refresh_metadata(&mut song, cache)
        .map_err(|e| e.to_string())?;
    library_db::update_song_fields(file_hash, &song).map_err(|e| e.to_string())?;
    Ok(true)
}

pub fn refresh_metadata(target: SongTarget) -> Result<usize, String> {
    let cache = CacheDir::new();
    run_for_target(
        target,
        library_db::iter_file_hashes_filtered_refreshable,
        |hash| refresh_metadata_one(hash, &cache),
    )
}

fn reanalyze(file_hash: &str, full: bool) {
    let cache = CacheDir::new();
    if full {
        cache.delete_song_cache(file_hash);
    } else {
        let _ = std::fs::remove_file(cache.transcript_path(file_hash));
        cache.delete_transcript_variants(file_hash);
        let _ = std::fs::remove_file(cache.lyrics_path(file_hash));
    }
    update_song_analyzed(file_hash, false, None, None, None, None);
    enqueue_one(file_hash);
}

fn materialize_lyrics_from_transcript(cache: &CacheDir, file_hash: &str) {
    if cache.lyrics_path(file_hash).is_file() {
        return;
    }

    let transcript_path = cache.transcript_path(file_hash);
    let Ok(data) = std::fs::read_to_string(&transcript_path) else {
        return;
    };

    #[derive(Deserialize)]
    struct Segment {
        #[serde(default)]
        text: String,
    }

    #[derive(Deserialize)]
    struct TranscriptShape {
        #[serde(default)]
        segments: Vec<Segment>,
    }

    let Ok(parsed) = serde_json::from_str::<TranscriptShape>(&data) else {
        return;
    };

    let lines: Vec<String> = parsed
        .segments
        .into_iter()
        .map(|s| s.text.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    if lines.is_empty() {
        return;
    }

    if let Err(e) = write_lyrics_file(cache, file_hash, &lines) {
        warn!("[analyzer] Failed to materialize lyrics from transcript for {file_hash}: {e}");
    }
}

// ─── Worker ──────────────────────────────────────────────────────────

fn spawn_worker() {
    std::thread::spawn(|| {
        let cache = CacheDir::new();

        loop {
            let file_hash = {
                let mut state = lock_unpoisoned(&ANALYZER);
                match state.queue.pop_front() {
                    Some(hash) => {
                        state.active_hash = Some(hash.clone());
                        hash
                    }
                    None => {
                        state.worker_running = false;
                        state.active_hash = None;
                        return;
                    }
                }
            };

            process_song(&file_hash, &cache);

            let mut state = lock_unpoisoned(&ANALYZER);
            state.active_hash = None;
        }
    });
}

fn process_song(initial_hash: &str, cache: &CacheDir) {
    let Some(song) = library_db::load_song_by_hash(initial_hash).ok().flatten() else {
        if !discard_cancelled_job(initial_hash, initial_hash) {
            warn!("[analyzer] Song with hash {initial_hash} not found in store, skipping");
        }
        return;
    };

    let (song, local_path, file_hash_owned) = match prepare_audio_for_analysis(&song, cache) {
        Ok(out) => out,
        Err(e) => {
            if !discard_cancelled_job(initial_hash, initial_hash) {
                warn!("[analyzer] Failed to prepare audio for analysis: {e}");
                let err_msg = format!("audio prep failed: {e}");
                update_queue_status(initial_hash, QueuedStatus::Failed(err_msg.clone()));
                let prev = previous_progress_snapshot(initial_hash);
                publish_progress_snapshot(AnalysisProgressSnapshot::failed(
                    initial_hash,
                    err_msg,
                    Some("initializing".to_string()),
                    None,
                    prev.as_ref(),
                ));
            }
            return;
        }
    };
    let file_hash = file_hash_owned.as_str();

    if discard_cancelled_job(initial_hash, file_hash) {
        return;
    }

    info!(
        "[analyzer] Starting analysis: {} (hash={})",
        local_path.display(),
        file_hash
    );

    update_queue_status(file_hash, QueuedStatus::Analyzing(0));
    publish_progress_snapshot(AnalysisProgressSnapshot::running_initial(file_hash));

    // Stems-only: keep the LRC-provided transcript and just separate stems.
    // The intent may have been keyed by the pre-rekey hash for remote songs.
    let stems_only = {
        let mut set = lock_unpoisoned(&STEMS_ONLY);
        set.remove(file_hash) || set.remove(initial_hash)
    };
    if stems_only && file_hash != initial_hash {
        // Move the pre-written transcript to the rekeyed hash so the pass can
        // patch it in place.
        let _ = std::fs::rename(
            cache.transcript_path(initial_hash),
            cache.transcript_path(file_hash),
        );
    }

    let config = AppConfig::load();
    let skip_automatic_lyrics = stems_only || lock_unpoisoned(&FORCE_TRANSCRIBE).remove(file_hash);
    let lyrics_path = if skip_automatic_lyrics {
        None
    } else {
        fetch_automatic_lyrics(&song, cache)
    };

    let mut cmd_json = serde_json::json!({
        "type": "analyze",
        "audio_path": local_path.to_string_lossy(),
        "cache_path": cache.path.to_string_lossy(),
        "hash": file_hash,
        "model": config.whisper_model(),
        "beam_size": config.beam_size(),
        "batch_size": config.batch_size(),
        "separator": config.separator(),
        "backing_vocals_in_karaoke": config.backing_vocals_in_karaoke(),
        "rmvpe_pitch_enabled": config.rmvpe_pitch_enabled(),
        "engine": config.asr_engine(),
        "asr_verify_lyrics": config.asr_verify_lyrics(),
        "align_backend": config.align_backend(),
        "vocal_detection_threshold_pct": config.vocal_detection_threshold_pct(),
    });

    if stems_only {
        cmd_json["skip_transcription"] = serde_json::json!(true);
    }

    if let Some(ref lp) = lyrics_path {
        cmd_json["lyrics"] = serde_json::json!(lp.to_string_lossy());
    }
    let language_hint = config
        .language_override(file_hash)
        .map(str::to_string)
        .or_else(|| lyrics_path.as_ref().and_then(|_| song.language.clone()))
        .filter(|lang| {
            // "unknown"/empty is not a real language: passing it as a forced
            // alignment language crashes whisperx, so let the worker detect it.
            let normalized = lang.trim().to_ascii_lowercase();
            !normalized.is_empty() && normalized != "unknown" && normalized != "und"
        });
    if let Some(lang) = language_hint {
        cmd_json["language"] = serde_json::json!(lang);
    }

    if discard_cancelled_job(initial_hash, file_hash) {
        return;
    }

    let json_str = match serde_json::to_string(&cmd_json) {
        Ok(json) => json,
        Err(error) => {
            if !discard_cancelled_job(initial_hash, file_hash) {
                update_queue_status(file_hash, QueuedStatus::Failed(error.to_string()));
            }
            return;
        }
    };
    let mut retried = false;

    loop {
        let mut guard = lock_unpoisoned(&ANALYZER_SERVER);

        if let Err(e) = ensure_server(&mut guard) {
            if !discard_cancelled_job(initial_hash, file_hash) {
                warn!("[analyzer] Failed to start server: {e}");
                update_queue_status(file_hash, QueuedStatus::Failed(e.to_string()));
            }
            return;
        }

        if discard_cancelled_job(initial_hash, file_hash) {
            *guard = None;
            return;
        }

        let Some(server) = guard.as_mut() else {
            update_queue_status(
                file_hash,
                QueuedStatus::Failed("analyzer server unavailable".into()),
            );
            return;
        };
        match send_and_monitor(server, &json_str, Some(file_hash), Some(initial_hash)) {
            Ok(SongResult::Done) => {
                let mut state = lock_unpoisoned(&ANALYZER);
                let cancelled =
                    state.cancelled.remove(initial_hash) | state.cancelled.remove(file_hash);
                if cancelled {
                    drop(state);
                    remove_from_queue(initial_hash);
                    remove_from_queue(file_hash);
                    lock_unpoisoned(&FORCE_TRANSCRIBE).remove(initial_hash);
                    lock_unpoisoned(&FORCE_TRANSCRIBE).remove(file_hash);
                    lock_unpoisoned(&STEMS_ONLY).remove(initial_hash);
                    lock_unpoisoned(&STEMS_ONLY).remove(file_hash);
                    *guard = None;
                } else {
                    finalize_song(file_hash, cache);
                }
                return;
            }
            Ok(SongResult::Cancelled) => {
                let _ = discard_cancelled_job(initial_hash, file_hash);
                *guard = None;
                return;
            }
            Ok(SongResult::Oom { msg, error_stage, error_model }) => {
                warn!("[analyzer] CUDA OOM, killing server to free GPU memory");
                *guard = None;

                if !retried {
                    retried = true;
                    info!("[analyzer] Respawning server and retrying with clean GPU");
                    update_queue_status(file_hash, QueuedStatus::Analyzing(0));
                    publish_progress_snapshot(AnalysisProgressSnapshot::running_initial(file_hash));
                    continue;
                }
                update_queue_status(file_hash, QueuedStatus::Failed(msg.clone()));
                let prev = previous_progress_snapshot(file_hash);
                publish_progress_snapshot(AnalysisProgressSnapshot::failed(
                    file_hash,
                    msg,
                    error_stage,
                    error_model,
                    prev.as_ref(),
                ));
                return;
            }
            Ok(SongResult::Error { msg, error_stage, error_model }) => {
                update_queue_status(file_hash, QueuedStatus::Failed(msg.clone()));
                let prev = previous_progress_snapshot(file_hash);
                publish_progress_snapshot(AnalysisProgressSnapshot::failed(
                    file_hash,
                    msg,
                    error_stage,
                    error_model,
                    prev.as_ref(),
                ));
                return;
            }
            Err(e) => {
                if discard_cancelled_job(initial_hash, file_hash) {
                    *guard = None;
                    return;
                }

                warn!("[analyzer] Server crashed: {e}");
                *guard = None;

                if !retried {
                    retried = true;
                    info!("[analyzer] Respawning server and retrying");
                    update_queue_status(file_hash, QueuedStatus::Analyzing(0));
                    publish_progress_snapshot(AnalysisProgressSnapshot::running_initial(file_hash));
                    continue;
                }
                let err_msg = format!("Server crashed: {e}");
                update_queue_status(file_hash, QueuedStatus::Failed(err_msg.clone()));
                let prev = previous_progress_snapshot(file_hash);
                publish_progress_snapshot(AnalysisProgressSnapshot::failed(
                    file_hash,
                    err_msg,
                    None,
                    None,
                    prev.as_ref(),
                ));
                return;
            }
        }
    }
}

fn finalize_song(file_hash: &str, cache: &CacheDir) {
    if cache.transcript_exists(file_hash) {
        if let Err(err) = crate::playback::ensure_playable_source_video(file_hash) {
            warn!("[analyzer] Playable source-video conversion failed for {file_hash}: {err}");
        }
        let meta = read_transcript_meta(cache, file_hash);
        remove_from_queue(file_hash);
        update_song_analyzed(
            file_hash,
            true,
            meta.language,
            Some(meta.source),
            meta.key,
            Some(meta.tempo),
        );
        let prev = previous_progress_snapshot(file_hash);
        publish_progress_snapshot(AnalysisProgressSnapshot::completed(file_hash, prev.as_ref()));
        info!("[analyzer] Analysis complete for {file_hash}");
    } else {
        let err_msg = "Transcript file not found after analysis".to_string();
        update_queue_status(file_hash, QueuedStatus::Failed(err_msg.clone()));
        let prev = previous_progress_snapshot(file_hash);
        publish_progress_snapshot(AnalysisProgressSnapshot::failed(
            file_hash,
            err_msg,
            Some("finalizing".to_string()),
            None,
            prev.as_ref(),
        ));
    }
}

// ─── LRC (play-original) preparation ─────────────────────────────────

/// Prepare an LRC-provided song that plays over its original mix, without
/// routing it through the analysis status queue.
///
/// The analyzer-free work runs synchronously so the song is immediately
/// playable: materialize the audio, rekey remote rows to the content hash, and
/// mark the song ready (source=Lrc, no_stems). None of this touches the
/// analyzer server, so it never stalls behind a running analysis.
///
/// The musical key is then detected on a background thread (which contends on
/// the analyzer server) and patched in once it lands, so the key/tempo controls
/// unlock later without blocking playback.
pub(crate) fn prepare_lrc_no_stems(file_hash: &str) -> Result<(), NightingaleError> {
    let cache = CacheDir::new();
    let Some(song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return Err(NightingaleError::Other("Song not found".into()));
    };

    // Materialize the audio and, for remote sources, rekey the row to the
    // content hash so all downstream cache files follow the usual layout.
    let (mut song, local_path, real_hash) = prepare_audio_for_analysis(&song, &cache)?;
    let real_hash = real_hash.to_string();

    // A rekey moves the row — carry the transcript we wrote under the original
    // hash across so the key pass can patch it in place.
    if real_hash != file_hash {
        let _ = std::fs::rename(
            cache.transcript_path(file_hash),
            cache.transcript_path(&real_hash),
        );
    }

    // Mark ready right away (key still unknown) so playback over the original
    // mix is available immediately, before the key detection runs.
    song.is_analyzed = true;
    song.transcript_source = Some(TranscriptSource::Lrc);
    song.key = None;
    song.override_key = None;
    song.tempo = 1.0;
    song.key_offset = 0;
    song.no_stems = true;
    library_db::update_song_fields(&real_hash, &song)
        .map_err(|e| NightingaleError::Other(e.to_string()))?;
    let _ = crate::playback::ensure_playable_source_video(&real_hash);

    // Detect the key off-queue in the background; patch it onto the row once it
    // lands so the key/tempo shift controls unlock without blocking playback.
    std::thread::spawn(move || {
        let cache = CacheDir::new();
        if let Err(e) = run_key_pass(&cache, &local_path, &real_hash) {
            warn!("[analyzer] LRC key detection failed for {real_hash}: {e}");
            return;
        }
        let meta = read_transcript_meta(&cache, &real_hash);
        if let Some(mut updated) = library_db::load_song_by_hash(&real_hash).ok().flatten() {
            updated.key = meta.key;
            let _ = library_db::update_song_fields(&real_hash, &updated);
        }
        info!("[analyzer] LRC key detection complete for {real_hash}");
    });
    Ok(())
}

/// Run a key-only analysis pass (no transcription, no stem separation) against
/// the running analyzer server, keeping it off the status queue. On success the
/// detected key is patched into the existing transcript by the pipeline.
fn run_key_pass(
    cache: &CacheDir,
    local_path: &Path,
    file_hash: &str,
) -> Result<(), NightingaleError> {
    let config = AppConfig::load();
    let cmd_json = serde_json::json!({
        "type": "analyze",
        "audio_path": local_path.to_string_lossy(),
        "cache_path": cache.path.to_string_lossy(),
        "hash": file_hash,
        "model": config.whisper_model(),
        "beam_size": config.beam_size(),
        "batch_size": config.batch_size(),
        "separator": config.separator(),
        "engine": config.asr_engine(),
        "align_backend": config.align_backend(),
        "vocal_detection_threshold_pct": config.vocal_detection_threshold_pct(),
        // Key only: keep the provided LRC transcript and the original mix.
        "skip_transcription": true,
        "skip_separation": true,
    });
    let json_str = serde_json::to_string(&cmd_json)?;

    let mut retried = false;
    loop {
        let mut guard = lock_unpoisoned(&ANALYZER_SERVER);
        ensure_server(&mut guard)?;
        let server = guard
            .as_mut()
            .ok_or_else(|| NightingaleError::Other("analyzer server unavailable".into()))?;
        // `None` progress hash keeps this off the status pipe (no queue rows).
        match send_and_monitor(server, &json_str, None, None) {
            Ok(SongResult::Done) => return Ok(()),
            Ok(SongResult::Cancelled) => {
                return Err(NightingaleError::Other("key detection cancelled".into()));
            }
            Ok(SongResult::Oom { .. }) | Err(_) => {
                *guard = None;
                if !retried {
                    retried = true;
                    continue;
                }
                return Err(NightingaleError::Other("key detection failed".into()));
            }
            Ok(SongResult::Error { msg, .. }) => {
                return Err(NightingaleError::Other(msg));
            }
        }
    }
}

// ─── Audio materialization for non-local sources ─────────────────────

/// Make sure the song's audio is present on disk and the row is keyed by the
/// true Blake3 hash before analysis kicks off. For `LocalFile` songs this is a
/// no-op. For Jellyfin songs we download once into `cache/sources/<hash>.<ext>`
/// then rekey the DB row + analysis queue from the placeholder id-hash to the
/// content hash so all downstream cache files (`<hash>_instrumental.mp3` etc.)
/// follow the existing convention.
fn prepare_audio_for_analysis(
    song: &Song,
    cache: &CacheDir,
) -> Result<(Song, PathBuf, String), NightingaleError> {
    match &song.origin {
        SongOrigin::LocalFile | SongOrigin::OnlineVideo { .. } => {
            Ok((song.clone(), song.path.clone(), song.file_hash.clone()))
        }
        // Remote origins go through their owning source's `ensure_local_media`
        // and then get rekeyed to the true Blake3 hash.
        SongOrigin::Jellyfin { .. } | SongOrigin::Navidrome { .. } | SongOrigin::Plex { .. } => {
            let source = source_for_song(song)?;
            let downloaded_path = source.ensure_local_media(song, cache)?;

            let real_hash = compute_file_hash(&downloaded_path)?;
            if real_hash == song.file_hash {
                return Ok((song.clone(), downloaded_path, song.file_hash.clone()));
            }

            let ext = downloaded_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("bin");
            let new_source_path = remote_media_path(cache, source.id(), &real_hash, Some(ext));

            if new_source_path != downloaded_path {
                if let Some(parent) = new_source_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if new_source_path.is_file() {
                    let _ = std::fs::remove_file(&downloaded_path);
                } else {
                    std::fs::rename(&downloaded_path, &new_source_path)?;
                }
            }

            let mut updated = song.clone();
            updated.file_hash = real_hash.clone();
            updated.path = new_source_path.clone();

            library_db::rekey_song(&song.file_hash, &real_hash, &updated).map_err(|e| {
                NightingaleError::Other(format!("failed to rekey remote song: {e}"))
            })?;

            Ok((updated, new_source_path, real_hash))
        }
    }
}

// ─── Server communication ────────────────────────────────────────────

enum SongResult {
    Done,
    Cancelled,
    Oom {
        msg: String,
        error_stage: Option<String>,
        error_model: Option<String>,
    },
    Error {
        msg: String,
        error_stage: Option<String>,
        error_model: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerEvent {
    Progress {
        #[serde(default)]
        status: Option<String>,
        #[serde(default)]
        pct: Option<u32>,
        #[serde(default)]
        msg: String,
        #[serde(default)]
        stage: Option<String>,
        #[serde(default)]
        stage_label: Option<String>,
        #[serde(default)]
        stage_status: Option<String>,
        #[serde(default)]
        stage_pct: Option<f64>,
        #[serde(default)]
        indeterminate: bool,
        #[serde(default)]
        items_done: Option<u64>,
        #[serde(default)]
        items_total: Option<u64>,
        #[serde(default)]
        substage: Option<String>,
        #[serde(default)]
        model_id: Option<String>,
        #[serde(default)]
        model_name: Option<String>,
        #[serde(default)]
        downloaded_bytes: Option<u64>,
        #[serde(default)]
        total_bytes: Option<u64>,
        #[serde(default)]
        speed_bps: Option<f64>,
        #[serde(default)]
        eta_seconds: Option<f64>,
        #[serde(default)]
        started_at_ms: Option<u64>,
        #[serde(default)]
        updated_at_ms: Option<u64>,
        #[serde(default)]
        elapsed_ms: Option<u64>,
        #[serde(default)]
        heartbeat: bool,
        #[serde(default)]
        error: Option<String>,
        #[serde(default)]
        error_stage: Option<String>,
        #[serde(default)]
        error_model: Option<String>,
    },
    Done,
    Cancelled,
    Error {
        #[serde(default)]
        kind: Option<String>,
        #[serde(default)]
        msg: String,
        #[serde(default)]
        error_stage: Option<String>,
        #[serde(default)]
        error_model: Option<String>,
    },
    #[serde(other)]
    Unknown,
}

fn send_and_monitor(
    server: &mut ServerProcess,
    json_cmd: &str,
    progress_hash: Option<&str>,
    initial_hash: Option<&str>,
) -> Result<SongResult, NightingaleError> {
    server.writer.write_all(json_cmd.as_bytes())?;
    server.writer.write_all(b"\n")?;
    server.writer.flush()?;

    let mut line_buf = String::new();
    loop {
        if progress_hash.is_some_and(|hash| {
            let state = lock_unpoisoned(&ANALYZER);
            state.cancelled.contains(hash)
                || initial_hash.is_some_and(|initial| state.cancelled.contains(initial))
        }) {
            return Ok(SongResult::Cancelled);
        }

        line_buf.clear();
        let bytes = server.reader.read_line(&mut line_buf)?;

        if bytes == 0 {
            return Err("Server closed connection unexpectedly".into());
        }

        if progress_hash.is_some_and(|hash| {
            let state = lock_unpoisoned(&ANALYZER);
            state.cancelled.contains(hash)
                || initial_hash.is_some_and(|initial| state.cancelled.contains(initial))
        }) {
            return Ok(SongResult::Cancelled);
        }

        let line = line_buf.trim();
        if line.is_empty() {
            continue;
        }

        let event: ServerEvent = match serde_json::from_str(line) {
            Ok(ev) => ev,
            Err(e) => {
                warn!("[analyzer] Skipping unparseable event: {e}; line={line:?}");
                continue;
            }
        };

        match event {
            ServerEvent::Progress {
                status,
                pct,
                msg,
                stage,
                stage_label,
                stage_status,
                stage_pct,
                indeterminate,
                items_done,
                items_total,
                substage,
                model_id,
                model_name,
                downloaded_bytes,
                total_bytes,
                speed_bps,
                eta_seconds,
                started_at_ms,
                updated_at_ms,
                elapsed_ms,
                heartbeat,
                error,
                error_stage,
                error_model,
            } => {
                if !heartbeat && !msg.is_empty() {
                    match pct {
                        Some(p) => info!("[analyzer] progress {p}% {msg}"),
                        None => info!("[analyzer] progress (indeterminate) {msg}"),
                    }
                }
                if let Some(hash) = progress_hash {
                    if let Some(p) = pct {
                        update_queue_status(hash, QueuedStatus::Analyzing(p as usize));
                    }
                    let prev = previous_progress_snapshot(hash);
                    let now = updated_at_ms.unwrap_or_else(now_epoch_ms);
                    let resolved_started = started_at_ms
                        .or_else(|| prev.as_ref().and_then(|p| p.started_at_ms))
                        .or(Some(now));
                    let resolved_elapsed = elapsed_ms.unwrap_or_else(|| {
                        resolved_started
                            .map(|s| now.saturating_sub(s))
                            .unwrap_or(0)
                    });
                    let job_state = match status.as_deref() {
                        Some("queued") => AnalysisJobState::Queued,
                        Some("completed") => AnalysisJobState::Completed,
                        Some("failed") => AnalysisJobState::Failed,
                        Some("cancelled") => AnalysisJobState::Cancelled,
                        _ => AnalysisJobState::Running,
                    };
                    publish_progress_snapshot(AnalysisProgressSnapshot {
                        file_hash: hash.to_string(),
                        status: job_state,
                        overall_pct: pct,
                        stage,
                        stage_label,
                        stage_status,
                        stage_pct,
                        indeterminate,
                        items_done,
                        items_total,
                        substage,
                        model_id,
                        model_name,
                        downloaded_bytes,
                        total_bytes,
                        speed_bps,
                        eta_seconds,
                        message: msg,
                        started_at_ms: resolved_started,
                        updated_at_ms: now,
                        elapsed_ms: resolved_elapsed,
                        heartbeat,
                        error,
                        error_stage,
                        error_model,
                    });
                }
            }
            ServerEvent::Done => return Ok(SongResult::Done),
            ServerEvent::Cancelled => return Ok(SongResult::Cancelled),
            ServerEvent::Error {
                kind,
                msg,
                error_stage,
                error_model,
            } => {
                let msg = if msg.is_empty() {
                    "Unknown error".to_string()
                } else {
                    msg
                };
                if kind.as_deref() == Some("oom") {
                    return Ok(SongResult::Oom {
                        msg,
                        error_stage,
                        error_model,
                    });
                }
                return Ok(SongResult::Error {
                    msg,
                    error_stage,
                    error_model,
                });
            }
            ServerEvent::Unknown => {
                warn!("[analyzer] Ignoring unknown event: {line}");
            }
        }
    }
}


// ─── Miyoria pitch reference, scoring, and model management IPC ──────

/// Load the cached 50 Hz RMVPE pitch reference JSON for a song, if present.
/// Returns `Ok(None)` for older analyzed songs that predate RMVPE extraction.
pub fn load_pitch_reference(file_hash: &str) -> Result<Option<serde_json::Value>, String> {
    let cache = CacheDir::new();
    let path = cache.pitch_ref_path(file_hash);
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path)
        .map_err(|e| format!("Failed to read pitch reference: {e}"))?;
    let val: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("Failed to parse pitch reference JSON: {e}"))?;
    Ok(Some(val))
}

fn send_sync_command(cmd_json: &serde_json::Value) -> Result<serde_json::Value, String> {
    let json_str = serde_json::to_string(cmd_json)
        .map_err(|e| format!("Failed to serialize analyzer command: {e}"))?;
    let mut guard = lock_unpoisoned(&ANALYZER_SERVER);
    ensure_server(&mut guard).map_err(|e| e.to_string())?;
    let server = guard
        .as_mut()
        .ok_or_else(|| "Analyzer server unavailable".to_string())?;

    if let Err(e) = server
        .writer
        .write_all(json_str.as_bytes())
        .and_then(|()| server.writer.write_all(b"\n"))
        .and_then(|()| server.writer.flush())
    {
        *guard = None;
        return Err(format!("Failed to send command to analyzer server: {e}"));
    }

    let mut line_buf = String::new();
    loop {
        line_buf.clear();
        let bytes = match server.reader.read_line(&mut line_buf) {
            Ok(n) => n,
            Err(e) => {
                *guard = None;
                return Err(format!("Analyzer server read error: {e}"));
            }
        };
        if bytes == 0 {
            *guard = None;
            return Err("Analyzer server closed connection unexpectedly".to_string());
        }
        let line = line_buf.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        match ev.get("type").and_then(|v| v.as_str()) {
            Some("progress") => {
                if let Some(msg) = ev.get("msg").and_then(|v| v.as_str())
                    && !msg.is_empty()
                {
                    info!("[analyzer] {msg}");
                }
            }
            Some("result") => {
                return Ok(ev.get("data").cloned().unwrap_or(serde_json::Value::Null));
            }
            Some("done") => {
                return Ok(ev);
            }
            Some("error") => {
                let msg = ev
                    .get("msg")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Analyzer error")
                    .to_string();
                return Err(msg);
            }
            _ => {}
        }
    }
}

/// Score a full recorded vocal performance file against the song's RMVPE pitch
/// reference using the Python analyzer worker.
pub fn score_voice_recording(
    file_hash: &str,
    voice_path: &str,
    key_offset: i32,
) -> Result<serde_json::Value, String> {
    let cache = CacheDir::new();
    let ref_path = cache.pitch_ref_path(file_hash);
    if !ref_path.is_file() {
        return Err("Pitch reference not available for this song".to_string());
    }
    let cmd = serde_json::json!({
        "type": "score_voice",
        "voice_path": voice_path,
        "pitch_ref_path": ref_path.to_string_lossy(),
        "key_offset": key_offset,
    });
    send_sync_command(&cmd)
}

/// Score a short realtime microphone PCM chunk (`f32` mono samples) against the
/// song's 50 Hz RMVPE pitch reference.
pub fn score_voice_stream_chunk(
    file_hash: &str,
    pcm_f32: Vec<f32>,
    sample_rate: u32,
    start_sec: f64,
    key_offset: i32,
) -> Result<serde_json::Value, String> {
    let cache = CacheDir::new();
    let ref_path = cache.pitch_ref_path(file_hash);
    if !ref_path.is_file() {
        return Err("Pitch reference not available for this song".to_string());
    }
    let cmd = serde_json::json!({
        "type": "score_voice_chunk",
        "pcm_f32": pcm_f32,
        "sample_rate": sample_rate,
        "start_sec": start_sec,
        "pitch_ref_path": ref_path.to_string_lossy(),
        "key_offset": key_offset,
    });
    send_sync_command(&cmd)
}

/// Query installation & license status for all managed Miyoria pipeline models.
pub fn list_karaoke_models() -> Result<serde_json::Value, String> {
    let cmd = serde_json::json!({
        "type": "model_status",
        "models_dir": models_dir().to_string_lossy(),
    });
    send_sync_command(&cmd)
}

/// Trigger an on-demand download of a specific managed karaoke model.
pub fn download_karaoke_model(model_id: &str) -> Result<serde_json::Value, String> {
    let cmd = serde_json::json!({
        "type": "download_model",
        "model_id": model_id,
        "models_dir": models_dir().to_string_lossy(),
    });
    send_sync_command(&cmd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn server_event_deserializes_determinate_and_indeterminate_progress() {
        let determinate_json = r#"{
            "type": "progress",
            "status": "running",
            "pct": 37,
            "stage": "separation",
            "stage_label": "Vocal Separation",
            "stage_status": "running",
            "stage_pct": 50.0,
            "indeterminate": false,
            "substage": "downloading",
            "model_id": "bs_roformer_viperx",
            "model_name": "BS-RoFormer ViperX",
            "downloaded_bytes": 52428800,
            "total_bytes": 104857600,
            "speed_bps": 10485760.0,
            "eta_seconds": 5.0,
            "msg": "Downloading BS-RoFormer ViperX...",
            "started_at_ms": 1700000000000,
            "updated_at_ms": 1700000005000,
            "elapsed_ms": 5000,
            "heartbeat": false
        }"#;
        let parsed: ServerEvent = serde_json::from_str(determinate_json).expect("determinate parse");
        match parsed {
            ServerEvent::Progress {
                pct,
                stage,
                substage,
                model_name,
                downloaded_bytes,
                total_bytes,
                speed_bps,
                eta_seconds,
                indeterminate,
                ..
            } => {
                assert_eq!(pct, Some(37));
                assert_eq!(stage.as_deref(), Some("separation"));
                assert_eq!(substage.as_deref(), Some("downloading"));
                assert_eq!(model_name.as_deref(), Some("BS-RoFormer ViperX"));
                assert_eq!(downloaded_bytes, Some(52_428_800));
                assert_eq!(total_bytes, Some(104_857_600));
                assert_eq!(speed_bps, Some(10_485_760.0));
                assert_eq!(eta_seconds, Some(5.0));
                assert!(!indeterminate);
            }
            other => panic!("expected Progress, got {other:?}"),
        }

        let indeterminate_json = r#"{
            "type": "progress",
            "pct": null,
            "stage": "separation",
            "substage": "downloading",
            "indeterminate": true,
            "downloaded_bytes": 4096,
            "total_bytes": null,
            "msg": "Downloading...",
            "heartbeat": true
        }"#;
        let parsed2: ServerEvent =
            serde_json::from_str(indeterminate_json).expect("indeterminate parse");
        match parsed2 {
            ServerEvent::Progress {
                pct,
                total_bytes,
                indeterminate,
                heartbeat,
                ..
            } => {
                assert_eq!(pct, None);
                assert_eq!(total_bytes, None);
                assert!(indeterminate);
                assert!(heartbeat);
            }
            other => panic!("expected Progress, got {other:?}"),
        }
    }

    #[test]
    fn server_event_deserializes_terminal_cancelled_and_error_with_context() {
        let cancelled: ServerEvent =
            serde_json::from_str(r#"{"type":"cancelled","msg":"Analysis cancelled"}"#)
                .expect("cancelled parse");
        assert!(matches!(cancelled, ServerEvent::Cancelled { .. }));

        let failed: ServerEvent = serde_json::from_str(
            r#"{"type":"error","msg":"SHA-256 mismatch","error_stage":"separation","error_model":"BS-RoFormer"}"#,
        )
        .expect("error parse");
        match failed {
            ServerEvent::Error {
                msg,
                error_stage,
                error_model,
                ..
            } => {
                assert_eq!(msg, "SHA-256 mismatch");
                assert_eq!(error_stage.as_deref(), Some("separation"));
                assert_eq!(error_model.as_deref(), Some("BS-RoFormer"));
            }
            other => panic!("expected Error, got {other:?}"),
        }
    }

    #[test]
    fn progress_store_tracks_lifecycle_and_notifies_listener() {
        let hash = "unit_test_progress_hash_1";
        let captured: Arc<Mutex<Vec<AnalysisProgressSnapshot>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = Arc::clone(&captured);
        register_analysis_progress_listener(move |snap| {
            captured_clone.lock().unwrap().push(snap.clone());
        });

        let running = AnalysisProgressSnapshot::running_initial(hash);
        assert_eq!(running.status, AnalysisJobState::Running);
        assert!(running.indeterminate);
        assert_eq!(running.overall_pct, None);
        publish_progress_snapshot(running.clone());

        let stored = get_analysis_progress();
        assert_eq!(stored.get(hash).map(|s| s.status), Some(AnalysisJobState::Running));

        let failed = AnalysisProgressSnapshot::failed(
            hash,
            "Network timeout".to_string(),
            Some("pitch".to_string()),
            Some("RMVPE".to_string()),
            Some(&running),
        );
        assert_eq!(failed.status, AnalysisJobState::Failed);
        assert_eq!(failed.error.as_deref(), Some("Network timeout"));
        assert_eq!(failed.error_stage.as_deref(), Some("pitch"));
        assert_eq!(failed.error_model.as_deref(), Some("RMVPE"));
        publish_progress_snapshot(failed);

        let completed = AnalysisProgressSnapshot::completed(hash, Some(&running));
        assert_eq!(completed.status, AnalysisJobState::Completed);
        assert_eq!(completed.overall_pct, Some(100));
        assert_eq!(completed.error, None);
        publish_progress_snapshot(completed);

        let received = captured.lock().unwrap();
        assert!(received.iter().any(|s| s.file_hash == hash && s.status == AnalysisJobState::Running));
        assert!(received.iter().any(|s| s.file_hash == hash && s.status == AnalysisJobState::Failed));
        assert!(received.iter().any(|s| s.file_hash == hash && s.status == AnalysisJobState::Completed));
    }
}
