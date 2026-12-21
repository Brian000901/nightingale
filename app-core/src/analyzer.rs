use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, Once, PoisonError};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::{info, warn};
use ts_rs::TS;

use crate::cache::{CacheDir, models_dir};
use crate::analysis_diagnostics::Trace;
use crate::config::AppConfig;
use crate::error::NightingaleError;
use crate::library_db;
use crate::library_model::{LibraryMenuFilters, SongTarget};
use crate::lyrics::{AutomaticLyrics, fetch_automatic_lyrics, write_lyrics_file, write_song_json_atomic};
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

#[derive(Debug, Clone, Serialize, Deserialize, Default, TS)]
#[ts(export)]
pub struct AnalysisQueue {
    pub entries: HashMap<String, QueuedStatus>,
    #[serde(default)]
    pub live: HashMap<String, AnalysisLive>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct AnalysisLive {
    pub provider: Option<String>,
    pub phase: Option<String>,
}

static LIVE: LazyLock<Mutex<HashMap<String, AnalysisLive>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn live_update(hash: &str, update: impl FnOnce(&mut AnalysisLive)) {
    update(lock_unpoisoned(&LIVE).entry(hash.to_owned()).or_default());
}

fn set_live_provider(hash: &str, path: Option<&Path>) {
    let provider = path.and_then(|path| std::fs::read(path).ok())
        .and_then(|data| serde_json::from_slice::<serde_json::Value>(&data).ok())
        .and_then(|value| value["lyrics_provider"].as_str().map(str::to_owned));
    live_update(hash, |live| { live.provider = provider; });
}

fn observe_live(hash: &str, event: &serde_json::Value) {
    let category = event["category"].as_str().unwrap_or_default();
    let name = event["name"].as_str().unwrap_or_default();
    let outcome = event["outcome"].as_str().unwrap_or_default();
    let provider = event["data"]["provider"].as_str().map(str::to_owned);
    live_update(hash, |live| {
        if category == "asr" && name == "transcription" && outcome == "started" {
            live.provider = None;
            live.phase = Some("transcribing".into());
        } else if category == "lyrics" {
            if matches!(outcome, "rejected" | "fallback") && matches!(name, "candidate" | "remix" | "short_edit") {
                live.provider = None;
            } else if matches!(outcome, "checking" | "accepted" | "accepted_for_alignment" | "started") && provider.is_some() {
                live.provider = provider;
            }
            if outcome == "checking" || name == "caption_language" {
                live.phase = Some("checking".into());
            }
        }
    });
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
        let live = lock_unpoisoned(&LIVE).iter().filter(|(hash, _)| matches!(entries.get(*hash), Some(QueuedStatus::Analyzing(_))))
            .map(|(hash, status)| (hash.clone(), status.clone())).collect();
        Self { entries, live }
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

fn spawn_server(cancel: Option<&AtomicBool>) -> Result<ServerProcess, NightingaleError> {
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
    // Drain stderr during imports, and bound the pipe handshake itself (the
    // TCP timeout only applies after Python has announced its port).
    if let Some(stderr) = child.stderr.take() {
        drain_lines_to_log(BufReader::new(stderr), "stderr");
    }
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let reader = match std::thread::Builder::new().name("analyzer-handshake".into()).spawn(move || {
        let mut reader = BufReader::new(stdout);
        let result = read_ready_handshake(&mut reader);
        let _ = tx.send((result, reader));
    }) {
        Ok(reader) => reader,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error.into());
        }
    };
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let received = loop {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) || Instant::now() >= deadline {
            break Err(NightingaleError::Other("Analyzer initialization cancelled or timed out".into()));
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok((result, reader)) => break result.map(|handshake| (handshake, reader)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => break Err(NightingaleError::Other("Analyzer handshake reader exited".into())),
        }
    };
    let (handshake, stdout_reader) = match received {
        Ok(pair) => pair,
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
            return Err(error);
        }
    };
    let _ = reader.join();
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
    cancel: Option<&AtomicBool>,
) -> Result<(), NightingaleError> {
    spawn_idle_watchdog();
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(NightingaleError::Other("Analyzer initialization cancelled".into()));
    }
    if guard.is_some() {
        return Ok(());
    }
    let server = spawn_server(cancel)?;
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
    playback_requests: HashSet<String>,
    active_hash: Option<String>,
    active_cancel: Option<Arc<AtomicBool>>,
    cancelled: HashSet<String>,
    worker_running: bool,
}

impl AnalyzerState {
    fn pop_next(&mut self) -> Option<String> {
        let next = self
            .queue
            .iter()
            .position(|hash| self.playback_requests.contains(hash))
            .unwrap_or(0);
        let hash = self.queue.remove(next)?;
        self.playback_requests.remove(&hash);
        Some(hash)
    }
}

static ANALYZER: LazyLock<Mutex<AnalyzerState>> = LazyLock::new(|| {
    Mutex::new(AnalyzerState {
        queue: VecDeque::new(),
        playback_requests: HashSet::new(),
        active_hash: None,
        active_cancel: None,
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
    lock_unpoisoned(&LIVE).remove(file_hash);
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
        // Mirror original-media playback and its lyric diagnostic from the
        // transcript so playback and the library status use the same result.
        let meta = read_transcript_meta(&CacheDir::new(), file_hash);
        song.no_stems = meta.no_stems;
        song.lyrics_error = meta.lyrics_error;
        song.lyrics_provider = meta.lyrics_provider;
    } else {
        song.key = None;
        song.override_key = None;
        song.tempo = 1.0;
        song.key_offset = 0;
        song.no_stems = false;
        song.lyrics_error = None;
        song.lyrics_provider = None;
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

fn enqueue_hashes(mut hashes: Vec<String>, skip_persisted: bool, playback_request: bool) -> usize {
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
        if state.active_hash.as_deref() == Some(&file_hash) {
            continue;
        }
        if playback_request {
            state.playback_requests.insert(file_hash.clone());
        }
        if !state.queue.iter().any(|hash| hash == &file_hash) {
            state.queue.push_back(file_hash.clone());
            newly_queued.push(file_hash);
        }
    }

    let should_start = !state.worker_running && !state.queue.is_empty();
    if should_start {
        state.worker_running = true;
    }
    for hash in &newly_queued {
        let _ = library_db::analysis_queue_upsert_row(hash, "queued", None, None);
    }
    drop(state);

    if should_start {
        spawn_worker();
    }

    newly_queued.len()
}

pub(crate) fn enqueue_one(file_hash: &str) {
    enqueue_hashes(vec![file_hash.to_string()], false, false);
}

/// Let a live song request run before queued background library analysis.
/// The current GPU job keeps running and live requests retain their FIFO order.
pub fn enqueue_playback_request(file_hash: &str) {
    enqueue_hashes(vec![file_hash.to_string()], false, true);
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
    Ok(enqueue_hashes(hashes, skip_persisted, false))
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
        state.playback_requests.remove(&hash);
        let persisted_analyzing = matches!(
            persisted.entries.get(&hash),
            Some(QueuedStatus::Analyzing(_))
        );
        if active || persisted_analyzing {
            state.cancelled.insert(hash.clone());
            if active && let Some(cancel) = &state.active_cancel { cancel.store(true, Ordering::Relaxed); }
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
    }

    if interrupt && let Some(stream) = lock_unpoisoned(&SERVER_INTERRUPT).as_ref() {
        let _ = stream.shutdown(Shutdown::Both);
    }

    Ok(affected.len())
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
    with_idle_song(file_hash, || {
        let cache = CacheDir::new();
        cache.delete_song_cache(file_hash);
        let _ = std::fs::remove_file(cache.analysis_diagnostics_path(file_hash));
        update_song_analyzed(file_hash, false, None, None, None, None);
    }).is_some()
}

pub fn delete_cache(target: SongTarget) -> Result<usize, String> {
    run_for_target(
        target,
        library_db::iter_file_hashes_filtered_full_reanalyzable,
        |hash| Ok(delete_cache_one(hash)),
    )
}

fn reanalyze_transcript_one(file_hash: &str, language: Option<String>) -> bool {
    if is_usdx_song(file_hash) { return false; }
    reanalyze(file_hash, false, false, language)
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

    reanalyze(file_hash, true, false, None)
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

    let changed = with_idle_song(file_hash, || {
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
    }).is_some();
    if changed { enqueue_one(file_hash); }
    changed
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

    reanalyze(file_hash, false, true, None)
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

fn reanalyze(file_hash: &str, full: bool, force: bool, language: Option<String>) -> bool {
    let changed = with_idle_song(file_hash, || {
        if let Some(lang) = language.filter(|lang| !lang.is_empty()) {
            let mut config = AppConfig::load();
            config.set_language_override(file_hash.to_string(), lang);
            config.save();
        }
        if force { lock_unpoisoned(&FORCE_TRANSCRIBE).insert(file_hash.to_string()); }
        let cache = CacheDir::new();
        if full {
            cache.delete_song_cache(file_hash);
        } else {
            let _ = std::fs::remove_file(cache.transcript_path(file_hash));
            cache.delete_transcript_variants(file_hash);
            let _ = std::fs::remove_file(cache.lyrics_path(file_hash));
        }
        update_song_analyzed(file_hash, false, None, None, None, None);
    }).is_some();
    if changed { enqueue_one(file_hash); }
    changed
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
            let (file_hash, cancel) = {
                let mut state = lock_unpoisoned(&ANALYZER);
                match state.pop_next() {
                    Some(hash) => {
                        state.active_hash = Some(hash.clone());
                        let cancel = Arc::new(AtomicBool::new(false));
                        state.active_cancel = Some(cancel.clone());
                        (hash, cancel)
                    }
                    None => {
                        state.worker_running = false;
                        state.active_hash = None;
                        state.active_cancel = None;
                        return;
                    }
                }
            };

            process_song(&file_hash, &cache, &cancel);

            let mut state = lock_unpoisoned(&ANALYZER);
            state.active_hash = None;
            state.active_cancel = None;
        }
    });
}

fn process_song(initial_hash: &str, cache: &CacheDir, cancel: &Arc<AtomicBool>) {
    let trace = Trace::new();
    let mut result_hash = initial_hash.to_owned();
    let mut completed = false;
    process_song_inner(initial_hash, cache, &trace, &mut result_hash, &mut completed, cancel);
    let queue = AnalysisQueue::load();
    let failure = match queue.entries.get(&result_hash) {
        Some(QueuedStatus::Failed(message)) => Some(message.as_str()),
        _ => None,
    };
    if let Ok(Some(song)) = library_db::load_song_by_hash(&result_hash) {
        let status = if failure.is_some() { "failed" }
            else if !completed { "cancelled" }
            else if song.lyrics_error.is_some() { "ready_without_lyrics" }
            else if song.no_stems && song.transcript_source == Some(TranscriptSource::Generated) { "ready_instrumental" }
            else { "ready" };
        trace.save(cache, &song, status, failure.or_else(|| completed.then_some(song.lyrics_error.as_deref()).flatten()));
    }
    lock_unpoisoned(&LIVE).remove(initial_hash);
    lock_unpoisoned(&LIVE).remove(&result_hash);
}

fn process_song_inner(initial_hash: &str, cache: &CacheDir, trace: &Trace, result_hash: &mut String, completed: &mut bool, cancel: &Arc<AtomicBool>) {
    let started = Instant::now();
    let Some(song) = library_db::load_song_by_hash(initial_hash).ok().flatten() else {
        if !discard_cancelled_job(initial_hash, initial_hash) {
            warn!("[analyzer] Song with hash {initial_hash} not found in store, skipping");
        }
        return;
    };

    update_queue_status(initial_hash, QueuedStatus::Analyzing(0));
    let prepare_started = Instant::now();
    let (song, local_path, file_hash_owned) = match prepare_audio_for_analysis(&song, cache) {
        Ok(out) => out,
        Err(e) => {
            trace.event("stage", "audio_preparation", "failed", serde_json::json!({"seconds": prepare_started.elapsed().as_secs_f64(), "reason": e.to_string()}));
            if !discard_cancelled_job(initial_hash, initial_hash) {
                warn!("[analyzer] Failed to prepare audio for analysis: {e}");
                update_queue_status(
                    initial_hash,
                    QueuedStatus::Failed(format!("audio prep failed: {e}")),
                );
            }
            return;
        }
    };
    let file_hash = file_hash_owned.as_str();
    *result_hash = file_hash_owned.clone();
    if file_hash != initial_hash {
        let mut state = lock_unpoisoned(&ANALYZER);
        if state.active_hash.as_deref() == Some(initial_hash) { state.active_hash = Some(file_hash_owned.clone()); }
    }
    trace.event("stage", "audio_preparation", "completed", serde_json::json!({"seconds": prepare_started.elapsed().as_secs_f64(), "rekeyed": file_hash != initial_hash}));

    if discard_cancelled_job(initial_hash, file_hash) {
        return;
    }

    info!(
        "[analyzer] Starting analysis: {} (hash={})",
        local_path.display(),
        file_hash
    );

    update_queue_status(file_hash, QueuedStatus::Analyzing(0));

    // Stems-only: keep the LRC-provided transcript and just separate stems.
    // The intent may have been keyed by the pre-rekey hash for remote songs.
    let stems_only = {
        let mut set = lock_unpoisoned(&STEMS_ONLY);
        set.remove(file_hash) | set.remove(initial_hash)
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
    let force_transcribe = {
        let mut force = lock_unpoisoned(&FORCE_TRANSCRIBE);
        force.remove(file_hash) | force.remove(initial_hash)
    };
    let skip_automatic_lyrics = stems_only || force_transcribe;
    // Initialization imports Python modules and establishes the IPC connection;
    // no analysis/model inference is sent until the provider decision is known.
    let (automatic, pending_short_edit, startup) = std::thread::scope(|scope| {
        let initializer = scope.spawn(|| {
            let lock_started = Instant::now();
            let mut guard = lock_unpoisoned(&ANALYZER_SERVER);
            let lock_wait = lock_started.elapsed().as_secs_f64();
            let cold = guard.is_none();
            let started_at = trace.elapsed();
            let started = Instant::now();
            let result = ensure_server(&mut guard, Some(cancel));
            let ended_at = trace.elapsed();
            trace.event("stage", "analyzer_initialization", if result.is_ok() { "completed" } else { "failed" }, serde_json::json!({"seconds": started.elapsed().as_secs_f64(), "lock_wait_seconds": lock_wait, "cold": cold, "background": true}));
            (result, started_at, ended_at)
        });
        let lyrics_start_at = trace.elapsed();
        let lyrics_started = Instant::now();
        let automatic = if skip_automatic_lyrics {
            trace.event("lyrics", "lookup", "skipped", serde_json::json!({"reason": if stems_only { "Provided transcript" } else { "Force transcription" }}));
            None
        } else {
            update_queue_status(file_hash, QueuedStatus::Analyzing(1));
            fetch_automatic_lyrics(&song, cache, None, trace, cancel)
        };
        let lyrics_end_at = trace.elapsed();
        trace.event("stage", "lyrics_lookup", if skip_automatic_lyrics { "skipped" } else if cancel.load(Ordering::Relaxed) { "cancelled" } else { "completed" }, serde_json::json!({"seconds": lyrics_started.elapsed().as_secs_f64()}));
        let (automatic, pending) = match automatic {
            Some(AutomaticLyrics::ShortEdit(search)) if !cancel.load(Ordering::Relaxed) => (None, search.start(cache, trace)),
            other => (other, None),
        };
        let wait = Instant::now();
        let (startup, init_start, init_end) = initializer.join().unwrap_or_else(|_| (Err(NightingaleError::Other("Analyzer initialization worker panicked".into())), 0.0, 0.0));
        let overlap = if skip_automatic_lyrics { 0.0 } else { (init_end.min(lyrics_end_at) - init_start.max(lyrics_start_at)).max(0.0) };
        trace.event("stage", "analyzer_initialization_wait", "completed", serde_json::json!({"seconds": wait.elapsed().as_secs_f64(), "timing_kind": "wait", "lookup_overlap_seconds": overlap}));
        (automatic, pending, startup)
    });
    if discard_cancelled_job(initial_hash, file_hash) {
        *lock_unpoisoned(&ANALYZER_SERVER) = None;
        return;
    }
    if let Err(error) = startup {
        update_queue_status(file_hash, QueuedStatus::Failed(error.to_string()));
        return;
    }
    let (lyrics_path, instrumental) = match automatic {
        Some(AutomaticLyrics::ShortEdit(_)) => (None, false),
        Some(AutomaticLyrics::Lyrics(path)) => (Some(path), false),
        Some(AutomaticLyrics::Instrumental) => {
            // Keep an empty transcript in the usual format. The key-only
            // Python pass stamps the key/tempo without loading any stem/ASR model.
            let result = write_song_json_atomic(cache, &cache.transcript_path(file_hash),
                &serde_json::json!({"language": "unknown", "source": "generated", "segments": [], "no_stems": true}));
            if let Err(error) = result {
                update_queue_status(file_hash, QueuedStatus::Failed(error.to_string()));
                return;
            }
            (None, true)
        }
        None => (None, false),
    };

    set_live_provider(file_hash, lyrics_path.as_deref());
    let mut cmd_json = serde_json::json!({
        "type": "analyze",
        "audio_path": local_path.to_string_lossy(),
        "cache_path": cache.path.to_string_lossy(),
        "hash": file_hash,
        "song_title": song.title,
        "separator": config.separator(),
        "align_backend": config.align_backend(),
        "vocal_detection_threshold_pct": config.vocal_detection_threshold_pct(),
        "detect_instrumental": !force_transcribe,
        "caption_fallback": true,
    });

    if stems_only || instrumental {
        cmd_json["skip_transcription"] = serde_json::json!(true);
    }
    if instrumental {
        cmd_json["skip_separation"] = serde_json::json!(true);
    }

    if let Some(ref lp) = lyrics_path {
        cmd_json["lyrics"] = serde_json::json!(lp.to_string_lossy());
    }
    if let Some(ref pending) = pending_short_edit {
        cmd_json["short_edit_references"] = serde_json::json!(pending.path.to_string_lossy());
        cmd_json["short_edit_lyrics_output"] = serde_json::json!(cache.lyrics_path(file_hash).to_string_lossy());
    }
    // A saved automatic detection is output, not a user override.
    // Re-evaluate it on realignment instead of forcing a stale language.
    let language_hint = config
        .language_override(file_hash)
        .map(str::to_string)
        .filter(|lang| {
            // "unknown"/empty is not a real language: passing it as a forced
            // alignment language has no acoustic model, so let the worker detect it.
            let normalized = lang.trim().to_ascii_lowercase();
            !normalized.is_empty() && normalized != "unknown" && normalized != "und" && normalized != "auto"
        });
    trace.event("general", "configuration", "configured", serde_json::json!({"language_override": language_hint, "force_transcribe": force_transcribe, "stems_only": stems_only, "separator": config.separator(), "align_backend": config.align_backend()}));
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
    // Keep any alternate lyric reference directory alive until the worker
    // finishes. A rejected CC track triggers this lookup only once per song.
    let mut pending_caption_fallback = None;
    let mut caption_fallback = |language: Option<&str>| {
        info!(?language, "[analyzer] Searching lyrics after caption language mismatch");
        live_update(file_hash, |live| { live.provider = None; live.phase = Some("fetchingLyrics".into()); });
        update_queue_status(file_hash, QueuedStatus::Analyzing(1));
        let lookup_started = Instant::now();
        let result = fetch_automatic_lyrics(&song, cache, Some(language.unwrap_or_default()), trace, cancel);
        trace.event("stage", "caption_fallback_lookup", "completed", serde_json::json!({"seconds": lookup_started.elapsed().as_secs_f64(), "language": language}));
        match result {
            Some(AutomaticLyrics::Lyrics(path)) => {
                set_live_provider(file_hash, Some(&path));
                serde_json::json!({"lyrics": path})
            },
            Some(AutomaticLyrics::Instrumental) => serde_json::json!({"instrumental": true}),
            Some(AutomaticLyrics::ShortEdit(search)) => {
                pending_caption_fallback = search.start(cache, trace);
                pending_caption_fallback.as_ref().map(|pending| serde_json::json!({
                    "short_edit_references": pending.path,
                    "short_edit_lyrics_output": cache.lyrics_path(file_hash),
                })).unwrap_or_else(|| serde_json::json!({}))
            }
            None => serde_json::json!({}),
        }
    };

    loop {
        update_queue_status(file_hash, QueuedStatus::Analyzing(2));
        let server_started = Instant::now();
        let mut guard = lock_unpoisoned(&ANALYZER_SERVER);

        if let Err(e) = ensure_server(&mut guard, Some(cancel)) {
            if !discard_cancelled_job(initial_hash, file_hash) {
                warn!("[analyzer] Failed to start server: {e}");
                update_queue_status(file_hash, QueuedStatus::Failed(e.to_string()));
            }
            return;
        }

        trace.event("stage", "analyzer_start", "completed", serde_json::json!({"seconds": server_started.elapsed().as_secs_f64(), "retry": retried}));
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
        match send_and_monitor(server, &json_str, Some(file_hash), Some(initial_hash), Some(&mut caption_fallback), Some(trace)) {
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
                    let finalize_started = Instant::now();
                    *completed = finalize_song(file_hash, cache, trace);
                    trace.event("stage", "finalization", if *completed { "completed" } else { "failed" }, serde_json::json!({"seconds": finalize_started.elapsed().as_secs_f64()}));
                    if song.duration_secs.is_finite() && song.duration_secs > 0.0 {
                        let elapsed = started.elapsed().as_secs_f64();
                        info!("[analyzer] Full analysis: {elapsed:.2}s for {:.2}s audio (RTF={:.3})",
                            song.duration_secs, elapsed / song.duration_secs);
                    }
                }
                return;
            }
            Ok(SongResult::Cancelled) => {
                let _ = discard_cancelled_job(initial_hash, file_hash);
                *guard = None;
                return;
            }
            Ok(SongResult::Oom(msg)) => {
                warn!("[analyzer] CUDA OOM, killing server to free GPU memory");
                *guard = None;

                if !retried {
                    retried = true;
                    trace.event("fallback", "analyzer_restart", "retry", serde_json::json!({"reason": msg}));
                    info!("[analyzer] Respawning server and retrying with clean GPU");
                    update_queue_status(file_hash, QueuedStatus::Analyzing(0));
                    continue;
                }
                update_queue_status(file_hash, QueuedStatus::Failed(msg));
                return;
            }
            Ok(SongResult::Error(msg)) => {
                update_queue_status(file_hash, QueuedStatus::Failed(msg));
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
                    trace.event("fallback", "analyzer_restart", "retry", serde_json::json!({"reason": e.to_string()}));
                    info!("[analyzer] Respawning server and retrying");
                    update_queue_status(file_hash, QueuedStatus::Analyzing(0));
                    continue;
                }
                update_queue_status(
                    file_hash,
                    QueuedStatus::Failed(format!("Server crashed: {e}")),
                );
                return;
            }
        }
    }
}

fn finalize_song(file_hash: &str, cache: &CacheDir, trace: &Trace) -> bool {
    if cache.transcript_exists(file_hash) {
        if let Err(err) = crate::playback::ensure_playable_source_video(file_hash) {
            trace.event("warning", "playable_video_conversion", "failed", serde_json::json!({"reason": err.to_string()}));
            warn!("[analyzer] Playable source-video conversion failed for {file_hash}: {err}");
        }
        let meta = read_transcript_meta(cache, file_hash);
        if let Some(error) = meta.lyrics_error.as_deref() {
            warn!("[analyzer] Lyrics unavailable for {file_hash}; original media is playable: {error}");
        }
        let updated = update_song_analyzed(
            file_hash,
            true,
            meta.language,
            Some(meta.source),
            meta.key,
            Some(meta.tempo),
        );
        if !updated {
            update_queue_status(file_hash, QueuedStatus::Failed("Could not update library analysis".into()));
            return false;
        }
        remove_from_queue(file_hash);
        info!("[analyzer] Analysis complete for {file_hash}");
        true
    } else {
        update_queue_status(
            file_hash,
            QueuedStatus::Failed("Transcript missing, invalid or incomplete after analysis".into()),
        );
        false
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
    let trace = Trace::new();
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
    song.lyrics_error = None;
    song.lyrics_provider = Some("provided".into());
    library_db::update_song_fields(&real_hash, &song)
        .map_err(|e| NightingaleError::Other(e.to_string()))?;
    let _ = crate::playback::ensure_playable_source_video(&real_hash);
    trace.event("lyrics", "manual_timed_lyrics", "accepted", serde_json::json!({"provider": "provided"}));
    trace.event("stage", "stems_and_alignment", "skipped", serde_json::json!({"reason": "Provided timestamps, original audio"}));
    trace.save(&cache, &song, "ready", None);

    // Detect the key off-queue in the background; patch it onto the row once it
    // lands so the key/tempo shift controls unlock without blocking playback.
    std::thread::spawn(move || {
        let cache = CacheDir::new();
        if let Err(e) = run_key_pass(&cache, &local_path, &real_hash, &trace) {
            trace.event("stage", "musical_key", "failed", serde_json::json!({"reason": e.to_string()}));
            warn!("[analyzer] LRC key detection failed for {real_hash}: {e}");
        }
        let meta = read_transcript_meta(&cache, &real_hash);
        if let Some(mut updated) = library_db::load_song_by_hash(&real_hash).ok().flatten() {
            if updated.transcript_source == Some(TranscriptSource::Lrc) && updated.no_stems {
                updated.key = meta.key;
                let _ = library_db::update_song_fields(&real_hash, &updated);
                if updated.is_analyzed {
                    trace.save(&cache, &song, "ready", None);
                }
            }
        }
        info!("[analyzer] LRC key pass finished for {real_hash}");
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
    trace: &Trace,
) -> Result<(), NightingaleError> {
    let config = AppConfig::load();
    let cmd_json = serde_json::json!({
        "type": "analyze",
        "audio_path": local_path.to_string_lossy(),
        "cache_path": cache.path.to_string_lossy(),
        "hash": file_hash,
        "separator": config.separator(),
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
        if with_idle_song(file_hash, || ()).is_none() || !library_db::load_song_by_hash(file_hash).ok().flatten().is_some_and(|song| song.transcript_source == Some(TranscriptSource::Lrc) && song.no_stems) {
            return Err(NightingaleError::Other("LRC key pass superseded by another analysis".into()));
        }
        ensure_server(&mut guard, None)?;
        let server = guard
            .as_mut()
            .ok_or_else(|| NightingaleError::Other("analyzer server unavailable".into()))?;
        // `None` progress hash keeps this off the status pipe (no queue rows).
        match send_and_monitor(server, &json_str, None, None, None, Some(trace)) {
            Ok(SongResult::Done) => return Ok(()),
            Ok(SongResult::Cancelled) => {
                return Err(NightingaleError::Other("key detection cancelled".into()));
            }
            Ok(SongResult::Oom(_)) | Err(_) => {
                *guard = None;
                if !retried {
                    retried = true;
                    continue;
                }
                return Err(NightingaleError::Other("key detection failed".into()));
            }
            Ok(SongResult::Error(msg)) => {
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
    Oom(String),
    Error(String),
}

/// Current analyzer model download, independent of song analysis progress.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDownloadProgress {
    pub model: String,
    pub file_name: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub phase: String,
}

static MODEL_DOWNLOAD_PROGRESS: LazyLock<Mutex<Option<ModelDownloadProgress>>> =
    LazyLock::new(|| Mutex::new(None));

pub fn load_model_download_progress() -> Option<ModelDownloadProgress> {
    lock_unpoisoned(&MODEL_DOWNLOAD_PROGRESS).clone()
}

struct ClearModelDownloadOnExit;

impl Drop for ClearModelDownloadOnExit {
    fn drop(&mut self) {
        *lock_unpoisoned(&MODEL_DOWNLOAD_PROGRESS) = None;
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ServerEvent {
    ModelDownload {
        #[serde(flatten)]
        progress: ModelDownloadProgress,
        active: bool,
    },
    Progress {
        pct: u32,
        #[serde(default)]
        msg: String,
    },
    Diagnostic { event: serde_json::Value },
    CaptionFallback {
        language: Option<String>,
    },
    Done,
    Error {
        #[serde(default)]
        kind: Option<String>,
        #[serde(default)]
        msg: String,
    },
    #[serde(other)]
    Unknown,
}

fn send_and_monitor(
    server: &mut ServerProcess,
    json_cmd: &str,
    progress_hash: Option<&str>,
    initial_hash: Option<&str>,
    mut caption_fallback: Option<&mut dyn FnMut(Option<&str>) -> serde_json::Value>,
    trace: Option<&Trace>,
) -> Result<SongResult, NightingaleError> {
    let _clear_download = ClearModelDownloadOnExit;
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
            ServerEvent::Progress { pct, msg } => {
                if !msg.is_empty() {
                    info!("[analyzer] progress {pct}% {msg}");
                }
                if let Some(hash) = progress_hash {
                    live_update(hash, |live| { live.phase = None; });
                    update_queue_status(hash, QueuedStatus::Analyzing(pct as usize));
                }
            }
            ServerEvent::Diagnostic { event } => {
                if let Some(hash) = progress_hash { observe_live(hash, &event); }
                if let Some(trace) = trace { trace.record(event); }
            }
            ServerEvent::ModelDownload { progress, active } => {
                *lock_unpoisoned(&MODEL_DOWNLOAD_PROGRESS) = active.then_some(progress);
            }
            ServerEvent::CaptionFallback { language } => {
                let response = caption_fallback.take()
                    .map(|lookup| lookup(language.as_deref()))
                    .unwrap_or_else(|| serde_json::json!({}));
                server.writer.write_all(serde_json::to_string(&response)?.as_bytes())?;
                server.writer.write_all(b"\n")?;
                server.writer.flush()?;
            }
            ServerEvent::Done => return Ok(SongResult::Done),
            ServerEvent::Error { kind, msg } => {
                let msg = if msg.is_empty() {
                    "Unknown error".to_string()
                } else {
                    msg
                };
                if kind.as_deref() == Some("oom") {
                    return Ok(SongResult::Oom(msg));
                }
                return Ok(SongResult::Error(msg));
            }
            ServerEvent::Unknown => {
                warn!("[analyzer] Ignoring unknown event: {line}");
            }
        }
    }
}


#[cfg(test)]
#[test]
fn caption_fallback_protocol_accepts_detected_or_unknown_language() {
    let detected: ServerEvent = serde_json::from_str(r#"{"type":"caption_fallback","language":"ja"}"#).unwrap();
    assert!(matches!(detected, ServerEvent::CaptionFallback { language: Some(lang) } if lang == "ja"));
    let unknown: ServerEvent = serde_json::from_str(r#"{"type":"caption_fallback","language":null}"#).unwrap();
    assert!(matches!(unknown, ServerEvent::CaptionFallback { language: None }));
}

#[cfg(test)]
#[test]
fn playback_requests_run_before_background_analysis() {
    let mut state = AnalyzerState {
        queue: ["library-1", "request-1", "library-2", "request-2"]
            .into_iter().map(str::to_owned).collect(),
        playback_requests: ["request-1", "request-2"]
            .into_iter().map(str::to_owned).collect(),
        active_hash: Some("current".into()),
        active_cancel: None,
        cancelled: HashSet::new(),
        worker_running: true,
    };
    assert_eq!(state.pop_next().as_deref(), Some("request-1"));
    assert_eq!(state.pop_next().as_deref(), Some("request-2"));
    assert_eq!(state.pop_next().as_deref(), Some("library-1"));
    assert_eq!(state.pop_next().as_deref(), Some("library-2"));
    assert!(state.pop_next().is_none());
    assert!(state.playback_requests.is_empty());
    assert_eq!(state.active_hash.as_deref(), Some("current"));
}

#[cfg(test)]
#[test]
fn model_download_protocol() {
    let event: ServerEvent = serde_json::from_str(
        r#"{"type":"model_download","model":"Karaoke","file_name":"model.ckpt","downloaded_bytes":500,"total_bytes":1000,"phase":"downloading","active":true}"#,
    )
    .unwrap();
    let ServerEvent::ModelDownload { progress, active } = event else {
        panic!("unexpected model download event");
    };
    assert!(active);
    assert_eq!(progress.downloaded_bytes, 500);
    assert_eq!(progress.total_bytes, Some(1000));
    assert_eq!(serde_json::to_value(&progress).unwrap()["file_name"], "model.ckpt");

    let event: ServerEvent = serde_json::from_str(
        r#"{"type":"model_download","model":"Karaoke","file_name":"model.ckpt","downloaded_bytes":0,"total_bytes":null,"phase":"finished","active":false}"#,
    )
    .unwrap();
    let ServerEvent::ModelDownload { progress, active } = event else {
        panic!("unexpected model download event");
    };
    assert!(!active);
    assert!(progress.total_bytes.is_none());
}
