mod vendor;
mod online_queue;
mod remote_admin;

use std::{
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use app_core::{
    AnalysisQueue, AppConfig, CacheStats, LibraryMenuItems, LibrarySource, LoadSongsParams,
    PixabayVideoDownloaded, PlaybackQueue, PlaybackSession, PlaybackSessionStore, ProfileStore,
    SongTarget, SongsStore, ensure_mp3_stems_ready_payload, load_lyrics_file, load_sidecar_lrc,
    save_lyrics_and_realign, search_lrclib_for_hash, shift_key_done_payload,
    shift_tempo_done_payload,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub trait CommandRuntime: Send + Sync + 'static {
    fn emit(&self, name: &str, payload: Value);

    fn set_monitor_gain(&self, _gain: f32) {}

    fn allow_directory(&self, _path: &Path) -> Result<(), String> {
        Ok(())
    }

    fn resolve_export_directory(&self, requested: Option<&Path>) -> Result<PathBuf, String> {
        requested
            .map(Path::to_path_buf)
            .ok_or_else(|| "export destination required".to_string())
    }

    fn supports_local_browser_cookies(&self) -> bool {
        false
    }

    /// Whether clients are allowed to set local filesystem override paths for
    /// managed tools. Enabled on desktop (Tauri) and disabled on web/LAN servers
    /// so remote clients cannot supply arbitrary host paths.
    fn allows_tool_path_override(&self) -> bool {
        true
    }
}

#[derive(Clone)]
pub struct CommandState {
    runtime: Arc<dyn CommandRuntime>,
    playback_queue: Arc<PlaybackQueue>,
    playback_sessions: Arc<PlaybackSessionStore>,
    playback_status: Arc<Mutex<PlaybackStatus>>,
    playback_progress: Arc<Mutex<PlaybackProgress>>,
    playback_options: Arc<Mutex<PlaybackOptions>>,
    remote_microphones: Arc<Mutex<Vec<RemoteMicrophone>>>,
    online_queue: Arc<online_queue::OnlineQueue>,
}

/// Bridges tool manager progress events into `state` (Tauri IPC or server WS)
/// without downloading dependencies until requested.
pub fn start_tool_bootstrap(state: CommandState) {
    let runtime = state.runtime.clone();
    app_core::register_progress_listener(move |event| {
        if let Ok(val) = serde_json::to_value(&event) {
            runtime.emit("tool-progress", val);
        }
        if matches!(
            event.state,
            app_core::ToolState::Ready
                | app_core::ToolState::Failed
                | app_core::ToolState::Cancelled
        ) && let Ok(overview) = serde_json::to_value(app_core::get_tools_overview())
        {
            runtime.emit("tools-status-changed", overview);
        }
    });
}

impl CommandState {
    pub fn new(runtime: Arc<dyn CommandRuntime>) -> Self {
        Self {
            runtime,
            playback_queue: Arc::new(PlaybackQueue::default()),
            playback_sessions: Arc::new(PlaybackSessionStore::default()),
            playback_status: Arc::new(Mutex::new(PlaybackStatus::default())),
            playback_progress: Arc::new(Mutex::new(PlaybackProgress::default())),
            playback_options: Arc::new(Mutex::new(PlaybackOptions::default())),
            remote_microphones: Arc::new(Mutex::new(Vec::new())),
            online_queue: Arc::new(online_queue::OnlineQueue::default()),
        }
    }

    fn playback_status(&self) -> PlaybackStatus {
        self.playback_status
            .lock()
            .map(|status| *status)
            .unwrap_or_default()
    }

    fn set_playback_status(&self, next: PlaybackStatus) -> PlaybackStatus {
        let Ok(mut status) = self.playback_status.lock() else {
            return PlaybackStatus::default();
        };
        *status = next;
        *status
    }

    fn playback_progress(&self) -> PlaybackProgress {
        self.playback_progress
            .lock()
            .map(|progress| *progress)
            .unwrap_or_default()
    }

    fn set_playback_progress(&self, next: PlaybackProgress) -> PlaybackProgress {
        let Ok(mut progress) = self.playback_progress.lock() else {
            return PlaybackProgress::default();
        };
        *progress = next;
        *progress
    }

    fn playback_options(&self) -> PlaybackOptions {
        self.playback_options
            .lock()
            .map(|options| options.clone())
            .unwrap_or_default()
    }

    fn set_playback_options(&self, next: PlaybackOptions) -> PlaybackOptions {
        let Ok(mut options) = self.playback_options.lock() else {
            return PlaybackOptions::default();
        };
        *options = next;
        options.clone()
    }

    fn remote_microphones(&self) -> Vec<RemoteMicrophone> {
        self.remote_microphones
            .lock()
            .map(|microphones| microphones.clone())
            .unwrap_or_default()
    }

    fn set_remote_microphones(&self, microphones: Vec<RemoteMicrophone>) -> Vec<RemoteMicrophone> {
        let Ok(mut stored) = self.remote_microphones.lock() else {
            return Vec::new();
        };
        *stored = microphones;
        stored.clone()
    }
}

/// What a remote client needs to know to mirror the host's playback actions.
/// The playback surface publishes it; other clients (the phone) read it. It
/// lives in the transport-neutral command state so desktop and web agree.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaybackStatus {
    pub active: bool,
    pub paused: bool,
    /// The end-of-song result screen is up.
    pub finished: bool,
    /// The queue has another entry to start.
    pub has_next: bool,
    /// Playback owns a separate window, which changes the exit wording.
    pub session_playback: bool,
}

/// Microphone the host offers to remote clients. Device IDs only mean
/// something on the host, so the phone picks from this published list.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteMicrophone {
    pub device_id: String,
    pub label: String,
}

/// What the playback surface publishes continuously so a remote can mirror the
/// host's transport without owning a second clock. The host interpolates its
/// own timeline; remotes only read what it last published.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaybackProgress {
    pub active: bool,
    /// The audio engine is advancing, so a remote may interpolate between updates.
    pub playing: bool,
    pub paused: bool,
    pub finished: bool,
    pub has_next: bool,
    pub session_playback: bool,
    pub position_ms: u64,
    pub duration_ms: u64,
    pub skip_intro: bool,
    pub skip_outro: bool,
    /// Absolute targets so remotes never guess a lyric boundary themselves.
    pub previous_line_ms: Option<u64>,
    pub next_line_ms: Option<u64>,
}

/// A labelled choice the host offers to remotes. Keys stay opaque to the
/// transport; the host is the only side that knows what they resolve to.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteOption {
    pub key: String,
    pub label: String,
}

/// Playback settings the host offers to remotes. Published on change only: it
/// carries option lists, so it must not ride the progress tick.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaybackOptions {
    pub guide_volume: f32,
    pub guide_available: bool,
    /// Several singers own their own microphones, so remotes hide per-singer controls.
    pub multiplayer: bool,
    pub mic_enabled: bool,
    pub mic_monitor_enabled: bool,
    pub selected_mic_id: Option<String>,
    pub microphones: Vec<RemoteMicrophone>,
    pub themes: Vec<RemoteOption>,
    pub theme_key: String,
    pub flavors: Vec<RemoteOption>,
    pub flavor_key: String,
    pub flavor_available: bool,
}

/// Fine-grained transport and settings actions a remote can request. Values are
/// checked against the published snapshot before the playback surface sees them.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(
    tag = "type",
    rename_all = "kebab-case",
    rename_all_fields = "camelCase"
)]
pub enum PlaybackControl {
    Seek { position_ms: u64 },
    SkipIntro,
    SkipOutro,
    SetGuideVolume { volume: f32 },
    ToggleMic,
    SelectMic { device_id: String },
    ToggleMonitoring,
    SelectTheme { key: String },
    SelectFlavor { key: String },
}

/// Actions a remote can ask the playback surface to perform.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlaybackCommand {
    Pause,
    Resume,
    /// Start the next queued entry, abandoning the current song if needed.
    Next,
    Exit,
}

fn sanitize_control(
    control: PlaybackControl,
    options: &PlaybackOptions,
    progress: &PlaybackProgress,
) -> Option<PlaybackControl> {
    match control {
        PlaybackControl::Seek { position_ms } => Some(PlaybackControl::Seek {
            position_ms: position_ms.min(progress.duration_ms),
        }),
        PlaybackControl::SkipIntro => Some(PlaybackControl::SkipIntro),
        PlaybackControl::SkipOutro => Some(PlaybackControl::SkipOutro),
        PlaybackControl::SetGuideVolume { volume } => (options.guide_available
            && volume.is_finite())
        .then(|| PlaybackControl::SetGuideVolume {
            volume: volume.clamp(0.0, 1.0),
        }),
        PlaybackControl::ToggleMic if !options.multiplayer => Some(PlaybackControl::ToggleMic),
        PlaybackControl::ToggleMonitoring if !options.multiplayer => {
            Some(PlaybackControl::ToggleMonitoring)
        }
        PlaybackControl::SelectMic { device_id }
            if !options.multiplayer
                && options
                    .microphones
                    .iter()
                    .any(|microphone| microphone.device_id == device_id) =>
        {
            Some(PlaybackControl::SelectMic { device_id })
        }
        PlaybackControl::SelectTheme { key }
            if options.themes.iter().any(|theme| theme.key == key) =>
        {
            Some(PlaybackControl::SelectTheme { key })
        }
        PlaybackControl::SelectFlavor { key }
            if options.flavor_available
                && options.flavors.iter().any(|flavor| flavor.key == key) =>
        {
            Some(PlaybackControl::SelectFlavor { key })
        }
        _ => None,
    }
}

#[derive(Debug, Deserialize)]
struct PlaybackCommandArgs {
    command: PlaybackCommand,
}

#[derive(Debug, Serialize)]
struct PlaybackCommandRequest {
    command: PlaybackCommand,
}

#[derive(Debug)]
pub struct CommandError {
    status: u16,
    message: String,
}

impl CommandError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
        }
    }

    pub fn status(&self) -> u16 {
        self.status
    }
}

impl std::fmt::Display for CommandError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for CommandError {}

type ApiError = CommandError;
type CmdResult = Result<Value, CommandError>;
static PROFILE_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone)]
struct EventEmitter(Arc<dyn CommandRuntime>);

impl EventEmitter {
    fn emit<T: Serialize>(&self, name: &str, payload: &T) {
        if let Ok(value) = serde_json::to_value(payload) {
            self.0.emit(name, value);
        }
    }

    fn emit_value(&self, name: &str, payload: Value) {
        self.0.emit(name, payload);
    }

    fn allow_directory(&self, path: &Path) -> Result<(), String> {
        self.0.allow_directory(path)
    }
}

pub fn notify_temporary_background_changed(state: &CommandState) {
    EventEmitter(state.runtime.clone()).emit("temporary-background-changed", &());
}
pub fn user_command_allowed(name: &str) -> bool {
    matches!(name, "load_playback_queue" | "add_playback_queue_entry" | "remove_playback_queue_entry" |
        "load_songs" | "load_interface_language" | "load_playback_status" | "load_playback_progress" | "load_model_download_progress" | "load_room_analysis_progress" |
        "search_online_videos" | "submit_online_queue_request" | "load_online_queue_requests" | "remove_online_queue_request")
}

pub async fn dispatch_for_user(state: CommandState, name: &str, payload: Value, owner: &str) -> CmdResult {
    if !user_command_allowed(name) {
        return Err(CommandError { status: 403, message: "Admin authentication required".to_string() });
    }
    dispatch_inner(state, name, payload, Some(owner)).await
}

pub async fn dispatch(state: CommandState, name: &str, payload: Value) -> CmdResult {
    dispatch_inner(state, name, payload, None).await
}

async fn dispatch_inner(state: CommandState, name: &str, payload: Value, owner: Option<&str>) -> CmdResult {
    let events = EventEmitter(state.runtime.clone());
    online_queue::ensure_cleanup_worker(&state);

    match name {
        // ── Config ───────────────────────────────────────────────────────
        "load_room_analysis_progress" => {
            let queue = AnalysisQueue::load();
            let active = queue.entries.iter().find_map(|(hash, status)| {
                if let app_core::QueuedStatus::Analyzing(percent) = status {
                    let title = SongsStore::load_by_hash(hash, None).map(|song| song.title);
                    Some(json!({"title": title, "percent": (*percent).min(100), "live": queue.live.get(hash)}))
                } else {
                    None
                }
            });
            Ok(active.unwrap_or(Value::Null))
        }
        "load_model_download_progress" => serde_json::to_value(app_core::load_model_download_progress()).map_err(serde_err),
        "load_config" => Ok(serde_json::to_value(AppConfig::load()).map_err(serde_err)?),
        "save_config" => save_config_cmd(events, payload),
        "load_remote_admin_settings" => Ok(remote_admin::settings(&AppConfig::load())),
        "patch_remote_admin_settings" => remote_admin::patch(events, payload),
        "analyzer_setup_refresh_needed" => Ok(Value::Bool(
            AppConfig::load().analyzer_setup_refresh_needed(),
        )),

        // ── Backgrounds ─────────────────────────────────────────────────
        "load_remote_backgrounds" => Ok(remote_backgrounds(&AppConfig::load())),
        "get_temporary_background" => serde_json::to_value(app_core::temporary_background()).map_err(serde_err),
        "clear_temporary_background" => {
            app_core::clear_temporary_background().map_err(ApiError::bad_request)?;
            events.emit("temporary-background-changed", &());
            Ok(remote_backgrounds(&AppConfig::load()))
        }
        "save_temporary_background" => {
            let saved = app_core::save_temporary_background().map_err(ApiError::bad_request)?;
            select_remote_background_cmd(events, json!({ "kind": "custom", "id": saved.id }))
        }
        "select_remote_background" => select_remote_background_cmd(events, payload),
        "add_custom_background_url" => add_custom_background_url_cmd(payload),
        "remove_custom_background" => remove_custom_background_cmd(payload),
        "remove_remote_background" => {
            let args: CustomBackgroundIdArgs = deserialize(payload)?;
            let config = app_core::remove_custom_background(&args.id).map_err(ApiError::bad_request)?;
            events.emit("remote-admin-settings-changed", &());
            events.emit("temporary-background-changed", &());
            Ok(remote_backgrounds(&config))
        }
        "resolve_custom_background_path" => resolve_custom_background_path_cmd(payload),
        "load_custom_background_shader" => load_custom_background_shader_cmd(payload),

        // ── Online import & auth ────────────────────────────────────────
        "import_online_song" => import_online_song_cmd(state, payload).await,
        "online_auth_get_overview" => {
            let overview =
                app_core::online_auth::get_overview(state.runtime.supports_local_browser_cookies());
            Ok(serde_json::to_value(overview).map_err(serde_err)?)
        }
        "online_auth_detect_browsers" => {
            if !state.runtime.supports_local_browser_cookies() {
                return Ok(json!([]));
            }
            let browsers = tokio::task::spawn_blocking(app_core::online_auth::detect_browsers)
                .await
                .map_err(blocking_task_err)?;
            Ok(serde_json::to_value(browsers).map_err(serde_err)?)
        }
        "online_auth_set_browser" => online_auth_set_browser_cmd(state, payload),
        "online_auth_import_cookies_text" => {
            if !state.runtime.supports_local_browser_cookies() {
                return Err(ApiError::bad_request("Use the protected cookie upload endpoint in web mode"));
            }
            online_auth_import_cookies_text_cmd(payload)
        }
        "online_auth_test" => online_auth_test_cmd(payload).await,
        "online_auth_clear" => online_auth_clear_cmd(payload),
        "online_auth_bilibili_qr_start" => {
            let start = tokio::task::spawn_blocking(app_core::online_auth::start_bilibili_qr_login)
                .await
                .map_err(blocking_task_err)?
                .map_err(map_online_import_error)?;
            Ok(serde_json::to_value(start).map_err(serde_err)?)
        }
        "online_auth_bilibili_qr_poll" => online_auth_bilibili_qr_poll_cmd(payload).await,
        "online_auth_bilibili_qr_cancel" => online_auth_bilibili_qr_cancel_cmd(payload),

        // ── Cache ────────────────────────────────────────────────────────
        "calculate_cache_stats" => {
            Ok(serde_json::to_value(CacheStats::calculate()).map_err(serde_err)?)
        }
        "clear_videos_command" => {
            app_core::clear_videos();
            Ok(Value::Null)
        }
        "clear_models_command" => {
            app_core::clear_models();
            Ok(Value::Null)
        }
        "clear_all" => {
            app_core::clear_models();
            app_core::clear_videos();
            Ok(Value::Null)
        }
        "read_log" => Ok(Value::String(read_log_tail())),

        // ── Profile ──────────────────────────────────────────────────────
        "load_profiles" => {
            let _guard = PROFILE_LOCK.lock().map_err(|_| ApiError::internal("Profiles unavailable"))?;
            Ok(serde_json::to_value(ProfileStore::load()).map_err(serde_err)?)
        }
        "create_profile" => {
            let args: NameArgs = deserialize(payload)?;
            let _guard = PROFILE_LOCK.lock().map_err(|_| ApiError::internal("Profiles unavailable"))?;
            let mut store = ProfileStore::load();
            store.create_profile(args.name);
            events.emit("profiles-changed", &());
            Ok(Value::Null)
        }
        "switch_profile" => {
            let args: NameArgs = deserialize(payload)?;
            let _guard = PROFILE_LOCK.lock().map_err(|_| ApiError::internal("Profiles unavailable"))?;
            let mut store = ProfileStore::load();
            store.switch_profile(&args.name);
            events.emit("profiles-changed", &());
            Ok(Value::Null)
        }
        "delete_profile" => {
            let args: NameArgs = deserialize(payload)?;
            let _guard = PROFILE_LOCK.lock().map_err(|_| ApiError::internal("Profiles unavailable"))?;
            let mut store = ProfileStore::load();
            store.delete_profile(&args.name);
            events.emit("profiles-changed", &());
            Ok(Value::Null)
        }
        "add_score" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                song_hash: String,
                score: u32,
                profile: Option<String>,
            }
            let args: Args = deserialize(payload)?;
            let _guard = PROFILE_LOCK.lock().map_err(|_| ApiError::internal("Profiles unavailable"))?;
            let mut store = ProfileStore::load();
            store.add_score(&args.song_hash, args.score, args.profile.as_deref());
            events.emit("profiles-changed", &());
            Ok(Value::Null)
        }

        // ── Playback queue ───────────────────────────────────────────────
        "search_online_videos" => online_queue::search(state, payload).await,
        "submit_online_queue_request" => online_queue::submit(state, payload, owner),
        "load_online_queue_requests" => online_queue::load(&state, owner),
        "remove_online_queue_request" => online_queue::remove(&state, payload, owner),
        "reserve_playback_song" => online_queue::reserve_playback(&state, payload),
        "renew_playback_song" => online_queue::change_playback_lease(&state, payload, false),
        "release_playback_song" => online_queue::change_playback_lease(&state, payload, true),
        "load_playback_queue" => {
            let entries = state.playback_queue.entries().map_err(ApiError::internal)?;
            let hashes = entries.iter().map(|entry| entry.song.file_hash.clone()).collect::<Vec<_>>();
            let songs = SongsStore::load_by_hashes(&hashes);
            let analysis = AnalysisQueue::load();
            let mut result = Vec::with_capacity(entries.len());
            for mut entry in entries {
                if let Some(song) = songs.iter().find(|song| song.file_hash == entry.song.file_hash
                    && song.source_id == entry.song.source_id) {
                    entry.song = song.clone();
                }
                let hash = entry.song.file_hash.clone();
                let mut value = serde_json::to_value(entry).map_err(serde_err)?;
                // The public queue only needs a status flag; the failure
                // message and complete diagnostic history stay admin-only.
                let status = analysis.entries.get(&hash).map(|status| match status {
                    app_core::QueuedStatus::Failed(_) => app_core::QueuedStatus::Failed(String::new()),
                    other => other.clone(),
                });
                value["analysisStatus"] = serde_json::to_value(status).map_err(serde_err)?;
                value["analysisLive"] = serde_json::to_value(analysis.live.get(&hash)).map_err(serde_err)?;
                result.push(value);
            }
            Ok(Value::Array(result))
        }
        "add_playback_queue_entry" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                file_hash: String,
                #[serde(default)]
                source_id: Option<String>,
                tempo: f64,
                key_offset: i32,
                #[serde(default)]
                add_to_front: bool,
                #[serde(default)]
                instrumental: bool,
            }
            let args: Args = deserialize(payload)?;
            let _lifecycle = state.online_queue.lifecycle.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
            let entries = state.online_queue.accept_request(owner, || state.playback_queue.add_with_mode(
                    &args.file_hash,
                    args.source_id.as_deref(),
                    args.tempo,
                    args.key_offset,
                    args.add_to_front,
                    owner,
                    args.instrumental,
                ).map_err(ApiError::bad_request))?;
            events.emit("playback-queue-changed", &entries);
            Ok(serde_json::to_value(entries).map_err(serde_err)?)
        }
        "move_playback_queue_entry" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                id: String,
                target_index: usize,
            }
            let args: Args = deserialize(payload)?;
            let entries = state
                .playback_queue
                .move_entry(&args.id, args.target_index)
                .map_err(ApiError::bad_request)?;
            events.emit("playback-queue-changed", &entries);
            Ok(serde_json::to_value(entries).map_err(serde_err)?)
        }
        "remove_playback_queue_entry" => {
            #[derive(Deserialize)]
            struct Args {
                id: String,
            }
            let args: Args = deserialize(payload)?;
            let entries = if let Some(owner) = owner {
                state.playback_queue.remove_owned(&args.id, owner)
                    .map_err(|message| CommandError { status: 403, message })?
            } else {
                state.playback_queue.remove(&args.id).map_err(ApiError::internal)?
            };
            events.emit("playback-queue-changed", &entries);
            Ok(serde_json::to_value(entries).map_err(serde_err)?)
        }
        "clear_playback_queue" => {
            let _lifecycle = state.online_queue.lifecycle.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
            online_queue::clear(&state)?;
            let entries = state.playback_queue.clear().map_err(ApiError::internal)?;
            events.emit("playback-queue-changed", &entries);
            Ok(serde_json::to_value(entries).map_err(serde_err)?)
        }

        // ── Playback control ─────────────────────────────────────────────
        "load_playback_status" => {
            Ok(serde_json::to_value(state.playback_status()).map_err(serde_err)?)
        }
        "set_playback_status" => {
            let status: PlaybackStatus = deserialize(payload)?;
            let status = state.set_playback_status(status);
            events.emit("playback-status-changed", &status);
            Ok(Value::Null)
        }
        "request_playback_command" => {
            let args: PlaybackCommandArgs = deserialize(payload)?;
            events.emit(
                "playback-command-requested",
                &PlaybackCommandRequest {
                    command: args.command,
                },
            );
            Ok(Value::Null)
        }
        "request_queue_playback" => {
            // The phone may name the singers; the host resolves microphones.
            events.emit_value("playback-queue-play-requested", payload);
            Ok(Value::Null)
        }
        "load_playback_progress" => {
            Ok(serde_json::to_value(state.playback_progress()).map_err(serde_err)?)
        }
        "set_playback_progress" => {
            let progress: PlaybackProgress = deserialize(payload)?;
            let progress = state.set_playback_progress(progress);
            events.emit("playback-progress-changed", &progress);
            Ok(Value::Null)
        }
        "load_playback_options" => {
            Ok(serde_json::to_value(state.playback_options()).map_err(serde_err)?)
        }
        "set_playback_options" => {
            let options: PlaybackOptions = deserialize(payload)?;
            let options = state.set_playback_options(options);
            events.emit("playback-options-changed", &options);
            Ok(Value::Null)
        }
        "request_playback_control" => {
            let control: PlaybackControl = deserialize(payload)?;
            let control = sanitize_control(
                control,
                &state.playback_options(),
                &state.playback_progress(),
            )
            .ok_or_else(|| ApiError::bad_request("playback control is not available"))?;
            events.emit("playback-control-requested", &control);
            Ok(Value::Null)
        }
        // The phone has no bootstrap payload (it is served by the LAN router),
        // so it asks for the interface language explicitly.
        "load_interface_language" => {
            Ok(serde_json::to_value(AppConfig::load().language).map_err(serde_err)?)
        }
        "load_remote_microphones" => {
            Ok(serde_json::to_value(state.remote_microphones()).map_err(serde_err)?)
        }
        "set_remote_microphones" => {
            #[derive(Deserialize)]
            struct Args {
                microphones: Vec<RemoteMicrophone>,
            }
            let Args { microphones } = deserialize(payload)?;
            Ok(
                serde_json::to_value(state.set_remote_microphones(microphones))
                    .map_err(serde_err)?,
            )
        }

        // ── Playback session ─────────────────────────────────────────────
        "load_playback_session" => {
            let session = state.playback_sessions.load().map_err(ApiError::internal)?;
            Ok(serde_json::to_value(session).map_err(serde_err)?)
        }
        "save_playback_session" => {
            #[derive(Deserialize)]
            struct Args {
                session: PlaybackSession,
            }
            let args: Args = deserialize(payload)?;
            let session = state
                .playback_sessions
                .save(args.session)
                .map_err(ApiError::internal)?;
            events.emit("playback-session-changed", &session);
            Ok(serde_json::to_value(session).map_err(serde_err)?)
        }

        // ── Scanner ──────────────────────────────────────────────────────
        "trigger_scan" => {
            app_core::start_scan();
            Ok(Value::Null)
        }
        "reconcile_cache" => {
            let summary = tokio::task::spawn_blocking(app_core::reconcile_cache)
                .await
                .map_err(blocking_task_err)?
                .map_err(ApiError::internal)?;
            Ok(serde_json::to_value(summary).map_err(serde_err)?)
        }
        "set_library_source" => {
            #[derive(Deserialize)]
            struct Args {
                source: LibrarySource,
            }
            let args: Args = deserialize(payload)?;
            let config = app_core::set_library_source(args.source).map_err(ApiError::internal)?;
            Ok(serde_json::to_value(config).map_err(serde_err)?)
        }
        "remove_library_source" => {
            #[derive(Deserialize)]
            struct Args {
                id: String,
            }
            let args: Args = deserialize(payload)?;
            let config =
                app_core::remove_library_source(&args.id).map_err(ApiError::bad_request)?;
            Ok(serde_json::to_value(config).map_err(serde_err)?)
        }
        "clear_library_source" => {
            let config = app_core::clear_library_sources().map_err(ApiError::internal)?;
            Ok(serde_json::to_value(config).map_err(serde_err)?)
        }
        "jellyfin_login" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                base_url: String,
                username: String,
                password: String,
            }
            let args: Args = deserialize(payload)?;
            let result =
                app_core::jellyfin_login(&args.base_url, &args.username, &args.password, None)
                    .map_err(|e| ApiError::bad_request(e.to_string()))?;
            Ok(serde_json::to_value(result).map_err(serde_err)?)
        }
        "jellyfin_ping" => {
            Ok(serde_json::to_value(app_core::jellyfin_ping_current()).map_err(serde_err)?)
        }
        "navidrome_login" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                base_url: String,
                username: String,
                password: String,
            }
            let args: Args = deserialize(payload)?;
            let result = app_core::navidrome_login(&args.base_url, &args.username, &args.password)
                .map_err(|e| ApiError::bad_request(e.to_string()))?;
            Ok(serde_json::to_value(result).map_err(serde_err)?)
        }
        "navidrome_ping" => {
            Ok(serde_json::to_value(app_core::navidrome_ping_current()).map_err(serde_err)?)
        }
        "plex_begin_pin" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                #[serde(default)]
                client_id: Option<String>,
            }
            let args: Args = deserialize(payload)?;
            let result =
                tokio::task::spawn_blocking(move || app_core::plex_begin_pin(args.client_id))
                    .await
                    .map_err(blocking_task_err)?
                    .map_err(|error| ApiError::bad_request(error.to_string()))?;
            Ok(serde_json::to_value(result).map_err(serde_err)?)
        }
        "plex_poll_pin" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                pin_id: String,
                client_id: String,
            }
            let args: Args = deserialize(payload)?;
            let result = tokio::task::spawn_blocking(move || {
                app_core::plex_poll_pin(&args.pin_id, &args.client_id)
            })
            .await
            .map_err(blocking_task_err)?
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
            Ok(serde_json::to_value(result).map_err(serde_err)?)
        }
        "plex_manual_login" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                base_url: String,
                access_token: String,
                #[serde(default)]
                client_id: Option<String>,
            }
            let args: Args = deserialize(payload)?;
            let result = tokio::task::spawn_blocking(move || {
                app_core::plex_manual_login(&args.base_url, &args.access_token, args.client_id)
            })
            .await
            .map_err(blocking_task_err)?
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
            Ok(serde_json::to_value(result).map_err(serde_err)?)
        }
        "plex_ping" => {
            let result = tokio::task::spawn_blocking(app_core::plex_ping_current)
                .await
                .map_err(blocking_task_err)?;
            Ok(serde_json::to_value(result).map_err(serde_err)?)
        }
        "load_songs" => {
            #[derive(Deserialize)]
            struct Args {
                params: LoadSongsParams,
            }
            let args: Args = deserialize(payload)?;
            Ok(serde_json::to_value(SongsStore::load(&args.params)).map_err(serde_err)?)
        }
        "load_songs_by_hashes" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                file_hashes: Vec<String>,
            }
            let args: Args = deserialize(payload)?;
            Ok(
                serde_json::to_value(SongsStore::load_by_hashes(&args.file_hashes))
                    .map_err(serde_err)?,
            )
        }
        "load_songs_meta" => Ok(serde_json::to_value(SongsStore::load_meta()).map_err(serde_err)?),
        "load_analysis_diagnostics" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args { file_hash: String }
            let args: Args = deserialize(payload)?;
            Ok(app_core::load_analysis_diagnostics(&args.file_hash).unwrap_or(Value::Null))
        }
        "load_analysis_queue" => {
            Ok(serde_json::to_value(AnalysisQueue::load()).map_err(serde_err)?)
        }
        "load_library_menu_items" => {
            let items: LibraryMenuItems = app_core::load_library_menu_items()
                .map_err(|e| ApiError::internal(e.to_string()))?;
            Ok(serde_json::to_value(items).map_err(serde_err)?)
        }

        // ── Analyzer ─────────────────────────────────────────────────────
        "enqueue" => {
            let args: SongTargetArgs = deserialize(payload)?;
            Ok(Value::from(
                app_core::enqueue(args.target).map_err(ApiError::internal)?,
            ))
        }
        "cancel_analysis" => {
            let args: SongTargetArgs = deserialize(payload)?;
            Ok(Value::from(
                app_core::cancel_analysis(args.target).map_err(ApiError::internal)?,
            ))
        }
        "delete_song_cache" => {
            let args: SongTargetArgs = deserialize(payload)?;
            Ok(Value::from(
                app_core::delete_cache(args.target).map_err(ApiError::internal)?,
            ))
        }
        "reanalyze_transcript" => {
            let args: SongTargetLanguageArgs = deserialize(payload)?;
            Ok(Value::from(
                app_core::reanalyze_transcript(args.target, args.language)
                    .map_err(ApiError::internal)?,
            ))
        }
        "reanalyze_full" => {
            let args: SongTargetArgs = deserialize(payload)?;
            Ok(Value::from(
                app_core::reanalyze_full(args.target).map_err(ApiError::internal)?,
            ))
        }
        "realign" => {
            let args: SongTargetLanguageArgs = deserialize(payload)?;
            Ok(Value::from(
                app_core::realign(args.target, args.language).map_err(ApiError::internal)?,
            ))
        }
        "reanalyze_force_transcribe" => {
            let args: SongTargetArgs = deserialize(payload)?;
            Ok(Value::from(
                app_core::reanalyze_force_transcribe(args.target).map_err(ApiError::internal)?,
            ))
        }
        "refresh_metadata" => {
            let args: SongTargetArgs = deserialize(payload)?;
            let count =
                tokio::task::spawn_blocking(move || app_core::refresh_metadata(args.target))
                    .await
                    .map_err(|e| ApiError::internal(e.to_string()))?
                    .map_err(ApiError::internal)?;
            Ok(Value::from(count))
        }
        "shift_key" => shift_key_cmd(events, payload),
        "shift_tempo" => shift_tempo_cmd(events, payload),

        // ── Lyrics ───────────────────────────────────────────────────────
        "load_lyrics" => {
            let args: FileHashArgs = deserialize(payload)?;
            Ok(serde_json::to_value(load_lyrics_file(&args.file_hash)).map_err(serde_err)?)
        }
        "search_lrclib_lyrics" => {
            let args: FileHashArgs = deserialize(payload)?;
            let candidates =
                tokio::task::spawn_blocking(move || search_lrclib_for_hash(&args.file_hash))
                    .await
                    .map_err(blocking_task_err)?;
            Ok(serde_json::to_value(candidates).map_err(serde_err)?)
        }
        "save_lyrics" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                file_hash: String,
                lines: Vec<String>,
            }
            let args: Args = deserialize(payload)?;
            save_lyrics_and_realign(&args.file_hash, args.lines).map_err(ApiError::bad_request)?;
            Ok(Value::Null)
        }
        "provide_lrc" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                file_hash: String,
                lrc_text: String,
                separate_stems: bool,
            }
            let args: Args = deserialize(payload)?;
            app_core::provide_lrc(&args.file_hash, &args.lrc_text, args.separate_stems)
                .map_err(ApiError::bad_request)?;
            Ok(Value::Null)
        }
        "apply_timed_lyrics" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                file_hash: String,
                lrc_text: String,
            }
            let args: Args = deserialize(payload)?;
            app_core::apply_timed_lyrics(&args.file_hash, &args.lrc_text)
                .map_err(ApiError::bad_request)?;
            Ok(Value::Null)
        }
        "align_lrc_lyrics" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                file_hash: String,
                lrc_text: String,
            }
            let args: Args = deserialize(payload)?;
            app_core::align_lrc_lyrics(&args.file_hash, &args.lrc_text)
                .map_err(ApiError::bad_request)?;
            Ok(Value::Null)
        }
        "load_sidecar_lrc" => {
            let args: FileHashArgs = deserialize(payload)?;
            let sidecar = tokio::task::spawn_blocking(move || load_sidecar_lrc(&args.file_hash))
                .await
                .map_err(blocking_task_err)?;
            Ok(serde_json::to_value(sidecar).map_err(serde_err)?)
        }

        // ── Playback ─────────────────────────────────────────────────────
        "load_transcript" => {
            let args: FileHashArgs = deserialize(payload)?;
            app_core::load_transcript(&args.file_hash)
                .map_err(|e| ApiError::internal(e.to_string()))
        }
        "get_audio_paths" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args { file_hash: String, #[serde(default)] instrumental: bool }
            let args: Args = deserialize(payload)?;
            let paths = if args.instrumental {
                app_core::get_instrumental_request_audio_paths(&args.file_hash)
                    .map_err(|e| ApiError::internal(e.to_string()))?
            } else {
                app_core::get_audio_paths(&args.file_hash)
            };
            Ok(
                serde_json::to_value(paths)
                    .map_err(serde_err)?,
            )
        }
        "ensure_mp3_stems" => ensure_mp3_stems_cmd(events, payload),
        "ensure_playable_source_video" => {
            let args: FileHashArgs = deserialize(payload)?;
            let path = app_core::ensure_playable_source_video(&args.file_hash)
                .ok()
                .flatten();
            Ok(serde_json::to_value(path).map_err(serde_err)?)
        }
        "export_song_nge" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                file_hash: String,
                #[serde(default)]
                dest_dir: Option<String>,
            }
            let args: Args = deserialize(payload)?;
            let dest_dir = state
                .runtime
                .resolve_export_directory(args.dest_dir.as_deref().map(Path::new))
                .map_err(ApiError::bad_request)?;
            let path = tokio::task::spawn_blocking(move || {
                app_core::export_song_nge(&args.file_hash, &dest_dir)
            })
            .await
            .map_err(blocking_task_err)?
            .map_err(|error| ApiError::bad_request(error.to_string()))?;
            Ok(Value::String(path.to_string_lossy().into_owned()))
        }
        "fetch_pixabay_videos" => fetch_pixabay_videos_cmd(events, payload),

        // ── Vendor & Managed Tools ───────────────────────────────────────
        "is_ready" => Ok(Value::Bool(app_core::is_ready())),
        "trigger_setup" => vendor::trigger_setup(events, payload),
        "get_tools_status" => {
            let overview = tokio::task::spawn_blocking(app_core::get_tools_overview)
                .await
                .map_err(blocking_task_err)?;
            Ok(serde_json::to_value(overview).map_err(serde_err)?)
        }
        "ensure_tool" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                tool: app_core::ToolKind,
                #[serde(default = "default_true")]
                blocking: bool,
            }
            let args: Args = deserialize(payload)?;
            let events_after = events.clone();
            let status = tokio::task::spawn_blocking(move || {
                app_core::ensure_tool(args.tool, args.blocking)?;
                Ok::<app_core::ToolStatusInfo, app_core::ToolError>(app_core::get_tool_status(
                    args.tool,
                ))
            })
            .await
            .map_err(blocking_task_err)?
            .map_err(|err| ApiError::internal(err.message))?;
            events_after.emit("tools-status-changed", &app_core::get_tools_overview());
            Ok(serde_json::to_value(status).map_err(serde_err)?)
        }
        "cancel_tool_download" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                tool: app_core::ToolKind,
            }
            let args: Args = deserialize(payload)?;
            let cancelled = app_core::cancel_tool_download(args.tool);
            Ok(json!({ "cancelled": cancelled }))
        }
        "check_tool_updates" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                #[serde(default)]
                force: bool,
            }
            let args: Args = if payload.is_null() {
                Args { force: true }
            } else {
                deserialize(payload)?
            };
            let overview =
                tokio::task::spawn_blocking(move || app_core::check_tool_updates(args.force))
                    .await
                    .map_err(blocking_task_err)?
                    .map_err(ApiError::internal)?;
            events.emit("tools-status-changed", &overview);
            Ok(serde_json::to_value(overview).map_err(serde_err)?)
        }
        "update_tool" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                tool: app_core::ToolKind,
            }
            let args: Args = deserialize(payload)?;
            let status = tokio::task::spawn_blocking(move || app_core::update_tool(args.tool))
                .await
                .map_err(blocking_task_err)?
                .map_err(|err| ApiError::internal(err.message))?;
            events.emit("tools-status-changed", &app_core::get_tools_overview());
            Ok(serde_json::to_value(status).map_err(serde_err)?)
        }
        "redownload_tool" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                tool: app_core::ToolKind,
            }
            let args: Args = deserialize(payload)?;
            let status = tokio::task::spawn_blocking(move || app_core::redownload_tool(args.tool))
                .await
                .map_err(blocking_task_err)?
                .map_err(|err| ApiError::internal(err.message))?;
            events.emit("tools-status-changed", &app_core::get_tools_overview());
            Ok(serde_json::to_value(status).map_err(serde_err)?)
        }
        "set_tool_override_path" => {
            if !state.runtime.allows_tool_path_override() {
                return Err(ApiError::bad_request(
                    "Tool path overrides cannot be changed from remote web clients",
                ));
            }
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Args {
                tool: app_core::ToolKind,
                #[serde(default)]
                path: Option<String>,
            }
            let args: Args = deserialize(payload)?;
            let status = app_core::set_tool_override_path(args.tool, args.path.as_deref())
                .map_err(ApiError::bad_request)?;
            events.emit("tools-status-changed", &app_core::get_tools_overview());
            Ok(serde_json::to_value(status).map_err(serde_err)?)
        }

        _ => Err(CommandError {
            status: 404,
            message: format!("unknown command {name}"),
        }),
    }
}

fn read_log_tail() -> String {
    const MAX_BYTES: u64 = 64 * 1024;

    let path = app_core::default_nightingale_dir().join("nightingale.log");
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };

    let len = file.metadata().map(|meta| meta.len()).unwrap_or(0);
    if len > MAX_BYTES && file.seek(SeekFrom::Start(len - MAX_BYTES)).is_err() {
        return String::new();
    }

    let mut bytes = Vec::new();
    if file.read_to_end(&mut bytes).is_err() {
        return String::new();
    }

    let text = String::from_utf8_lossy(&bytes);
    // Drop the partial first line of a tail read and a line still being written.
    let text = if len > MAX_BYTES {
        text.split_once('\n').map_or("", |(_, rest)| rest)
    } else {
        &text
    };

    text.rfind('\n')
        .map_or(text, |end| &text[..=end])
        .to_string()
}

fn serde_err(e: serde_json::Error) -> ApiError {
    ApiError::internal(format!("serialise: {e}"))
}

fn blocking_task_err(error: tokio::task::JoinError) -> ApiError {
    ApiError::internal(format!("blocking command failed: {error}"))
}

fn deserialize<T: for<'de> Deserialize<'de>>(value: Value) -> Result<T, ApiError> {
    serde_json::from_value(value).map_err(|e| ApiError::bad_request(format!("invalid args: {e}")))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct NameArgs {
    name: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FileHashArgs {
    file_hash: String,
}

#[derive(Deserialize)]
struct SongTargetArgs {
    target: SongTarget,
}

#[derive(Deserialize)]
struct SongTargetLanguageArgs {
    target: SongTarget,
    #[serde(default)]
    language: Option<String>,
}

#[derive(Deserialize)]
struct SaveConfigArgs {
    config: AppConfig,
}

fn save_config_cmd(events: EventEmitter, payload: Value) -> CmdResult {
    let SaveConfigArgs { mut config } = deserialize(payload)?;
    let _guard = remote_admin::SETTINGS_LOCK.lock()
        .map_err(|_| ApiError::internal("Settings unavailable"))?;
    let current = AppConfig::load();
    // Shared display selectors use focused settings patches. Stale full-config
    // saves from another playback surface must not revert that change.
    config.align_backend = current.align_backend.clone();
    config.auto_continue_delay_secs = current.auto_continue_delay_secs;
    config.background_fit = current.background_fit;
    config.lyrics_chinese_script = current.lyrics_chinese_script;
    config.lyrics_romanize_ja = current.lyrics_romanize_ja;
    config.lyrics_romanize_zh = current.lyrics_romanize_zh;
    config.lyrics_romanize_yue = current.lyrics_romanize_yue;
    config.lyrics_romanize_ko = current.lyrics_romanize_ko;
    let was_auto_analyze = current.auto_analyze();
    // Tool executables are configured only through the dedicated host-only command.
    config.tool_paths = current.tool_paths.clone();
    config.desktop_window = current.desktop_window;
    config.playback_window = current.playback_window;
    config.save();
    events.0.set_monitor_gain(config.mic_monitor_gain());
    if config.auto_analyze() && !was_auto_analyze {
        let _ = app_core::enqueue(SongTarget::Filter {
            filters: Box::new(app_core::LibraryMenuFilters::default()),
        });
    }
    events.emit("remote-admin-settings-changed", &());
    serde_json::to_value(config).map_err(serde_err)
}

#[derive(Deserialize)]
struct AddCustomBackgroundUrlArgs {
    name: String,
    url: String,
}

// Only expose labels, IDs and the selected background to phones, never AppConfig
// (which can include library credentials and local paths).
fn remote_backgrounds(config: &AppConfig) -> Value {
    let backgrounds: Vec<Value> = config
        .custom_backgrounds
        .iter()
        .map(|background| {
            json!({
                "id": background.id,
                "name": background.name,
                "kind": background.background_type,
            })
        })
        .collect();
    let temporary = app_core::temporary_background().map(|b| json!({"id": b.id, "name": b.name, "kind": b.background_type}));
    json!({ "backgrounds": backgrounds, "selected": config.last_background, "temporary": temporary })
}

fn select_remote_background_cmd(events: EventEmitter, payload: Value) -> CmdResult {
    let selection: app_core::BackgroundSelection = deserialize(payload)?;
    let mut config = AppConfig::load();
    let valid = match &selection {
        app_core::BackgroundSelection::BuiltInShader { id } => [
            "plasma", "waves", "nebula", "starfield", "sonar", "voronoi", "vortex",
            "metaballs", "spectrum", "oscilloscope", "pitch-guide",
        ].contains(&id.as_str()),
        app_core::BackgroundSelection::Pixabay => true,
        app_core::BackgroundSelection::Custom { id } => config
            .custom_backgrounds
            .iter()
            .any(|background| background.id == *id),
    };
    if !valid {
        return Err(ApiError::bad_request("background not found"));
    }
    app_core::clear_temporary_background().map_err(ApiError::bad_request)?;
    config.last_background = Some(selection.clone());
    config.save();
    events.emit("remote-background-selected", &selection);
    events.emit("temporary-background-changed", &());
    Ok(remote_backgrounds(&config))
}

fn add_custom_background_url_cmd(payload: Value) -> CmdResult {
    let args: AddCustomBackgroundUrlArgs = deserialize(payload)?;
    let config =
        app_core::add_custom_background_url(args.name, args.url).map_err(ApiError::bad_request)?;
    serde_json::to_value(config).map_err(serde_err)
}

#[derive(Deserialize)]
struct CustomBackgroundIdArgs {
    id: String,
}

fn remove_custom_background_cmd(payload: Value) -> CmdResult {
    let args: CustomBackgroundIdArgs = deserialize(payload)?;
    let config = app_core::remove_custom_background(&args.id).map_err(ApiError::bad_request)?;
    serde_json::to_value(config).map_err(serde_err)
}

fn resolve_custom_background_path_cmd(payload: Value) -> CmdResult {
    let args: CustomBackgroundIdArgs = deserialize(payload)?;
    let path = app_core::resolve_custom_background_path(&args.id).map_err(ApiError::bad_request)?;
    serde_json::to_value(path).map_err(serde_err)
}

fn load_custom_background_shader_cmd(payload: Value) -> CmdResult {
    let args: CustomBackgroundIdArgs = deserialize(payload)?;
    let source =
        app_core::load_custom_background_shader(&args.id).map_err(ApiError::bad_request)?;
    serde_json::to_value(source).map_err(serde_err)
}

fn shift_key_cmd(events: EventEmitter, payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        file_hash: String,
        key: String,
        pitch_ratio: f64,
        key_offset: i32,
    }
    let args: Args = deserialize(payload)?;
    std::thread::spawn(move || {
        let payload =
            shift_key_done_payload(args.file_hash, args.key, args.pitch_ratio, args.key_offset);
        events.emit("shift-key-done", &payload);
    });
    Ok(Value::Null)
}

fn shift_tempo_cmd(events: EventEmitter, payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Args {
        file_hash: String,
        tempo: f64,
    }
    let args: Args = deserialize(payload)?;
    std::thread::spawn(move || {
        let payload = shift_tempo_done_payload(args.file_hash, args.tempo);
        events.emit("shift-tempo-done", &payload);
    });
    Ok(Value::Null)
}

fn ensure_mp3_stems_cmd(events: EventEmitter, payload: Value) -> CmdResult {
    let args: FileHashArgs = deserialize(payload)?;
    std::thread::spawn(move || {
        events.emit(
            "stems-ready",
            &ensure_mp3_stems_ready_payload(args.file_hash),
        );
    });
    Ok(Value::Null)
}

fn fetch_pixabay_videos_cmd(events: EventEmitter, payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args {
        flavor: String,
    }
    let args: Args = deserialize(payload)?;
    let cached = app_core::get_cached_pixabay_videos(&args.flavor);

    let flavor_for_thread = args.flavor.clone();
    let events_clone = events.clone();
    std::thread::spawn(move || {
        let flavor_for_emit = flavor_for_thread.clone();
        app_core::download_pixabay_videos(&flavor_for_thread, move |path, evicted_path| {
            events_clone.emit(
                "pixabay-video-downloaded",
                &PixabayVideoDownloaded::new(flavor_for_emit.clone(), path, evicted_path),
            );
        });
    });

    Ok(json!(cached))
}

#[cfg(test)]
mod room_permission_tests {
    use super::user_command_allowed;

    #[test]
    fn users_have_only_queue_and_read_commands() {
        assert!(user_command_allowed("add_playback_queue_entry"));
        assert!(user_command_allowed("remove_playback_queue_entry"));
        assert!(user_command_allowed("load_playback_progress"));
        assert!(user_command_allowed("load_room_analysis_progress"));
        assert!(!user_command_allowed("load_analysis_queue"));
        assert!(!user_command_allowed("load_analysis_diagnostics"));
        assert!(user_command_allowed("search_online_videos"));
        for command in ["clear_playback_queue", "move_playback_queue_entry", "request_playback_control", "reserve_playback_song", "renew_playback_song", "release_playback_song", "load_remote_admin_settings", "patch_remote_admin_settings", "remove_remote_background", "enqueue", "cancel_analysis", "reanalyze_full", "save_lyrics", "trigger_scan", "create_profile", "delete_profile", "save_config", "select_remote_background", "load_config", "import_online_song", "online_auth_get_overview", "online_auth_set_browser", "online_auth_import_cookies_text", "online_auth_bilibili_qr_start", "ensure_tool", "set_tool_override_path"] {
            assert!(!user_command_allowed(command));
        }
    }
}

fn default_true() -> bool {
    true
}

fn map_online_import_error(error: app_core::OnlineImportError) -> ApiError {
    use app_core::OnlineImportError;

    let message = format!("[{}] {error}", error.code());
    match error {
        OnlineImportError::InvalidUrl(_)
        | OnlineImportError::UnsupportedHost(_)
        | OnlineImportError::SsrfBlocked(_)
        | OnlineImportError::PrivateOrDeleted(_)
        | OnlineImportError::GeoRestricted(_)
        | OnlineImportError::AgeRestricted(_)
        | OnlineImportError::LoginRequired(_)
        | OnlineImportError::MembershipRequired(_)
        | OnlineImportError::AuthExpired(_)
        | OnlineImportError::BrowserLocked(_)
        | OnlineImportError::BrowserDecryptionFailed(_)
        | OnlineImportError::BrowserProfileNotFound(_)
        | OnlineImportError::BrowserPermissionDenied(_)
        | OnlineImportError::CookieInvalid(_)
        | OnlineImportError::LiveStreamUnsupported
        | OnlineImportError::DurationExceeded { .. }
        | OnlineImportError::FileSizeExceeded { .. }
        | OnlineImportError::FormatUnavailable(_)
        | OnlineImportError::AlreadyImporting(_) => ApiError::bad_request(message),
        OnlineImportError::ToolMissing { .. }
        | OnlineImportError::NetworkOrTimeout(_)
        | OnlineImportError::BilibiliSearchBlocked
        | OnlineImportError::BilibiliMediaHttpRejected { .. }
        | OnlineImportError::DownloadFailed(_)
        | OnlineImportError::Io(_) => ApiError::internal(message),
    }
}

async fn import_online_song_cmd(state: CommandState, payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args {
        url: String,
        #[serde(default = "default_true", alias = "autoAnalyze")]
        auto_analyze: bool,
        #[serde(default, alias = "requestId")]
        request_id: Option<String>,
    }
    let args: Args = deserialize(payload)?;
    let runtime = state.runtime.clone();
    let permit = state.online_queue.imports.clone().acquire_owned().await
        .map_err(|_| ApiError::internal("Online downloads unavailable"))?;
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        app_core::import_online_song(&args.url, args.auto_analyze, |progress| {
            let mut event = serde_json::to_value(progress).unwrap_or_default();
            if let Some(request_id) = args.request_id.as_ref().filter(|id| id.len() <= 128)
                && let Some(object) = event.as_object_mut()
            {
                object.insert("requestId".to_owned(), json!(request_id));
            }
            runtime.emit("online-import-progress", event);
        })
    })
    .await
    .map_err(blocking_task_err)?
    .map_err(map_online_import_error)?;
    serde_json::to_value(result).map_err(serde_err)
}

fn online_auth_set_browser_cmd(state: CommandState, payload: Value) -> CmdResult {
    if !state.runtime.supports_local_browser_cookies() {
        return Err(ApiError::bad_request(
            "Local browser cookie import is not available on this server",
        ));
    }
    #[derive(Deserialize)]
    struct Args {
        platform: app_core::OnlineVideoPlatform,
        browser: String,
        #[serde(default)]
        profile: Option<String>,
    }
    let args: Args = deserialize(payload)?;
    let record = app_core::online_auth::set_browser_cookies(
        args.platform,
        &args.browser,
        args.profile.as_deref(),
    )
    .map_err(map_online_import_error)?;
    serde_json::to_value(record).map_err(serde_err)
}

fn online_auth_import_cookies_text_cmd(payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args {
        platform: app_core::OnlineVideoPlatform,
        content: String,
    }
    let args: Args = deserialize(payload)?;
    let record = app_core::online_auth::import_cookies_text(args.platform, &args.content)
        .map_err(map_online_import_error)?;
    serde_json::to_value(record).map_err(serde_err)
}

async fn online_auth_test_cmd(payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args {
        platform: app_core::OnlineVideoPlatform,
    }
    let args: Args = deserialize(payload)?;
    let result = tokio::task::spawn_blocking(move || {
        app_core::online_auth::test_platform_auth(args.platform)
    })
    .await
    .map_err(blocking_task_err)?
    .map_err(map_online_import_error)?;
    serde_json::to_value(result).map_err(serde_err)
}

fn online_auth_clear_cmd(payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args {
        platform: app_core::OnlineVideoPlatform,
    }
    let args: Args = deserialize(payload)?;
    let record = app_core::online_auth::clear_platform_auth(args.platform)
        .map_err(map_online_import_error)?;
    serde_json::to_value(record).map_err(serde_err)
}

async fn online_auth_bilibili_qr_poll_cmd(payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args {
        #[serde(alias = "sessionId")]
        session_id: String,
    }
    let args: Args = deserialize(payload)?;
    let result = tokio::task::spawn_blocking(move || {
        app_core::online_auth::poll_bilibili_qr_login(&args.session_id)
    })
    .await
    .map_err(blocking_task_err)?
    .map_err(map_online_import_error)?;
    serde_json::to_value(result).map_err(serde_err)
}

fn online_auth_bilibili_qr_cancel_cmd(payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args {
        #[serde(alias = "sessionId")]
        session_id: String,
    }
    let args: Args = deserialize(payload)?;
    let cancelled = app_core::online_auth::cancel_bilibili_qr_login(&args.session_id);
    Ok(json!({ "cancelled": cancelled }))
}

