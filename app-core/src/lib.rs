mod analyzer;
mod backgrounds;
mod cache;
mod config;
mod error;
mod library_db;
mod library_menu;
mod library_model;
mod lrc;
mod lyrics;
pub mod media_server;
pub mod nge_format;
pub mod online_auth;
pub mod online_import;
mod playback;
mod playback_queue;
mod playback_session;
mod profile;
pub mod remote_bg_upload;
mod remote_control;
mod scanner;
mod secret;
mod song;
mod song_export;
mod source;
pub mod tools;
mod usdx;
mod vendor;
mod vendor_scripts;

pub use analyzer::{
    AnalysisQueue, cancel_analysis, delete_cache, enqueue, realign, reanalyze_force_transcribe,
    reanalyze_full, reanalyze_transcript, refresh_metadata, shutdown_server,
};
pub use backgrounds::{
    BackgroundSelection, CustomBackground, CustomBackgroundKind, CustomBackgroundSource,
    MAX_BACKGROUND_UPLOAD_BYTES, add_custom_background_url, custom_background_kind_for_name,
    custom_background_max_bytes, import_custom_background_file, load_custom_background_shader,
    register_sanitized_image_background, remove_custom_background, resolve_custom_background_path,
    resolve_managed_image_file,
};
pub use cache::{
    CacheDir, CachePaths, CacheStats, cache_roots, change_app_data_path, clear_models,
    clear_videos, default_nightingale_dir, nightingale_dir, normalized_target_path, same_path,
    set_default_data_path, tools_dir,
};
pub use config::{AppConfig, LibrarySource, LibrarySourceEntry, WindowState};
pub use library_db::{init_library, library_db_path};
pub use library_menu::{LibraryMenuItem, LibraryMenuItems, load_library_menu_items};
pub use library_model::{
    LibraryMenuFilters, LoadSongsParams, SongSort, SongSortColumn, SongTarget, SongsMeta,
    SongsStore, SortDirection,
};
pub use lyrics::{
    LineWindow, LrclibCandidate, LyricsFile, SidecarLrc, SidecarLrcKind, align_lrc_lyrics,
    apply_timed_lyrics, load_lyrics_file, load_sidecar_lrc, provide_lrc, save_lyrics_and_realign,
    search_lrclib_for_hash,
};
pub use media_server::{MediaEndpoint, local_media_roots};
pub use online_auth::{
    BilibiliQrPollResult, BilibiliQrPollStatus, BilibiliQrStart, DetectedBrowser,
    DetectedBrowserProfile, OnlineAuthCapabilities, OnlineAuthMethod, OnlineAuthOverview,
    OnlineAuthStatus, OnlineAuthTestResult, PlatformAuthRecord,
};
pub use online_import::{
    DetectedJsRuntime, ImportLimits, JsRuntimeKind, JsRuntimeStatus, OnlineImportError,
    OnlineImportProgress, OnlineVideoMetadata, OnlineVideoPlatform, ParsedOnlineUrl,
    detect_js_runtime, parse_online_url,
};
pub use playback::{
    AudioPaths, PixabayVideoDownloaded, ShiftDone, ShiftResult, StemsReady,
    download_pixabay_videos, ensure_mp3_stems, ensure_mp3_stems_ready_payload,
    ensure_playable_source_video, get_audio_paths, get_cached_pixabay_videos, load_transcript,
    prefetch_one_per_flavor, shift_key, shift_key_done_payload, shift_tempo,
    shift_tempo_done_payload,
};
pub use playback_queue::{PlaybackQueue, PlaybackQueueEntry};
pub use playback_session::{PlaybackPlayer, PlaybackSession, PlaybackSessionStore};
pub use profile::ProfileStore;
pub use remote_bg_upload::{
    CreatedUploadToken, MAX_REMOTE_IMAGE_BYTES, TokenAuthError, UploadScope, UploadTokenManager,
    UploadTokenSessionInfo, configured_token_ttl, global_upload_token_manager,
};
pub use remote_control::{REMOTE_PORT, RemoteControl, RemoteInfo, lan_base, lan_ip};
pub use scanner::{CacheReconcileSummary, reconcile_cache, start_scan};
pub use song::{Song, SongOrigin};
pub use song_export::{export_song_nge, exports_dir};
pub use source::{
    JellyfinAuth, JellyfinSource, MediaSource, NavidromeAuth, NavidromeSource, PlexAuth,
    PlexSource, SourceKind, active_source,
    jellyfin::{
        JellyfinHealth, JellyfinLibrary, JellyfinLoginResult, login as jellyfin_login,
        ping as jellyfin_ping, ping_current as jellyfin_ping_current,
    },
    navidrome::{
        NavidromeHealth, NavidromeLoginResult, login as navidrome_login, ping as navidrome_ping,
        ping_current as navidrome_ping_current,
    },
    plex::{
        PlexHealth, PlexPinPollResult, PlexPinStart, PlexSection, PlexServer,
        begin_pin as plex_begin_pin, manual_login as plex_manual_login, ping as plex_ping,
        ping_current as plex_ping_current, poll_pin as plex_poll_pin,
    },
};
pub use tools::{
    ToolError, ToolErrorKind, ToolKind, ToolPathOverrides, ToolProgressEvent, ToolSource,
    ToolState, ToolStatusInfo, ToolsOverview, cancel_tool_download, check_tool_updates,
    ensure_tool, get_tool_status, get_tools_overview, redownload_tool, register_progress_listener,
    resolve_tool, resolve_tool_path, run_background_bootstrap, set_tool_override_path, update_tool,
};
pub use vendor::{
    SetupFolders, SetupProgress, SetupStep, clear_vendor_dir, is_ready, mark_ready,
    refresh_analyzer_scripts_if_ready, resolve_data_path_input, run_vendor_setup, step_create_venv,
    step_download_ffmpeg, step_download_uv, step_extract_scripts, step_install_packages,
    step_install_python,
};

fn sync_library_meta(config: &AppConfig) -> Result<(), String> {
    let label = config
        .library_sources
        .iter()
        .map(|entry| entry.label.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let count = library_db::count_songs().map_err(|error| error.to_string())?;
    library_db::update_library_meta(&label, count).map_err(|error| error.to_string())
}

pub fn replace_library_sources(sources: Vec<LibrarySource>) -> Result<AppConfig, String> {
    library_db::bump_scan_generation();
    let mut config = AppConfig::load();
    let previous: Vec<String> = config
        .library_sources
        .iter()
        .map(|entry| entry.id.clone())
        .collect();
    config.replace_sources(sources);
    config.last_folder = None;
    config.save();

    for id in previous {
        if config.source_by_id(&id).is_none() {
            library_db::delete_songs_for_source(&id).map_err(|error| error.to_string())?;
            library_db::delete_playlists_for_source(&id).map_err(|error| error.to_string())?;
        }
    }
    library_db::analysis_queue_prune_orphans().map_err(|error| error.to_string())?;

    sync_library_meta(&config)?;
    start_scan();
    Ok(config)
}

pub fn set_library_source(source: LibrarySource) -> Result<AppConfig, String> {
    let mut config = AppConfig::load();
    let previous = config
        .library_sources
        .iter()
        .find(|entry| entry.source.kind() == source.kind())
        .map(|entry| entry.id.clone());
    let entry = config.upsert_source(source);
    config.last_folder = None;
    config.save();

    if let Some(previous) = previous
        && previous != entry.id
    {
        library_db::bump_scan_generation();
        library_db::delete_songs_for_source(&previous).map_err(|error| error.to_string())?;
        library_db::delete_playlists_for_source(&previous).map_err(|error| error.to_string())?;
        library_db::analysis_queue_prune_orphans().map_err(|error| error.to_string())?;
        sync_library_meta(&config)?;
    }

    start_scan();
    Ok(config)
}

pub fn remove_library_source(id: &str) -> Result<AppConfig, String> {
    library_db::bump_scan_generation();
    let mut config = AppConfig::load();
    if !config.remove_source(id) {
        return Err("library source not found".to_string());
    }
    config.save();
    library_db::delete_songs_for_source(id).map_err(|error| error.to_string())?;
    library_db::delete_playlists_for_source(id).map_err(|error| error.to_string())?;
    library_db::analysis_queue_prune_orphans().map_err(|error| error.to_string())?;
    sync_library_meta(&config)?;
    Ok(config)
}

pub fn clear_library_sources() -> Result<AppConfig, String> {
    library_db::bump_scan_generation();
    let mut config = AppConfig::load();
    config.library_sources.clear();
    config.library_source = None;
    config.last_folder = None;
    config.save();
    library_db::replace_all_songs_sorted(&[]).map_err(|error| error.to_string())?;
    library_db::analysis_queue_clear().map_err(|error| error.to_string())?;
    library_db::clear_playlists().map_err(|error| error.to_string())?;
    library_db::update_library_meta("", 0).map_err(|error| error.to_string())?;
    Ok(config)
}

pub fn startup() -> Result<(), String> {
    init_library().map_err(|e| e.to_string())?;

    AnalysisQueue::clear();

    let config = AppConfig::load();
    if let Err(e) = library_db::backfill_source_ids(&config.library_sources) {
        tracing::warn!("Failed to backfill song source ids: {e}");
    }

    let cache = CacheDir::new();

    if let Err(e) = library_db::rewrite_legacy_jellyfin_paths(&cache.path) {
        tracing::warn!("Failed to migrate legacy Jellyfin paths: {e}");
    }

    if let Err(e) = refresh_analyzer_scripts_if_ready() {
        tracing::warn!("Failed to refresh analyzer scripts: {e}");
    }

    if config.auto_analyze() {
        let _ = enqueue(SongTarget::Filter {
            filters: Box::new(LibraryMenuFilters::default()),
        });
    }

    Ok(())
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct OnlineImportResult {
    pub song: Song,
    pub already_existed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_count: Option<u32>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct RemoteBackgroundUploadResult {
    pub background: CustomBackground,
    pub config: AppConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub song: Option<Song>,
}

/// Imports a YouTube or Bilibili video URL into the local Nightingale library
/// via yt-dlp, reusing the existing video playback and ML analysis pipeline.
pub fn import_online_song(
    raw_url: &str,
    auto_analyze: bool,
    on_progress: impl Fn(OnlineImportProgress),
) -> Result<OnlineImportResult, OnlineImportError> {
    let mut parsed = parse_online_url(raw_url)?;
    on_progress(OnlineImportProgress {
        stage: "validating".to_string(),
        message: "Validating URL".to_string(),
        url: parsed.canonical_url.clone(),
        percent: Some(5),
    });

    if parsed.is_short_link {
        parsed = online_import::resolve_b23_short_link(&parsed)?;
    }

    if let Ok(Some(existing)) =
        library_db::find_online_video_song(parsed.platform, &parsed.video_id, parsed.page)
        && existing.path.is_file()
    {
        return Ok(OnlineImportResult {
            song: existing,
            already_existed: true,
            page_count: None,
            warnings: Vec::new(),
        });
    }

    let cache = CacheDir::new();
    let songs_cache = cache::songs_cache_dir();
    let imports_dir = songs_cache.join("imports");
    let limits = ImportLimits::from_env();
    let completed = match online_import::execute_import_pipeline(
        &online_import::RealYtDlpRunner,
        &parsed,
        &limits,
        &imports_dir,
        &songs_cache,
        &on_progress,
    ) {
        Ok(completed) => completed,
        Err(err) => {
            if matches!(
                err,
                OnlineImportError::LoginRequired(_)
                    | OnlineImportError::AgeRestricted(_)
                    | OnlineImportError::MembershipRequired(_)
                    | OnlineImportError::AuthExpired(_)
            ) {
                let was_configured = online_auth::mark_platform_expired_if_configured(
                    parsed.platform,
                    err.code(),
                    &err.to_string(),
                );
                if was_configured && let OnlineImportError::LoginRequired(msg) = err {
                    return Err(OnlineImportError::AuthExpired(msg));
                }
            }
            return Err(err);
        }
    };

    let album_art_path = completed
        .album_art_path
        .or_else(|| song::extract_video_thumbnail_to_cache(&completed.final_path, &cache));

    let source_id = match parsed.platform {
        OnlineVideoPlatform::YouTube => "online-youtube",
        OnlineVideoPlatform::Bilibili => "online-bilibili",
    };
    let album = match parsed.platform {
        OnlineVideoPlatform::YouTube => "YouTube",
        OnlineVideoPlatform::Bilibili => "Bilibili",
    };

    let song = Song {
        path: completed.final_path,
        file_hash: completed.file_hash,
        source_id: Some(source_id.to_string()),
        title: completed.metadata.title,
        artist: completed.metadata.artist,
        album: album.to_string(),
        genre: None,
        duration_secs: completed.metadata.duration_secs,
        album_art_path,
        is_analyzed: false,
        language: None,
        transcript_source: None,
        key: None,
        override_key: None,
        tempo: 1.0,
        key_offset: 0,
        is_video: true,
        usdx: None,
        origin: SongOrigin::OnlineVideo {
            platform: parsed.platform,
            video_id: parsed.video_id,
            source_url: parsed.canonical_url,
            page: parsed.page,
        },
        no_stems: false,
        custom_background_id: None,
    };

    if let Err(error) = library_db::upsert_imported_song(&song) {
        let _ = std::fs::remove_file(&song.path);
        return Err(OnlineImportError::DownloadFailed(format!(
            "failed saving song: {error}"
        )));
    }

    if auto_analyze && is_ready() {
        let _ = enqueue(SongTarget::Hashes {
            hashes: vec![song.file_hash.clone()],
        });
    }

    on_progress(OnlineImportProgress {
        stage: "done".to_string(),
        message: "Import complete".to_string(),
        url: match &song.origin {
            SongOrigin::OnlineVideo { source_url, .. } => source_url.clone(),
            _ => String::new(),
        },
        percent: Some(100),
    });

    let mut warnings = Vec::new();
    for warning in completed.warnings {
        if !warning.trim().is_empty() && !warnings.iter().any(|existing| existing == &warning) {
            warnings.push(warning);
        }
    }

    Ok(OnlineImportResult {
        song,
        already_existed: false,
        page_count: completed.metadata.page_count,
        warnings,
    })
}

/// Persists (or clears when `None`) a per-song custom background override.
pub fn set_song_custom_background(
    file_hash: &str,
    background_id: Option<&str>,
) -> Result<Song, String> {
    let mut song = library_db::load_song_by_hash(file_hash)
        .map_err(|error| format!("failed loading song: {error}"))?
        .ok_or_else(|| "song not found".to_string())?;

    if let Some(bg_id) = background_id {
        let config = AppConfig::load();
        let bg = config
            .custom_backgrounds
            .iter()
            .find(|item| item.id == bg_id)
            .ok_or_else(|| "custom background not found".to_string())?;
        if matches!(bg.source, CustomBackgroundSource::Managed { .. }) {
            let _ = resolve_custom_background_path(bg_id)?;
        }
        song.custom_background_id = Some(bg_id.to_string());
    } else {
        song.custom_background_id = None;
    }

    library_db::update_song_fields(file_hash, &song)
        .map_err(|error| format!("failed saving song background: {error}"))?;
    Ok(song)
}

/// Validates, re-encodes (stripping EXIF), persists, and optionally applies a
/// remotely uploaded image background.
pub fn import_sanitized_remote_background(
    temp_path: &std::path::Path,
    display_name: &str,
    scope: &UploadScope,
) -> Result<RemoteBackgroundUploadResult, String> {
    let ffmpeg = ensure_tool(ToolKind::Ffmpeg, true)
        .map(|r| r.path)
        .map_err(|e| {
            format!(
                "ffmpeg is required to validate and sanitize uploaded images: {}",
                e.message
            )
        })?;
    let sanitized = remote_bg_upload::sanitize_and_reencode_image(
        temp_path,
        &backgrounds::backgrounds_dir(),
        &ffmpeg,
    )
    .map_err(|error| error.to_string())?;

    let (background, config) =
        register_sanitized_image_background(display_name.to_string(), &sanitized)?;

    let song = match scope {
        UploadScope::Song { file_hash } => {
            match set_song_custom_background(file_hash, Some(&background.id)) {
                Ok(song) => Some(song),
                Err(error) => {
                    let _ = remove_custom_background(&background.id);
                    return Err(error);
                }
            }
        }
        UploadScope::Library => None,
    };

    Ok(RemoteBackgroundUploadResult {
        background,
        config,
        song,
    })
}

pub fn qr_svg_for_url(url: &str) -> Option<String> {
    remote_control::qr_svg_public(url)
}
