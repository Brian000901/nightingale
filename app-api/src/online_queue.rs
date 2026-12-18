use super::{ApiError, CmdResult, CommandError, CommandState, EventEmitter, deserialize, serde_err};
use app_core::{AnalysisQueue, QueuedStatus, SongTarget, SongsStore};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

struct Request {
    id: String,
    owner: Option<String>,
    url: String,
    title: Option<String>,
    status: &'static str,
    hash: Option<String>,
    error_code: Option<String>,
    instrumental: bool,
    percent: Option<f64>,
    downloaded_bytes: Option<u64>,
    total_bytes: Option<u64>,
    speed: Option<String>,
    eta: Option<String>,
    message: Option<String>,
}

const DOWNLOAD_SLOTS: u32 = 5;
const MAX_PENDING: usize = 32;
const LEASE_TIME: Duration = Duration::from_secs(300);
const RELEASE_GRACE: Duration = Duration::from_secs(15);

pub(super) struct OnlineQueue {
    requests: Mutex<Vec<Request>>,
    pub(super) imports: Arc<Semaphore>,
    searches: Arc<Semaphore>,
    // Serializes queue additions and playback reservations against cleanup.
    pub(super) lifecycle: Mutex<()>,
    leases: Mutex<HashMap<String, (String, Instant)>>,
    cleanup_started: AtomicBool,
}
impl Default for OnlineQueue {
    fn default() -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            imports: Arc::new(Semaphore::new(DOWNLOAD_SLOTS as usize)),
            searches: Arc::new(Semaphore::new(2)),
            lifecycle: Mutex::new(()),
            leases: Mutex::new(HashMap::new()),
            cleanup_started: AtomicBool::new(false),
        }
    }
}
fn owned(request: &Request, owner: Option<&str>) -> bool {
    owner.is_none() || request.owner.as_deref() == owner
}
pub(super) fn load(state: &CommandState, owner: Option<&str>) -> CmdResult {
    let requests = state.online_queue.requests.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
    Ok(json!(requests.iter().map(|r| json!({
        "id": r.id,
        "url": r.url,
        "title": r.title,
        "status": r.status,
        "canRemove": owned(r, owner),
        "errorCode": r.error_code,
        "instrumental": r.instrumental,
        "percent": r.percent,
        "downloadedBytes": r.downloaded_bytes,
        "totalBytes": r.total_bytes,
        "speed": r.speed,
        "eta": r.eta,
        "message": r.message,
    })).collect::<Vec<_>>()))
}
pub(super) fn submit(state: CommandState, payload: Value, owner: Option<&str>) -> CmdResult {
    #[derive(Deserialize)]
    struct Args { url: String, #[serde(default)] instrumental: bool }
    let args: Args = deserialize(payload)?;
    let parsed = app_core::parse_online_url(&args.url).map_err(|_| ApiError::bad_request("Only supported YouTube and Bilibili video URLs are allowed"))?;
    let id = app_core::RemoteControl::default().token;
    let owner = owner.map(str::to_owned);
    {
        let _lifecycle = state.online_queue.lifecycle.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
        let mut requests = state.online_queue.requests.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
        if requests.len() >= MAX_PENDING {
            return Err(ApiError::bad_request("Too many pending song requests"));
        }
        requests.push(Request {
            id: id.clone(),
            owner: owner.clone(),
            url: parsed.canonical_url.clone(),
            title: None,
            status: "queued",
            hash: None,
            error_code: None,
            instrumental: args.instrumental,
            percent: None,
            downloaded_bytes: None,
            total_bytes: None,
            speed: None,
            eta: None,
            message: None,
        });
    }
    let queue = state.clone();
    let url = parsed.canonical_url;
    tokio::spawn(async move {
        if let Err(code) = run(&queue, &id, &url, owner.as_deref(), args.instrumental).await {
            if let Ok(mut requests) = queue.online_queue.requests.lock()
                && let Some(request) = requests.iter_mut().find(|request| request.id == id)
            {
                request.status = "failed";
                request.error_code = Some(code);
            }
        }
    });
    Ok(json!({"accepted": true}))
}
fn update(
    state: &CommandState,
    id: &str,
    status: &'static str,
    title: Option<String>,
    percent: Option<f64>,
    message: Option<String>,
) -> bool {
    let Ok(mut requests) = state.online_queue.requests.lock() else { return false; };
    let Some(request) = requests.iter_mut().find(|r| r.id == id) else { return false; };
    request.status = status;
    request.percent = percent;
    request.message = message;
    if status != "downloading" {
        request.downloaded_bytes = None;
        request.total_bytes = None;
        request.speed = None;
        request.eta = None;
    }
    if title.is_some() { request.title = title; }
    true
}

fn update_download_progress(
    state: &CommandState,
    id: &str,
    progress: &app_core::OnlineImportProgress,
) {
    let Ok(mut requests) = state.online_queue.requests.lock() else { return; };
    let Some(request) = requests.iter_mut().find(|r| r.id == id) else { return; };
    request.percent = progress.percent;
    request.downloaded_bytes = progress.downloaded_bytes;
    request.total_bytes = progress.total_bytes;
    request.speed.clone_from(&progress.speed);
    request.eta.clone_from(&progress.eta);
}
async fn run(state: &CommandState, id: &str, url: &str, owner: Option<&str>, instrumental: bool) -> Result<(), String> {
    let failure = || "request_failed".to_string();
    let song = {
        let permit = state.online_queue.imports.clone().acquire_owned().await.map_err(|_| failure())?;
        if !update(state, id, "downloading", None, None, None) { return Ok(()); }
        let url = url.to_owned();
        let state_for_progress = state.clone();
        let id_for_progress = id.to_owned();
        let result = tokio::task::spawn_blocking(move || {
            // Return the permit with the result so cleanup cannot run before
            // the request's newly downloaded song hash has been registered.
            let result = app_core::import_online_song_for_queue(&url, |progress| {
                update_download_progress(&state_for_progress, &id_for_progress, &progress);
            });
            (result, permit)
        }).await.map_err(|_| failure())?;
        let (result, _permit) = result;
        let song = result.map_err(|error| error.code().to_owned())?.song;
        let mut requests = state.online_queue.requests.lock().map_err(|_| failure())?;
        let Some(request) = requests.iter_mut().find(|request| request.id == id) else { return Ok(()); };
        request.hash = Some(song.file_hash.clone());
        request.title = Some(song.title.clone());
        request.status = "waiting_analysis";
        request.percent = None;
        request.downloaded_bytes = None;
        request.total_bytes = None;
        request.speed = None;
        request.eta = None;
        request.message = None;
        EventEmitter(state.runtime.clone()).emit("online-queue-library-changed", &());
        song
    };
    let hash = song.file_hash;
    let source = song.source_id;
    if instrumental {
        // The request owns this mode, not the song hash. A simultaneous
        // normal karaoke request can still analyze/use the same download.
        let _lifecycle = state.online_queue.lifecycle.lock().map_err(|_| failure())?;
        let mut requests = state.online_queue.requests.lock().map_err(|_| failure())?;
        let Some(index) = requests.iter().position(|r| r.id == id) else { return Ok(()); };
        let entries = state.playback_queue.add_with_mode(&hash, source.as_deref(), 1.0, 0, false, owner, true).map_err(|_| failure())?;
        requests.remove(index);
        EventEmitter(state.runtime.clone()).emit("playback-queue-changed", &entries);
        return Ok(());
    }
    if !song.is_analyzed {
        let _guard = state.online_queue.lifecycle.lock().map_err(|_| failure())?;
        if !state.online_queue.requests.lock().map_err(|_| failure())?.iter().any(|request| request.id == id) {
            return Ok(());
        }
        if !app_core::is_ready() { return Err("analyzer_not_ready".into()); }
        // The existing analyzer has exactly one worker for the whole host.
        app_core::enqueue(SongTarget::Hashes { hashes: vec![hash.clone()] }).map_err(|_| failure())?;
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(7200);
    loop {
        let queue = AnalysisQueue::load();
        let analysis_status = queue.entries.get(&hash).cloned();
        let analysis_detail = queue.details.get(&hash).cloned();
        let (status, percent, message) = match &analysis_status {
            Some(QueuedStatus::Analyzing(pct)) => {
                let effective_pct = analysis_detail
                    .as_ref()
                    .and_then(|d| d.download_percent)
                    .unwrap_or_else(|| (*pct).min(100) as f64);
                let msg = analysis_detail
                    .map(|d| d.message)
                    .filter(|m| !m.is_empty());
                ("analyzing", Some(effective_pct), msg)
            }
            _ => ("waiting_analysis", None, None),
        };
        if !update(state, id, status, None, percent, message) { return Ok(()); }
        if let Some(song) = SongsStore::load_by_hash(&hash, source.as_deref()) {
            if song.is_analyzed {
                let _lifecycle = state.online_queue.lifecycle.lock().map_err(|_| failure())?;
                // Deletion and queue hand-off are atomic relative to cleanup.
                let mut requests = state.online_queue.requests.lock().map_err(|_| failure())?;
                let Some(index) = requests.iter().position(|r| r.id == id) else { return Ok(()); };
                let entries = state.playback_queue.add(&hash, source.as_deref(), song.tempo, song.key_offset, false, owner).map_err(|_| failure())?;
                requests.remove(index);
                EventEmitter(state.runtime.clone()).emit("playback-queue-changed", &entries);
                return Ok(());
            }
        }
        if matches!(analysis_status, Some(QueuedStatus::Failed(_))) || tokio::time::Instant::now() >= deadline { return Err("analysis_failed".into()); }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}
pub(super) fn remove(state: &CommandState, payload: Value, owner: Option<&str>) -> CmdResult {
    let _lifecycle = state.online_queue.lifecycle.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
    #[derive(Deserialize)]
    struct Args { id: String }
    let args: Args = deserialize(payload)?;
    let mut requests = state.online_queue.requests.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
    let index = requests.iter().position(|r| r.id == args.id && owned(r, owner))
        .ok_or_else(|| CommandError { status: 403, message: "Cannot remove this request".into() })?;
    requests.remove(index);
    Ok(Value::Null)
}
pub(super) fn clear(state: &CommandState) -> Result<(), CommandError> {
    state.online_queue.requests.lock().map_err(|_| ApiError::internal("online queue unavailable"))?.clear();
    Ok(())
}



pub(super) async fn search(state: CommandState, payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args {
        platform: app_core::online_import::OnlineVideoPlatform,
        query: String,
    }
    let args: Args = deserialize(payload)?;
    // Bound simultaneous expensive extractor processes across all clients.
    let permit = state.online_queue.searches.clone().try_acquire_owned()
        .map_err(|_| CommandError { status: 429, message: "Search busy; try again shortly".into() })?;
    let results = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        app_core::online_import::search_online_videos(args.platform, &args.query)
    })
        .await.map_err(super::blocking_task_err)?
        .map_err(super::map_online_import_error)?;
    serde_json::to_value(results).map_err(serde_err)
}


/// Playback reservations cover the interval before the entry is removed, audio
/// preparation, playback, and the result screen. Keep files briefly after
/// release to allow WebView/Windows handles to close.
pub(super) fn reserve_playback(state: &CommandState, payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Args { file_hash: String, source_id: Option<String> }
    let args: Args = deserialize(payload)?;
    let _guard = state.online_queue.lifecycle.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
    let song = SongsStore::load_by_hash(&args.file_hash, args.source_id.as_deref())
        .ok_or_else(|| ApiError::bad_request("Song is no longer available"))?;
    let lease = app_core::RemoteControl::default().token;
    state.online_queue.leases.lock().map_err(|_| ApiError::internal("online queue unavailable"))?
        .insert(lease.clone(), (song.file_hash, Instant::now() + LEASE_TIME));
    Ok(json!(lease))
}

pub(super) fn change_playback_lease(state: &CommandState, payload: Value, release: bool) -> CmdResult {
    #[derive(Deserialize)]
    struct Args { lease: String }
    let args: Args = deserialize(payload)?;
    let _guard = state.online_queue.lifecycle.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
    if let Some((_, expires)) = state.online_queue.leases.lock().map_err(|_| ApiError::internal("online queue unavailable"))?.get_mut(&args.lease) {
        *expires = Instant::now() + if release { RELEASE_GRACE } else { LEASE_TIME };
    }
    Ok(Value::Null)
}

pub(super) fn ensure_cleanup_worker(state: &CommandState) {
    if state.online_queue.cleanup_started.swap(true, Ordering::AcqRel) { return; }
    let state = state.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(5)).await;
            let state = state.clone();
            let _ = tokio::task::spawn_blocking(move || cleanup(&state)).await;
        }
    });
}

fn cleanup(state: &CommandState) {
    // Don't touch any files while an import is probing, writing, or promoting
    // an existing temporary entry into a permanent library song.
    let Ok(_permits) = state.online_queue.imports.clone().try_acquire_many_owned(DOWNLOAD_SLOTS) else { return; };
    let Ok(_guard) = state.online_queue.lifecycle.lock() else { return; };
    let Ok(requests) = state.online_queue.requests.lock() else { return; };
    if requests.iter().any(|request| request.status != "failed" && request.hash.is_none()) { return; }
    let mut protected: HashSet<String> = requests.iter()
        .filter(|request| request.status != "failed")
        .filter_map(|request| request.hash.clone()).collect();
    drop(requests);
    let Ok(entries) = state.playback_queue.entries() else { return; };
    protected.extend(entries.into_iter().map(|entry| entry.song.file_hash));
    let Ok(mut leases) = state.online_queue.leases.lock() else { return; };
    let now = Instant::now();
    leases.retain(|_, (_, expires)| *expires > now);
    protected.extend(leases.values().map(|(hash, _)| hash.clone()));
    drop(leases);
    if app_core::cleanup_unreferenced_online_songs(&protected) > 0 {
        EventEmitter(state.runtime.clone()).emit("online-queue-library-changed", &());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn five_shared_download_slots() {
        let queue = OnlineQueue::default();
        let _five = queue.imports.clone().try_acquire_many_owned(5).expect("five slots");
        assert!(queue.imports.clone().try_acquire_owned().is_err());
    }
}
