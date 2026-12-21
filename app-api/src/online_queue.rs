use super::{ApiError, CmdResult, CommandError, CommandState, EventEmitter, deserialize, serde_err};
use app_core::{AnalysisQueue, QueuedStatus, SongsStore};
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
    download_progress: Option<app_core::OnlineImportProgress>,
}

const DOWNLOAD_SLOTS: u32 = 5;
const MAX_PENDING: usize = 32;
const LEASE_TIME: Duration = Duration::from_secs(300);
const RELEASE_GRACE: Duration = Duration::from_secs(15);
const REQUEST_COOLDOWN: Duration = Duration::from_secs(10);

pub(super) struct OnlineQueue {
    requests: Mutex<Vec<Request>>,
    pub(super) imports: Arc<Semaphore>,
    searches: Arc<Semaphore>,
    request_cooldowns: Mutex<HashMap<String, Instant>>,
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
            request_cooldowns: Mutex::new(HashMap::new()),
            lifecycle: Mutex::new(()),
            leases: Mutex::new(HashMap::new()),
            cleanup_started: AtomicBool::new(false),
        }
    }
}

impl OnlineQueue {
    /// Limit successful remote requests per guest, across library and online
    /// sources. Holding this lock through acceptance also handles two tabs
    /// submitting simultaneously. Failed submissions never start a cooldown.
    pub(super) fn accept_request<T>(
        &self,
        owner: Option<&str>,
        accept: impl FnOnce() -> Result<T, CommandError>,
    ) -> Result<T, CommandError> {
        let Some(owner) = owner else { return accept(); };
        let mut cooldowns = self.request_cooldowns.lock().map_err(|_| ApiError::internal("queue cooldown unavailable"))?;
        let now = Instant::now();
        cooldowns.retain(|_, deadline| *deadline > now);
        if let Some(deadline) = cooldowns.get(owner) {
            let remaining = deadline.saturating_duration_since(now).as_millis().div_ceil(1000);
            return Err(CommandError { status: 429, message: format!("Please wait {remaining}s before queuing another song") });
        }
        let result = accept()?;
        cooldowns.insert(owner.to_owned(), Instant::now() + REQUEST_COOLDOWN);
        Ok(result)
    }
}

fn owned(request: &Request, owner: Option<&str>) -> bool {
    owner.is_none() || request.owner.as_deref() == owner
}
pub(super) fn load(state: &CommandState, owner: Option<&str>) -> CmdResult {
    let requests = state.online_queue.requests.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
    let analysis = AnalysisQueue::load();
    Ok(json!(requests.iter().map(|r| {
        let percent = r.hash.as_ref().and_then(|hash| match analysis.entries.get(hash) {
            Some(QueuedStatus::Analyzing(percent)) => Some((*percent).min(100)),
            _ => None,
        });
        let status = if r.status == "waiting_analysis" && percent.is_some() { "analyzing" } else { r.status };
        json!({
        "id": r.id, "url": r.url, "title": r.title, "status": status, "canRemove": owned(r, owner), "errorCode": r.error_code, "instrumental": r.instrumental, "analysisProgress": percent, "analysisLive": r.hash.as_ref().and_then(|hash| analysis.live.get(hash)), "downloadProgress": r.download_progress,
        })
    }).collect::<Vec<_>>()))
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
        state.online_queue.accept_request(owner.as_deref(), || {
            let mut requests = state.online_queue.requests.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
            if requests.len() >= MAX_PENDING {
                return Err(ApiError::bad_request("Too many pending song requests"));
            }
            requests.push(Request { id: id.clone(), owner: owner.clone(), url: parsed.canonical_url.clone(), title: None, status: "queued", hash: None, error_code: None, instrumental: args.instrumental, download_progress: None });
            Ok(())
        })?;
    }
    let queue = state.clone();
    let url = parsed.canonical_url;
    tokio::spawn(async move {
        if let Err(code) = run(&queue, &id, &url, owner.as_deref(), args.instrumental).await {
            if let Ok(mut requests) = queue.online_queue.requests.lock()
                && let Some(request) = requests.iter_mut().find(|request| request.id == id)
            {
                request.status = "failed";
                request.download_progress = None;
                request.error_code = Some(code);
            }
        }
    });
    Ok(json!({"accepted": true}))
}
fn update(state: &CommandState, id: &str, status: &'static str, title: Option<String>) -> bool {
    let Ok(mut requests) = state.online_queue.requests.lock() else { return false; };
    let Some(request) = requests.iter_mut().find(|r| r.id == id) else { return false; };
    request.status = status;
    if status != "downloading" {
        request.download_progress = None;
    }
    if title.is_some() { request.title = title; }
    true
}
fn update_download_progress(state: &CommandState, id: &str, progress: app_core::OnlineImportProgress) {
    let Ok(mut requests) = state.online_queue.requests.lock() else { return; };
    if let Some(request) = requests.iter_mut().find(|r| r.id == id && r.status == "downloading") {
        request.download_progress = Some(progress);
    }
}
async fn run(state: &CommandState, id: &str, url: &str, owner: Option<&str>, instrumental: bool) -> Result<(), String> {
    let failure = || "request_failed".to_string();
    let song = {
        let permit = state.online_queue.imports.clone().acquire_owned().await.map_err(|_| failure())?;
        if !update(state, id, "downloading", None) { return Ok(()); }
        let url = url.to_owned();
        let progress_state = state.clone();
        let progress_id = id.to_owned();
        let result = tokio::task::spawn_blocking(move || {
            // Return the permit with the result so cleanup cannot run before
            // the request's newly downloaded song hash has been registered.
            let result = app_core::import_online_song_for_queue(&url, |progress| {
                update_download_progress(&progress_state, &progress_id, progress);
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
        request.download_progress = None;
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
        app_core::enqueue_playback_request(&hash);
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(7200);
    loop {
        let analysis_status = AnalysisQueue::load().entries.get(&hash).cloned();
        let status = if matches!(analysis_status, Some(QueuedStatus::Analyzing(_))) { "analyzing" } else { "waiting_analysis" };
        if !update(state, id, status, None) { return Ok(()); }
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
        if analysis_status.is_none() { return Err("analysis_cancelled".into()); }
        if matches!(analysis_status, Some(QueuedStatus::Failed(_))) || tokio::time::Instant::now() >= deadline { return Err("analysis_failed".into()); }
        tokio::time::sleep(Duration::from_secs(2)).await;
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

    #[test]
    fn queue_cooldown_is_per_guest_and_starts_only_on_acceptance() {
        let queue = OnlineQueue::default();
        assert!(queue.accept_request::<()>(Some("first"), || Err(ApiError::bad_request("rejected"))).is_err());
        assert!(queue.accept_request(Some("first"), || Ok(())).is_ok());
        let rejected = queue.accept_request(Some("first"), || -> Result<(), CommandError> {
            panic!("a second request must not be accepted during the cooldown")
        }).unwrap_err();
        assert_eq!(rejected.status(), 429);
        assert!(queue.accept_request(Some("second"), || Ok(())).is_ok());
        assert!(queue.accept_request(None, || Ok(())).is_ok());
        let mut cooldowns = queue.request_cooldowns.lock().unwrap();
        cooldowns.insert("first".into(), Instant::now() - Duration::from_secs(1));
        drop(cooldowns);
        assert!(queue.accept_request(Some("first"), || Ok(())).is_ok());
    }
}
