use super::{ApiError, CmdResult, CommandError, CommandState, EventEmitter, deserialize, serde_err};
use app_core::{AnalysisQueue, QueuedStatus, SongTarget, SongsStore};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::Semaphore;

struct Request {
    id: String,
    owner: Option<String>,
    url: String,
    title: Option<String>,
    status: &'static str,
}

pub(super) struct OnlineQueue {
    requests: Mutex<Vec<Request>>,
    imports: Semaphore,
    searches: std::sync::Arc<Semaphore>,
}
impl Default for OnlineQueue {
    fn default() -> Self {
        Self { requests: Mutex::new(Vec::new()), imports: Semaphore::new(1), searches: std::sync::Arc::new(Semaphore::new(2)) }
    }
}
fn owned(request: &Request, owner: Option<&str>) -> bool {
    owner.is_none() || request.owner.as_deref() == owner
}
pub(super) fn load(state: &CommandState, owner: Option<&str>) -> CmdResult {
    let requests = state.online_queue.requests.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
    Ok(json!(requests.iter().map(|r| json!({
        "id": r.id, "url": r.url, "title": r.title, "status": r.status, "canRemove": owned(r, owner),
    })).collect::<Vec<_>>()))
}
pub(super) fn submit(state: CommandState, payload: Value, owner: Option<&str>) -> CmdResult {
    #[derive(Deserialize)]
    struct Args { url: String }
    let args: Args = deserialize(payload)?;
    let parsed = app_core::parse_online_url(&args.url).map_err(|_| ApiError::bad_request("Only supported YouTube and Bilibili video URLs are allowed"))?;
    let id = app_core::RemoteControl::default().token;
    let owner = owner.map(str::to_owned);
    {
        let mut requests = state.online_queue.requests.lock().map_err(|_| ApiError::internal("online queue unavailable"))?;
        if requests.len() >= 32 || (owner.is_some() && requests.iter().filter(|r| r.owner == owner && r.status != "failed").count() >= 2) {
            return Err(ApiError::bad_request("Too many pending song requests"));
        }
        requests.push(Request { id: id.clone(), owner: owner.clone(), url: parsed.canonical_url.clone(), title: None, status: "queued" });
    }
    let queue = state.clone();
    let url = parsed.canonical_url;
    tokio::spawn(async move {
        if run(&queue, &id, &url, owner.as_deref()).await.is_err() {
            update(&queue, &id, "failed", None);
        }
    });
    Ok(json!({"accepted": true}))
}
fn update(state: &CommandState, id: &str, status: &'static str, title: Option<String>) -> bool {
    let Ok(mut requests) = state.online_queue.requests.lock() else { return false; };
    let Some(request) = requests.iter_mut().find(|r| r.id == id) else { return false; };
    request.status = status;
    if title.is_some() { request.title = title; }
    true
}
async fn run(state: &CommandState, id: &str, url: &str, owner: Option<&str>) -> Result<(), ()> {
    let result = {
        let _permit = state.online_queue.imports.acquire().await.map_err(|_| ())?;
        if !update(state, id, "downloading", None) { return Ok(()); }
        let url = url.to_owned();
        tokio::task::spawn_blocking(move || app_core::import_online_song(&url, false, |_| {}))
            .await.map_err(|_| ())?.map_err(|_| ())?
    };
    let song = result.song;
    if !update(state, id, "analyzing", Some(song.title.clone())) { return Ok(()); }
    let hash = song.file_hash;
    let source = song.source_id;
    if !song.is_analyzed {
        if !app_core::is_ready() { return Err(()); }
        app_core::enqueue(SongTarget::Hashes { hashes: vec![hash.clone()] }).map_err(|_| ())?;
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3600);
    loop {
        if !update(state, id, "analyzing", None) { return Ok(()); }
        if let Some(song) = SongsStore::load_by_hash(&hash, source.as_deref()) {
            if song.is_analyzed {
                // Hold the request lock through the append: deletion cannot race
                // a completed request into resurrecting a canceled entry.
                let mut requests = state.online_queue.requests.lock().map_err(|_| ())?;
                let Some(index) = requests.iter().position(|r| r.id == id) else { return Ok(()); };
                let entries = state.playback_queue.add(&hash, source.as_deref(), song.tempo, song.key_offset, false, owner).map_err(|_| ())?;
                requests.remove(index);
                EventEmitter(state.runtime.clone()).emit("playback-queue-changed", &entries);
                return Ok(());
            }
        }
        if matches!(AnalysisQueue::load().entries.get(&hash), Some(QueuedStatus::Failed(_))) || tokio::time::Instant::now() >= deadline { return Err(()); }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}
pub(super) fn remove(state: &CommandState, payload: Value, owner: Option<&str>) -> CmdResult {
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
