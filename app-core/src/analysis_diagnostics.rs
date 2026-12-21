//! Per-attempt analysis trace. It observes decisions and never controls them.
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};

use crate::{CacheDir, Song, SongOrigin, library_db, online_import::parse_online_url};

const HISTORY_LIMIT: usize = 5;
const EVENT_LIMIT: usize = 512;
const EVENT_BYTES_LIMIT: usize = 16 * 1024;
const TRACE_BYTES_LIMIT: usize = 512 * 1024;
static WRITE_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone)]
pub(crate) struct Trace {
    started: Instant,
    timestamp: f64,
    events: Arc<Mutex<TraceEvents>>,
}

#[derive(Default)]
struct TraceEvents {
    entries: Vec<Value>,
    dropped: usize,
    bytes: usize,
}

impl Trace {
    pub(crate) fn new() -> Self {
        Self {
            started: Instant::now(),
            timestamp: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64(),
            events: Arc::new(Mutex::new(TraceEvents::default())),
        }
    }

    pub(crate) fn elapsed(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub(crate) fn event(&self, category: &str, name: &str, outcome: &str, data: Value) {
        self.record(json!({"category": category, "name": name, "outcome": outcome, "data": data}));
    }

    pub(crate) fn record(&self, mut event: Value) {
        if !event.is_object() {
            return;
        }
        event["at_seconds"] = json!(self.elapsed());
        if let Ok(mut events) = self.events.lock() {
            let bytes = serde_json::to_vec(&event).map_or(EVENT_BYTES_LIMIT + 1, |value| value.len());
            if events.entries.len() < EVENT_LIMIT && bytes <= EVENT_BYTES_LIMIT && events.bytes + bytes <= TRACE_BYTES_LIMIT {
                events.bytes += bytes;
                events.entries.push(event);
            } else {
                events.dropped += 1;
            }
        }
    }

    pub(crate) fn save(&self, cache: &CacheDir, song: &Song, status: &str, error: Option<&str>) {
        let elapsed = self.elapsed();
        let Ok(events) = self.events.lock() else {
            return;
        };
        let current = json!({
            "timestamp": self.timestamp, "status": status, "audio_duration": song.duration_secs,
            "song": diagnostic_song(song),
            "total_seconds": elapsed,
            "rtf": (song.duration_secs.is_finite() && song.duration_secs > 0.0).then(|| elapsed / song.duration_secs),
            "language": if status.starts_with("ready") { song.language.as_deref() } else { None },
            "transcript_source": if status.starts_with("ready") { song.transcript_source } else { None },
            "lyrics_provider": if status.starts_with("ready") { song.lyrics_provider.as_deref() } else { None },
            "error": error, "events": events.entries, "events_truncated": events.dropped > 0,
            "dropped_events": events.dropped,
        });
        drop(events);
        let Ok(_write_guard) = WRITE_LOCK.lock() else {
            return;
        };
        let path = cache.analysis_diagnostics_path(&song.file_hash);
        let mut attempts = read(&path)
            .and_then(|v| v["attempts"].as_array().cloned())
            .unwrap_or_default();
        attempts.retain(|attempt| attempt["timestamp"].as_f64() != Some(self.timestamp));
        attempts.push(current);
        attempts.sort_by(|a, b| {
            b["timestamp"]
                .as_f64()
                .unwrap_or_default()
                .total_cmp(&a["timestamp"].as_f64().unwrap_or_default())
        });
        attempts.truncate(HISTORY_LIMIT);
        let result = (|| -> std::io::Result<()> {
            let tmp =
                crate::online_import::TempDirGuard::new_in(&cache.path, "analysis_diagnostics")
                    .map_err(std::io::Error::other)?;
            let candidate = tmp.path().join("trace.json");
            std::fs::write(
                &candidate,
                serde_json::to_vec(&json!({"version": 1, "attempts": attempts}))?,
            )?;
            std::fs::rename(candidate, path)
        })();
        if let Err(error) = result {
            tracing::warn!("[analyzer] Could not save analysis diagnostics: {error}");
        }
    }
}

// Only expose public video identifiers. Local file paths and authenticated
// media server URLs are unnecessary for sharing analysis diagnostics.
fn diagnostic_song(song: &Song) -> Value {
    let source_url = match &song.origin {
        SongOrigin::OnlineVideo { source_url, .. } => parse_online_url(source_url).ok().map(|video| video.canonical_url),
        _ => None,
    };
    json!({"title": song.title, "artist": song.artist, "source_url": source_url})
}

fn include_legacy_song_metadata(diagnostics: &mut Value, song: &Song) {
    if let Some(attempts) = diagnostics.get_mut("attempts").and_then(Value::as_array_mut) {
        for attempt in attempts.iter_mut().filter(|attempt| attempt.is_object() && attempt.get("song").is_none()) {
            attempt["song"] = diagnostic_song(song);
        }
    }
}

fn read(path: &Path) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Only exposed through an administrator command. Check the library row before
/// constructing the cache path; arbitrary caller-controlled paths are invalid.
pub fn load_analysis_diagnostics(hash: &str) -> Option<Value> {
    if hash.len() != 32 || !hash.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let song = library_db::load_song_by_hash(hash).ok().flatten()?;
    let mut diagnostics = read(&CacheDir::new().analysis_diagnostics_path(hash))?;
    include_legacy_song_metadata(&mut diagnostics, &song);
    Some(diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_events_are_dropped_without_losing_later_decisions() {
        let trace = Trace::new();
        trace.event("quality", "oversized", "measured", json!({"data": "x".repeat(EVENT_BYTES_LIMIT)}));
        trace.event("lyrics", "candidate", "selected", json!({"provider": "netease"}));
        let events = trace.events.lock().unwrap();
        assert_eq!(events.dropped, 1);
        assert_eq!(events.entries.len(), 1);
        assert_eq!(events.entries[0]["name"], "candidate");
    }

    #[test]
    fn legacy_diagnostics_include_public_video_metadata_without_overwriting_history() {
        let song: Song = serde_json::from_value(json!({
            "path": "private/local/file.mp4", "file_hash": "0123456789abcdef0123456789abcdef",
            "title": "Current title", "artist": "Singer", "album": "YouTube", "duration_secs": 100.0,
            "is_analyzed": true, "is_video": true,
            "origin": {"kind": "online_video", "platform": "youtube", "video_id": "eTplxWaAD8o",
                "source_url": "https://youtu.be/eTplxWaAD8o?si=tracking", "temporary": true}
        })).unwrap();
        let mut diagnostics = json!({"version": 1, "attempts": [{"timestamp": 1},
            {"timestamp": 2, "song": {"title": "Previous title", "artist": "Singer", "source_url": null}}]});
        include_legacy_song_metadata(&mut diagnostics, &song);
        assert_eq!(diagnostics["attempts"][0]["song"], json!({"title": "Current title", "artist": "Singer",
            "source_url": "https://www.youtube.com/watch?v=eTplxWaAD8o"}));
        assert_eq!(diagnostics["attempts"][1]["song"]["title"], "Previous title");
        assert!(!diagnostics.to_string().contains("private/local/file.mp4"));
    }

    #[test]
    fn history_is_persistent_bounded_and_updates_the_same_attempt() {
        let temp =
            crate::online_import::TempDirGuard::new_in(&std::env::temp_dir(), "analysis_trace")
                .unwrap();
        let cache = CacheDir {
            path: temp.path().to_path_buf(),
        };
        let song: Song = serde_json::from_value(json!({
            "path": "test.mp3", "file_hash": "0123456789abcdef0123456789abcdef",
            "title": "test", "artist": "", "album": "", "duration_secs": 100.0,
            "is_analyzed": true, "is_video": false, "transcript_source": "Lyrics",
            "lyrics_provider": "lrclib"
        }))
        .unwrap();
        for index in 0..7 {
            let mut trace = Trace::new();
            trace.timestamp = index as f64;
            trace.event(
                "lyrics",
                "provider_lookup",
                "found",
                json!({"provider": "lrclib"}),
            );
            trace.save(&cache, &song, "ready", None);
            if index == 6 {
                trace.event(
                    "stage",
                    "finalization",
                    "completed",
                    json!({"seconds": 0.1}),
                );
                trace.save(&cache, &song, "ready", None);
            }
        }
        let value = read(&cache.analysis_diagnostics_path(&song.file_hash)).unwrap();
        let attempts = value["attempts"].as_array().unwrap();
        assert_eq!(attempts.len(), HISTORY_LIMIT);
        assert_eq!(attempts[0]["timestamp"], 6.0);
        assert_eq!(attempts[0]["events"].as_array().unwrap().len(), 2);
        assert_eq!(attempts[0]["lyrics_provider"], "lrclib");
        assert_eq!(attempts[0]["song"], json!({"title": "test", "artist": "", "source_url": null}));
        assert_eq!(attempts[4]["timestamp"], 2.0);
    }
}
