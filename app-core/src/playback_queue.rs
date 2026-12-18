use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::{Song, SongsStore};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaybackQueueEntry {
    pub id: String,
    pub song: Song,
    pub tempo: f64,
    pub key_offset: i32,
    #[serde(default)]
    pub requested_by: Option<String>,
    #[serde(default)]
    pub instrumental: bool,
}

#[derive(Debug, Default)]
pub struct PlaybackQueue {
    entries: Mutex<VecDeque<PlaybackQueueEntry>>,
    next_id: AtomicU64,
}

impl PlaybackQueue {
    pub fn entries(&self) -> Result<Vec<PlaybackQueueEntry>, String> {
        self.entries
            .lock()
            .map(|entries| entries.iter().cloned().collect())
            .map_err(|_| "playback queue lock poisoned".to_string())
    }

    pub fn add(
        &self,
        file_hash: &str,
        source_id: Option<&str>,
        tempo: f64,
        key_offset: i32,
        add_to_front: bool,
        requested_by: Option<&str>,
    ) -> Result<Vec<PlaybackQueueEntry>, String> {
        self.add_with_mode(file_hash, source_id, tempo, key_offset, add_to_front, requested_by, false)
    }

    pub fn add_with_mode(
        &self,
        file_hash: &str,
        source_id: Option<&str>,
        tempo: f64,
        key_offset: i32,
        add_to_front: bool,
        requested_by: Option<&str>,
        instrumental: bool,
    ) -> Result<Vec<PlaybackQueueEntry>, String> {
        let song = SongsStore::load_by_hash(file_hash, source_id)
            .ok_or_else(|| "song not found".to_string())?;
        if matches!(song.origin, crate::SongOrigin::OnlineVideo { .. }) {
            crate::online_import::validate_import_duration(
                song.duration_secs, crate::online_import::ImportLimits::from_env().max_duration_secs,
            ).map_err(|error| error.to_string())?;
        }
        if !song.is_analyzed && !instrumental {
            return Err("song must be analyzed before it can be queued".to_string());
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed).to_string();
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "playback queue lock poisoned".to_string())?;

        let entry = PlaybackQueueEntry {
            id,
            tempo: if instrumental { 1.0 } else if requested_by.is_some() { song.tempo } else { tempo },
            key_offset: if instrumental { 0 } else if requested_by.is_some() { song.key_offset } else { key_offset },
            song,
            requested_by: requested_by.map(str::to_owned),
            instrumental,
        };
        if add_to_front && requested_by.is_none() {
            entries.push_front(entry);
        } else {
            entries.push_back(entry);
        }

        Ok(entries.iter().cloned().collect())
    }

    pub fn move_entry(
        &self,
        id: &str,
        target_index: usize,
    ) -> Result<Vec<PlaybackQueueEntry>, String> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "playback queue lock poisoned".to_string())?;
        let source_index = entries
            .iter()
            .position(|entry| entry.id == id)
            .ok_or_else(|| "queue entry not found".to_string())?;

        if target_index >= entries.len() {
            return Err("queue position out of range".to_string());
        }

        let entry = entries
            .remove(source_index)
            .ok_or_else(|| "queue entry not found".to_string())?;
        let target_index = target_index.min(entries.len());
        entries.insert(target_index, entry);

        Ok(entries.iter().cloned().collect())
    }

    pub fn remove(&self, id: &str) -> Result<Vec<PlaybackQueueEntry>, String> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "playback queue lock poisoned".to_string())?;

        entries.retain(|entry| entry.id != id);

        Ok(entries.iter().cloned().collect())
    }

    /// Ownership check and mutation are atomic under the queue lock.
    pub fn remove_owned(&self, id: &str, owner: &str) -> Result<Vec<PlaybackQueueEntry>, String> {
        let mut entries = self.entries.lock().map_err(|_| "playback queue lock poisoned".to_string())?;
        let position = entries.iter().position(|entry| entry.id == id && entry.requested_by.as_deref() == Some(owner))
            .ok_or_else(|| "You can only remove your own queued songs".to_string())?;
        entries.remove(position);
        Ok(entries.iter().cloned().collect())
    }

    pub fn clear(&self) -> Result<Vec<PlaybackQueueEntry>, String> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "playback queue lock poisoned".to_string())?;

        entries.clear();

        Ok(Vec::new())
    }
}

