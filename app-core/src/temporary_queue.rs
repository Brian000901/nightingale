//! Lifecycle for disposable online queue downloads. Persistent imports and
//! library media are deliberately excluded; cache files can be shared by hash.
use std::{
    collections::HashSet,
    fs, io,
    path::Path,
    sync::{Condvar, LazyLock, Mutex},
};

use crate::{CacheDir, Song, SongOrigin, analyzer, library_db};

static IMPORT_KEYS: LazyLock<(Mutex<HashSet<String>>, Condvar)> =
    LazyLock::new(|| (Mutex::new(HashSet::new()), Condvar::new()));

pub(crate) struct ImportKey(String);
pub(crate) fn lock_import_key(key: String) -> ImportKey {
    let (keys, wake) = &*IMPORT_KEYS;
    let mut keys = keys.lock().unwrap_or_else(|error| error.into_inner());
    while keys.contains(&key) {
        keys = wake.wait(keys).unwrap_or_else(|error| error.into_inner());
    }
    keys.insert(key.clone());
    ImportKey(key)
}
impl Drop for ImportKey {
    fn drop(&mut self) {
        let (keys, wake) = &*IMPORT_KEYS;
        keys.lock().unwrap_or_else(|error| error.into_inner()).remove(&self.0);
        wake.notify_all();
    }
}

fn remove_file(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => fs::remove_file(path),
        Ok(_) => Err(io::Error::other("Not a managed regular file")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn managed_path(path: &Path, directory: &Path) -> bool {
    path.parent().and_then(|parent| parent.canonicalize().ok())
        .zip(directory.canonicalize().ok())
        .is_some_and(|(parent, root)| parent == root)
}

fn is_song_artifact(name: &str, hash: &str) -> bool {
    let Some(suffix) = name.strip_prefix(hash).and_then(|name| name.strip_prefix('_')) else {
        return false;
    };
    matches!(suffix, "transcript.json" | "lyrics.json" | "analysis.json" | "instrumental.mp3" | "vocals.mp3" | "instrumental.ogg" | "vocals.ogg" | "cover.jpg" | "cover.png" | "cover.webp")
        || (suffix.starts_with("transcript_") && suffix.ends_with(".json"))
        || (suffix.starts_with("vocals_") && suffix.ends_with(".mp3.model"))
        || ((suffix.starts_with("instrumental_") || suffix.starts_with("vocals_")) && suffix.ends_with(".mp3"))
}

fn clean_song(song: &Song, cache: &CacheDir) -> Result<(), String> {
    if !matches!(song.origin, SongOrigin::OnlineVideo { temporary: true, .. })
        || song.file_hash.len() != 32
        || !song.file_hash.bytes().all(|c| c.is_ascii_hexdigit())
        || !managed_path(&song.path, &cache.path.join("imports"))
    {
        return Err("not a managed temporary import".into());
    }
    let rows = library_db::load_songs_by_hashes(std::slice::from_ref(&song.file_hash))
        .map_err(|error| error.to_string())?;
    // Keep shared stems/lyrics for other rows even if their bytes are identical.
    let shared_hash = rows.iter().any(|row| row.path != song.path);
    let shared_art = library_db::thumbnail_has_other_reference(song)
        .map_err(|error| error.to_string())?;
    // On Windows an open WebView may still hold this file. Leave the row in
    // place on failure so the next sweep (or startup) can retry.
    remove_file(&song.path).map_err(|error| error.to_string())?;
    if !shared_hash {
        for entry in fs::read_dir(&cache.path).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            let name = entry.file_name();
            if name.to_str().is_some_and(|name| is_song_artifact(name, &song.file_hash)) {
                // A cover may also be referenced by a different media hash.
                if shared_art && song.album_art_path.as_deref() == Some(entry.path().as_path()) {
                    continue;
                }
                remove_file(&entry.path()).map_err(|error| error.to_string())?;
            }
        }
        remove_file(&cache.path.join("playable_videos").join(format!("{}.mp4", song.file_hash)))
            .map_err(|error| error.to_string())?;
    }
    if !shared_art
        && let Some(art) = &song.album_art_path
        && managed_path(art, &cache.path)
        && art.file_name().and_then(|name| name.to_str()).is_some_and(|name| {
            name.split_once("_cover.").is_some_and(|(hash, ext)|
                hash.len() == 32 && hash.bytes().all(|c| c.is_ascii_hexdigit())
                    && matches!(ext, "jpg" | "png" | "webp"))
        })
    {
        remove_file(art).map_err(|error| error.to_string())?;
    }
    library_db::delete_temporary_online_song(song).map_err(|error| error.to_string())?;
    if !shared_hash {
        let _ = library_db::analysis_queue_delete(&song.file_hash);
    }
    Ok(())
}

/// Call only while new downloads and playback-queue mutations are excluded.
/// Startup may pass an empty set because the playback queue is in-memory.
pub fn cleanup_unreferenced_online_songs(protected: &HashSet<String>) -> usize {
    let Ok(songs) = library_db::load_temporary_online_songs() else { return 0; };
    if songs.is_empty() { return 0; }
    let cache = CacheDir::new();
    let mut removed = 0;
    for song in songs {
        if protected.contains(&song.file_hash) {
            continue;
        }
        match analyzer::with_idle_song(&song.file_hash, || clean_song(&song, &cache)) {
            Some(Ok(())) => removed += 1,
            Some(Err(error)) => tracing::debug!(hash = %song.file_hash, %error, "Temporary queue cleanup deferred"),
            None => {}
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn online_search_tests_cleanup_artifact_names_are_exact() {
        let hash = "0123456789abcdef0123456789abcdef";
        assert!(is_song_artifact(&format!("{hash}_instrumental.mp3"), hash));
        assert!(is_song_artifact(&format!("{hash}_vocals_C_1.0.mp3"), hash));
        assert!(is_song_artifact(&format!("{hash}_vocals_C_1.0.mp3.model"), hash));
        assert!(!is_song_artifact(&format!("{hash}other_vocals.mp3"), hash));
        assert!(!is_song_artifact(&format!("{hash}_original.mp4"), hash));
    }
}
