//! Local positive-only disk cache for online lyrics providers (LRCLIB / NetEase).
//!
//! Policy:
//! - ONLY successful, non-empty lyrics results are cached locally.
//! - NO negative caching: misses, `nolyric`, timeouts, rate limits, and network
//!   errors are NEVER persisted to cache so they remain retryable later.
//! - Cache entries live under `<songs_cache_dir>/lyrics_provider_cache/` and are
//!   never exported into `.nge` song bundles.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Default positive cache TTL: 30 days.
pub(crate) const POSITIVE_TTL_SECS: u64 = 30 * 24 * 60 * 60;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct CachedLyricPayload {
    pub provider: String,
    pub track_name: String,
    pub artist_name: String,
    pub album_name: String,
    pub duration_secs: f64,
    pub external_id: Option<String>,
    pub synced_lyrics: Option<String>,
    pub plain_lyrics: Option<String>,
    pub yrc_lyrics: Option<String>,
    pub fetched_at: u64,
    pub expires_at: u64,
}

impl CachedLyricPayload {
    pub(crate) fn has_lyrics(&self) -> bool {
        self.synced_lyrics
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || self
                .plain_lyrics
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            || self
                .yrc_lyrics
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Deterministic cache key hashed with SHA-256 so filenames are always safe.
pub(crate) fn cache_key_hash(
    provider: &str,
    norm_title: &str,
    norm_artist: &str,
    duration_secs: Option<f64>,
) -> String {
    let bucket = duration_secs
        .filter(|d| d.is_finite() && *d > 0.0)
        .map(|d| (d / 5.0).round() as i64)
        .unwrap_or(-1);
    let raw = format!("{provider}:{norm_title}:{norm_artist}:{bucket}");
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

pub(crate) struct PositiveLyricsCache {
    dir: PathBuf,
}

impl PositiveLyricsCache {
    pub(crate) fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    fn entry_path(&self, key_hash: &str) -> PathBuf {
        self.dir.join(format!("{key_hash}.json"))
    }

    /// Look up a non-expired successful cached entry. Returns `None` on miss,
    /// expiration, or corrupt JSON.
    pub(crate) fn get(&self, key_hash: &str) -> Option<CachedLyricPayload> {
        let path = self.entry_path(key_hash);
        let raw = std::fs::read_to_string(&path).ok()?;
        let entry: CachedLyricPayload = serde_json::from_str(&raw).ok()?;
        if !entry.has_lyrics() {
            return None;
        }
        let now = now_unix_secs();
        if entry.expires_at > 0 && now > entry.expires_at {
            let _ = std::fs::remove_file(&path);
            return None;
        }
        Some(entry)
    }

    /// Persist a successful lyrics payload atomically. Rejects empty payloads
    /// so negative results are NEVER cached.
    pub(crate) fn put_success(&self, key_hash: &str, mut payload: CachedLyricPayload) -> bool {
        if !payload.has_lyrics() {
            return false;
        }
        let now = now_unix_secs();
        if payload.fetched_at == 0 {
            payload.fetched_at = now;
        }
        if payload.expires_at == 0 {
            payload.expires_at = now.saturating_add(POSITIVE_TTL_SECS);
        }
        if std::fs::create_dir_all(&self.dir).is_err() {
            return false;
        }
        let dest = self.entry_path(key_hash);
        let tmp = self.dir.join(format!("{key_hash}.part"));
        let Ok(json) = serde_json::to_string_pretty(&payload) else {
            return false;
        };
        if std::fs::write(&tmp, json).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return false;
        }
        if std::fs::rename(&tmp, &dest).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return false;
        }
        true
    }

    #[allow(dead_code)]
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cache_dir(suffix: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "nightingale_lyrics_cache_test_{}_{suffix}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        base
    }

    #[test]
    fn caches_successful_payload_and_refuses_negative_caching() {
        let dir = temp_cache_dir("pos_neg");
        let cache = PositiveLyricsCache::new(dir.clone());
        let key = cache_key_hash("netease", "qingtian", "zhoujielun", Some(269.0));

        // Attempting to cache an empty/miss payload MUST be refused.
        let empty = CachedLyricPayload {
            provider: "netease".to_string(),
            track_name: "晴天".to_string(),
            artist_name: "周杰伦".to_string(),
            album_name: String::new(),
            duration_secs: 269.0,
            external_id: Some("186016".to_string()),
            synced_lyrics: None,
            plain_lyrics: None,
            yrc_lyrics: None,
            fetched_at: 0,
            expires_at: 0,
        };
        assert!(!cache.put_success(&key, empty));
        assert!(cache.get(&key).is_none());

        // Caching a valid non-empty result succeeds and can be read back.
        let good = CachedLyricPayload {
            provider: "netease".to_string(),
            track_name: "晴天".to_string(),
            artist_name: "周杰伦".to_string(),
            album_name: "叶惠美".to_string(),
            duration_secs: 269.0,
            external_id: Some("186016".to_string()),
            synced_lyrics: Some("[00:10.00]故事的小黄花".to_string()),
            plain_lyrics: None,
            yrc_lyrics: None,
            fetched_at: 0,
            expires_at: 0,
        };
        assert!(cache.put_success(&key, good));
        let hit = cache.get(&key);
        assert!(hit.is_some());
        if let Some(entry) = hit {
            assert_eq!(entry.synced_lyrics.as_deref(), Some("[00:10.00]故事的小黄花"));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn expired_entry_is_evicted_and_returns_none() {
        let dir = temp_cache_dir("expired");
        let cache = PositiveLyricsCache::new(dir.clone());
        let key = cache_key_hash("lrclib", "song", "artist", Some(200.0));
        let expired = CachedLyricPayload {
            provider: "lrclib".to_string(),
            track_name: "Song".to_string(),
            artist_name: "Artist".to_string(),
            album_name: String::new(),
            duration_secs: 200.0,
            external_id: None,
            synced_lyrics: Some("[00:01.00]Hi".to_string()),
            plain_lyrics: None,
            yrc_lyrics: None,
            fetched_at: 1,
            expires_at: 2, // already expired
        };
        assert!(cache.put_success(&key, expired));
        assert!(cache.get(&key).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
