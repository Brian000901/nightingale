use std::path::{Path, PathBuf};
use std::collections::HashMap;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::{info, warn};
use ts_rs::TS;
use unicode_normalization::UnicodeNormalization;

use crate::analyzer::{
    enqueue_one, is_usdx_song, mark_stems_only, prepare_lrc_no_stems, update_song_analyzed,
};
use crate::cache::CacheDir;
use crate::library_db;
use crate::lrc::{self, ParsedLrc};
use crate::song::{Song, SongOrigin, TranscriptSource, read_transcript_meta};
use crate::usdx::decode_text;

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct LrclibCandidate {
    #[serde(default, alias = "trackName")]
    pub track_name: String,
    #[serde(default, alias = "artistName")]
    pub artist_name: String,
    #[serde(default, alias = "albumName")]
    pub album_name: String,
    #[serde(default, alias = "duration")]
    pub duration_secs: f64,
    #[serde(default, skip_serializing)]
    #[ts(skip)]
    instrumental: bool,
    #[serde(skip_deserializing, default)]
    pub lines: Vec<String>,
    /// Raw LRC (line-level synced lyrics) from LRCLIB, when available. Exposed
    /// to the frontend so the editor can offer timed lyrics without alignment.
    /// `alias` (not `rename`) so it deserializes from LRCLIB's `syncedLyrics`
    /// but still serializes as `synced_lyrics` for the frontend type.
    #[serde(default, alias = "syncedLyrics")]
    pub synced_lyrics: Option<String>,
    #[serde(default, rename = "plainLyrics", skip_serializing)]
    #[ts(skip)]
    plain_lyrics: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct LyricsFile {
    pub lines: Vec<String>,
    /// Per-line time windows from line-timed LRC, parallel to `lines`. When
    /// present, alignment only places each line's words inside its window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(optional)]
    pub windows: Option<Vec<LineWindow>>,
}

/// Start and end of a lyric line, in seconds on the original-tempo timeline.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct LineWindow {
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum SidecarLrcKind {
    Lrc,
    Elrc,
}

impl SidecarLrcKind {
    fn rank(self) -> u8 {
        match self {
            Self::Lrc => 0,
            Self::Elrc => 1,
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Lrc => "lrc",
            Self::Elrc => "elrc",
        }
    }
}

/// An `.lrc` / `.elrc` file found next to a local song's audio. `file_name` is
/// the bare basename so the UI can say which file was picked without ever
/// receiving a directory.
#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct SidecarLrc {
    pub text: String,
    pub file_name: String,
    pub kind: SidecarLrcKind,
}

const SIDECAR_LRC_MAX_BYTES: u64 = 1024 * 1024;

// Matching is intentionally separate from transport: broad searches may return
// unrelated tracks, which are useful for the manual picker but unsafe for ASR alignment.
#[derive(Debug)]
struct LrclibHints {
    titles: Vec<String>,
    artists: Vec<String>,
    vocal_credits: Vec<String>,
    album: String,
    duration: f64,
    online: bool,
}

// OpenCC's first-candidate single-character mapping (Apache-2.0). Fold
// only for matching/query variants; never rewrite the returned lyric text.
static TITLE_FOLD: LazyLock<HashMap<char, char>> = LazyLock::new(|| {
    include_str!("../data/zh-title-fold.txt").lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let mut chars = line.chars();
            Some((chars.next()?, chars.next()?))
        }).collect()
});

fn simplified(text: &str) -> String {
    text.chars().map(|c| TITLE_FOLD.get(&c).copied().unwrap_or(c)).collect()
}

fn match_key(text: &str) -> String {
    simplified(&text.nfkc().flat_map(char::to_lowercase).filter(|c| c.is_alphanumeric()).collect::<String>())
}

// Featured artists are credits, not a different recording/version. Remove
// only credit suffixes, never arbitrary parenthesized text.
fn strip_feature_credit(title: &str) -> &str {
    let title = title.trim();
    for (open, close) in [('(', ')'), ('[', ']'), ('（', '）'), ('【', '】')] {
        if title.ends_with(close) && let Some(start) = title.rfind(open) {
            let credit = title[start + open.len_utf8()..title.len() - close.len_utf8()].trim().to_ascii_lowercase();
            if ["ft.", "feat.", "ft ", "feat ", "featuring "].iter().any(|prefix| credit.starts_with(*prefix))
                && !version_label(&credit)
            {
                return title[..start].trim();
            }
        }
    }
    title
}

fn track_key(text: &str) -> String {
    match_key(strip_feature_credit(text))
}

fn push_title(titles: &mut Vec<String>, title: &str) {
    // Search spellings are not comparison keys. A dot, bracket or semicolon
    // may be part of the official title (e.g. world.execute(me);).
    let title = title.trim();
    if !match_key(title).is_empty() && !titles.iter().any(|old| old == title) {
        titles.push(title.to_owned());
    }
}

fn video_decoration(text: &str) -> bool {
    let key = match_key(text);
    if version_label(text) || text.split_whitespace().any(version_label) {
        return false;
    }
    ["official", "musicvideo", "lyricvideo", "lyrics", "officialaudio", "mv", "pv",
        "visualizer", "完整版", "官方", "歌詞", "歌词", "字幕", "影像版", "4k", "1080p"]
        .iter().any(|tag| key == *tag
            || (tag.len() > 2 && (key.starts_with(*tag) || key.ends_with(*tag))))
        || matches!(key.as_str(), "officialmv" | "officialpv" | "mv完整版" | "pv完整版")
}

// Only strip known video decorations, not meaningful version names (live,
// acoustic, remix, etc.). Quoted titles often follow a series or channel tag.
fn clean_video_title(input: &str) -> String {
    let mut title = input.trim().to_owned();
    loop {
        let mut changed = false;
        for (open, close) in [('(', ')'), ('[', ']'), ('【', '】'), ('（', '）')] {
            if title.ends_with(close)
                && let Some(start) = title.rfind(open)
            {
                let inner = &title[start + open.len_utf8()..title.len() - close.len_utf8()];
                if video_decoration(inner) {
                    title.truncate(start);
                    title = title.trim().to_owned();
                    changed = true;
                    break;
                }
            }
        }
        if !changed { break; }
    }
    // yt-dlp titles sometimes have no brackets around a trailing MV label.
    for suffix in [" official music video", " official video", " official mv", " official pv",
        " lyric video", " official audio", " mv", " pv", " 官方完整版", " PV完整版", " MV完整版"]
    {
        let suffix_lower = suffix.to_ascii_lowercase();
        if title.to_ascii_lowercase().ends_with(suffix_lower.as_str()) {
            title.truncate(title.len() - suffix.len());
            break;
        }
    }
    title.trim().to_owned()
}

fn version_label(text: &str) -> bool {
    let key = match_key(text);
    ["live", "remix", "acoustic", "cover", "instrumental", "remaster", "version", "vip", "bootleg", "spedup", "slowed",
        "現場", "现场", "翻唱", "伴奏", "混音", "純音樂", "纯音乐"]
        .iter().any(|tag| key.starts_with(*tag) || key.ends_with(*tag))
}

fn artist_parts(artist: &str) -> Vec<String> {
    let stripped = artist.trim().strip_suffix(" - Topic").unwrap_or(artist.trim());
    if stripped.is_empty() || stripped.eq_ignore_ascii_case("Unknown Artist") {
        return Vec::new();
    }
    let separated = stripped.replace(" feat. ", "+").replace(" ft. ", "+").replace(" featuring ", "+")
        .replace("  ", "+");
    let mut parts = vec![stripped.to_owned()];
    for part in separated.split(['+', '&', '×', '、', ',']) {
        let part = part.trim();
        if !part.is_empty() && !parts.iter().any(|old| match_key(old) == match_key(part)) {
            parts.push(part.to_owned());
        }
    }
    parts
}

impl LrclibHints {
    fn new(title: &str, artist: &str, album: &str, duration: f64, online: bool) -> Self {
        let mut titles = Vec::new();
        let mut artists = artist_parts(artist);
        if online {
            let cleaned = clean_video_title(title);
            let cleaned = strip_feature_credit(&cleaned).to_owned();
            // Prefer a clearly delimited song title such as 【series】「song」.
            for (open, close) in [('「', '」'), ('『', '』'), ('《', '》')] {
                if let Some((_, rest)) = cleaned.split_once(open)
                    && let Some((name, _)) = rest.split_once(close)
                {
                    let outside = format!("{} {}", cleaned.split_once(open).map(|(prefix, _)| prefix).unwrap_or_default(), rest.split_once(close).map(|(_, suffix)| suffix).unwrap_or_default());
                    if !outside.split_whitespace().any(version_label) {
                        push_title(&mut titles, name);
                    }
                }
            }
            let mut untagged = cleaned.as_str();
            // A leading video category/series tag is not part of the song title.
            if untagged.starts_with('【')
                && let Some((_, rest)) = untagged.split_once('】')
                && !rest.trim().is_empty()
            {
                untagged = rest.trim();
            }
            let has_han = untagged.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c));
            let split = untagged.replace(" - ", "｜").replace(" – ", "｜")
                .replace(" — ", "｜").replace(" | ", "｜").replace(" —", "｜");
            // Unspaced hyphens delimit Chinese video tags, but not Latin
            // titles such as LaVI-Bavellabion inside quotation marks.
            let split = if has_han && !untagged.contains(['「', '『', '《']) { split.replace('-', "｜") } else { split };
            let parts: Vec<_> = split.split('｜').map(str::trim)
                .filter(|s| !s.is_empty() && !video_decoration(s)).collect();
            if parts.len() >= 2 {
                let reversed = parts.len() == 2 && artists.iter().any(|a| match_key(a) == match_key(parts[1]));
                if reversed {
                    push_title(&mut titles, parts[0]);
                } else if parts.len() == 2 && version_label(parts[1]) {
                    // Preserve a genuine alternate recording/version.
                    push_title(&mut titles, untagged);
                } else {
                    // Common form: artist - title (or series - title).
                    push_title(&mut titles, &parts[1..].join(" - "));
                    for a in artist_parts(parts[0]) {
                        if !artists.iter().any(|old| match_key(old) == match_key(&a)) {
                            artists.push(a);
                        }
                    }
                }
            } else if let Some(part) = parts.first() {
                push_title(&mut titles, part);
            }
            push_title(&mut titles, untagged);
            push_title(&mut titles, &cleaned);
        }
        push_title(&mut titles, title);
        Self { titles, artists, vocal_credits: Vec::new(), album: album.to_owned(), duration, online }
    }

    fn from_song(song: &Song) -> Self {
        Self::new(&song.title, &song.artist, &song.album, song.duration_secs,
            matches!(&song.origin, SongOrigin::OnlineVideo { .. }))
    }

    fn with_vocal_credits(mut self, credits: &[String]) -> Self {
        self.vocal_credits = credits.iter().flat_map(|a| artist_parts(a)).collect();
        self
    }

    fn artist_matches(&self, artist: &str) -> bool {
        let parts = artist_parts(artist);
        let hints = if self.vocal_credits.is_empty() { &self.artists } else { &self.vocal_credits };
        hints.iter().any(|hint| {
            let key = match_key(hint);
            key.chars().count() >= 2 && parts.iter().any(|part| match_key(part) == key)
        })
    }

    fn title_similarity(&self, title: &str) -> u32 {
        let key = track_key(title);
        self.titles.iter().map(|hint| similarity(&track_key(hint), &key)).max().unwrap_or(0)
    }

    fn score(&self, result: &LrclibCandidate) -> i64 {
        let title = i64::from(self.title_similarity(&result.track_name)) * 1000;
        let artist = if self.artist_matches(&result.artist_name) { 15_000 } else { 0 };
        let album = if !self.album.is_empty() && match_key(&self.album) == match_key(&result.album_name) { 500 } else { 0 };
        let delta = (result.duration_secs - self.duration).abs();
        let duration = if delta.is_finite() { (5000.0 - delta * 100.0).max(0.0) as i64 } else { 0 };
        title + artist + album + duration
    }

    fn acceptable(&self, result: &LrclibCandidate) -> bool {
        // Similar titles may appear in the manual picker, but never
        // automatically substitute lyrics from a different song or version.
        if !self.titles.iter().any(|title| track_key(title) == track_key(&result.track_name))
            || !self.duration.is_finite() || self.duration <= 0.0
            || !result.duration_secs.is_finite() || result.duration_secs <= 0.0
        {
            return false;
        }
        let delta = (self.duration - result.duration_secs).abs();
        let artist = self.artist_matches(&result.artist_name);
        // A no-lyrics database entry is not sufficient evidence. Require
        // explicit instrumental metadata, exact matching artist and close length.
        if result.instrumental {
            return artist && delta <= 3.0;
        }
        if artist {
            delta <= 30.0 && delta / self.duration <= 0.15
        } else {
            if !self.vocal_credits.is_empty() { return false; }
            let key = track_key(&result.track_name);
            let len = key.chars().count();
            // Some promotional MVs omit part of the studio version. Extend
            // the duration window only for a distinctive primary clean title
            // extracted from a decorated online title; best() rejects ambiguity.
            let cleaned_primary = self.online
                && self.titles.first().is_some_and(|t| track_key(t) == key)
                && self.titles.iter().skip(1).any(|t| track_key(t) != key)
                && len >= 5;
            len >= 4 && (delta <= 8.0
                || (cleaned_primary && delta <= 30.0 && delta / self.duration <= 0.15))
        }
    }

    fn best<'a>(&self, results: &'a [LrclibCandidate]) -> Option<&'a LrclibCandidate> {
        let best = results.iter().filter(|r| self.acceptable(r)).max_by_key(|r| self.score(r))?;
        // Contradictory exact records must not silently suppress lyrics.
        if best.instrumental && results.iter().any(|r| !r.instrumental && self.acceptable(r)) {
            return results.iter().filter(|r| !r.instrumental && self.acceptable(r)).max_by_key(|r| self.score(r));
        }
        if !self.artist_matches(&best.artist_name) {
            let best_parts = artist_parts(&best.artist_name);
            // Different singers with equally plausible title/duration: leave
            // the choice to the editor rather than align the wrong lyrics.
            if results.iter().any(|r| self.acceptable(r)
                && !artist_parts(&r.artist_name).iter().any(|a| best_parts.iter().any(|b| match_key(a) == match_key(b))))
            {
                return None;
            }
        }
        Some(best)
    }

    fn queries(&self, raw_title: &str, raw_artist: &str) -> Vec<String> {
        let mut urls = Vec::new();
        let mut add = |query: String| {
            if !urls.contains(&query) { urls.push(query); }
        };
        let track = |title: &str| format!("track_name={}", urlencoding::encode(title));
        let keyword_query = |title: &str| format!("q={}", urlencoding::encode(title));
        let raw_title = raw_title.trim();
        let known = !raw_artist.trim().is_empty() && !raw_artist.eq_ignore_ascii_case("Unknown Artist");
        if let Some(title) = self.titles.first() {
            // Use the same full-keyword search as LRCLIB's search UI first.
            // Never pass match_key() or a punctuation-stripped value here.
            add(keyword_query(title));
            let artist = self.vocal_credits.first().or(self.artists.get(1)).or(self.artists.first());
            if let Some(artist) = artist {
                add(format!("{}&artist_name={}", track(title), urlencoding::encode(artist)));
            }
            add(track(title));
            if !raw_title.is_empty() {
                add(keyword_query(raw_title));
            }
            let folded = simplified(title);
            if folded != *title { add(track(&folded)); }
            // Preserve the short CJK keyword fallback for differing middle
            // dots, scripts and other punctuation in database records.
            if title.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c)) {
                let chars: Vec<_> = title.chars().filter(|c| c.is_alphanumeric()).collect();
                let keyword: String = chars.iter().take(chars.len().div_ceil(2).max(2)).copied().collect();
                if !keyword.is_empty() {
                    add(keyword_query(&keyword));
                }
            }
            // A second legitimate spelling must not disappear just because
            // its normalized comparison key is identical.
            if let Some(next) = self.titles.get(1) {
                add(keyword_query(next));
                add(track(next));
            }
        }
        if !raw_title.is_empty() {
            if known {
                add(format!("{}&artist_name={}", track(raw_title), urlencoding::encode(raw_artist)));
            }
            add(track(raw_title));
        }
        urls.truncate(8);
        urls
    }
}

fn similarity(left: &str, right: &str) -> u32 {
    if left == right { return if left.is_empty() { 0 } else { 100 }; }
    let a: Vec<_> = left.chars().take(512).collect();
    let b: Vec<_> = right.chars().take(512).collect();
    let max = a.len().max(b.len());
    if max == 0 { return 0; }
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let old = row[j + 1];
            row[j + 1] = (old + 1).min(row[j] + 1).min(diagonal + usize::from(x != y));
            diagonal = old;
        }
    }
    ((max - row[b.len()]) * 100 / max) as u32
}

fn parse_lyric_candidate(mut r: LrclibCandidate) -> Option<LrclibCandidate> {
    r.lines = r.plain_lyrics.as_deref().unwrap_or_default().lines()
        .map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
    if r.synced_lyrics.as_deref().is_some_and(|s| s.trim().is_empty()) {
        r.synced_lyrics = None;
    }
    if !r.lines.is_empty() || r.synced_lyrics.is_some() {
        // A contradictory flag is weaker than actual supplied lyric text.
        r.instrumental = false;
    }
    if r.lines.is_empty() && r.synced_lyrics.is_none() && !r.instrumental { None } else { Some(r) }
}

pub(crate) fn lrclib_candidates(song: &Song) -> Vec<LrclibCandidate> {
    lrclib_candidates_with_hints(song, &LrclibHints::from_song(song))
}
// A rejected query or timed-out request is not evidence that the other
// spellings have no lyrics. Respect rate limits/authentication errors and
// avoid repeated requests when the service is unavailable.
fn lrclib_try_next_query(error: &ureq::Error) -> bool {
    matches!(error, ureq::Error::StatusCode(400 | 404 | 422 | 500) | ureq::Error::Timeout(_))
}

fn lrclib_candidates_with_hints(song: &Song, hints: &LrclibHints) -> Vec<LrclibCandidate> {
    if hints.titles.is_empty() { return Vec::new(); }
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(5))).build();
    let agent = ureq::Agent::new_with_config(config);
    let started = Instant::now();
    let mut results: Vec<LrclibCandidate> = Vec::new();
    for query in hints.queries(&song.title, &song.artist) {
        if started.elapsed() >= Duration::from_secs(18) { break; }
        info!("[lrclib] Searching: {query}");
        let url = format!("https://lrclib.net/api/search?{query}");
        let resp = match agent.get(&url)
            .header("User-Agent", "Nightingale/1.0 (https://github.com/Brian000901/nightingale)")
            .call() {
            Ok(r) => r,
            Err(e) => {
                warn!("[lrclib] Search request failed: {e}");
                if lrclib_try_next_query(&e) { continue; }
                break;
            }
        };
        // Decode each record separately: instrumental or malformed entries
        // must never discard a good lyric returned alongside them.
        let values: Vec<serde_json::Value> = match resp.into_body().read_json() {
            Ok(r) => r,
            Err(e) => {
                warn!("[lrclib] Failed to parse search results: {e}");
                continue;
            }
        };
        for value in values {
            let Ok(candidate) = serde_json::from_value::<LrclibCandidate>(value) else { continue; };
            let Some(candidate) = parse_lyric_candidate(candidate) else { continue; };
            if !results.iter().any(|r| r.track_name == candidate.track_name
                && r.artist_name == candidate.artist_name && r.album_name == candidate.album_name
                && r.duration_secs == candidate.duration_secs && r.lines == candidate.lines
                && r.synced_lyrics == candidate.synced_lyrics && r.instrumental == candidate.instrumental)
            {
                results.push(candidate);
            }
        }
        // A confident artist+title match doesn't need additional network calls.
        if hints.best(&results).is_some_and(|r| !r.instrumental && hints.artist_matches(&r.artist_name) && (hints.duration - r.duration_secs).abs() <= 8.0) { break; }
    }
    results.sort_by_key(|r| std::cmp::Reverse(hints.score(r)));
    info!("[lrclib] Search returned {} usable records", results.len());
    results
}

pub fn search_lrclib_for_hash(file_hash: &str) -> Vec<LrclibCandidate> {
    let Some(song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return Vec::new();
    };
    lrclib_candidates(&song).into_iter().filter(|r| !r.instrumental).collect()
}

pub fn load_lyrics_file(file_hash: &str) -> Option<LyricsFile> {
    let cache = CacheDir::new();
    let path = cache.lyrics_path(file_hash);
    if !path.is_file() {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    serde_json::from_slice::<LyricsFile>(&bytes).ok()
}

/// Read-only lookup of a sidecar LRC next to a local song's audio. Nothing is
/// written; the editor decides whether to save the text. Remote origins point
/// `Song.path` at a cache placeholder and USDX songs at their descriptor, so
/// both are skipped. Any failure is treated as "no sidecar".
pub fn load_sidecar_lrc(file_hash: &str) -> Option<SidecarLrc> {
    let song = library_db::load_song_by_hash(file_hash).ok().flatten()?;
    if !matches!(song.origin, SongOrigin::LocalFile) || song.usdx.is_some() {
        return None;
    }

    let parent = song.path.parent()?;
    let stem = song.path.file_stem()?.to_str()?;
    let (path, kind) = find_sidecar(parent, stem)?;

    // A symlinked sidecar must not read outside the song's own directory.
    let canonical_parent = parent.canonicalize().ok()?;
    let canonical_file = path.canonicalize().ok()?;
    if canonical_file.parent()? != canonical_parent.as_path() {
        return None;
    }

    let metadata = std::fs::metadata(&canonical_file).ok()?;
    if !metadata.is_file() || metadata.len() > SIDECAR_LRC_MAX_BYTES {
        return None;
    }

    let bytes = std::fs::read(&canonical_file).ok()?;
    let text = normalize_newlines(&decode_text(&bytes));
    if text.trim().is_empty() {
        return None;
    }

    Some(SidecarLrc {
        text,
        file_name: path.file_name()?.to_str()?.to_string(),
        kind,
    })
}

/// Windows LRC tools commonly write CRLF; the raw text lands in the editor and
/// is sent back on save, so stray returns are normalised here.
fn normalize_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn match_sidecar_name(name: &str, stem: &str) -> Option<(SidecarLrcKind, bool)> {
    let path = Path::new(name);
    let ext = path.extension()?.to_str()?;
    let kind = if ext.eq_ignore_ascii_case("lrc") {
        SidecarLrcKind::Lrc
    } else if ext.eq_ignore_ascii_case("elrc") {
        SidecarLrcKind::Elrc
    } else {
        return None;
    };
    let file_stem = path.file_stem()?.to_str()?;
    if !file_stem.eq_ignore_ascii_case(stem) {
        return None;
    }
    let exact = file_stem == stem && ext == kind.extension();
    Some((kind, exact))
}

/// Case-insensitive sibling lookup so `Song.LRC` still matches on
/// case-sensitive filesystems. Exact-case names win, then `.lrc` over `.elrc`,
/// then name order so `read_dir` ordering never changes the result.
fn find_sidecar(parent: &Path, stem: &str) -> Option<(PathBuf, SidecarLrcKind)> {
    let mut best: Option<((bool, u8, String), PathBuf, SidecarLrcKind)> = None;
    for entry in std::fs::read_dir(parent).ok()?.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let Some((kind, exact)) = match_sidecar_name(name, stem) else {
            continue;
        };
        // `metadata` follows symlinks; the caller's canonicalize check keeps
        // the target inside the song's directory.
        let path = entry.path();
        if !std::fs::metadata(&path).is_ok_and(|m| m.is_file()) {
            continue;
        }
        let key = (!exact, kind.rank(), name.to_string());
        if best.as_ref().is_none_or(|(current, _, _)| key < *current) {
            best = Some((key, path, kind));
        }
    }
    best.map(|(_, path, kind)| (path, kind))
}

pub fn save_lyrics_and_realign(file_hash: &str, lines: Vec<String>) -> Result<(), String> {
    if is_usdx_song(file_hash) {
        return Err("Cannot edit lyrics for USDX songs".to_string());
    }

    let normalized: Vec<String> = lines
        .into_iter()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    if normalized.is_empty() {
        return Err("Lyrics cannot be empty".to_string());
    }

    store_lyrics_and_realign(
        file_hash,
        &LyricsFile {
            lines: normalized,
            windows: None,
        },
    )
}

/// Save line-timed LRC and realign it: each line keeps its LRC timing as a
/// window and alignment only times the words inside it.
pub fn align_lrc_lyrics(file_hash: &str, lrc_text: &str) -> Result<(), String> {
    if is_usdx_song(file_hash) {
        return Err("Cannot edit lyrics for USDX songs".to_string());
    }

    let parsed = lrc::parse_lrc(lrc_text)?;
    let (lines, windows) = parsed
        .segments
        .iter()
        .map(|segment| {
            (
                segment.text.clone(),
                LineWindow {
                    start: segment.start,
                    end: segment.end,
                },
            )
        })
        .unzip();

    store_lyrics_and_realign(
        file_hash,
        &LyricsFile {
            lines,
            windows: Some(windows),
        },
    )
}

fn store_lyrics_and_realign(file_hash: &str, lyrics: &LyricsFile) -> Result<(), String> {
    let cache = CacheDir::new();
    let previous_language = library_db::load_song_by_hash(file_hash)
        .ok()
        .flatten()
        .and_then(|song| song.language);
    write_lyrics_json(&cache, file_hash, lyrics)
        .map_err(|e| format!("Failed to write lyrics file: {e}"))?;

    let _ = std::fs::remove_file(cache.transcript_path(file_hash));
    cache.delete_transcript_variants(file_hash);

    update_song_analyzed(file_hash, false, previous_language, None, None, None);
    enqueue_one(file_hash);
    Ok(())
}

/// Build the transcript JSON (playback shape) from parsed LRC segments.
fn build_lrc_transcript(
    parsed: &ParsedLrc,
    language: Option<&str>,
    key: Option<&str>,
    tempo: f64,
    no_stems: bool,
) -> serde_json::Value {
    serde_json::json!({
        // Leave language null when unknown so it isn't later mistaken for a
        // forced alignment language override (wav2vec2 has no "unknown" model).
        "language": language,
        "source": "lrc",
        "key": key,
        "tempo": tempo,
        "no_stems": no_stems,
        "segments": parsed.segments,
    })
}

fn write_transcript_json(
    cache: &CacheDir,
    file_hash: &str,
    value: &serde_json::Value,
) -> std::io::Result<()> {
    let out = cache.transcript_path(file_hash);
    let json = serde_json::to_vec_pretty(value).map_err(std::io::Error::other)?;
    std::fs::write(&out, json)
}

/// Provide LRC / Enhanced LRC for a not-yet-analyzed song, building the
/// transcript directly and skipping transcription. When `separate_stems` is
/// true, a stems-only analysis pass is queued (guide vocals + karaoke
/// instrumental); otherwise the song plays over its original mix and the guide
/// control is hidden on playback.
pub fn provide_lrc(file_hash: &str, lrc_text: &str, separate_stems: bool) -> Result<(), String> {
    if is_usdx_song(file_hash) {
        return Err("Cannot provide lyrics for USDX songs".to_string());
    }

    let parsed = lrc::parse_lrc(lrc_text)?;

    let Some(song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return Err("Song not found".to_string());
    };

    let cache = CacheDir::new();
    cache.delete_transcript_variants(file_hash);
    let _ = std::fs::remove_file(cache.lyrics_path(file_hash));

    let language = song.language.clone();

    if separate_stems {
        let value = build_lrc_transcript(&parsed, language.as_deref(), None, 1.0, false);
        write_transcript_json(&cache, file_hash, &value)
            .map_err(|e| format!("Failed to write transcript: {e}"))?;
        // Stays not-analyzed until stem separation finishes.
        update_song_analyzed(file_hash, false, language, None, None, None);
        mark_stems_only(file_hash);
        enqueue_one(file_hash);
    } else {
        let value = build_lrc_transcript(&parsed, language.as_deref(), None, 1.0, true);
        write_transcript_json(&cache, file_hash, &value)
            .map_err(|e| format!("Failed to write transcript: {e}"))?;
        // Playing over the original mix needs no separation. Prepare everything
        // synchronously (materialize audio, detect the key) and only then mark
        // the song ready — no status-queue pass, and no transient window where
        // playback assets aren't in place yet.
        prepare_lrc_no_stems(file_hash).map_err(|e| e.to_string())?;
    }

    Ok(())
}

/// Apply provided timed LRC to an already-analyzed song, rebuilding the
/// transcript directly (no realignment) while keeping the existing stems.
pub fn apply_timed_lyrics(file_hash: &str, lrc_text: &str) -> Result<(), String> {
    if is_usdx_song(file_hash) {
        return Err("Cannot edit lyrics for USDX songs".to_string());
    }

    let parsed = lrc::parse_lrc(lrc_text)?;

    let Some(song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return Err("Song not found".to_string());
    };

    let cache = CacheDir::new();
    let meta = read_transcript_meta(&cache, file_hash);
    // Base (unshifted) key so timings line up with the canonical stems.
    let key = song.key.clone().or(meta.key);
    let no_stems = song.no_stems;

    // Timing changed: drop any tempo-shifted transcript variants and the plain
    // lyrics sidecar, and reset the song back to its base key/tempo.
    cache.delete_transcript_variants(file_hash);
    let _ = std::fs::remove_file(cache.lyrics_path(file_hash));

    let value = build_lrc_transcript(
        &parsed,
        song.language.as_deref(),
        key.as_deref(),
        1.0,
        no_stems,
    );
    write_transcript_json(&cache, file_hash, &value)
        .map_err(|e| format!("Failed to write transcript: {e}"))?;

    let mut updated = song;
    updated.is_analyzed = true;
    updated.transcript_source = Some(TranscriptSource::Lrc);
    updated.key = key;
    updated.override_key = None;
    updated.tempo = 1.0;
    updated.key_offset = 0;
    updated.no_stems = no_stems;
    library_db::update_song_fields(file_hash, &updated).map_err(|e| e.to_string())?;

    Ok(())
}

pub(crate) fn write_lyrics_file(
    cache: &CacheDir,
    file_hash: &str,
    lines: &[String],
) -> std::io::Result<PathBuf> {
    write_lyrics_json(
        cache,
        file_hash,
        &LyricsFile {
            lines: lines.to_vec(),
            windows: None,
        },
    )
}

fn write_lyrics_json(
    cache: &CacheDir,
    file_hash: &str,
    lyrics: &LyricsFile,
) -> std::io::Result<PathBuf> {
    let out = cache.lyrics_path(file_hash);
    let json = serde_json::to_vec_pretty(lyrics).map_err(std::io::Error::other)?;
    std::fs::write(&out, json)?;
    Ok(out)
}

/// Respect an existing lyric sidecar (including manual edits), then try
/// original-language human CC, NetEase, LRCLIB, original-language automatic CC, ASR.
pub(crate) enum AutomaticLyrics {
    Lyrics(PathBuf),
    Instrumental,
}
pub(crate) fn fetch_automatic_lyrics(song: &Song, cache: &CacheDir) -> Option<AutomaticLyrics> {
    let existing = cache.lyrics_path(&song.file_hash);
    if std::fs::read(&existing).ok()
        .and_then(|bytes| serde_json::from_slice::<LyricsFile>(&bytes).ok())
        .is_some_and(|lyrics| lyrics.lines.iter().any(|line| !line.trim().is_empty()))
    {
        return Some(AutomaticLyrics::Lyrics(existing));
    }
    let captions = crate::youtube_captions::YoutubeCaptions::probe(song);
    let from_cc = |automatic| {
        let lines = captions.as_ref()?.download(cache, automatic)?;
        // Realign the supplied words against separated vocals, rather than
        // assuming the video's line-level display timestamps are word timing.
        write_lyrics_file(cache, &song.file_hash, &lines).ok()
    };
    let hints = LrclibHints::from_song(song).with_vocal_credits(
        captions.as_ref().map(|c| c.vocal_credits.as_slice()).unwrap_or_default());
    from_cc(false).map(AutomaticLyrics::Lyrics)
        .or_else(|| fetch_netease_lyrics(song, cache, &hints))
        .or_else(|| fetch_lrclib_lyrics(song, cache, &hints))
        .or_else(|| from_cc(true).map(AutomaticLyrics::Lyrics))
}

// NetEase's public web endpoints are informal, so a timeout, denial, bad
// schema, ambiguous recording or missing lyric should simply fall back.
fn netease_search_records(value: &serde_json::Value) -> Vec<(u64, LrclibCandidate)> {
    if value.get("code").and_then(|v| v.as_u64()) != Some(200) { return Vec::new(); }
    value.pointer("/result/songs").and_then(|v| v.as_array()).into_iter().flatten()
        .filter_map(|song| {
            let id = song.get("id")?.as_u64()?;
            let track_name = song.get("name")?.as_str()?.to_owned();
            let artist_name = song.get("artists").or_else(|| song.get("ar"))?.as_array()?
                .iter().filter_map(|a| a.get("name")?.as_str()).collect::<Vec<_>>().join(" + ");
            let duration_secs = song.get("duration").or_else(|| song.get("dt"))?.as_f64()? / 1000.0;
            let album_name = song.get("album").or_else(|| song.get("al")).and_then(|a| a.get("name"))
                .and_then(|v| v.as_str()).unwrap_or_default().to_owned();
            Some((id, LrclibCandidate { track_name, artist_name, album_name, duration_secs,
                instrumental: false, lines: Vec::new(), synced_lyrics: None, plain_lyrics: None }))
        }).collect()
}

fn netease_original_lines(value: &serde_json::Value) -> Option<Vec<String>> {
    if value.get("code").and_then(|v| v.as_u64()) != Some(200) { return None; }
    let original = value.pointer("/lrc/lyric")?.as_str()?;
    let parsed = lrc::parse_lrc(original).ok()?;
    let lines: Vec<String> = parsed.segments.into_iter().map(|segment| segment.text)
        .filter(|text| {
            let value = text.trim();
            if value.is_empty() { return false; }
            let lower = value.to_lowercase();
            // Metadata credits are frequently timed at the beginning of an
            // otherwise empty or instrumental upload. Don't align those as vocals.
            let label = lower.split_once([':', '：']).map(|(key, _)| key.trim());
            !label.is_some_and(|key| ["作词", "作詞", "作曲", "编曲", "編曲", "制作", "製作", "混音", "母带", "母帶",
                "演唱", "歌手", "lyricist", "composer", "arranger", "producer"].contains(&key))
                && !["纯音乐", "純音樂", "instrumental"].iter().any(|prefix| lower.starts_with(*prefix))
        }).collect();
    if lines.len() < 2 || lines.iter().map(|line| line.chars().count()).sum::<usize>() < 12 { return None; }
    Some(lines)
}

fn fetch_netease_lyrics(song: &Song, cache: &CacheDir, hints: &LrclibHints) -> Option<AutomaticLyrics> {
    let title = hints.titles.first()?;
    let agent = ureq::Agent::new_with_config(ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(4))).build());
    let started = Instant::now();
    let mut queries = Vec::new();
    let folded_title = simplified(title);
    if let Some(artist) = hints.vocal_credits.first().or(hints.artists.get(1)).or(hints.artists.first()) {
        queries.push(format!("{folded_title} {}", simplified(artist)));
    }
    queries.push(folded_title.clone());
    if folded_title != *title { queries.push(title.clone()); }
    queries.dedup();
    let mut records: Vec<(u64, LrclibCandidate)> = Vec::new();
    for query in queries {
        if started.elapsed() >= Duration::from_secs(10) { break; }
        let url = format!("https://music.163.com/api/search/get/web?s={}&type=1&limit=20&offset=0", urlencoding::encode(&query));
        let value: serde_json::Value = match agent.get(&url).header("User-Agent", "Nightingale/1.0")
            .header("Referer", "https://music.163.com/").call().ok().and_then(|r| r.into_body().read_json().ok()) {
                Some(value) => value,
                None => break,
            };
        for (id, candidate) in netease_search_records(&value) {
            if !records.iter().any(|(old, _)| *old == id) { records.push((id, candidate)); }
        }
        let candidates: Vec<_> = records.iter().map(|(_, info)| info.clone()).collect();
        // Don't stop on a title-only hit: alternate singers may exist.
        if hints.best(&candidates).is_some_and(|r| hints.artist_matches(&r.artist_name)
            && (hints.duration - r.duration_secs).abs() <= 8.0) { break; }
    }
    let candidates: Vec<_> = records.iter().map(|(_, info)| info.clone()).collect();
    let best = hints.best(&candidates)?;
    // Try a few equivalent records of this recording if the preferred album
    // does not include lyrics, but never silently substitute another singer.
    let mut eligible: Vec<_> = records.iter().filter(|(_, candidate)| {
        hints.acceptable(candidate) && track_key(&candidate.track_name) == track_key(&best.track_name)
            && (candidate.duration_secs - best.duration_secs).abs() <= 8.0
            && artist_parts(&candidate.artist_name).iter().any(|a| artist_parts(&best.artist_name).iter().any(|b| match_key(a) == match_key(b)))
    }).collect();
    eligible.sort_by_key(|(_, candidate)| std::cmp::Reverse(hints.score(candidate)));
    for (id, candidate) in eligible.into_iter().take(2) {
        if started.elapsed() >= Duration::from_secs(14) { break; }
        let url = format!("https://music.163.com/api/song/lyric?id={id}&lv=1");
        let value: serde_json::Value = match agent.get(&url).header("User-Agent", "Nightingale/1.0")
            .header("Referer", "https://music.163.com/").call().ok().and_then(|r| r.into_body().read_json().ok()) {
                Some(value) => value,
                None => continue,
            };
        if let Some(lines) = netease_original_lines(&value) {
            info!("[netease] Using {} original lyric lines for {} by {}", lines.len(), candidate.track_name, candidate.artist_name);
            if let Ok(path) = write_lyrics_file(cache, &song.file_hash, &lines) {
                return Some(AutomaticLyrics::Lyrics(path));
            }
        }
    }
    None
}

fn fetch_lrclib_lyrics(song: &Song, cache: &CacheDir, hints: &LrclibHints) -> Option<AutomaticLyrics> {
    let candidates = lrclib_candidates_with_hints(song, hints);
    let pick = hints.best(&candidates)?;
    if pick.instrumental {
        info!("[lrclib] Confirmed instrumental: {} by {}", pick.track_name, pick.artist_name);
        return Some(AutomaticLyrics::Instrumental);
    }
    // Use synced-only records as plain text when necessary. Line positions
    // are aligned to this video's actual audio, not copied from another MV.
    let lines: Vec<String> = if pick.lines.is_empty() {
        let parsed = pick.synced_lyrics.as_deref().and_then(|lrc| lrc::parse_lrc(lrc).ok())?;
        parsed.segments.into_iter().map(|segment| segment.text)
            .filter(|line| !line.trim().is_empty()).collect()
    } else {
        pick.lines.clone()
    };
    if lines.is_empty() { return None; }
    info!("[lrclib] Extracted {} lines from \"{}\" by \"{}\"", lines.len(), pick.track_name, pick.artist_name);
    match write_lyrics_file(cache, &song.file_hash, &lines) {
        Ok(out) => Some(AutomaticLyrics::Lyrics(out)),
        Err(e) => {
            warn!("[lrclib] Failed to write lyrics: {e}");
            None
        }
    }
}

#[cfg(test)]
mod lrclib_search_tests {
    use super::*;
    use serde_json::json;

    fn candidate(title: &str, artist: &str, duration: f64) -> LrclibCandidate {
        parse_lyric_candidate(serde_json::from_value(json!({
            "trackName": title, "artistName": artist, "duration": duration,
            "albumName": "", "plainLyrics": "Test text", "syncedLyrics": null
        })).unwrap()).unwrap()
    }

    #[test]
    fn noisy_video_title_and_uploader_can_find_a_clean_track() {
        let hints = LrclibHints::new("高捷少女之歌-下一站與你-PV完整版", "Video Channel", "YouTube", 210.0, true);
        let good = candidate("下一站・與你", "KSP + 薛南", 235.0);
        let wrong = candidate("其他歌曲", "Video Channel", 235.0);
        assert_eq!(hints.title_similarity(&good.track_name), 100);
        assert!(hints.queries("高捷少女之歌-下一站與你-PV完整版", "Video Channel")
            .iter().any(|q| q == &format!("track_name={}", urlencoding::encode("下一站與你"))));
        // LRCLIB stores alternate releases with equivalent artist spellings.
        let results = vec![wrong, good,
            candidate("下一站．與你", "KSP   薛南", 235.0),
            candidate("下一站.與你", "KSP", 235.0)];
        assert!(hints.best(&results).is_some());
    }

    #[test]
    fn unknown_artist_still_searches_and_ambiguous_versions_do_not_auto_match() {
        let hints = LrclibHints::new("Example Song", "Unknown Artist", "", 180.0, true);
        assert!(!hints.queries("Example Song", "Unknown Artist").is_empty());
        assert!(hints.best(&[candidate("Example Song", "Singer 1", 180.0),
            candidate("Example Song", "Singer 2", 181.0)]).is_none());
        assert!(hints.best(&[candidate("Example Song", "Singer 1", 260.0)]).is_none());
        assert!(hints.best(&[candidate("Example Songs", "Singer 1", 180.0)]).is_none());
    }

    #[test]
    fn artist_and_duration_rank_the_correct_record() {
        let hints = LrclibHints::new("KSP - Example Song (Official MV)", "Upload Channel", "", 235.0, true);
        let results = vec![candidate("Example Song", "Another Artist", 235.0),
            candidate("Example Song", "KSP + Guest", 238.0)];
        assert_eq!(hints.best(&results).unwrap().artist_name, "KSP + Guest");
        let live = LrclibHints::new("Example Song - Live", "KSP", "", 235.0, true);
        assert!(live.best(&[candidate("Live", "Example Song", 235.0)]).is_none());
    }

    #[test]
    fn feature_credit_and_video_label_match_original_not_remix() {
        let hints = LrclibHints::new("PIKASONIC & Tatsunoshin - Lockdown (ft.NEONA) [Official Video]", "PIKASONIC", "", 211.0, true);
        let records = vec![candidate("Lockdown (KOTONOHOUSE Remix)", "PIKASONIC", 186.0),
            candidate("Lockdown (feat. NEONA)", "PIKASONIC & Tatsunoshin", 211.0)];
        assert_eq!(hints.best(&records).unwrap().track_name, "Lockdown (feat. NEONA)");
        assert!(hints.queries("raw", "PIKASONIC").iter().any(|q| q.starts_with("track_name=Lockdown&")));
    }

    #[test]
    fn punctuation_is_kept_in_exact_keyword_and_track_queries() {
        let title = "world.execute(me);";
        for (raw, artist, online) in [
            (title, "Mili", false),
            (title, "Unknown Artist", true),
            ("Mili - world.execute(me); (Official MV)", "Mili", true),
        ] {
            let hints = LrclibHints::new(raw, artist, "", 210.0, online);
            assert_eq!(hints.titles.first().map(String::as_str), Some(title));
            let queries = hints.queries(raw, artist);
            assert_eq!(queries.first(), Some(&"q=world.execute%28me%29%3B".to_owned()));
            assert!(queries.iter().any(|q| q == "track_name=world.execute%28me%29%3B"));
            assert!(queries.iter().any(|q| q == &format!("q={}", urlencoding::encode(raw))));
            assert!(queries.len() <= 8);
            let records = [candidate(title, "Mili", 210.0)];
            assert_eq!(hints.best(&records).map(|r| r.track_name.as_str()), Some(title));
        }
        let hints = LrclibHints::new("world.execute(me)", "Mili", "", 210.0, true);
        assert_eq!(hints.titles.first().map(String::as_str), Some("world.execute(me)"));
        assert_eq!(hints.queries("world.execute(me)", "Mili")[0], "q=world.execute%28me%29");
    }

    #[test]
    fn equal_comparison_keys_do_not_discard_search_spellings_or_expand_duration() {
        let mut titles = Vec::new();
        push_title(&mut titles, "world.execute(me);");
        push_title(&mut titles, "world.execute(me)");
        push_title(&mut titles, "world.execute(me);");
        assert_eq!(titles, ["world.execute(me);", "world.execute(me)"]);
        assert_eq!(track_key(&titles[0]), track_key(&titles[1]));

        let mut hints = LrclibHints::new("world.execute(me);", "Unknown Artist", "", 210.0, true);
        hints.titles = titles;
        let queries = hints.queries("world.execute(me);", "Unknown Artist");
        assert!(queries.iter().any(|q| q == "q=world.execute%28me%29"));
        assert!(!hints.acceptable(&candidate("world.execute(me);", "Other Singer", 230.0)));
    }

    #[test]
    fn query_specific_errors_allow_fallback_but_rate_limits_stop_search() {
        for status in [400, 404, 422, 500] {
            assert!(lrclib_try_next_query(&ureq::Error::StatusCode(status)));
        }
        for status in [401, 403, 429, 503] {
            assert!(!lrclib_try_next_query(&ureq::Error::StatusCode(status)));
        }
    }

    #[test]
    fn instrumental_requires_matching_artist_and_duration() {
        let hints = LrclibHints::new("Distinct Song", "Artist", "", 180.0, true);
        let record = |artist: &str, secs: f64| parse_lyric_candidate(serde_json::from_value(json!({
            "trackName": "Distinct Song", "artistName": artist, "duration": secs, "instrumental": true
        })).unwrap()).unwrap();
        assert!(hints.best(&[record("Unknown", 180.0)]).is_none());
        assert!(hints.best(&[record("Artist", 200.0)]).is_none());
        assert!(hints.best(&[record("Artist", 181.0)]).unwrap().instrumental);
        assert!(!hints.best(&[record("Artist", 180.0), candidate("Distinct Song", "Artist", 181.0)]).unwrap().instrumental);
    }

    #[test]
    fn netease_supports_simplified_title_and_explicit_vocal_credit() {
        let hints = LrclibHints::new("魔法少女ノ魔女裁判 「LaVI-Bavellabion」 Lyric Video", "Game Channel", "", 248.0, true)
            .with_vocal_credits(&["三木谷奈々".into()]);
        let results = vec![candidate("LaVI-Bavellabion (feat. GUMI)", "SLAVE.V-V-R + GUMI", 249.0),
            candidate("LaVI-Bavellabion", "三木谷奈々", 250.0)];
        assert_eq!(hints.best(&results).unwrap().artist_name, "三木谷奈々");
        assert_eq!(track_key("下一站．與你"), track_key("下一站．与你"));
        let data = json!({"code":200,"result":{"songs":[{"id":123,"name":"Test","artists":[{"name":"Singer"}],"duration":180000}]}});
        let parsed = netease_search_records(&data);
        assert_eq!(parsed[0].0, 123);
        assert_eq!(parsed[0].1.duration_secs, 180.0);
        assert!(netease_original_lines(&json!({"code":200,"lrc":{"lyric":"[00:00.00]純音樂
[00:01.00]作詞: Someone"}})).is_none());
    }

    #[test]
    fn null_plain_lyrics_accepts_synced_only_and_skips_instrumental() {
        let synced = serde_json::from_value(json!({
            "trackName": "Example", "artistName": "Singer", "duration": 235,
            "plainLyrics": null, "syncedLyrics": "[00:01.00]Test text"
        })).unwrap();
        assert!(parse_lyric_candidate(synced).unwrap().synced_lyrics.is_some());
        let instrumental = serde_json::from_value(json!({
            "trackName": "Example", "plainLyrics": null, "syncedLyrics": null
        })).unwrap();
        assert!(parse_lyric_candidate(instrumental).is_none());
    }
}
