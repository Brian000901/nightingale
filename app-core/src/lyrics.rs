use std::path::{Path, PathBuf};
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
    album: String,
    duration: f64,
}

fn match_key(text: &str) -> String {
    text.nfkc().flat_map(char::to_lowercase).filter(|c| c.is_alphanumeric()).collect()
}

fn trim_title(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || "-–—|｜:：\"'「」『』《》【】[]()（）".contains(c))
}

fn push_title(titles: &mut Vec<String>, title: &str) {
    let title = trim_title(title);
    let key = match_key(title);
    if !key.is_empty() && !titles.iter().any(|old| match_key(old) == key) {
        titles.push(title.to_owned());
    }
}

fn video_decoration(text: &str) -> bool {
    let key = match_key(text);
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
    ["live", "remix", "acoustic", "cover", "instrumental", "remaster", "version",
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
            // Prefer a clearly delimited song title such as 【series】「song」.
            for (open, close) in [('「', '」'), ('『', '』'), ('《', '》')] {
                if let Some((_, rest)) = cleaned.split_once(open)
                    && let Some((name, _)) = rest.split_once(close)
                {
                    push_title(&mut titles, name);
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
            let split = if has_han { split.replace('-', "｜") } else { split };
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
        Self { titles, artists, album: album.to_owned(), duration }
    }

    fn from_song(song: &Song) -> Self {
        Self::new(&song.title, &song.artist, &song.album, song.duration_secs,
            matches!(&song.origin, SongOrigin::OnlineVideo { .. }))
    }

    fn artist_matches(&self, artist: &str) -> bool {
        let parts = artist_parts(artist);
        self.artists.iter().any(|hint| {
            let key = match_key(hint);
            key.chars().count() >= 2 && parts.iter().any(|part| match_key(part) == key)
        })
    }

    fn title_similarity(&self, title: &str) -> u32 {
        let key = match_key(title);
        self.titles.iter().map(|hint| similarity(&match_key(hint), &key)).max().unwrap_or(0)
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
        if !self.titles.iter().any(|title| match_key(title) == match_key(&result.track_name))
            || !self.duration.is_finite() || self.duration <= 0.0
            || !result.duration_secs.is_finite() || result.duration_secs <= 0.0
        {
            return false;
        }
        let delta = (self.duration - result.duration_secs).abs();
        if self.artist_matches(&result.artist_name) {
            delta <= 30.0
        } else {
            // An MV may be posted by a different channel. Require a strong
            // title and close duration in that case, not just a search hit.
            match_key(&result.track_name).chars().count() >= 4 && delta <= 8.0
        }
    }

    fn best<'a>(&self, results: &'a [LrclibCandidate]) -> Option<&'a LrclibCandidate> {
        let best = results.iter().filter(|r| self.acceptable(r)).max_by_key(|r| self.score(r))?;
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
        let known = !raw_artist.trim().is_empty() && !raw_artist.eq_ignore_ascii_case("Unknown Artist");
        if known {
            add(format!("{}&artist_name={}", track(raw_title), urlencoding::encode(raw_artist)));
        }
        if let Some(title) = self.titles.first() {
            let artist = self.artists.get(1).or(self.artists.first());
            if let Some(artist) = artist {
                add(format!("{}&artist_name={}", track(title), urlencoding::encode(artist)));
            }
            // Title-only identifies music even if the channel name is wrong.
            add(track(title));
            add(track(raw_title));
            // Try the next cleaned spelling, then keyword search. CJK titles
            // can differ solely in punctuation (e.g. a middle dot).
            if let Some(next) = self.titles.get(1) {
                add(track(next));
            }
            let keyword: String = if title.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c)) {
                let chars: Vec<_> = title.chars().filter(|c| c.is_alphanumeric()).collect();
                chars.iter().take(chars.len().div_ceil(2).max(2)).copied().collect()
            } else {
                title.to_owned()
            };
            if !keyword.is_empty() {
                add(format!("q={}", urlencoding::encode(&keyword)));
            }
        }
        urls.truncate(6);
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
    if r.lines.is_empty() && r.synced_lyrics.is_none() { None } else { Some(r) }
}

pub(crate) fn lrclib_candidates(song: &Song) -> Vec<LrclibCandidate> {
    let hints = LrclibHints::from_song(song);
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
        let resp = match agent.get(&url).header("User-Agent", "Nightingale/1.0").call() {
            Ok(r) => r,
            Err(e) => {
                warn!("[lrclib] Search request failed: {e}");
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
                && r.synced_lyrics == candidate.synced_lyrics)
            {
                results.push(candidate);
            }
        }
        // A confident artist+title match doesn't need additional network calls.
        if hints.best(&results).is_some_and(|r| hints.artist_matches(&r.artist_name)) { break; }
    }
    results.sort_by_key(|r| std::cmp::Reverse(hints.score(r)));
    info!("[lrclib] Search returned {} results with lyrics", results.len());
    results
}

pub fn search_lrclib_for_hash(file_hash: &str) -> Vec<LrclibCandidate> {
    let Some(song) = library_db::load_song_by_hash(file_hash).ok().flatten() else {
        return Vec::new();
    };
    lrclib_candidates(&song)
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
        // forced alignment language override (whisperx has no "unknown" model).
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
/// original-language human CC, LRCLIB, original-language automatic CC, ASR.
pub(crate) fn fetch_automatic_lyrics(song: &Song, cache: &CacheDir) -> Option<PathBuf> {
    let existing = cache.lyrics_path(&song.file_hash);
    if std::fs::read(&existing).ok()
        .and_then(|bytes| serde_json::from_slice::<LyricsFile>(&bytes).ok())
        .is_some_and(|lyrics| lyrics.lines.iter().any(|line| !line.trim().is_empty()))
    {
        return Some(existing);
    }
    let captions = crate::youtube_captions::YoutubeCaptions::probe(song);
    let from_cc = |automatic| {
        let lines = captions.as_ref()?.download(cache, automatic)?;
        // Realign the supplied words against separated vocals, rather than
        // assuming the video's line-level display timestamps are word timing.
        write_lyrics_file(cache, &song.file_hash, &lines).ok()
    };
    from_cc(false)
        .or_else(|| fetch_lrclib_lyrics(song, cache))
        .or_else(|| from_cc(true))
}

fn fetch_lrclib_lyrics(song: &Song, cache: &CacheDir) -> Option<PathBuf> {
    let candidates = lrclib_candidates(song);
    let hints = LrclibHints::from_song(song);
    let pick = hints.best(&candidates)?;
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
        Ok(out) => Some(out),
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
        let hints = LrclibHints::new("高捷少女之歌-下一站與你-PV完整版", "Video Channel", "YouTube", 235.0, true);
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
