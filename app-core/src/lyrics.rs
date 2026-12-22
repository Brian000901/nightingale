use crate::analysis_diagnostics::Trace;
use std::path::{Path, PathBuf};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::{info, warn};
use ts_rs::TS;
use unicode_normalization::UnicodeNormalization;

use crate::analyzer::{
    enqueue_one, is_usdx_song, mark_stems_only, prepare_lrc_no_stems, update_song_analyzed, with_idle_song,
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
    #[serde(skip)]
    #[ts(skip)]
    duration_unknown: bool,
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
#[derive(Debug, Clone)]
struct LyricsSearchHints {
    titles: Vec<String>,
    // When a real structured recording credit exists, other raw spellings
    // remain useful discovery queries but do not establish another track.
    structured_titles: Vec<String>,
    structured_artists: Vec<String>,
    translated_titles: Vec<String>,
    artists: Vec<String>,
    // Keep title/artist orientations paired. An alternative song title must
    // not borrow the uploader or the artist inferred from the other split.
    primary_pair: Option<(String, String)>,
    reverse_pair: Option<(String, String)>,
    parallel_recording_credits: Vec<(String, String)>,
    uploader: String,
    vocal_credits: Vec<String>,
    album: String,
    duration: f64,
    online: bool,
    remix_fallback: bool,
    short_edit_fallback: bool,
    short_recording: bool,
    version_reference: bool,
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

// Recognize credit labels without changing the original spelling or byte
// offsets of artist names. NFKC handles full-width Latin letters and periods.
fn feature_prefix(value: &str) -> Option<&str> {
    let word_end = value.find(|c: char| !c.is_ascii_alphabetic()
        && !matches!(c, 'Ａ'..='Ｚ' | 'ａ'..='ｚ')).unwrap_or(value.len());
    let word: String = value[..word_end].nfkc().flat_map(char::to_lowercase).collect();
    if !matches!(word.as_str(), "feat" | "ft" | "featuring") { return None; }
    let tail = &value[word_end..];
    let credit = if let Some(rest) = tail.strip_prefix(['.', '．']) { rest.trim_start() }
        else if tail.starts_with(char::is_whitespace) { tail.trim_start() }
        else { return None; };
    (!credit.is_empty()).then_some(credit)
}

fn feature_marker(title: &str) -> Option<(usize, &str)> {
    title.rmatch_indices(char::is_whitespace).find_map(|(index, _)|
        feature_prefix(title[index..].trim_start()).map(|credit| (index, credit)))
}

// Featured artists are credits, not a different recording/version. Remove
// only credit suffixes, never arbitrary parenthesized text.
fn feature_credit(title: &str) -> Option<(&str, &str)> {
    let title = title.trim();
    for (open, close) in [('(', ')'), ('[', ']'), ('（', '）'), ('【', '】')] {
        if title.ends_with(close) && let Some(start) = title.rfind(open) {
            let text = title[start + open.len_utf8()..title.len() - close.len_utf8()].trim();
            if let Some(credit) = feature_prefix(text) && !version_label(text) {
                return Some((title[..start].trim(), credit));
            }
        }
    }
    if let Some((index, credit)) = feature_marker(title) {
        // A featured artist before the artist/track separator belongs to
        // the artist field. Removing everything after it would make all
        // songs by that artist share the same comparison key.
        if index > 0 && !structural_title_pair(title).is_some_and(|(left, _)| index < left.len())
            && !version_label(credit) && structural_title_pair(credit).is_none()
            && ![('(', ')'), ('[', ']'), ('（', '）'), ('【', '】'), ('「', '」'), ('『', '』'), ('《', '》')]
                .iter().any(|&(open, close)| trailing_group(title, open, close).is_some_and(|(base, label)|
                    base.len() > index && !label.trim().is_empty() && !video_decoration(label)))
        {
            return Some((title[..index].trim(), credit.trim()));
        }
    }
    None
}

fn strip_feature_credit(title: &str) -> &str {
    feature_credit(title).map_or(title.trim(), |(base, _)| base)
}

fn track_key(text: &str) -> String {
    let title = strip_feature_credit(text);
    let key = match_key(title);
    // Symbol-only titles (e.g. currency symbols) must retain their identity,
    // including when the only letters are in a trailing remix qualifier.
    if key.is_empty() {
        title.nfkc().flat_map(char::to_lowercase)
            .filter(|c| !c.is_whitespace()).collect()
    } else if let Some(base) = remix_base_title(title)
        && match_key(base).is_empty()
    {
        format!("{}:{key}", track_key(base))
    } else {
        // These symbols can distinguish titles with otherwise identical letters.
        // Keep ordinary typographic punctuation tolerant (e.g. middle dots).
        simplified(&title.nfkc().flat_map(char::to_lowercase).filter(|c| c.is_alphanumeric()
            || matches!(c, '+' | '&' | '/' | '=' | '%' | '#' | '@' | '×' | '÷' | '$' | '¥' | '€')).collect::<String>())
    }
}

fn push_title(titles: &mut Vec<String>, title: &str) {
    // Search spellings are not comparison keys. A dot, bracket or semicolon
    // may be part of the official title (e.g. world.execute(me);).
    let title = title.trim();
    if !track_key(title).is_empty() && !titles.iter().any(|old| old == title) {
        titles.push(title.to_owned());
    }
}

// OP/ED numbers are video context only when explicitly separated from the
// title (brackets or a standalone title segment). Never remove a bare
// occurrence inside a song name.
fn opening_ending_tag(text: &str) -> bool {
    let key = match_key(text);
    ["op", "ed", "opening", "ending", "animeop", "animeed", "animeopening", "animeending",
        "片頭曲", "片尾曲", "主題歌", "オープニング", "エンディング",
        "openingtheme", "endingtheme", "tvアニメop", "tvアニメed", "アニメop", "アニメed"]
        .iter().any(|prefix| key.strip_prefix(*prefix)
            .is_some_and(|tail| tail.chars().all(|c| c.is_ascii_digit())))
}

// Short edits are a separate search mode. Do not globally strip these
// recording qualifiers or loosen the normal duration/artist checks.
fn short_edit_tag(text: &str) -> bool {
    let key = match_key(text);
    opening_ending_tag(text) || matches!(key.as_str(),
        "tvsize" | "tvver" | "tvversion" | "shortver" | "shortversion" | "shortedit"
        | "radioedit" | "animeedit" | "animetvsize" | "ncop" | "nced"
        | "ノンクレジットop" | "ノンクレジットed" | "ノンクレジットオープニング"
        | "ノンクレジットエンディング" | "短版" | "電視版" | "电视版"
        | "ワンコーラス" | "1コーラス" | "onechorus")
}

fn short_edit_context(text: &str) -> bool {
    let normalized: String = text.nfkc().flat_map(char::to_lowercase).collect();
    let key = match_key(&normalized);
    // Explicit edit phrases, including Japanese video descriptions in
    // titles. Avoid treating an OP/ED substring of an ordinary word as a tag.
    if ["tvsize", "tvversion", "shortversion", "shortver", "shortedit",
        "radioedit", "animeedit", "ノンクレジット", "ノンテロップ", "オープニング", "エンディング", "片頭曲", "片尾曲",
        "アニメop", "アニメed", "電視版", "电视版", "ワンコーラス", "1コーラス", "onechorus"]
        .iter().any(|tag| key.contains(*tag))
    { return true; }
    normalized.split(|c: char| !c.is_ascii_alphanumeric()).any(|word| {
        !word.is_empty() && word != key && (opening_ending_tag(word)
            || ["ncop", "nced"].iter().any(|prefix| word.strip_prefix(*prefix)
                .is_some_and(|suffix| suffix.chars().all(|c| c.is_ascii_digit()))))
    })
}

// Anime uploads often put an explicit performer and quoted song after
// the final separator, independently of the uploader/series name.
fn short_edit_credit_pair(raw_title: &str) -> Option<(&str, &str)> {
    // Publisher titles often use OP映像（song／artist） before a campaign tag.
    // Only call this parser in explicit OP/ED context.
    for (open, close) in [('（', '）'), ('(', ')')] {
        for (index, _) in raw_title.match_indices(open) {
            let Some((inside, _)) = raw_title[index + open.len_utf8()..].split_once(close) else { continue; };
            if let Some((title, artist)) = inside.split_once('／').or_else(|| inside.split_once(" / ")) {
                let (title, artist) = (title.trim(), artist.trim());
                if !title.is_empty() && !artist.is_empty() && !version_label(artist)
                    && !short_edit_context(artist) && !short_edit_context(title)
                    && title.chars().count() <= 120 && artist.chars().count() <= 80 {
                    return Some((title, artist));
                }
            }
        }
    }
    let mut tails: Vec<&str> = [" | ", "｜", " - ", " – ", " — ", "：", ":"].iter()
        .filter_map(|sep| raw_title.rsplit_once(*sep).map(|(_, tail)| tail))
        .collect();
    tails.extend(["主題歌", "挿入歌", "主題曲", "オープニングテーマ", "エンディングテーマ", "♪", "♫"]
        .iter().filter_map(|tag| raw_title.rsplit_once(*tag).map(|(_, tail)| tail)));
    tails.sort_by_key(|tail| tail.len());
    for tail in tails {
        for (open, close) in [('「', '」'), ('『', '』'), ('《', '》'), ('“', '”'), ('"', '"')] {
            if let Some((artist, rest)) = tail.split_once(open)
                && let Some((title, suffix)) = rest.split_once(close) {
                let artist = artist.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '♪' | '♫')).trim_end();
                let title = title.trim();
                if !artist.is_empty() && !title.is_empty() && suffix.trim().is_empty()
                    && !short_edit_context(artist) && !version_label(artist)
                    && artist.chars().count() <= 80 {
                    return Some((title, artist));
                }
            }
        }
    }
    None
}

fn media_credit_pair(title: &str) -> Option<(&str, &str)> {
    let lower = title.to_ascii_lowercase();
    let media = short_edit_context(title)
        || ["主題歌", "挿入歌", "主題曲", "テーマソング", "opening movie", "opening theme",
            "ending theme", "theme song", "official trailer", "anime trailer", "pv第"].iter()
            .any(|tag| lower.contains(*tag));
    if !media { return None; }
    if let Some(pair) = short_edit_credit_pair(title) { return Some(pair); }
    for sep in [" | ", "｜", " - ", " – ", " — ", "：", "♪", "♫"] {
        if let Some((_, tail)) = title.rsplit_once(sep)
            && let Some((artist, song, _)) = flexible_title_pair(tail.trim(), |_| false)
            && tail.to_ascii_lowercase().contains(" by ")
        {
            return Some((song, artist));
        }
        if let Some((_, tail)) = title.split_once(sep)
            && let Some((artist, song)) = split_artist_title(tail.trim())
            && !version_label(artist) && !short_edit_context(artist)
        {
            return Some((unquote_title(song), artist));
        }
    }
    None
}

fn full_edit_tag(text: &str) -> bool {
    matches!(match_key(text).as_str(), "fullversion" | "fullver" | "fullsize" | "完整版" | "完整版本")
}

// Only remove a named version at a title boundary. In particular, don't
// truncate a song title containing "OP" or a meaningful pair of brackets.
fn strip_edit_tag(title: &str, tag: fn(&str) -> bool) -> &str {
    let mut title = title.trim();
    loop {
        let before = title;
        for (open, close) in [('(', ')'), ('[', ']'), ('（', '）'), ('【', '】'), ('［', '］')] {
            if let Some((label, tail)) = title.strip_prefix(open).and_then(|s| s.split_once(close))
                && tag(label) && !tail.trim().is_empty() {
                title = trim_tag_separator(tail, true);
                break;
            }
            if let Some((base, label)) = title.strip_suffix(close).and_then(|s| s.rsplit_once(open))
                && tag(label) && !base.trim().is_empty() {
                title = trim_tag_separator(base, false);
                break;
            }
        }
        if before == title {
            for sep in [" - ", " – ", " — ", " | ", "｜"] {
                if let Some((base, label)) = title.rsplit_once(sep)
                    && tag(label) && !base.trim().is_empty() {
                    title = base.trim();
                    break;
                }
            }
        }
        if before == title {
            // Bare multi-word version suffixes are common in audio tags.
            let lower = title.to_ascii_lowercase();
            for suffix in [" tv size", " tv-size", " tv ver.", " tv version", " short ver.",
                " short version", " short edit", " radio edit", " anime edit", " full version", " full ver."] {
                if lower.ends_with(suffix) && tag(suffix) && title.len() > suffix.len() {
                    title = title[..title.len()-suffix.len()].trim();
                    break;
                }
            }
        }
        if before == title { return title; }
    }
}

fn video_decoration(text: &str) -> bool {
    if version_label(text) { return false; }
    if opening_ending_tag(text) { return true; }
    let parts: Vec<_> = text.split(['/', '／', '|', '｜', '・', ',', '，']).map(str::trim).collect();
    if parts.len() > 1 && parts.iter().all(|part| !part.is_empty() && video_decoration(part)) { return true; }
    let key = match_key(text);
    // Exact known labels, optionally followed by a quality indicator. Avoid
    // substring matching (a track named "Officially Missing You" is a title).
    let mut label = key.as_str();
    while let Some(shorter) = ["4k", "2160p", "1080p", "720p", "hq", "hd", "60fps", "320kbps"].iter()
        .find_map(|quality| label.strip_suffix(*quality))
    {
        label = shorter;
    }
    matches!(label,
        "official" | "officialmusicvideo" | "officialvideo" | "officialmv" | "officialpv"
        | "officialaudio" | "officiallyricvideo" | "musicvideo" | "lyricvideo" | "lyrics"
        | "mv" | "pv" | "visualizer" | "audio" | "fullaudio" | "performancevideo"
        | "amv" | "mad" | "fanmadevideo" | "reupload" | "archive" | "hqaudio" | "320kbps"
        | "完整版" | "官方" | "官方mv" | "官方完整版"
        | "mv完整版" | "pv完整版" | "歌詞" | "歌词" | "歌詞版" | "歌词版" | "字幕"
        | "中文字幕" | "中日字幕" | "中英字幕" | "雙語字幕" | "双语字幕" | "影像版"
        | "公式mv" | "公式musicvideo")
        || matches!(key.as_str(), "4k" | "2160p" | "1080p" | "720p" | "hq" | "hd" | "60fps" | "4k60fps" | "320kbps")
}

fn release_year(text: &str) -> bool {
    let normalized: String = text.trim().nfkc().collect();
    normalized.len() == 4 && normalized.parse::<u16>().is_ok_and(|year| (1900..=2099).contains(&year))
}

// Remove a separator only as part of removing a confirmed video tag, never
// apply arbitrary punctuation trimming to a song name.
fn trim_tag_separator(text: &str, leading: bool) -> &str {
    let text = text.trim();
    if leading {
        for sep in ["- ", "– ", "— ", "| ", "｜"] {
            if let Some(rest) = text.strip_prefix(sep) { return rest.trim(); }
        }
    } else {
        for sep in [" -", " –", " —", " |", "｜"] {
            if let Some(rest) = text.strip_suffix(sep) { return rest.trim(); }
        }
    }
    text
}

fn leading_group(text: &str, open: char, close: char) -> Option<(&str, &str)> {
    let inner = text.strip_prefix(open)?;
    let mut depth = 1;
    for (index, ch) in inner.char_indices() {
        if ch == open { depth += 1; }
        if ch == close { depth -= 1; }
        if depth == 0 { return Some((&inner[..index], &inner[index + close.len_utf8()..])); }
    }
    None
}

fn trailing_group(text: &str, open: char, close: char) -> Option<(&str, &str)> {
    let inner = text.strip_suffix(close)?;
    let mut depth = 1;
    for (index, ch) in inner.char_indices().rev() {
        if ch == close { depth += 1; }
        if ch == open { depth -= 1; }
        if depth == 0 { return Some((&inner[..index], &inner[index + open.len_utf8()..])); }
    }
    None
}

// Strip repeated, explicit edge decorations. Unknown bracket text, recording
// versions and meaningful punctuation are preserved. The original full
// title is also kept as a fallback search spelling.
fn clean_video_title(input: &str) -> String {
    let mut title = input.trim();
    loop {
        let mut next = None;
        for (open, close) in [('(', ')'), ('[', ']'), ('【', '】'), ('（', '）'), ('［', '］')] {
            if let Some((tag, tail)) = leading_group(title, open, close)
                && (video_decoration(tag) || (release_year(tag) && split_artist_title(tail).is_some()))
                && !trim_tag_separator(tail, true).is_empty()
            {
                next = Some(trim_tag_separator(tail, true));
                break;
            }
            if let Some((base, tag)) = trailing_group(title, open, close)
                && video_decoration(tag) && !trim_tag_separator(base, false).is_empty()
            {
                next = Some(trim_tag_separator(base, false));
                break;
            }
        }
        if next.is_none() {
            if let Some((base, tag)) = title.rsplit_once(char::is_whitespace)
                && tag.starts_with('#')
                && matches!(match_key(tag).as_str(), "music" | "mv" | "officialmv" | "lyrics" | "amv")
                && split_artist_title(base).is_some()
            {
                next = Some(base.trim());
            }
        }
        if next.is_none() {
            // Tags with an explicit separator can be unbracketed, including
            // the legacy Chinese "song-PV完整版" form.
            for sep in [" - ", " – ", " — ", " | ", "｜", "-"] {
                if let Some((base, tag)) = title.rsplit_once(sep)
                    && !base.trim().is_empty() && video_decoration(tag)
                    && (!matches!(match_key(tag).as_str(), "mad" | "amv" | "archive" | "audio")
                        || split_artist_title(base).is_some())
                    && (sep != "-" || contains_cjk(tag))
                {
                    next = Some(base.trim());
                    break;
                }
            }
        }
        if next.is_none() {
            // Bare OP/ED is intentionally excluded. The same word may be a
            // real song title, so require brackets or a separator for it.
            let lower = title.to_ascii_lowercase();
            for suffix in [" official music video", " official lyric video", " official video",
                " official mv", " official pv", " lyric video", " official audio",
                " music video", " visualizer", " performance video", " full audio",
                " fanmade video", " reupload", " hq audio", " 320kbps",
                " 官方完整版", " 官方mv", " pv完整版",
                " mv完整版", " mv", " pv", " 中文字幕", " 中日字幕", " 中英字幕",
                " 4k60fps", " 4k", " 2160p", " 1080p", " 720p", " 60fps", " hd", " hq"]
            {
                if lower.ends_with(suffix)
                    && !trim_tag_separator(&title[..title.len() - suffix.len()], false).is_empty()
                {
                    next = Some(trim_tag_separator(&title[..title.len() - suffix.len()], false));
                    break;
                }
            }
        }
        match next {
            Some(shorter) if shorter.len() < title.len() => title = shorter,
            _ => break,
        }
    }
    title.to_owned()
}

fn version_label(text: &str) -> bool {
    let normalized: String = text.nfkc().flat_map(char::to_lowercase).collect();
    let words: Vec<_> = normalized.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty()).collect();
    let key = match_key(text);
    // Word boundaries matter: "Alive", "Uncover" and "Olive" are not versions.
    words.iter().any(|word| matches!(*word,
        "live" | "remix" | "acoustic" | "unplugged" | "cover" | "covered" | "instrumental" | "remaster"
        | "remastered" | "version" | "vip" | "bootleg" | "karaoke" | "nightcore" | "daycore"
        | "slowed" | "rework" | "edit" | "remake" | "medley" | "mashup" | "demo" | "unreleased"))
        || ["tvsize", "fullversion", "shortversion", "shortver", "extendedmix", "radiomix",
            "radioedit", "originalmix", "clubmix", "spedup", "bassboosted", "8daudio",
            "offvocal", "onvocal", "pianover", "orchestralver",
            "現場", "现场", "翻唱", "伴奏", "混音", "純音樂", "纯音乐", "完整版音源",
            "歌ってみた", "歌いました", "カバー", "弾き語り", "インスト", "カラオケ"]
            .iter().any(|tag| key == *tag || key.ends_with(*tag))
        || matches!(key.as_str(), "完整版" | "完整版本")
}

// A standalone version qualifier after a separator is not a track name.
// Longer actual titles containing a version, such as "Song (Live)", still
// need to be separated from their artist.
// Only explicit trailing remix qualifiers may be removed, never "remix"
// in the middle of a song name or a different version such as a cover.
// Full-width tilde and wave dash are common Japanese title delimiters.
fn remix_label(text: &str) -> bool {
    let normalized: String = text.nfkc().flat_map(char::to_lowercase).collect();
    let words: Vec<_> = normalized.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty()).collect();
    !words.iter().any(|w| matches!(*w, "cover" | "instrumental" | "karaoke" | "live" | "medley" | "mashup"))
        && (words.last().is_some_and(|word| matches!(*word,
            "remix" | "bootleg" | "rework" | "vip" | "edit" | "nightcore" | "daycore" | "remake" | "remaster" | "remastered"))
            || words.iter().any(|word| matches!(*word, "slowed" | "nightcore" | "daycore"))
            || words.windows(2).any(|words| matches!(words, ["sped", "up"] | ["remix", "by"] | ["bootleg", "by"] | ["rework", "by"]))
            || ["spedup", "extendedmix", "radiomix", "clubmix", "originalmix", "vipmix", "bassboosted", "8daudio", "混音"]
                .iter().any(|tag| match_key(text) == match_key(tag)))
}

fn performance_label(text: &str) -> bool {
    let words = artist_words(text);
    let key = match_key(text);
    !words.iter().any(|word| matches!(word.as_str(), "instrumental" | "karaoke" | "medley" | "mashup"))
        && (words.iter().any(|word| matches!(word.as_str(), "cover" | "covered" | "live" | "acoustic" | "unplugged" | "demo" | "unreleased"))
            || ["pianoversion", "pianover", "studioversion", "翻唱", "歌ってみた", "歌いました", "カバー", "弾き語り", "現場", "现场"]
                .iter().any(|tag| key == match_key(tag)))
}

fn instrumental_label(text: &str) -> bool {
    matches!(match_key(text).as_str(), "instrumental" | "instrumentalversion" | "instrumentalver" | "instrumentalmix"
        | "offvocal" | "offvocalversion" | "offvocalver" | "novocals" | "backingtrack" | "karaoke" | "karaokeversion"
        | "純音樂" | "纯音乐" | "純音樂版" | "纯音乐版" | "伴奏" | "伴奏版" | "インスト" | "インスト版" | "カラオケ")
}

fn instrumental_video_title(title: &str) -> bool {
    let title = clean_video_title(title);
    let title = title.trim();
    // Only explicit metadata at a title boundary identifies the recording.
    // A title such as "Instrumental Dreams" (or simply "Instrumental") is
    // valid song text and cannot establish that the audio contains no vocals.
    let brackets = [('(', ')'), ('[', ']'), ('【', '】'), ('（', '）'), ('［', '］')];
    if brackets.iter().any(|&(open, close)| trailing_group(title, open, close).is_some_and(|(_, label)|
        matches!(match_key(label).as_str(), "vocalversion" | "vocalver" | "vocalcover" | "onvocal" | "withvocals"))) {
        return false;
    }
    for (open, close) in brackets {
        if let Some((label, rest)) = leading_group(title, open, close)
            && instrumental_label(label) && !rest.trim().is_empty() {
            return true;
        }
        if let Some((base, label)) = trailing_group(title, open, close)
            && instrumental_label(label) && !base.trim().is_empty()
            && !base.trim_end().ends_with(['-', '–', '—', '|', '｜', ':', '：', '/', '／']) {
            return true;
        }
    }
    for sep in [" - ", " – ", " — ", " | ", "｜", " / ", " ／ ", ": ", "："] {
        if let Some((base, label)) = title.rsplit_once(sep)
            && !base.trim().is_empty() && instrumental_label(label)
            && (match_key(label) != "instrumental" || structural_title_pair(base).is_some()) {
            return true;
        }
    }
    // Multiword version labels are sufficiently specific even without brackets.
    let lower: String = title.nfkc().flat_map(char::to_lowercase).collect();
    [" instrumental version", " instrumental ver.", " off vocal", " no vocals", " backing track", " 伴奏版", " 純音樂版", " 纯音乐版"]
        .iter().any(|suffix| lower.ends_with(suffix) && lower.len() > suffix.len())
}

fn recording_base_title(title: &str, qualifier: fn(&str) -> bool) -> Option<&str> {
    let title = title.trim();
    let base = [('(', ')'), ('[', ']'), ('（', '）'), ('【', '】'), ('［', '］'),
        ('~', '~'), ('〜', '〜'), ('～', '～')]
        .iter().find_map(|&(open, close)| {
            let inner = title.strip_suffix(close)?;
            let (base, label) = inner.rsplit_once(open)?;
            qualifier(label).then_some(base)
        })
        .or_else(|| [" - ", " – ", " — ", " − "].iter().find_map(|&sep| {
            let (base, label) = title.rsplit_once(sep)?;
            qualifier(label).then_some(base)
        }))
        .or_else(|| leading_version_tag(title).and_then(|(label, rest)| qualifier(label).then_some(rest)))?.trim();
    let base = [('「', '」'), ('『', '』'), ('《', '》'), ('“', '”'), ('"', '"')]
        .iter().find_map(|&(open, close)| base.strip_prefix(open)?.strip_suffix(close))
        .unwrap_or(base).trim();
    (!base.is_empty() && !version_label(base)).then_some(base)
}

fn remix_base_title(title: &str) -> Option<&str> {
    recording_base_title(title, remix_label)
}

fn bare_version_base(title: &str) -> Option<&str> {
    let lower = title.to_ascii_lowercase();
    let base = [" cover by ", " covered by ", " remix by ", " bootleg by "].iter()
        .find_map(|tag| lower.rsplit_once(tag).map(|(base, _)| &title[..base.len()]))
        .or_else(|| [" cover", " live", " acoustic", " bootleg", " remix", " nightcore",
            " sped up", " slowed", " daycore", " bass boosted", " 8d audio", "歌ってみた", "歌いました", "翻唱"].iter()
            .find_map(|suffix| lower.strip_suffix(suffix).map(|base| &title[..base.len()])))?.trim();
    (!base.is_empty() && !version_label(base)).then_some(base)
}

fn leading_version_tag(title: &str) -> Option<(&str, &str)> {
    for (open, close) in [('(', ')'), ('[', ']'), ('（', '）'), ('【', '】'), ('［', '］')] {
        if let Some((label, rest)) = title.strip_prefix(open).and_then(|s| s.split_once(close))
            && (remix_label(label) || performance_label(label) || standalone_version_segment(label))
            && !rest.trim().is_empty()
        {
            return Some((label.trim(), rest.trim()));
        }
    }
    for sep in [" - ", " – ", " — ", " | ", "｜", ": ", "："] {
        if let Some((label, rest)) = title.split_once(sep)
            && standalone_version_segment(label) && !rest.trim().is_empty()
        {
            return Some((label.trim(), rest.trim()));
        }
    }
    let lower = title.to_ascii_lowercase();
    for label in ["nightcore ", "daycore ", "sped up ", "slowed "] {
        if lower.starts_with(label) && !title[label.len()..].trim().is_empty() {
            return Some((title[..label.len()].trim(), title[label.len()..].trim()));
        }
    }
    None
}

fn standalone_version_segment(text: &str) -> bool {
    matches!(match_key(text).as_str(),
        "live" | "remix" | "acoustic" | "cover" | "instrumental" | "remaster"
        | "remastered" | "version" | "vip" | "bootleg" | "karaoke" | "nightcore" | "daycore"
        | "slowed" | "spedup" | "tvsize" | "fullversion" | "shortversion" | "shortver"
        | "extendedmix" | "radiomix" | "radioedit" | "offvocal" | "onvocal" | "clubmix"
        | "現場" | "现场" | "翻唱" | "伴奏" | "混音" | "純音樂" | "纯音乐" | "完整版" | "完整版本")
}

fn contains_cjk(text: &str) -> bool {
    text.chars().any(|c| matches!(c, '\u{3400}'..='\u{9fff}' | '\u{3040}'..='\u{30ff}' | '\u{ac00}'..='\u{d7af}'))
}

fn title_script(text: &str) -> Option<&'static str> {
    let text: String = text.nfkc().collect();
    if text.chars().any(|c| ('\u{3040}'..='\u{30ff}').contains(&c)) {
        Some("kana")
    } else if text.chars().any(|c| ('\u{ac00}'..='\u{d7af}').contains(&c)) {
        Some("hangul")
    } else if text.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c)) {
        Some("han")
    } else if text.chars().any(|c| ('\u{0400}'..='\u{052f}').contains(&c)) {
        Some("cyrillic")
    } else if text.chars().any(|c| ('\u{0600}'..='\u{06ff}').contains(&c)) {
        Some("arabic")
    } else if text.chars().any(|c| c.is_alphabetic()) {
        Some("alphabetic")
    } else { None }
}

// A spaced artist separator is structural; keep the rest of the title byte
// for byte, including further hyphens. For legacy Chinese titles only accept
// an unspaced hyphen when both adjacent characters are Han.
fn split_at_top_level(title: &str, separator_len: impl Fn(&str) -> Option<usize>) -> Option<(&str, &str)> {
    let mut closing = Vec::new();
    for (index, character) in title.char_indices() {
        if closing.last() == Some(&character) {
            closing.pop();
            continue;
        }
        if closing.is_empty() {
            if let Some(length) = separator_len(&title[index..]) {
                let left = title[..index].trim();
                let right = title[index + length..].trim();
                if !left.is_empty() && !right.is_empty() { return Some((left, right)); }
            }
        }
        if let Some(close) = match character {
            '(' => Some(')'), '[' => Some(']'), '【' => Some('】'), '（' => Some('）'),
            '［' => Some('］'), '「' => Some('」'), '『' => Some('』'), '《' => Some('》'),
            '“' => Some('”'), '"' => Some('"'), _ => None,
        } {
            closing.push(close);
        }
    }
    None
}

fn split_top_level<'a>(title: &'a str, separators: &[&str]) -> Option<(&'a str, &'a str)> {
    split_at_top_level(title, |tail| separators.iter().find(|sep| tail.starts_with(**sep)).map(|sep| sep.len()))
}

fn split_artist_title(title: &str) -> Option<(&str, &str)> {
    let spaced_pair = split_top_level(title, &[" - ", " – ", " — ", " − ", " | ", "｜"]);
    // Some uploads omit one of the spaces around a separator, especially
    // after Japanese artist punctuation or an explicit featured credit.
    if let Some((left, right)) = split_top_level(title, &["- ", "– ", "— ", "− ", " -", " –", " —", " −"])
        && spaced_pair.is_none_or(|(prefix, _)| left.len() < prefix.len())
        && (left.ends_with(['。', '！', '？', '」', '』', '）', ')', '】', ']'])
            || feature_marker(left).is_some())
    {
        return Some((left, right));
    }
    if spaced_pair.is_some() { return spaced_pair; }
    if title.contains(['「', '『', '《', '"', '(', '（', '[', '【', '［', '“']) { return None; }
    for (index, _) in title.match_indices('-') {
        let left = &title[..index];
        let right = &title[index + 1..];
        let han = |c: char| ('\u{3400}'..='\u{9fff}').contains(&c);
        if left.chars().next_back().is_some_and(han) && right.chars().next().is_some_and(han) {
            return Some((left.trim(), right.trim()));
        }
    }
    None
}

const ALTERNATE_TITLE_SEPARATORS: &[&str] = &[" / ", " ／ ", ": ", "："];

fn structural_title_pair(title: &str) -> Option<(&str, &str)> {
    let standard = split_artist_title(title);
    let alternate = split_top_level(title, ALTERNATE_TITLE_SEPARATORS);
    match (standard, alternate) {
        (Some(a), Some(b)) => Some(if a.0.len() <= b.0.len() { a } else { b }),
        (a, b) => a.or(b),
    }
}

fn unquote_title(value: &str) -> &str {
    let value = value.trim();
    [('「', '」'), ('『', '』'), ('《', '》'), ('“', '”'), ('"', '"'), ('‘', '’')]
        .iter().find_map(|&(open, close)| value.strip_prefix(open)?.strip_suffix(close))
        .unwrap_or(value).trim()
}

// The boolean marks structures which could equally be a literal song
// title; their alternate interpretation needs an actual provider artist.
fn flexible_title_pair<'a>(title: &'a str, known_artist: impl Fn(&str) -> bool)
    -> Option<(&'a str, &'a str, bool)>
{
    let lower = title.to_ascii_lowercase();
    if let Some((base, _)) = lower.rsplit_once(" by ") {
        let song = unquote_title(&title[..base.len()]);
        let artist = title[base.len() + 4..].trim();
        if !song.is_empty() && !artist.is_empty() && !version_label(artist) {
            return Some((artist, song, !known_artist(artist)));
        }
    }
    let mut ambiguous_pair = None;
    for sep in ALTERNATE_TITLE_SEPARATORS {
        if let Some((left, right)) = split_top_level(title, &[*sep]) {
            if version_label(left) || version_label(right) { continue; }
            if known_artist(left) || known_artist(right) {
                return Some((left, right, false));
            }
            if ambiguous_pair.is_none_or(|(prefix, _, _): (&str, &str, bool)| left.len() < prefix.len()) {
                ambiguous_pair = Some((left, right, true));
            }
        }
    }
    if ambiguous_pair.is_some() { return ambiguous_pair; }
    for (open, close) in [('(', ')'), ('（', '）'), ('[', ']'), ('【', '】')] {
        if let Some((inner, rest)) = title.strip_prefix(open).and_then(|s| s.split_once(close)) {
            let (inner, rest) = (inner.trim(), rest.trim());
            if !inner.is_empty() && !rest.is_empty() && !video_decoration(inner) && !version_label(inner) {
                return Some((inner, unquote_title(rest), !known_artist(inner)));
            }
        }
        if let Some((outer, inner)) = title.strip_suffix(close).and_then(|s| s.rsplit_once(open)) {
            let (outer, inner) = (outer.trim(), inner.trim());
            if outer.is_empty() || inner.is_empty() || video_decoration(inner) || version_label(inner) { continue; }
            if known_artist(outer) { return Some((outer, inner, false)); }
            if known_artist(inner) { return Some((inner, outer, false)); }
            if outer.chars().count() >= 3 && inner.chars().count() >= 2 {
                return Some((outer, inner, true));
            }
        }
    }
    None
}

// A slash often joins translated titles, but can also be a real part of a
// track name or a medley. Only generate alternate spellings for a clearly
// different script; retain the entire spelling as well.
fn push_song_title(titles: &mut Vec<String>, translated_titles: &mut Vec<String>, title: &str) {
    push_title(titles, title);
    if version_label(title) { return; }
    let parts = title.split_once(" / ").or_else(|| title.split_once(" ／ "))
        .or_else(|| title.split_once(" | ").or_else(|| title.split_once("｜")))
        .or_else(|| [('(', ')'), ('（', '）'), ('[', ']'), ('【', '】')].iter().find_map(|&(open, close)| {
            title.strip_suffix(close)?.rsplit_once(open)
        }));
    if let Some((left, right)) = parts {
        let left = left.trim();
        let right = right.trim();
        if !left.is_empty() && !right.is_empty() && !right.contains(" / ") && !video_decoration(right)
            && title_script(left).is_some() && title_script(right).is_some()
            && title_script(left) != title_script(right)
        {
            push_title(titles, left);
            push_title(titles, right);
            push_title(translated_titles, left);
            push_title(translated_titles, right);
        } else if !left.is_empty() && release_year(right) {
            push_title(titles, left);
            push_title(translated_titles, left);
        }
    }
}

// A bilingual upload can repeat the recording credit in two scripts. Treat
// these as two explicit artist/track pairs only when both halves are complete
// and the uploader independently matches one of the billed artists.
fn parallel_recording_credits(title: &str, uploader: &str) -> Vec<(String, String)> {
    fn credit(side: &str) -> Option<(&str, &str)> {
        for (open, close) in [('「', '」'), ('『', '』'), ('《', '》'), ('“', '”'), ('"', '"')] {
            if let Some((artist, rest)) = side.split_once(open)
                && let Some(song) = rest.strip_suffix(close)
                && !artist.trim().is_empty() && !song.trim().is_empty()
                && split_artist_title(artist.trim()).is_none()
            {
                return Some((song.trim(), artist.trim()));
            }
        }
        let (artist, song) = split_artist_title(side)?;
        if split_artist_title(song).is_some() || artist.contains(['/', '／']) || song.contains(['/', '／']) {
            return None;
        }
        Some((unquote_title(song), artist))
    }

    if version_label(title) || short_edit_context(title) { return Vec::new(); }
    let Some((left, right)) = split_top_level(title, &["/", "／"]) else { return Vec::new(); };
    let (Some((song_a, artist_a)), Some((song_b, artist_b))) = (credit(left), credit(right)) else { return Vec::new(); };
    let different_scripts = |a: &str, b: &str| title_script(a).zip(title_script(b)).is_some_and(|(a, b)| a != b);
    let uploader = match_key(clean_channel_name(uploader));
    if !different_scripts(artist_a, artist_b) || !different_scripts(song_a, song_b)
        || uploader.chars().count() < 2
        || ![artist_a, artist_b].iter().any(|artist| match_key(artist) == uploader)
    {
        return Vec::new();
    }
    [(song_a.to_owned(), artist_a.to_owned()), (song_b.to_owned(), artist_b.to_owned())].into()
}

fn clean_channel_name(artist: &str) -> &str {
    let artist = artist.trim();
    let lower = artist.to_ascii_lowercase();
    for suffix in [" - topic", " official artist channel", " official channel"] {
        if lower.ends_with(suffix) && artist.len() > suffix.len() {
            return artist[..artist.len() - suffix.len()].trim();
        }
    }
    for (open, close) in [('【', '】'), ('[', ']'), ('(', ')'), ('（', '）')] {
        if let Some((base, label)) = artist.strip_suffix(close).and_then(|s| s.rsplit_once(open))
            && !base.trim().is_empty()
            && ["活動終了", "活動休止", "公式", "公式チャンネル", "official", "officialchannel",
                "officialartistchannel", "topic"].iter().any(|tag| match_key(label) == match_key(tag))
        {
            return base.trim();
        }
    }
    artist
}

fn split_artist_collaboration(artist: &str) -> Option<(&str, &str)> {
    split_at_top_level(artist, |tail| {
        let character = tail.chars().next()?;
        let rest = &tail[character.len_utf8()..];
        if matches!(character, '+' | '＋') && rest.chars().next().is_some_and(char::is_numeric) {
            // A signed number can be part of a stage name, e.g. "+81".
            return None;
        }
        if matches!(character, '+' | '＋' | '&' | '＆' | '×' | '、' | ',' | '，' | '／') {
            return Some(character.len_utf8());
        }
        if !character.is_whitespace() { return None; }
        let next = tail.trim_start();
        let spaces = tail.len() - next.len();
        if let Some(credit) = feature_prefix(next) {
            return Some(tail.len() - credit.len());
        }
        if let Some((word, _)) = next.split_once(char::is_whitespace) {
            let word_key: String = word.nfkc().flat_map(char::to_lowercase).collect();
            if matches!(word_key.as_str(), "with" | "vs" | "vs." | "x" | "/") {
                return Some(spaces + word.len());
            }
        }
        tail.starts_with("  ").then_some(spaces)
    })
}

fn artist_parts(artist: &str) -> Vec<String> {
    let stripped = clean_channel_name(artist);
    if stripped.is_empty() || stripped.eq_ignore_ascii_case("Unknown Artist") {
        return Vec::new();
    }
    // Keep the original billing alongside independently listed collaborators.
    // A stack handles chained and parenthesized credits in their original order.
    let mut parts = vec![stripped.to_owned()];
    let mut pending = vec![stripped];
    while let Some(part) = pending.pop() {
        if let Some((left, right)) = feature_credit(part).or_else(|| split_artist_collaboration(part)) {
            if !left.is_empty() && !right.is_empty() {
                pending.push(right);
                pending.push(left);
                continue;
            }
        }
        if !part.is_empty() && !parts.iter().any(|old| match_key(old) == match_key(part)) {
            parts.push(part.to_owned());
        }
    }
    parts
}

// A shortened Western artist label is not a global alias. Require whole
// words, and independently corroborate every omitted word with the uploader
// (or a verified vocal credit). Never use arbitrary substring/fuzzy matches.
fn artist_words(name: &str) -> Vec<String> {
    let normalized: String = name.nfkc().flat_map(char::to_lowercase).collect();
    normalized.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty()).map(str::to_owned).collect()
}

fn artist_abbreviation(short: &str, full: &str, uploader: &str, credited: bool) -> bool {
    let short = artist_words(short);
    let full = artist_words(full);
    let channel = if uploader.eq_ignore_ascii_case("Unknown Artist") {
        Vec::new()
    } else {
        artist_words(clean_channel_name(uploader))
    };
    if short.is_empty() || short.iter().any(|word| word.len() < 3
        || !word.chars().all(|c| c.is_ascii_alphabetic()))
        || full.len() <= short.len() || !short.iter().all(|word| full.contains(word))
    { return false; }
    let omitted: Vec<_> = full.iter().filter(|word| !short.contains(word)).collect();
    !omitted.is_empty() && (credited || omitted.iter().all(|word|
        word.len() >= 3 && word.chars().all(|c| c.is_ascii_alphabetic())
            && !matches!(word.as_str(), "official" | "music" | "channel" | "topic" | "records" | "artist")
            && channel.contains(word)))
}

fn recording_metadata(song: &Song) -> Option<&crate::online_import::VideoRecordingMetadata> {
    match &song.origin {
        SongOrigin::OnlineVideo { recording_metadata, .. } => recording_metadata.as_ref(),
        _ => None,
    }
}

impl LyricsSearchHints {
    fn new(title: &str, artist: &str, album: &str, duration: f64, online: bool) -> Self {
        let mut titles = Vec::new();
        let mut translated_titles = Vec::new();
        let mut artists = artist_parts(artist);
        let mut primary_pair = None;
        let mut reverse_pair = None;
        let mut parallel_credits = Vec::new();
        if online {
            let cleaned = clean_video_title(title);
            let allow_parallel_credits = !version_label(&cleaned) && !short_edit_context(&cleaned);
            let featured = feature_credit(&cleaned).map(|(_, credit)| artist_parts(credit)).unwrap_or_default();
            let cleaned = strip_feature_credit(&cleaned).to_owned();
            if let Some((song, artist)) = media_credit_pair(&cleaned) {
                push_song_title(&mut titles, &mut translated_titles, song);
                primary_pair = Some((song.to_owned(), artist.to_owned()));
                for name in artist_parts(artist) {
                    if !artists.iter().any(|old| match_key(old) == match_key(&name)) {
                        artists.push(name);
                    }
                }
            }
            // Publisher titles can quote the anime name before naming its ED/OP.
            // The actual track is the quote directly after the theme marker.
            for (open, close) in [('「', '」'), ('『', '』'), ('《', '》'), ('“', '”')] {
                if !titles.is_empty() { break; }
                if let Some((prefix, tail)) = cleaned.rsplit_once(open)
                    && let Some((name, suffix)) = tail.split_once(close)
                    && suffix.trim().is_empty()
                    && short_edit_context(prefix)
                    && prefix.contains(['」', '』', '》', '”']) {
                    push_song_title(&mut titles, &mut translated_titles, name);
                    break;
                }
            }
            // A quote may delimit only the main title. Keep meaningful text
            // following the quote, including subtitles and recording versions.
            let has_theme_title = !titles.is_empty();
            for (open, close) in [('「', '」'), ('『', '』'), ('《', '》'), ('“', '”'), ('"', '"')] {
                if has_theme_title { break; }
                if let Some((prefix, rest)) = cleaned.split_once(open)
                    && let Some((name, suffix)) = rest.split_once(close)
                    && !version_label(prefix)
                {
                    let prefix = prefix.trim();
                    let suffix = suffix.trim();
                    let artist_prefix = artists.iter().any(|a| match_key(a) == match_key(prefix));
                    let separated_prefix = prefix.ends_with(['-', '–', '—', '|', '｜', '】', ']']);
                    if open == '"' && !prefix.is_empty() && !artist_prefix && !separated_prefix { continue; }
                    if suffix.is_empty() || video_decoration(suffix) || opening_ending_tag(suffix) {
                        push_song_title(&mut titles, &mut translated_titles, name);
                    } else if prefix.is_empty() || artist_prefix || separated_prefix {
                        push_song_title(&mut titles, &mut translated_titles, &format!("{} {}", name.trim(), suffix));
                    }
                }
            }
            let mut untagged = cleaned.as_str();
            let mut prefix_version = None;
            if let Some((label, rest)) = leading_version_tag(untagged) {
                prefix_version = Some(label);
                untagged = rest;
            }
            // Retain the existing series/category syntax for 【series】 titles,
            // with the unmodified title still available as a fallback.
            let matches_artist = |part: &str| artist_parts(part).iter().any(|piece| {
                // A channel may omit a numerical stage-name suffix. Use the
                // base only if the channel independently corroborates it;
                // neither the number nor a guessed alias becomes an artist.
                let base = piece.rsplit_once(char::is_whitespace).and_then(|(base, suffix)| {
                    let digits = suffix.strip_prefix(['+', '＋'])?;
                    (!digits.is_empty() && digits.chars().all(char::is_numeric)).then(|| match_key(base))
                });
                let key = match_key(piece);
                artists.iter().any(|artist| {
                    let artist = match_key(artist);
                    artist == key || base.as_ref() == Some(&artist)
                })
            });
            if untagged.starts_with('【')
                && let Some((_, rest)) = untagged.split_once('】')
                && !rest.trim().is_empty()
                && (titles.len() > 0 || flexible_title_pair(untagged, matches_artist).is_none())
            {
                untagged = rest.trim();
            }
            // Slash and colon are common alternative separators, but are
            // also part of real titles. Only split them with artist evidence.
            let standard = split_artist_title(untagged).map(|(left, right)| (left, right, false));
            let flexible = flexible_title_pair(untagged, matches_artist);
            let paired = match (standard, flexible) {
                (Some(a), Some(b)) if !b.2 && ((b.0.len() < a.0.len() && matches_artist(b.0))
                    || ((matches_artist(b.0) || matches_artist(b.1)) && !(matches_artist(a.0) || matches_artist(a.1)))) => Some(b),
                (a, b) => a.or(b),
            };
            if let Some((left, right, ambiguous)) = paired {
                let may_pair = titles.is_empty();
                if ambiguous { push_song_title(&mut titles, &mut translated_titles, untagged); }
                let left = clean_video_title(left);
                let right = clean_video_title(right);
                let left_known = matches_artist(&left);
                let right_known = matches_artist(&right);
                let reversed = right_known && !left_known;
                let ambiguous_feature_artist = if ambiguous && !left_known && !right_known {
                    feature_credit(&left).map(|(base, _)| base)
                } else { None };
                // Be conservative around version qualifiers, bilingual titles,
                // multi-segment titles, and explicit quoted song names.
                let simple_pair = may_pair
                    && !version_label(&left) && !version_label(&right)
                    && !left.contains(" / ") && !right.contains(" / ")
                    && !left.contains(" ／ ") && !right.contains(" ／ ")
                    && split_artist_title(&right).is_none()
                    && !track_key(&left).is_empty() && !track_key(&right).is_empty()
                    && track_key(&left) != track_key(&right);
                if reversed {
                    if simple_pair { primary_pair = Some((left.clone(), right.clone())); }
                    push_song_title(&mut titles, &mut translated_titles, &left);
                } else if standalone_version_segment(&right)
                    || ((remix_label(&right) && remix_base_title(&right).is_none()
                        || performance_label(&right) && recording_base_title(&right, performance_label).is_none())
                        && !left_known) {
                    // Ambiguous "song - Live / TV Size / Remix" is a version,
                    // not a singer named "song" and a track named "Live".
                    push_song_title(&mut titles, &mut translated_titles, untagged);
                } else if let Some(base_artist) = ambiguous_feature_artist {
                    // This slash/colon may belong to the song's contributor
                    // list. Search the alternative, but a shared guest alone
                    // must not turn the other segment into an accepted song.
                    if simple_pair { primary_pair = Some((right.clone(), base_artist.to_owned())); }
                    push_song_title(&mut titles, &mut translated_titles, &right);
                    push_title(&mut translated_titles, &right);
                } else {
                    if simple_pair {
                        primary_pair = Some((right.clone(), left.clone()));
                        if !left_known && !right_known && !untagged.to_ascii_lowercase().contains(" by ") {
                            reverse_pair = Some((left.clone(), right.clone()));
                        }
                    }
                    push_song_title(&mut titles, &mut translated_titles, &right);
                    if ambiguous { push_title(&mut translated_titles, &right); }
                    for a in artist_parts(&left) {
                        if !artists.iter().any(|old| match_key(old) == match_key(&a)) {
                            artists.push(a);
                        }
                    }
                }
            } else {
                push_song_title(&mut titles, &mut translated_titles, untagged);
            }
            if let Some(label) = prefix_version {
                // A leading [Cover] or [Nightcore] tag belongs to the
                // recording even when it precedes the artist name.
                titles = titles.iter().map(|name| format!("{name} ({label})")).collect();
                translated_titles.clear();
                primary_pair = None;
                reverse_pair = None;
            } else {
                push_title(&mut titles, untagged);
            }
            push_title(&mut titles, &cleaned);
            if allow_parallel_credits { parallel_credits = parallel_recording_credits(&cleaned, artist); }
            if !parallel_credits.is_empty() {
                // The explicit pairs are more reliable than treating the
                // entire prefix before a later hyphen as the artist.
                let mut ordered = Vec::new();
                for (song, _) in &parallel_credits {
                    push_title(&mut ordered, song);
                    push_title(&mut translated_titles, song);
                }
                for old in &titles { push_title(&mut ordered, old); }
                titles = ordered;
                primary_pair = None;
                reverse_pair = None;
            }
            for artist in featured {
                if !artists.iter().any(|old| match_key(old) == match_key(&artist)) {
                    artists.push(artist);
                }
            }
        }
        push_title(&mut titles, title);
        Self { titles, structured_titles: Vec::new(), structured_artists: Vec::new(), translated_titles, artists, primary_pair, reverse_pair, parallel_recording_credits: parallel_credits, uploader: artist.to_owned(),
            vocal_credits: Vec::new(), album: album.to_owned(), duration, online, remix_fallback: false, short_edit_fallback: false, short_recording: false, version_reference: false }
    }

    fn from_song(song: &Song) -> Self {
        let metadata = recording_metadata(song);
        let title = metadata.and_then(|m| m.video_title.as_deref()).unwrap_or(&song.title);
        let uploader = metadata.filter(|m| m.track_title.is_some()).and_then(|m| m.uploader.as_deref()).unwrap_or(&song.artist);
        let mut hints = Self::new(title, uploader, &song.album, song.duration_secs,
            matches!(&song.origin, SongOrigin::OnlineVideo { .. }));
        if let Some(metadata) = metadata {
            hints = hints.with_recording_metadata(title, metadata.track_title.as_deref(), &metadata.artists, true);
        }
        hints
    }

    fn with_recording_metadata(mut self, raw_title: &str, track: Option<&str>, artists: &[String], trusted: bool) -> Self {
        let Some(track) = track else { return self; };
        // A structured release title/artist is particularly useful for videos
        // with promotional titles. Don't use studio metadata to erase an
        // explicit cover, remix, live, or short-version qualifier.
        if artists.is_empty() || version_label(raw_title) || short_edit_context(raw_title) {
            return self;
        }
        // A shorter structured title must not erase an explicit sequel or
        // subtitle from the parsed video title. Keep the detailed spelling.
        let track_key_value = track_key(track);
        if self.titles.first().is_some_and(|title| {
            let key = track_key(title);
            key != track_key_value && key.starts_with(&track_key_value)
                && !self.translated_titles.iter().any(|alias| track_key(alias) == track_key_value)
                && title.nfkc().flat_map(char::to_lowercase).collect::<String>()
                    .strip_prefix(&track.nfkc().flat_map(char::to_lowercase).collect::<String>())
                    .is_some_and(|tail| tail.starts_with(char::is_whitespace) || tail.starts_with(['(', '[', '：', ':', '—']))
        }) { return self; }
        if !self.parallel_recording_credits.iter().any(|(song, _)| track_key(song) == track_key_value) {
            self.parallel_recording_credits.clear();
        }
        let mut titles = Vec::new();
        let mut aliases = Vec::new();
        push_song_title(&mut titles, &mut aliases, track);
        if trusted {
            let mut structured = titles.clone();
            // An explicit raw artist/song pair may give a localized title
            // while the recording tag uses another script. Both are useful
            // identity evidence when the raw performer is corroborated.
            if let Some((song, artist)) = &self.primary_pair
                && title_script(song).zip(title_script(track)).is_some_and(|(a, b)| a != b)
                && artist_parts(artist).iter().any(|piece| artist_parts(&self.uploader).iter()
                    .any(|uploader| match_key(piece) == match_key(uploader)))
            {
                push_title(&mut structured, song);
            }
            if self.translated_titles.iter().any(|title| track_key(title) == track_key_value) {
                for alias in &self.translated_titles { push_title(&mut structured, alias); }
            }
            for (title, _) in &self.parallel_recording_credits { push_title(&mut structured, title); }
            self.structured_titles = structured;
        }
        for alias in aliases { push_title(&mut self.translated_titles, &alias); }
        for old in &self.titles { push_title(&mut titles, old); }
        self.titles = titles;
        let mut credited: Vec<_> = artists.iter().flat_map(|artist| artist_parts(artist)).collect();
        if trusted { self.structured_artists.clone_from(&credited); }
        if let Some(artist) = credited.first() {
            self.primary_pair = Some((track.to_owned(), artist.clone()));
            self.reverse_pair = None;
        }
        for old in &self.artists {
            if !credited.iter().any(|artist| match_key(artist) == match_key(old)) {
                credited.push(old.clone());
            }
        }
        self.artists = credited;
        self
    }

    fn with_vocal_credits(mut self, credits: &[String]) -> Self {
        for credit in credits.iter().flat_map(|a| artist_parts(a)) {
            // A description may append a group, former stage name or handle
            // in parentheses. The base performer is an alias only if the
            // video title or channel independently corroborates it.
            for (open, close) in [('(', ')'), ('（', '）')] {
                if let Some((base, _)) = credit.strip_suffix(close).and_then(|s| s.rsplit_once(open))
                    && self.artists.iter().any(|artist| match_key(artist) == match_key(base))
                {
                    push_title(&mut self.vocal_credits, base);
                    break;
                }
            }
            push_title(&mut self.vocal_credits, &credit);
        }
        self
    }

    fn original_remix_hints(&self) -> Option<Self> {
        let base = remix_base_title(self.titles.first()?)?;
        let mut hints = Self::new(base, "", "", self.duration, false);
        hints.artists.clone_from(&self.artists);
        hints.vocal_credits.clone_from(&self.vocal_credits);
        if hints.artists.is_empty() && hints.vocal_credits.is_empty() { return None; }
        hints.remix_fallback = true;
        Some(hints)
    }

    fn version_reference_hints(&self, raw_title: &str) -> Option<Self> {
        if !self.online || instrumental_video_title(raw_title)
            || artist_words(raw_title).iter().any(|word| matches!(word.as_str(), "medley" | "mashup"))
        {
            return None;
        }
        let base = self.titles.iter().find_map(|title|
            recording_base_title(title, performance_label).or_else(|| remix_base_title(title))
                .or_else(|| bare_version_base(title)))?;
        let mut hints = Self::new(base, &self.uploader, "", self.duration, true);
        // The person singing a cover is often different from the database
        // artist. Keep singer names as ranking evidence, but authenticate
        // the selected original lyrics independently against the recording.
        for artist in self.artists.iter().chain(self.vocal_credits.iter()) {
            if !hints.artists.iter().any(|old| match_key(old) == match_key(artist)) {
                hints.artists.push(artist.clone());
            }
        }
        hints.version_reference = true;
        Some(hints)
    }

    fn longer_remix_hints(&self) -> Option<Self> {
        let title = self.titles.first()?;
        remix_base_title(title)?;
        if !self.short_recording || self.vocal_credits.is_empty() { return None; }
        let mut hints = self.clone();
        hints.titles.truncate(1);
        hints.translated_titles.clear();
        hints.primary_pair = None;
        hints.reverse_pair = None;
        hints.short_edit_fallback = true;
        Some(hints)
    }

    fn with_short_edit_track(mut self, raw_title: &str, track: Option<&str>) -> Self {
        if short_edit_context(raw_title) || short_edit_context(&self.album) {
            self.short_recording = true;
            let pair = short_edit_credit_pair(raw_title);
            // An explicit song/performer pair is stronger than an ambiguous
            // description-derived track name.
            let Some(track) = pair.map(|(title, _)| title).or(track) else {
                let mut titles = Vec::new();
                for old in &self.titles { push_title(&mut titles, strip_edit_tag(old, short_edit_tag)); }
                for old in &self.titles { push_title(&mut titles, old); }
                self.titles = titles;
                return self;
            };
            if let Some((title, artist)) = pair
                && track_key(strip_edit_tag(track, short_edit_tag)) == track_key(strip_edit_tag(title, short_edit_tag)) {
                self.vocal_credits = artist_parts(artist);
                self.primary_pair = None;
                self.reverse_pair = None;
            }
            let mut titles = Vec::new();
            push_title(&mut titles, track);
            // Also search the actual short-title spelling via normal matching.
            // No duration check is relaxed here.
            push_title(&mut titles, strip_edit_tag(track, short_edit_tag));
            for old in &self.titles { push_title(&mut titles, old); }
            self.titles = titles;
        }
        self
    }

    fn short_edit_hints(&self, raw_title: &str, raw_artist: &str, track: Option<&str>) -> Option<Self> {
        if !self.duration.is_finite() || !(20.0..=240.0).contains(&self.duration)
            || !(short_edit_context(raw_title) || short_edit_context(&self.album))
        { return None; }
        // A short cover/medley is not necessarily a subset of the original.
        if artist_words(raw_title).iter().any(|word| matches!(word.as_str(),
            "cover" | "remix" | "medley" | "mashup" | "instrumental" | "karaoke" | "live"))
        { return None; }
        let cleaned = clean_video_title(strip_edit_tag(raw_title, short_edit_tag));
        let cleaned = ["歌いました", "歌ってみた"].iter()
            .find_map(|suffix| cleaned.strip_suffix(*suffix)
                .filter(|base| base.ends_with(char::is_whitespace))
                .map(str::trim_end))
            .unwrap_or(cleaned.as_str()).to_owned();
        let mut hints = Self::new(&cleaned, raw_artist, &self.album, self.duration, true);
        // Anime uploads frequently quote the series name first and the
        // actual song second. Give an explicit second quoted title priority.
        for (open, close) in [('「', '」'), ('『', '』'), ('《', '》'), ('“', '”'), ('"', '"')] {
            let names: Vec<_> = cleaned.split(open).skip(1)
                .filter_map(|part| part.split_once(close).map(|(name, _)| name.trim()))
                .filter(|name| !name.is_empty()).collect();
            if names.len() >= 2
                && let Some(name) = names.last() {
                let mut titles = Vec::new();
                push_title(&mut titles, strip_edit_tag(name, short_edit_tag));
                for old in &hints.titles { push_title(&mut titles, old); }
                hints.titles = titles;
                break;
            }
        }
        // Keep exact cleaned title alternatives only. Never accept a version
        // tag by itself as the name of a song.
        let mut titles = Vec::new();
        for title in &hints.titles {
            let base = strip_edit_tag(title, short_edit_tag);
            if !short_edit_tag(base) && !version_label(base) { push_title(&mut titles, base); }
        }
        if let Some(track) = short_edit_credit_pair(raw_title).map(|(title, _)| title).or(track) {
            let track = strip_edit_tag(track, short_edit_tag);
            if !short_edit_tag(track) && !version_label(track) {
                let mut preferred = Vec::new();
                push_title(&mut preferred, track);
                for title in &titles { push_title(&mut preferred, title); }
                titles = preferred;
            }
        }
        if titles.is_empty() { return None; }
        hints.titles = titles;
        hints.vocal_credits.clone_from(&self.vocal_credits);
        for artist in &self.artists {
            if !hints.artists.iter().any(|a| match_key(a) == match_key(artist)) {
                hints.artists.push(artist.clone());
            }
        }
        hints.short_edit_fallback = true;
        hints.short_recording = true;
        Some(hints)
    }

    fn artist_matches(&self, artist: &str) -> bool {
        let parts = artist_parts(artist);
        let hints = if !self.vocal_credits.is_empty() { &self.vocal_credits }
            else if !self.structured_artists.is_empty() { &self.structured_artists } else { &self.artists };
        hints.iter().chain(&self.structured_artists).any(|hint| {
            let key = match_key(hint);
            key.chars().count() >= 2 && parts.iter().any(|part| match_key(part) == key)
        })
    }

    fn primary_title_matches(&self, title: &str) -> bool {
        let title = if self.short_edit_fallback { strip_edit_tag(title, full_edit_tag) }
            else if self.short_recording { strip_edit_tag(title, short_edit_tag) } else { title };
        let key = track_key(title);
        let titles = if self.structured_titles.is_empty() { &self.titles } else { &self.structured_titles };
        titles.iter().any(|hint| track_key(hint) == key)
    }

    fn pair_matches(&self, result: &LrclibCandidate, pair: &(String, String)) -> bool {
        let (title, artist) = pair;
        if self.remix_fallback || self.short_edit_fallback || self.version_reference || result.instrumental
            || track_key(title) != track_key(&result.track_name)
            || !self.duration.is_finite() || self.duration <= 0.0
            || (!result.duration_unknown && (
                !result.duration_secs.is_finite() || result.duration_secs <= 0.0
                || (self.duration - result.duration_secs).abs() > 8.0
                || (self.duration - result.duration_secs).abs() / self.duration > 0.15
            ))
            || (result.duration_unknown && self.short_recording
                && strip_edit_tag(&result.track_name, short_edit_tag) == result.track_name.trim())
            || (!self.vocal_credits.is_empty() && !self.artist_matches(&result.artist_name))
        { return false; }
        let credited = !self.vocal_credits.is_empty() && self.artist_matches(&result.artist_name);
        let parts = artist_parts(&result.artist_name);
        artist_parts(artist).iter().any(|short| {
            let key = match_key(short);
            key.chars().count() >= 2 && parts.iter().any(|full|
                match_key(full) == key || artist_abbreviation(short, full, &self.uploader, credited))
        })
    }

    fn paired_artist_matches(&self, result: &LrclibCandidate) -> bool {
        self.primary_pair.iter().chain(self.reverse_pair.iter())
            .any(|pair| self.pair_matches(result, pair))
    }

    // A vocalist can be credited separately from the recording artist (e.g.
    // a project or band). Keep the alternative restricted to explicit title
    // and performer pairs on a corroborated upload, never to other variants.
    fn parallel_artist_matches(&self, result: &LrclibCandidate) -> bool {
        if self.remix_fallback || self.short_recording || self.short_edit_fallback || self.version_reference
            || result.instrumental { return false; }
        let parts = artist_parts(&result.artist_name);
        let uploader = match_key(clean_channel_name(&self.uploader));
        let key = track_key(&result.track_name);
        self.parallel_recording_credits.iter().any(|(title, artist)| {
            track_key(title) == key && parts.iter().any(|part| {
                let performer = match_key(part);
                performer == match_key(artist) || performer == uploader
            })
        })
    }

    fn recording_billing_conflicts(&self, result: &LrclibCandidate) -> bool {
        if self.remix_fallback || self.short_edit_fallback || self.version_reference || self.reverse_pair.is_some() {
            return false;
        }
        let Some(pair) = &self.primary_pair else { return false; };
        let (title, artist) = pair;
        if track_key(title) != track_key(&result.track_name)
            && !self.structured_titles.iter().any(|title| track_key(title) == track_key(&result.track_name)) { return false; }
        let names = |value: &str| {
            let parts = artist_parts(value);
            let leaves = if parts.len() > 1 { &parts[1..] } else { &parts[..] };
            leaves.iter().map(|part| match_key(part)).filter(|key| key.chars().count() >= 2).collect::<Vec<_>>()
        };
        let mut billing = if self.structured_artists.is_empty() { names(artist) }
            else { self.structured_artists.iter().flat_map(|name| names(name)).collect::<Vec<_>>() };
        billing.sort();
        billing.dedup();
        let candidate = names(&result.artist_name);
        // If both records explicitly name collaborators but neither list is
        // a subset, sharing one contributor cannot identify this recording.
        let conflicting_collaboration = billing.len() > 1 && candidate.len() > 1
            && billing.iter().any(|name| candidate.contains(name))
            && billing.iter().any(|name| !candidate.contains(name))
            && candidate.iter().any(|name| !billing.contains(name));
        if conflicting_collaboration && (self.vocal_credits.is_empty() || !self.artist_matches(&result.artist_name)) {
            return true;
        }
        // A corroborated artist/title pair has stronger evidence than a bare
        // title found under a publisher's channel. Retain the distinctive-title
        // fallback for that latter case and existing explicitly credited aliases.
        let uploader = names(&self.uploader);
        (!self.structured_artists.is_empty() || (!billing.is_empty() && billing.iter().any(|name| uploader.contains(name))))
            && !self.artist_matches(&result.artist_name) && !self.pair_matches(result, pair)
            && !self.parallel_artist_matches(result)
    }

    fn candidate_artist_matches(&self, result: &LrclibCandidate) -> bool {
        !self.recording_billing_conflicts(result)
            && ((self.primary_title_matches(&result.track_name) && self.artist_matches(&result.artist_name))
                || self.paired_artist_matches(result) || self.parallel_artist_matches(result))
    }

    fn title_similarity(&self, title: &str) -> u32 {
        let title = if self.short_edit_fallback { strip_edit_tag(title, full_edit_tag) }
            else if self.short_recording { strip_edit_tag(title, short_edit_tag) } else { title };
        let key = track_key(title);
        self.titles.iter().chain(self.reverse_pair.iter().map(|pair| &pair.0))
            .map(|hint| similarity(&track_key(hint), &key)).max().unwrap_or(0)
    }

    fn score(&self, result: &LrclibCandidate) -> i64 {
        let title = i64::from(self.title_similarity(&result.track_name)) * 1000;
        let artist = if self.candidate_artist_matches(result) { 15_000 } else { 0 };
        let album = if !self.album.is_empty() && match_key(&self.album) == match_key(&result.album_name) { 500 } else { 0 };
        let duration = if result.duration_unknown {
            0
        } else {
            let delta = (result.duration_secs - self.duration).abs();
            if delta.is_finite() { (5000.0 - delta * 100.0).max(0.0) as i64 } else { 0 }
        };
        title + artist + album + duration
    }

    fn acceptable(&self, result: &LrclibCandidate) -> bool {
        // Similar titles may appear in the manual picker, but never
        // automatically substitute lyrics from a different song or version.
        if !self.duration.is_finite() || self.duration <= 0.0
            || (!result.duration_unknown && (!result.duration_secs.is_finite() || result.duration_secs <= 0.0))
        {
            return false;
        }
        if self.recording_billing_conflicts(result) { return false; }
        if self.paired_artist_matches(result) { return true; }
        if !self.primary_title_matches(&result.track_name) { return false; }
        let delta = (self.duration - result.duration_secs).abs();
        let artist = self.artist_matches(&result.artist_name) || self.parallel_artist_matches(result);
        if self.version_reference {
            let title = &result.track_name;
            let distinctive = track_key(title).chars().count() >= if contains_cjk(title) { 3 } else { 5 };
            return !result.instrumental && !version_label(title) && (artist || distinctive);
        }
        if self.short_edit_fallback {
            // A longer recording is only a reference for independent ASR
            // verification. Never mark the shorter recording instrumental.
            let base = strip_edit_tag(&result.track_name, full_edit_tag);
            let key = track_key(base);
            let distinctive = key.chars().count() >= if contains_cjk(base) { 3 } else { 5 };
            let duration_ok = result.duration_unknown
                || (result.duration_secs >= self.duration + 15.0
                    && result.duration_secs >= self.duration * 1.15);
            if self.titles.first().is_some_and(|title| remix_base_title(title).is_some()) {
                return artist && !result.instrumental && !result.duration_unknown && duration_ok;
            }
            return !result.instrumental && !version_label(base) && !short_edit_tag(base)
                && duration_ok
                && (artist || (self.vocal_credits.is_empty() && distinctive
                    && self.titles.first().is_some_and(|t| track_key(t) == key)));
        }
        if self.remix_fallback {
            // An original mix can have a different tempo/length. Artist and
            // exact base title are mandatory; never reuse another edit or
            // declare a remix instrumental based on the original recording.
            // The analyzer independently verifies the sung words before use.
            return artist && !result.instrumental && !version_label(&result.track_name);
        }
        // A bilingual alias can also be a medley or a second song. It is useful
        // for the manual picker, but don't auto-match it without artist evidence.
        if !artist && self.translated_titles.iter().any(|title| track_key(title) == track_key(&result.track_name)) {
            return false;
        }
        // A no-lyrics database entry is not sufficient evidence. Require
        // explicit instrumental metadata, exact matching artist and close length.
        if result.instrumental {
            return !result.duration_unknown && artist && delta <= 3.0;
        }
        if result.duration_unknown {
            return artist && (!self.short_recording
                || strip_edit_tag(&result.track_name, short_edit_tag) != result.track_name.trim());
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

    fn rejection_reason(&self, candidate: &LrclibCandidate) -> &'static str {
        if self.acceptable(candidate) { return "Eligible candidate lost to ambiguous title or performer evidence"; }
        if !self.duration.is_finite() || self.duration <= 0.0
            || (!candidate.duration_unknown && (!candidate.duration_secs.is_finite() || candidate.duration_secs <= 0.0)) {
            return "Invalid recording duration";
        }
        if !self.primary_title_matches(&candidate.track_name) { return "Title does not match the permitted recording spelling"; }
        if self.recording_billing_conflicts(candidate) { return "Recording artist or explicit collaboration credits conflict"; }
        let artist = self.artist_matches(&candidate.artist_name) || self.parallel_artist_matches(candidate);
        if self.short_edit_fallback {
            if candidate.instrumental { return "Instrumental cannot be a vocal reference"; }
            if !candidate.duration_unknown && (candidate.duration_secs < self.duration + 15.0 || candidate.duration_secs < self.duration * 1.15) {
                return "Recording is not sufficiently longer than the clip";
            }
            if version_label(strip_edit_tag(&candidate.track_name, full_edit_tag)) || short_edit_tag(strip_edit_tag(&candidate.track_name, full_edit_tag)) {
                return "Incompatible recording version";
            }
            return "Insufficient performer or distinctive-title evidence for full-version reference";
        }
        if self.version_reference || self.remix_fallback { return "Incompatible version, instrumental, or insufficient performer evidence"; }
        if candidate.instrumental { return "Instrumental metadata lacks matching artist or duration"; }
        if candidate.duration_unknown { return if self.short_recording { "Unknown duration cannot establish the short recording" } else { "Unknown duration without matching performer" }; }
        if !artist && !self.vocal_credits.is_empty() { return "Performer does not match vocal credits"; }
        if artist { return "Recording duration differs from requested version"; }
        "Duration or title evidence insufficient without matching performer"
    }

    fn best<'a>(&self, results: &'a [LrclibCandidate]) -> Option<&'a LrclibCandidate> {
        // If both title/artist orientations have corroborated matches, neither
        // orientation is safe to choose automatically, regardless of ranking.
        if let (Some(primary), Some(reverse)) = (&self.primary_pair, &self.reverse_pair)
            && results.iter().any(|r| self.pair_matches(r, primary)
                || (track_key(&r.track_name) == track_key(&primary.0) && self.acceptable(r)
                    && self.artist_matches(&r.artist_name)))
            && results.iter().any(|r| self.pair_matches(r, reverse))
        { return None; }
        let best = results.iter().filter(|r| self.acceptable(r)).max_by_key(|r| self.score(r))?;
        if self.version_reference { return Some(best); }
        // Contradictory exact records must not silently suppress lyrics.
        if best.instrumental && results.iter().any(|r| !r.instrumental && self.acceptable(r)) {
            return results.iter().filter(|r| !r.instrumental && self.acceptable(r)).max_by_key(|r| self.score(r));
        }
        if !self.candidate_artist_matches(best)
            || self.reverse_pair.as_ref().is_some_and(|pair| self.pair_matches(best, pair))
        {
            let best_parts = artist_parts(&best.artist_name);
            // Different singers with equally plausible title/duration: leave
            // the choice to the editor rather than align the wrong lyrics.
            if results.iter().any(|r| self.acceptable(r)
                && (!self.candidate_artist_matches(best) || track_key(&r.track_name) == track_key(&best.track_name))
                && !artist_parts(&r.artist_name).iter().any(|a| best_parts.iter().any(|b| match_key(a) == match_key(b))))
            {
                return None;
            }
        }
        Some(best)
    }

    fn search_queries(&self, raw_title: &str, raw_artist: &str) -> Vec<SearchQuery> {
        let mut queries = Vec::new();
        let mut add = |query: SearchQuery| {
            if !queries.contains(&query) { queries.push(query); }
        };
        let raw_title = raw_title.trim();
        let known = !raw_artist.trim().is_empty() && !raw_artist.eq_ignore_ascii_case("Unknown Artist");
        if let Some(title) = self.titles.first() {
            add(SearchQuery::Keyword(title.clone()));
            for (song, artist) in &self.parallel_recording_credits {
                add(SearchQuery::Keyword(song.clone()));
                add(SearchQuery::Track(song.clone(), Some(artist.clone())));
            }
            if let Some((reverse_title, reverse_artist)) = &self.reverse_pair {
                add(SearchQuery::Keyword(reverse_title.clone()));
                add(SearchQuery::Track(reverse_title.clone(), Some(reverse_artist.clone())));
            }
            if let Some((paired_title, paired_artist)) = &self.primary_pair
                && track_key(paired_title) != track_key(title)
            {
                add(SearchQuery::Keyword(paired_title.clone()));
                add(SearchQuery::Track(paired_title.clone(), Some(paired_artist.clone())));
            }
            let artist = self.vocal_credits.first()
                .or(self.primary_pair.as_ref().map(|(_, artist)| artist))
                .or(self.artists.get(1)).or(self.artists.first());
            if let Some(artist) = artist {
                add(SearchQuery::Track(title.clone(), Some(artist.clone())));
            }
            if let Some(performer) = self.vocal_credits.get(1) {
                add(SearchQuery::Track(title.clone(), Some(performer.clone())));
            }
            add(SearchQuery::Track(title.clone(), None));
            if !raw_title.is_empty() { add(SearchQuery::Keyword(raw_title.into())); }
            for alias in self.translated_titles.iter().take(2) {
                add(SearchQuery::Keyword(alias.clone()));
            }
            // Some databases index punctuation inside a CJK title as a word
            // boundary. Make a distinctive prefix query before the bounded
            // query budget is consumed by alternate video-title spellings.
            if title.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c))
                && !title.chars().any(|c| c.is_ascii_alphabetic())
            {
                let chars: Vec<_> = title.chars().filter(|c| c.is_alphanumeric()).collect();
                if chars.len() >= 4 {
                    let keyword: String = chars.iter().take(chars.len().div_ceil(2).max(3)).copied().collect();
                    add(SearchQuery::Keyword(keyword));
                }
            }
            let folded = simplified(title);
            let normalized: String = title.nfkc().collect();
            if normalized != *title {
                add(SearchQuery::Keyword(normalized));
            }
            if folded != *title {
                add(SearchQuery::Track(folded, None));
            }
            for next in self.titles.iter().skip(1).filter(|next| next.as_str() != raw_title).take(2) {
                add(SearchQuery::Keyword(next.clone()));
            }
            // Search punctuation-separated spellings as a final discovery
            // query; matching still requires the exact normalized title.
            let spaced = title.split(|c: char| !c.is_alphanumeric())
                .filter(|word| !word.is_empty()).collect::<Vec<_>>().join(" ");
            if !spaced.is_empty() && spaced != *title {
                add(SearchQuery::Keyword(spaced));
            }
            if let Some(next) = self.titles.get(1) {
                add(SearchQuery::Track(next.clone(), None));
            }
        }
        if !raw_title.is_empty() {
            if known { add(SearchQuery::Track(raw_title.into(), Some(raw_artist.into()))); }
            add(SearchQuery::Track(raw_title.into(), None));
        }
        queries.truncate(8);
        queries
    }

    #[cfg(test)]
    fn queries(&self, raw_title: &str, raw_artist: &str) -> Vec<String> {
        self.search_queries(raw_title, raw_artist).iter().map(SearchQuery::lrclib).collect()
    }

    fn confident(&self, candidate: &LrclibCandidate) -> bool {
        !candidate.instrumental && self.candidate_artist_matches(candidate)
            && (self.remix_fallback || self.short_edit_fallback || self.version_reference || candidate.duration_unknown
                || (self.duration - candidate.duration_secs).abs() <= 8.0)
    }

}

// Provider-agnostic query plan. LRCLIB has structured fields; the other
// providers expose a keyword endpoint. They receive the same title variants
// in the same order (with duplicate wire queries omitted for each provider).
#[derive(Debug, Clone, PartialEq, Eq)]
enum SearchQuery {
    Keyword(String),
    Track(String, Option<String>),
}

impl SearchQuery {
    fn keyword(&self) -> String {
        match self {
            Self::Keyword(title) | Self::Track(title, None) => title.clone(),
            Self::Track(title, Some(artist)) => format!("{title} {artist}"),
        }
    }

    fn lrclib(&self) -> String {
        match self {
            Self::Keyword(title) => format!("q={}", urlencoding::encode(title)),
            Self::Track(title, artist) => {
                let track = format!("track_name={}", urlencoding::encode(title));
                match artist {
                    Some(artist) => format!("{track}&artist_name={}", urlencoding::encode(artist)),
                    None => track,
                }
            }
        }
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
    let hints = LyricsSearchHints::from_song(song);
    let queries = hints.search_queries(&song.title, &song.artist);
    let cancel = AtomicBool::new(false);
    let agent = lyrics_agent();
    let (mut records, mut references) =
        search_provider(LyricsProvider::Lrclib, &agent, &hints, &queries, &cancel, Instant::now(), None, None);
    records.append(&mut references);
    records.sort_by_key(|record| std::cmp::Reverse(hints.score(&record.candidate)));
    records.into_iter().map(|r| r.candidate).collect()
}

// A rejected query or timed-out request is not evidence that the other
// spellings have no lyrics. Respect authentication errors and rate limits.
fn search_try_next_query(error: &ureq::Error) -> bool {
    matches!(error, ureq::Error::StatusCode(400 | 404 | 422 | 500) | ureq::Error::Timeout(_))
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
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    // An original-mix candidate must not appear as trusted editor lyrics
    // until the analyzer verifies it against the actual remix.
    if value.get("verify_remix").and_then(|v| v.as_bool()) == Some(true) { return None; }
    serde_json::from_value::<LyricsFile>(value).ok()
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
    with_idle_song(file_hash, || -> Result<(), String> {
        let cache = CacheDir::new();
        let previous_language = library_db::load_song_by_hash(file_hash)
            .ok()
            .flatten()
            .and_then(|song| song.language);
        let path = cache.lyrics_path(file_hash);
        let mut value = serde_json::to_value(lyrics).map_err(|e| e.to_string())?;
        value["lyrics_provider"] = serde_json::json!("provided");
        write_song_json_atomic(&cache, &path, &value)
            .map_err(|e| format!("Failed to write lyrics file: {e}"))?;

        let _ = std::fs::remove_file(cache.transcript_path(file_hash));
        cache.delete_transcript_variants(file_hash);

        update_song_analyzed(file_hash, false, previous_language, None, None, None);
        Ok(())
    }).ok_or_else(|| "Song analysis is still running".to_string())??;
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
        "lyrics_provider": "provided",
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
    write_song_json_atomic(cache, &out, value)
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
    with_idle_song(file_hash, || -> Result<(), String> {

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
        } else {
            let value = build_lrc_transcript(&parsed, language.as_deref(), None, 1.0, true);
            write_transcript_json(&cache, file_hash, &value)
                .map_err(|e| format!("Failed to write transcript: {e}"))?;
        }
        Ok(())
    }).ok_or_else(|| "Song analysis is still running".to_string())??;
    if separate_stems {
        enqueue_one(file_hash);
    } else {
        // Publish the song as ready after audio preparation; key detection runs in the background.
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

    let trace = Trace::new();
    let parsed = lrc::parse_lrc(lrc_text)?;
    with_idle_song(file_hash, || -> Result<(), String> {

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
        updated.lyrics_error = None;
        updated.lyrics_provider = Some("provided".into());
        library_db::update_song_fields(file_hash, &updated).map_err(|e| e.to_string())?;

        trace.event("lyrics", "manual_timed_lyrics", "accepted", serde_json::json!({"provider": "provided", "lines": parsed.segments.len()}));
        trace.event("stage", "alignment", "skipped", serde_json::json!({"reason": "Provided timestamps"}));
        trace.save(&cache, &updated, "ready", None);
        Ok(())
    }).ok_or_else(|| "Song analysis is still running".to_string())?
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
    let json = serde_json::to_value(lyrics).map_err(std::io::Error::other)?;
    write_song_json_atomic(cache, &out, &json)?;
    Ok(out)
}

// Publish a complete automatic lyric sidecar, including provenance, atomically.
pub(crate) fn write_song_json_atomic(cache: &CacheDir, path: &Path, value: &serde_json::Value) -> std::io::Result<()> {
    let temp = crate::online_import::TempDirGuard::new_in(&cache.path, "automatic_lyrics")
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    let candidate = temp.path().join("lyrics.json");
    let json = serde_json::to_vec_pretty(value).map_err(std::io::Error::other)?;
    std::fs::write(&candidate, json)?;
    std::fs::rename(candidate, path)
}

/// Respect an existing lyric sidecar (including manual edits), then try
/// original-language human CC, parallel providers (ordered preference),
/// verified original-mix fallback, short-edit references, ASR.
/// Short-edit references are searched in the background only if the earlier
/// sources fail; they are never written into the trusted lyric cache here.
pub(crate) enum AutomaticLyrics {
    Lyrics(PathBuf),
    Instrumental,
    ShortEdit(ShortEditSearch),
}

pub(crate) struct ShortEditSearch {
    hints: LyricsSearchHints,
    queries: Vec<SearchQuery>,
    prepared: Vec<(LyricsProvider, FetchedLyrics)>,
    full_lookup: bool,
    lookup_reason: &'static str,
    memo: Arc<LookupMemo>,
}

pub(crate) struct PendingShortEdit {
    // The worker owns a second guard until its bounded in-flight request exits.
    _dir: Arc<crate::online_import::TempDirGuard>,
    pub path: PathBuf,
    cancel: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    trace: Trace,
}

impl Drop for PendingShortEdit {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            if worker.is_finished() { let _ = worker.join(); }
            else {
                self.trace.event("lyrics", "short_edit_lookup", "cancel_requested", serde_json::json!({"reason": "Analysis ended; outstanding bounded request will release temporary files", "background": true}));
            }
        }
    }
}

fn reference_payload(provider: LyricsProvider, found: FetchedLyrics, hints: &LyricsSearchHints) -> serde_json::Value {
    let eligible = hints.short_edit_fallback && provider == LyricsProvider::Netease
        && found.metadata["duration"].as_f64().is_some_and(|duration| duration >= hints.duration + 15.0 && duration >= hints.duration * 1.15);
    serde_json::json!({"provider": provider.provenance(), "record_id": found.record_id,
        "record": found.metadata, "lines": found.lines, "variant": if hints.version_reference { "remix_original" } else { "short_edit" },
        "same_recording": eligible, "timing": found.timing})
}

fn merge_reference(candidates: &mut Vec<serde_json::Value>, candidate: serde_json::Value) {
    if let Some(existing) = candidates.iter_mut().find(|existing| existing["provider"] == candidate["provider"]
        && existing["record_id"] == candidate["record_id"] && existing["lines"] == candidate["lines"]) {
        if existing["timing"].is_null() && !candidate["timing"].is_null() { *existing = candidate; }
        else if existing["reference_audio"].is_null() && !candidate["reference_audio"].is_null() {
            existing["reference_audio"] = candidate["reference_audio"].clone();
        }
        return;
    }
    candidates.push(candidate);
    candidates.sort_by_key(|value| match value["provider"].as_str() { Some("netease") => 0, Some("lrclib") => 1, _ => 2 });
}

fn publish_references(path: &Path, candidates: &[serde_json::Value], trace: &Trace) {
    let temp = path.with_extension("tmp");
    let result = serde_json::to_vec(candidates).map_err(std::io::Error::other)
        .and_then(|bytes| std::fs::write(&temp, bytes))
        .and_then(|()| std::fs::rename(&temp, path));
    if let Err(error) = result {
        trace.event("lyrics", "reference_publish", "failed", serde_json::json!({"reason": error.to_string()}));
        warn!("[lyrics] Short-edit reference lookup could not publish result: {error}");
    }
}

fn prepare_reference_audio(candidates: &mut [serde_json::Value], directory: &Path, cancel: &AtomicBool, trace: &Trace, memo: &LookupMemo) -> bool {
    // One prioritized NetEase recording, and only a timing type supported by
    // the existing waveform verifier. Downloading never establishes identity.
    let candidate = candidates.iter_mut().find(|candidate| candidate["provider"] == "netease"
        && candidate["same_recording"] == true && matches!(candidate["timing"]["format"].as_str(), Some("provider_line_windows" | "yrc")));
    if let Some(candidate) = candidate {
        if let Some(id) = candidate["record_id"].as_str() {
            match fetch_reference_audio(LyricsProvider::Netease, id, directory, cancel, trace, memo) {
                Ok(path) => candidate["reference_audio"] = serde_json::json!(path),
                Err(failure) => return failure == ReferenceAudioFailure::Unavailable,
            }
        }
    } else {
        trace.event("lyrics", "reference_audio", "skipped", serde_json::json!({"reason": "No eligible NetEase full-recording candidate with compatible timing", "background": true}));
    }
    false
}

impl ShortEditSearch {
    pub(crate) fn start(self, cache: &CacheDir, trace: &Trace) -> Option<PendingShortEdit> {
        let worker_trace = trace.clone();
        let dir = match crate::online_import::TempDirGuard::new_in(&cache.path, "short_edit_lyrics") {
            Ok(dir) => Arc::new(dir),
            Err(error) => {
                trace.event("lyrics", "short_edit_lookup", "failed", serde_json::json!({"reason": error.to_string()}));
                return None;
            }
        };
        let path = dir.path().join("references.json");
        let partial = dir.path().join("references.partial.json");
        let worker_dir = dir.clone();
        let worker_path = path.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let ShortEditSearch { hints, queries, prepared, full_lookup, lookup_reason, memo } = self;
        if memo.cancelled(&cancel) { return None; }
        let mut candidates = Vec::new();
        for (provider, found) in prepared {
            trace.event("lyrics", "reference_candidate", "retained", serde_json::json!({"provider": provider.provenance(), "record": found.metadata, "lines": found.lines.len(), "has_timing": found.timing.is_some()}));
            merge_reference(&mut candidates, reference_payload(provider, found, &hints));
        }
        if !candidates.is_empty() { publish_references(&partial, &candidates, trace); }
        trace.event("lyrics", "short_edit_lookup", "started", serde_json::json!({"background": true, "prepared_references": candidates.len(), "full_lookup": full_lookup, "reason": lookup_reason}));
        let worker = std::thread::Builder::new().name("short-edit-lyrics".into()).spawn(move || {
            let trace = &worker_trace;
            let cancel = &*worker_cancel;
            let started = Instant::now();
            if full_lookup {
                trace.event("lyrics", "full_version_search", "started", serde_json::json!({"background": true, "prepared_references": candidates.len(), "reason": lookup_reason}));
                std::thread::scope(|scope| {
                    let hints = &hints;
                    let queries = &queries;
                    let memo = &*memo;
                    let workers = [LyricsProvider::Netease, LyricsProvider::Lrclib, LyricsProvider::Utaten].map(|provider| (provider, scope.spawn(move || {
                        if hints.version_reference && provider == LyricsProvider::Lrclib {
                            return lrclib_version_references(hints, queries, cancel, trace, memo);
                        }
                        match fetch_provider(provider, hints, queries, cancel, trace, memo) {
                            Some(FoundLyrics::Lines(found) | FoundLyrics::Reference(found)) => vec![found],
                            _ => Vec::new(),
                        }
                    })));
                    for (provider, worker) in workers {
                        let mut alternate = None;
                        let found_candidates = match worker.join() {
                            Ok(found) => found,
                            Err(_) => {
                                trace.event("lyrics", "full_version_search", "failed", serde_json::json!({"provider": provider.provenance(), "reason": "Provider worker panicked"}));
                                Vec::new()
                            }
                        };
                        for mut found in found_candidates {
                            if memo.cancelled(cancel) { break; }
                            trace.event("lyrics", "reference_candidate", "collected", serde_json::json!({"provider": provider.provenance(), "record": found.metadata, "lines": found.lines.len(), "has_timing": found.timing.is_some()}));
                            alternate = found.alternate_record.take();
                            merge_reference(&mut candidates, reference_payload(provider, found, hints));
                        }
                        if memo.cancelled(cancel) { continue; }
                        if !candidates.is_empty() { publish_references(&partial, &candidates, trace); }
                        if provider == LyricsProvider::Netease {
                            let unavailable = prepare_reference_audio(&mut candidates, worker_dir.path(), cancel, trace, memo);
                            if unavailable && !memo.cancelled(cancel) && let Some(record) = alternate
                                && let Some(found) = fetch_alternate_reference(&record, memo, trace) {
                                trace.event("lyrics", "reference_candidate", "collected", serde_json::json!({"provider": provider.provenance(), "record": found.metadata, "lines": found.lines.len(), "has_timing": found.timing.is_some()}));
                                let mut candidate = reference_payload(provider, found, hints);
                                // Preserve the fetched text even if the public media endpoint fails.
                                merge_reference(&mut candidates, candidate.clone());
                                publish_references(&partial, &candidates, trace);
                                prepare_reference_audio(std::slice::from_mut(&mut candidate), worker_dir.path(), cancel, trace, memo);
                                merge_reference(&mut candidates, candidate);
                            }
                            if !memo.cancelled(cancel) && !candidates.is_empty() { publish_references(&partial, &candidates, trace); }
                        }
                    }
                });
                trace.event("lyrics", "full_version_search", if memo.cancelled(cancel) { "cancelled" } else { "completed" }, serde_json::json!({"seconds": started.elapsed().as_secs_f64(), "background": true, "candidates": candidates.len()}));
            } else {
                trace.event("lyrics", "full_version_search", "skipped", serde_json::json!({"reason": lookup_reason, "background": true}));
                if !memo.cancelled(cancel) { prepare_reference_audio(&mut candidates, worker_dir.path(), cancel, trace, &memo); }
            }
            if !memo.cancelled(cancel) { publish_references(&worker_path, &candidates, trace); }
            trace.event("lyrics", "short_edit_lookup", if memo.cancelled(cancel) { "cancelled" } else { "completed" }, serde_json::json!({"seconds": started.elapsed().as_secs_f64(), "background": true, "candidates": candidates.len()}));
        });
        let worker = match worker {
            Ok(worker) => Some(worker),
            Err(error) => {
                trace.event("lyrics", "short_edit_lookup", "failed", serde_json::json!({"reason": error.to_string()}));
                // The initial snapshot, if any, is still usable by Python.
                if !dir.path().join("references.partial.json").is_file() { publish_references(&path, &[], trace); }
                None
            }
        };
        Some(PendingShortEdit { _dir: dir, path, cancel, worker, trace: trace.clone() })
    }
}
fn prepared_reference_search(hints: LyricsSearchHints, title: &str, artist: &str, track: Option<&str>,
    prepared: Vec<(LyricsProvider, FetchedLyrics)>, memo: Arc<LookupMemo>) -> Option<ShortEditSearch> {
    let additional = hints.longer_remix_hints()
        .or_else(|| hints.short_edit_hints(title, artist, track))
        .or_else(|| hints.version_reference_hints(title));
    let full_lookup = additional.is_some();
    let hints = additional.unwrap_or(hints);
    let queries = hints.search_queries(hints.titles.first()?, artist);
    Some(ShortEditSearch { hints, queries, prepared, full_lookup, lookup_reason: if full_lookup { "Retained references do not preclude eligible full-version candidates" } else { "No eligible short-edit or version-reference hints" }, memo })
}

/// Earlier NetEase sidecars kept only YRC, losing the independent LRC timeline.
/// Retrieve that same record once when its identity and original lyric text
/// are still available. A failed lookup leaves the old cache usable.
fn enrich_legacy_yrc(cache: &CacheDir, path: &Path, value: &serde_json::Value, trace: &Trace, cancel: &AtomicBool) {
    if value["lyrics_provider"] != "netease" || value["timed_lyrics"]["format"] != "yrc"
        || !value["timed_lyrics"]["line_timing"].is_null() || cancel.load(Ordering::Relaxed) { return; }
    let Some(id) = value["lyrics_record"]["record_id"].as_str().filter(|id| !id.is_empty() && id.bytes().all(|c| c.is_ascii_digit())) else {
        trace.event("lyrics", "legacy_yrc_line_timing", "skipped", serde_json::json!({"reason": "Cached record has no retained NetEase ID"}));
        return;
    };
    let started = Instant::now();
    let url = format!("https://music.163.com/api/song/lyric?id={id}&lv=1&yv=1");
    let result = provider_json(LyricsProvider::Netease, &provider_agent(LyricsProvider::Netease), &url)
        .map_err(|error| error.to_string()).and_then(|response| {
            if netease_original_lines(&response).map(|lines| serde_json::json!(lines)).as_ref() != value.get("lines") {
                return Err("Same-record LRC text differs from cached lyrics".into());
            }
            netease_line_timing(&response).ok_or_else(|| "No independent LRC available".into())
        }).and_then(|lines| {
            if cancel.load(Ordering::Relaxed) { return Err("Analysis cancelled".into()); }
            let unchanged = std::fs::read(path).ok().and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok()).as_ref() == Some(value);
            if !unchanged { return Err("Lyric cache changed during lookup".into()); }
            let mut enriched = value.clone();
            enriched["timed_lyrics"]["line_timing"] = lines;
            write_song_json_atomic(cache, path, &enriched).map_err(|error| error.to_string())
        });
    trace.event("lyrics", "legacy_yrc_line_timing", if result.is_ok() { "completed" } else { "fallback" },
        serde_json::json!({"record_id": id, "seconds": started.elapsed().as_secs_f64(), "reason": result.err()}));
}

pub(crate) fn fetch_automatic_lyrics(song: &Song, cache: &CacheDir, vocals_language: Option<&str>, trace: &Trace, job_cancel: &Arc<AtomicBool>) -> Option<AutomaticLyrics> {
    if job_cancel.load(Ordering::Relaxed) { return None; }
    let existing = cache.lyrics_path(&song.file_hash);
    let stored_metadata = recording_metadata(song);
    let original_title = stored_metadata.and_then(|metadata| metadata.video_title.as_deref()).unwrap_or(&song.title);
    let explicit_instrumental = matches!(&song.origin, SongOrigin::OnlineVideo { .. })
        && instrumental_video_title(original_title);
    let mut caption_language = vocals_language;
    if let Some(value) = std::fs::read(&existing).ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        && serde_json::from_value::<LyricsFile>(value.clone()).ok()
            .is_some_and(|lyrics| lyrics.lines.iter().any(|line| !line.trim().is_empty()))
    {
        let provider = value.get("lyrics_provider").and_then(|provider| provider.as_str());
        if explicit_instrumental && provider.is_some_and(|provider| provider != "provided") {
            trace.event("instrumental", "title", "detected", serde_json::json!({}));
            info!("[lyrics] Instrumental recording explicitly labeled in video title");
            return Some(AutomaticLyrics::Instrumental);
        }
        if provider == Some("youtube_auto") || (vocals_language.is_some() && provider == Some("youtube_manual")) {
            trace.event("lyrics", "cache", "rejected", serde_json::json!({"provider": provider, "reason": "Automatic caption or previously rejected manual caption"}));
            let rejected_language = value.pointer("/timed_lyrics/language_hint").and_then(|v| v.as_str());
            if provider == Some("youtube_manual") && rejected_language == vocals_language {
                // The matching language label was already rejected (e.g.
                // the actual caption text was translated or invalid).
                caption_language = Some("");
            }
            // Remove only the rejected generated-caption sidecar that was
            // just inspected. Preserve any manual edit made in the meantime.
            let unchanged = std::fs::read(&existing).ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .is_some_and(|current| current == value);
            if !unchanged {
                return Some(AutomaticLyrics::Lyrics(existing));
            }
            if let Err(error) = std::fs::remove_file(&existing) {
                warn!("[lyrics] Could not remove rejected caption cache: {error}");
            } else {
                info!("[lyrics] Discarding rejected YouTube caption cache");
            }
        } else {
            trace.event("lyrics", "cache", "hit", serde_json::json!({"provider": provider.unwrap_or("provided"), "record": value.get("lyrics_record")}));
            enrich_legacy_yrc(cache, &existing, &value, trace, job_cancel);
            return Some(AutomaticLyrics::Lyrics(existing));
        }
    }
    trace.event("lyrics", "cache", "miss", serde_json::json!({}));
    if explicit_instrumental {
        trace.event("instrumental", "title", "detected", serde_json::json!({}));
        info!("[lyrics] Instrumental recording explicitly labeled in video title");
        return Some(AutomaticLyrics::Instrumental);
    }
    let caption_started = Instant::now();
    let captions = crate::youtube_captions::YoutubeCaptions::probe(song, caption_language);
    if job_cancel.load(Ordering::Relaxed) { return None; }
    let probed_metadata = captions.as_ref().and_then(|caption| caption.recording_metadata.as_ref());
    let raw_title = probed_metadata.and_then(|m| m.video_title.as_deref()).unwrap_or(original_title);
    let raw_artist = probed_metadata.filter(|m| m.track_title.is_some()).and_then(|m| m.uploader.as_deref())
        .or_else(|| stored_metadata.filter(|m| m.track_title.is_some()).and_then(|m| m.uploader.as_deref())).unwrap_or(&song.artist);
    if matches!(&song.origin, SongOrigin::OnlineVideo { .. }) && instrumental_video_title(raw_title) {
        trace.event("instrumental", "title", "detected", serde_json::json!({"source": "video_metadata"}));
        return Some(AutomaticLyrics::Instrumental);
    }
    let structured = probed_metadata.filter(|m| m.track_title.is_some() && !m.artists.is_empty())
        .or_else(|| stored_metadata.filter(|m| m.track_title.is_some() && !m.artists.is_empty()));
    let track = structured.and_then(|m| m.track_title.as_deref())
        .or_else(|| captions.as_ref().and_then(|c| c.track_title.as_deref()))
        .or_else(|| stored_metadata.and_then(|m| m.track_title.as_deref()));
    let credits = captions.as_ref().map(|c| c.vocal_credits.as_slice()).unwrap_or_default();
    let recording_artists = structured.map(|m| m.artists.as_slice())
        .or_else(|| captions.as_ref().map(|c| c.music_artists.as_slice())).unwrap_or_default();
    let hints = LyricsSearchHints::new(raw_title, raw_artist, &song.album, song.duration_secs,
            matches!(&song.origin, SongOrigin::OnlineVideo { .. }))
        .with_recording_metadata(raw_title, track,
            if recording_artists.is_empty() { credits } else { recording_artists }, structured.is_some())
        .with_vocal_credits(credits)
        .with_short_edit_track(raw_title, track);
    if let Some(payload) = captions.as_ref().and_then(|captions| captions.download_payload(cache)) {
        if job_cancel.load(Ordering::Relaxed) { return None; }
        let path = cache.lyrics_path(&song.file_hash);
        if write_song_json_atomic(cache, &path, &payload).is_ok() {
            trace.event("lyrics", "provider_lookup", "selected", serde_json::json!({"provider": "youtube_manual", "seconds": caption_started.elapsed().as_secs_f64()}));
            return Some(AutomaticLyrics::Lyrics(path));
        }
    }
    if matches!(&song.origin, SongOrigin::OnlineVideo { platform: crate::online_import::OnlineVideoPlatform::YouTube, .. }) {
        trace.event("lyrics", "provider_lookup", "no_usable_caption", serde_json::json!({"provider": "youtube_manual", "seconds": caption_started.elapsed().as_secs_f64(), "requested_language": caption_language}));
    }
    let queries = hints.search_queries(raw_title, raw_artist);
    trace.event("lyrics", "search_hints", "prepared", serde_json::json!({
        "raw_title": raw_title,
        "structured_track": structured.and_then(|m| m.track_title.as_deref()),
        "structured_artists": structured.map(|m| &m.artists),
        "titles": hints.titles.iter().take(8).collect::<Vec<_>>(),
        "artists": hints.artists.iter().take(8).collect::<Vec<_>>(),
        "vocal_credits": hints.vocal_credits.iter().take(8).collect::<Vec<_>>(),
        "parallel_recording_credits": hints.parallel_recording_credits,
        "queries": queries.iter().map(SearchQuery::keyword).collect::<Vec<_>>(),
    }));
    let memo = Arc::new(LookupMemo { job_cancel: Some(job_cancel.clone()), ..LookupMemo::default() });
    let (direct, mut prepared) = parallel_lyrics(&hints, &queries, trace, &memo);
    if job_cancel.load(Ordering::Relaxed) { return None; }
    if let Some((provider, found)) = direct {
        if let Some(result) = cache_provider_lyrics(song, cache, provider, found, false) {
            return Some(result);
        }
    }
    if !prepared.is_empty() {
        return prepared_reference_search(hints, raw_title, raw_artist, track, prepared, memo)
            .map(AutomaticLyrics::ShortEdit);
    }
    if let Some(longer) = hints.longer_remix_hints() {
        let queries = longer.search_queries(longer.titles.first()?, "");
        let (direct, references) = parallel_lyrics(&longer, &queries, trace, &memo);
        if job_cancel.load(Ordering::Relaxed) { return None; }
        prepared.extend(references);
        if let Some((provider, FoundLyrics::Lines(found))) = direct {
            prepared.push((provider, found));
            return Some(AutomaticLyrics::ShortEdit(ShortEditSearch {
                hints: longer, queries, prepared, full_lookup: false, lookup_reason: "Longer-version lookup already completed", memo,
            }));
        }
    }
    if let Some(original) = hints.original_remix_hints() {
        let queries = original.search_queries(original.titles.first()?, "");
        let (direct, references) = parallel_lyrics(&original, &queries, trace, &memo);
        if job_cancel.load(Ordering::Relaxed) { return None; }
        prepared.extend(references);
        if let Some((provider, found)) = direct
            && let Some(result) = cache_provider_lyrics(song, cache, provider, found, true) { return Some(result); }
    }
    let additional = hints.short_edit_hints(raw_title, raw_artist, track)
        .or_else(|| hints.version_reference_hints(raw_title));
    let full_lookup = additional.is_some();
    if !full_lookup && prepared.is_empty() { return None; }
    let hints = additional.unwrap_or(hints);
    let queries = hints.search_queries(hints.titles.first()?, raw_artist);
    Some(AutomaticLyrics::ShortEdit(ShortEditSearch { hints, queries, prepared, full_lookup, lookup_reason: if full_lookup { "Eligible short-edit or version-reference hints" } else { "No eligible additional full-version hints" }, memo }))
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
                duration_unknown: false, instrumental: false, lines: Vec::new(),
                synced_lyrics: None, plain_lyrics: None }))
        }).collect()
}

fn netease_original_segments(value: &serde_json::Value) -> Option<Vec<lrc::LrcSegment>> {
    if value.get("code").and_then(|v| v.as_u64()) != Some(200) { return None; }
    let original = value.pointer("/lrc/lyric")?.as_str()?;
    let parsed = lrc::parse_lrc(original).ok()?;
    let lines: Vec<_> = parsed.segments.into_iter()
        .filter(|segment| {
            let value = segment.text.trim();
            if value.is_empty() { return false; }
            let lower = value.to_lowercase();
            // Metadata credits are frequently timed at the beginning of an
            // otherwise empty or instrumental upload. Don't align those as vocals.
            let label = lower.split_once([':', '：']).map(|(key, _)| key.trim());
            !label.is_some_and(|key| ["作词", "作詞", "作曲", "编曲", "編曲", "制作", "製作", "制作人", "製作人", "混音", "母带", "母帶",
                "演唱", "歌手", "lyricist", "composer", "arranger", "producer"].contains(&key))
                && !["纯音乐", "純音樂", "instrumental"].iter().any(|prefix| lower.starts_with(*prefix))
        }).collect();
    if lines.len() < 2 || lines.iter().map(|line| line.text.chars().count()).sum::<usize>() < 12 { return None; }
    Some(lines)
}

fn netease_original_lines(value: &serde_json::Value) -> Option<Vec<String>> {
    Some(netease_original_segments(value)?.into_iter().map(|segment| segment.text).collect())
}

fn netease_line_timing(value: &serde_json::Value) -> Option<serde_json::Value> {
    let data: Vec<_> = netease_original_segments(value)?.into_iter().map(|segment|
        serde_json::json!({"text": segment.text, "start": segment.start, "end": segment.end})
    ).collect();
    // Plain LRC only states line onsets. Enhanced LRC may specify explicit
    // word ends, so do not infer silence boundaries from that format.
    let ends_inferred = value.pointer("/lrc/lyric").and_then(|v| v.as_str()).is_some_and(|lrc| !lrc.contains('<'));
    Some(serde_json::json!({"format": "provider_line_windows", "data": data, "ends_inferred": ends_inferred}))
}

fn decode_html_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((before, after)) = rest.split_once('&') {
        out.push_str(before);
        if let Some((entity, tail)) = after.split_once(';') {
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                _ => entity.strip_prefix("#x").or_else(|| entity.strip_prefix("#X"))
                    .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                    .or_else(|| entity.strip_prefix('#').and_then(|dec| dec.parse::<u32>().ok()))
                    .and_then(char::from_u32),
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = tail;
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn strip_html_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn utaten_strip_subtitle(title: &str) -> &str {
    let title = title.trim();
    let Some(without_close) = title.strip_suffix(')') else { return title; };
    let mut depth = 1usize;
    let mut open_idx = None;
    for (idx, ch) in without_close.char_indices().rev() {
        match ch {
            ')' => depth += 1,
            '(' => {
                depth -= 1;
                if depth == 0 {
                    open_idx = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(open_idx) = open_idx else { return title; };
    let base = title[..open_idx].trim();
    let inner = without_close[open_idx + 1..].trim();
    if base.is_empty() || inner.is_empty() { return title; }
    let tieup_markers = [
        "主題歌", "テーマ", "オープニング", "エンディング", "挿入歌", "CM",
        "イメージソング", "アニメ", "ドラマ", "映画", "ゲーム", "テレビ", "NHK", "「", "『",
    ];
    let lower = inner.to_ascii_lowercase();
    let is_qualifier = version_label(inner)
        || short_edit_tag(inner)
        || full_edit_tag(inner)
        || ["ver.", "英語", "日本語", "中国語", "english", "japanese", "acoustic", "piano", "orchestra"]
            .iter().any(|q| lower.contains(*q) || inner.contains(*q));
    if !is_qualifier && tieup_markers.iter().any(|m| inner.contains(*m)) {
        base
    } else {
        title
    }
}

fn utaten_extract_href(anchor_open: &str) -> Option<&str> {
    let (_, after_href) = anchor_open.split_once("href=")?;
    let (quote, rest) = if let Some(r) = after_href.strip_prefix('"') {
        ('"', r)
    } else if let Some(r) = after_href.strip_prefix('\'') {
        ('\'', r)
    } else {
        return None;
    };
    let (href, _) = rest.split_once(quote)?;
    if href.starts_with("/lyric/")
        && !href.contains(char::is_whitespace)
        && !href.contains("..")
        && !href.contains('?')
        && !href.contains('#')
        && !href.contains("://")
    {
        Some(href)
    } else {
        None
    }
}

fn utaten_search_records(html: &str) -> Vec<SearchRecord> {
    let Some(table_start) = html.find("<table class=\"searchResult") else { return Vec::new(); };
    let table_rest = &html[table_start..];
    let table = match table_rest.find("</table>") {
        Some(end) => &table_rest[..end],
        None => table_rest,
    };
    let mut records = Vec::new();
    let mut cursor = table;
    let marker = "<p class=\"searchResult__title\">";
    while let Some(pos) = cursor.find(marker) {
        let after_marker = &cursor[pos + marker.len()..];
        cursor = after_marker;
        let Some(p_end) = after_marker.find("</p>") else { break; };
        let title_block = &after_marker[..p_end];
        let Some(a_pos) = title_block.find("<a ") else { continue; };
        let a_rest = &title_block[a_pos..];
        let Some((anchor_open, after_open)) = a_rest.split_once('>') else { continue; };
        let Some(href) = utaten_extract_href(anchor_open) else { continue; };
        let Some((raw_title, _)) = after_open.split_once("</a>") else { continue; };
        let decoded_title = collapse_whitespace(&decode_html_entities(&strip_html_tags(raw_title)));
        let track_name = utaten_strip_subtitle(&decoded_title).to_owned();
        if track_name.is_empty() { continue; }

        let next_title = after_marker[p_end..].find(marker);
        let row_tail = match next_title {
            Some(next) => &after_marker[p_end..p_end + next],
            None => &after_marker[p_end..],
        };
        let mut artists = Vec::new();
        if let Some(artist_pos) = row_tail.find("<td class=\"searchResult__artist\">") {
            let artist_rest = &row_tail[artist_pos..];
            let end = artist_rest.find("<div class=\"searchResult__lyricist\">")
                .or_else(|| artist_rest.find("</td>"))
                .unwrap_or(artist_rest.len());
            let mut artist_slice = &artist_rest[..end];
            while let Some(link_pos) = artist_slice.find("<a ") {
                let link_rest = &artist_slice[link_pos..];
                let Some((_, link_after)) = link_rest.split_once('>') else { break; };
                let Some((raw_artist, after_link)) = link_after.split_once("</a>") else { break; };
                let name = collapse_whitespace(&decode_html_entities(&strip_html_tags(raw_artist)));
                if !name.is_empty() { artists.push(name); }
                artist_slice = after_link;
            }
        }
        let artist_name = artists.join(" + ");
        records.push(SearchRecord {
            id: href.to_owned(),
            candidate: LrclibCandidate {
                track_name,
                artist_name,
                album_name: String::new(),
                duration_secs: 0.0,
                duration_unknown: true,
                instrumental: false,
                lines: Vec::new(),
                synced_lyrics: None,
                plain_lyrics: None,
            },
            timing: None,
        });
    }
    records
}

fn find_matching_tag_end(html: &str, start_after_open: usize, open_prefix: &str, close_tag: &str) -> Option<usize> {
    let mut depth = 1usize;
    let rest = &html[start_after_open..];
    let mut idx = 0usize;
    while idx < rest.len() {
        let slice = &rest[idx..];
        let next_open = slice.find(open_prefix);
        let next_close = slice.find(close_tag);
        match (next_open, next_close) {
            (Some(o), Some(c)) if o < c => {
                depth += 1;
                idx += o + open_prefix.len();
            }
            (_, Some(c)) => {
                depth -= 1;
                if depth == 0 {
                    return Some(start_after_open + idx + c);
                }
                idx += c + close_tag.len();
            }
            _ => break,
        }
    }
    None
}

fn strip_span_class(html: &str, class_marker: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(pos) = rest.find("<span") {
        out.push_str(&rest[..pos]);
        let after_span = &rest[pos..];
        let Some((open_tag, _)) = after_span.split_once('>') else {
            out.push_str(after_span);
            return out;
        };
        if open_tag.contains(class_marker) {
            let content_start = open_tag.len() + 1;
            if let Some(close_start) = find_matching_tag_end(after_span, content_start, "<span", "</span>") {
                rest = &after_span[close_start + "</span>".len()..];
                continue;
            }
        }
        let step = open_tag.len() + 1;
        out.push_str(&after_span[..step]);
        rest = &after_span[step..];
    }
    out.push_str(rest);
    out
}

fn replace_br_with_newline(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(lt) = rest.find('<') {
        out.push_str(&rest[..lt]);
        let after_lt = &rest[lt..];
        let Some(gt) = after_lt.find('>') else {
            out.push_str(after_lt);
            return out;
        };
        let tag = &after_lt[1..gt];
        let trimmed = tag.trim().trim_end_matches('/').trim();
        if trimmed.eq_ignore_ascii_case("br") {
            out.push('\n');
        } else {
            out.push_str(&after_lt[..=gt]);
        }
        rest = &after_lt[gt + 1..];
    }
    out.push_str(rest);
    out
}

fn utaten_original_lines(html: &str) -> Option<Vec<String>> {
    let scope = match html.find("class=\"lyricBody") {
        Some(pos) => &html[pos..],
        None => html,
    };
    let hira_pos = scope.find("<div class=\"hiragana\"")?;
    let hira_rest = &scope[hira_pos..];
    let (open_tag, _) = hira_rest.split_once('>')?;
    let content_start = open_tag.len() + 1;
    let content_end = find_matching_tag_end(hira_rest, content_start, "<div", "</div>")?;
    let inner = &hira_rest[content_start..content_end];
    let without_rt = strip_span_class(inner, "class=\"rt\"");
    let with_newlines = replace_br_with_newline(&without_rt);
    let text = decode_html_entities(&strip_html_tags(&with_newlines));
    let lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    if lines.len() < 2 || lines.iter().map(|line| line.chars().count()).sum::<usize>() < 12 {
        return None;
    }
    Some(lines)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LyricsProvider { Netease, Lrclib, Utaten }

impl LyricsProvider {
    fn provenance(self) -> &'static str {
        match self {
            Self::Netease => "netease",
            Self::Lrclib => "lrclib",
            Self::Utaten => "utaten",
        }
    }

    fn search_url(self, query: &SearchQuery) -> String {
        match self {
            Self::Netease => format!("https://music.163.com/api/search/get/web?s={}&type=1&limit=20&offset=0",
                urlencoding::encode(&query.keyword())),
            Self::Lrclib => format!("https://lrclib.net/api/search?{}", query.lrclib()),
            Self::Utaten => match query {
                SearchQuery::Keyword(title) | SearchQuery::Track(title, None) => format!(
                    "https://utaten.com/search?title={}&sort=popular_sort_asc",
                    urlencoding::encode(title),
                ),
                SearchQuery::Track(title, Some(artist)) => format!(
                    "https://utaten.com/search?title={}&artist_name={}&sort=popular_sort_asc",
                    urlencoding::encode(title),
                    urlencoding::encode(artist),
                ),
            },
        }
    }
}

#[derive(Clone)]
struct SearchRecord {
    id: String,
    candidate: LrclibCandidate,
    timing: Option<serde_json::Value>,
}

struct FetchedLyrics {
    lines: Vec<String>,
    timing: Option<serde_json::Value>,
    record_id: String,
    metadata: serde_json::Value,
    alternate_record: Option<SearchRecord>,
}

fn record_metadata(record: &SearchRecord) -> serde_json::Value {
    let candidate = &record.candidate;
    serde_json::json!({"record_id": record.id, "track": candidate.track_name.chars().take(200).collect::<String>(),
        "artist": candidate.artist_name.chars().take(200).collect::<String>(),
        "duration": (!candidate.duration_unknown).then_some(candidate.duration_secs),
        "timing_type": record.timing.as_ref().and_then(|t| t["format"].as_str())
            .or_else(|| candidate.synced_lyrics.as_ref().map(|_| "lrc"))})
}

fn fetched_lyrics(record: &SearchRecord, lines: Vec<String>, timing: Option<serde_json::Value>) -> FetchedLyrics {
    let mut metadata = record_metadata(record);
    if let Some(format) = timing.as_ref().and_then(|t| t["format"].as_str()) {
        metadata["timing_type"] = serde_json::json!(format);
    }
    FetchedLyrics { lines, timing, record_id: record.id.clone(), metadata, alternate_record: None }
}

// Job-local reuse of successful requests across normal and full-version
// searches. Cache raw records, not decisions made with the earlier hints.
#[derive(Default)]
struct LookupMemo {
    searches: Mutex<HashMap<String, Vec<SearchRecord>>>,
    details: Mutex<HashMap<String, serde_json::Value>>,
    blocked_providers: Mutex<HashMap<&'static str, u16>>,
    job_cancel: Option<Arc<AtomicBool>>,
}

impl LookupMemo {
    fn cancelled(&self, local: &AtomicBool) -> bool {
        local.load(Ordering::Relaxed) || self.job_cancel.as_ref().is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    fn blocked_status(&self, provider: LyricsProvider) -> Option<u16> {
        self.blocked_providers.lock().ok()?.get(provider.provenance()).copied()
    }

    fn remember_denial(&self, provider: LyricsProvider, error: &ureq::Error) {
        if let ureq::Error::StatusCode(status @ (401 | 403 | 429)) = error
            && let Ok(mut blocked) = self.blocked_providers.lock() {
            blocked.insert(provider.provenance(), *status);
        }
    }
}

#[derive(PartialEq, Eq)]
enum ReferenceAudioFailure { Unavailable, Failed }

fn fetch_reference_audio(provider: LyricsProvider, id: &str, directory: &Path,
    cancel: &AtomicBool, trace: &Trace, memo: &LookupMemo) -> Result<PathBuf, ReferenceAudioFailure> {
    let started = Instant::now();
    if provider != LyricsProvider::Netease || id.is_empty() || !id.bytes().all(|c| c.is_ascii_digit()) {
        return Err(ReferenceAudioFailure::Failed);
    }
    if memo.cancelled(cancel) { return Err(ReferenceAudioFailure::Failed); }
    trace.event("lyrics", "reference_audio", "started", serde_json::json!({"provider": provider.provenance(), "record_id": id, "background": true}));
    let result = (|| -> Result<PathBuf, (String, ReferenceAudioFailure)> {
        let agent = ureq::Agent::new_with_config(ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(15))).build());
        let url = format!("https://music.163.com/song/media/outer/url?id={id}.mp3");
        let response = provider_request(provider, &agent, &url).map_err(|e| { let unavailable = matches!(e, ureq::Error::StatusCode(404)); (e.to_string(), if unavailable { ReferenceAudioFailure::Unavailable } else { ReferenceAudioFailure::Failed }) })?;
        let content_type = response.headers().get("content-type").and_then(|v| v.to_str().ok());
        if !content_type.is_some_and(|v| v.starts_with("audio/")) {
            return Err((format!("Provider did not return audio (content type: {})", content_type.unwrap_or("unknown").chars().take(80).collect::<String>()), ReferenceAudioFailure::Unavailable));
        }
        let bytes = response.into_body().with_config().limit(16 * 1024 * 1024).read_to_vec().map_err(|e| (e.to_string(), ReferenceAudioFailure::Failed))?;
        if bytes.is_empty() { return Err(("Provider returned empty audio".into(), ReferenceAudioFailure::Unavailable)); }
        if memo.cancelled(cancel) { return Err(("Analysis ended".into(), ReferenceAudioFailure::Failed)); }
        let path = directory.join(format!("reference-{id}.mp3"));
        std::fs::write(&path, bytes).map_err(|e| (e.to_string(), ReferenceAudioFailure::Failed))?;
        Ok(path)
    })();
    trace.event("lyrics", "reference_audio", if result.is_ok() { "completed" } else if memo.cancelled(cancel) { "cancelled" } else { "failed" },
        serde_json::json!({"provider": provider.provenance(), "record_id": id, "seconds": started.elapsed().as_secs_f64(), "background": true,
            "reason": result.as_ref().err().map(|(error, _)| error.chars().take(300).collect::<String>())}));
    result.map_err(|(_, unavailable)| unavailable)
}

enum FoundLyrics {
    Lines(FetchedLyrics),
    Instrumental,
    Reference(FetchedLyrics),
}

fn lyrics_agent() -> ureq::Agent {
    provider_agent(LyricsProvider::Lrclib)
}

fn provider_agent(provider: LyricsProvider) -> ureq::Agent {
    let timeout = match provider {
        LyricsProvider::Utaten => Duration::from_secs(8),
        LyricsProvider::Netease | LyricsProvider::Lrclib => Duration::from_secs(4),
    };
    ureq::Agent::new_with_config(ureq::Agent::config_builder()
        .timeout_global(Some(timeout)).build())
}

fn provider_request(provider: LyricsProvider, agent: &ureq::Agent, url: &str) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
    let request = agent.get(url)
        .header("User-Agent", "Nightingale/1.5 (https://github.com/Brian000901/nightingale)");
    let request = match provider {
        LyricsProvider::Netease => request.header("Referer", "https://music.163.com/"),
        LyricsProvider::Utaten => request
            .header("Referer", "https://utaten.com/")
            .header("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"),
        LyricsProvider::Lrclib => request,
    };
    request.call()
}

fn provider_json(provider: LyricsProvider, agent: &ureq::Agent, url: &str) -> Result<serde_json::Value, ureq::Error> {
    provider_request(provider, agent, url)?.into_body().read_json()
}

fn provider_html(provider: LyricsProvider, agent: &ureq::Agent, url: &str) -> Result<String, ureq::Error> {
    provider_request(provider, agent, url)?
        .into_body()
        .with_config()
        .limit(2 * 1024 * 1024)
        .read_to_string()
}

fn lrclib_timing(value: &serde_json::Value) -> Option<serde_json::Value> {
    let data = value.get("lyricsfile")?.as_str()?;
    if value.get("hasWordSync").and_then(|v| v.as_bool()) != Some(true)
        || data.len() > 1024 * 1024 { return None; }
    Some(serde_json::json!({"format": "lyricsfile", "data": data}))
}

// Search API duration metadata can be wrong. A 90s record whose last
// timestamp is at 240s is not the actual short recording.
fn lyric_timing_fits(candidate: &LrclibCandidate, duration: f64) -> bool {
    candidate.synced_lyrics.as_deref().and_then(|text| lrc::parse_lrc(text).ok())
        .and_then(|parsed| parsed.segments.last().map(|seg| seg.start))
        .is_none_or(|last| last <= duration + 4.0)
}

fn lrclib_needs_reference(candidate: &LrclibCandidate, hints: &LyricsSearchHints) -> bool {
    !lyric_timing_fits(candidate, hints.duration)
        || (hints.online && !candidate.duration_unknown
            && (hints.duration - candidate.duration_secs).abs() > 8.0
            && !hints.candidate_artist_matches(candidate))
}

fn search_records(provider: LyricsProvider, value: serde_json::Value) -> Vec<SearchRecord> {
    match provider {
        LyricsProvider::Netease => netease_search_records(&value).into_iter().map(|(id, candidate)|
            SearchRecord { id: id.to_string(), candidate, timing: None }).collect(),
        LyricsProvider::Lrclib => value.as_array().into_iter().flatten().filter_map(|value| {
            let candidate = parse_lyric_candidate(serde_json::from_value(value.clone()).ok()?)?;
            Some(SearchRecord { id: value.get("id").and_then(|v| v.as_u64()).map(|id| id.to_string())
                .unwrap_or_default(), candidate, timing: lrclib_timing(value) })
        }).collect(),
        LyricsProvider::Utaten => Vec::new(),
    }
}

fn search_provider(provider: LyricsProvider, agent: &ureq::Agent, hints: &LyricsSearchHints,
    queries: &[SearchQuery], cancel: &AtomicBool, started: Instant, trace: Option<&Trace>, memo: Option<&LookupMemo>) -> (Vec<SearchRecord>, Vec<SearchRecord>)
{
    let mut results: Vec<SearchRecord> = Vec::new();
    let mut references: Vec<SearchRecord> = Vec::new();
    let mut seen = Vec::new();
    let mut cache_hits = 0;
    let mut network_requests = 0;
    let mut network_seconds = 0.0;
    let mut blocked_requests = 0;
    // The reverse keyword and structured query precede the primary structured
    // query; do not accept an early hit before checking both orientations.
    let orientation_queries = if hints.reverse_pair.is_some() { 4 } else { 1 };
    for (index, query) in queries.iter().enumerate() {
        if memo.map_or_else(|| cancel.load(Ordering::Relaxed), |memo| memo.cancelled(cancel)) || started.elapsed() >= Duration::from_secs(18) { break; }
        if provider == LyricsProvider::Utaten && seen.len() >= orientation_queries.max(3) { break; }
        let url = provider.search_url(query);
        if seen.contains(&url) { continue; }
        seen.push(url.clone());
        let cached = memo.and_then(|memo| memo.searches.lock().ok()?.get(&url).cloned());
        let fetched_records = if let Some(records) = cached {
            cache_hits += 1;
            records
        } else {
            if memo.and_then(|memo| memo.blocked_status(provider)).is_some() {
                blocked_requests += 1;
                continue;
            }
            network_requests += 1;
            info!(?provider, "[lyrics] Searching: {}", query.keyword());
            let request_started = Instant::now();
            let response = if provider == LyricsProvider::Utaten {
                provider_html(provider, agent, &url).map(|html| utaten_search_records(&html))
            } else {
                provider_json(provider, agent, &url).map(|value| search_records(provider, value))
            };
            let request_seconds = request_started.elapsed().as_secs_f64();
            network_seconds += request_seconds;
            let records = match response {
                Ok(records) => records,
                Err(error) => {
                    if let Some(trace) = trace {
                        trace.event("lyrics", "provider_request", "error", serde_json::json!({
                            "provider": provider.provenance(), "reason": error.to_string().chars().take(300).collect::<String>(), "seconds": request_seconds
                        }));
                    }
                    warn!(?provider, "[lyrics] Search request failed: {error}");
                    if let Some(memo) = memo {
                        memo.remember_denial(provider, &error);
                        // A permanent invalid query is an empty result for this job.
                        if matches!(error, ureq::Error::StatusCode(400 | 404 | 422))
                            && let Ok(mut searches) = memo.searches.lock() { searches.insert(url, Vec::new()); }
                    }
                    if search_try_next_query(&error) { continue; }
                    break;
                }
            };
            if let Some(memo) = memo && let Ok(mut searches) = memo.searches.lock() {
                searches.insert(url, records.clone());
            }
            records
        };
        for record in fetched_records {
            let reference = hints.short_edit_fallback || hints.remix_fallback || hints.version_reference;
            let target = if !reference && provider == LyricsProvider::Lrclib && lrclib_needs_reference(&record.candidate, hints) {
                if !hints.acceptable(&record.candidate) { continue; }
                info!(track=%record.candidate.track_name, duration=record.candidate.duration_secs,
                    expected=hints.duration, "[lyrics] Retaining alternate recording for vocal verification");
                &mut references
            } else { &mut results };
            if !target.iter().any(|old| {
                if !record.id.is_empty() { old.id == record.id }
                else {
                    let a = &old.candidate;
                    let b = &record.candidate;
                    a.track_name == b.track_name && a.artist_name == b.artist_name
                        && a.album_name == b.album_name && a.duration_secs == b.duration_secs
                        && a.lines == b.lines && a.synced_lyrics == b.synced_lyrics && a.instrumental == b.instrumental
                }
            }) { target.push(record); }
        }
        let candidates: Vec<_> = results.iter().map(|r| r.candidate.clone()).collect();
        if index + 1 >= orientation_queries
            && hints.best(&candidates).is_some_and(|r| hints.confident(r)) { break; }
    }
    if let Some(trace) = trace {
        let accepted = results.iter().filter(|r| hints.acceptable(&r.candidate)).count();
        trace.event("lyrics", "provider_search", "completed", serde_json::json!({"provider": provider.provenance(), "queries": seen.len(), "cache_hits": cache_hits, "network_requests": network_requests, "network_seconds": network_seconds, "blocked_requests": blocked_requests, "records": results.len(), "acceptable_records": accepted, "reference_records": references.len(), "seconds": started.elapsed().as_secs_f64(), "cancelled": cancel.load(Ordering::Relaxed)}));
    }
    results.sort_by_key(|r| std::cmp::Reverse(hints.score(&r.candidate)));
    references.sort_by_key(|r| std::cmp::Reverse(hints.score(&r.candidate)));
    (results, references)
}

fn lrclib_lines(candidate: &LrclibCandidate) -> Option<Vec<String>> {
    if candidate.lines.is_empty() {
        candidate.synced_lyrics.as_deref().and_then(|text| lrc::parse_lrc(text).ok())
            .map(|parsed| parsed.segments.into_iter().map(|segment| segment.text)
                .filter(|line| !line.trim().is_empty()).collect())
    } else { Some(candidate.lines.clone()) }
}

fn lrclib_reference(hints: &LyricsSearchHints, records: &[SearchRecord]) -> Option<FoundLyrics> {
    let candidates: Vec<_> = records.iter().map(|record| record.candidate.clone()).collect();
    let best = hints.best(&candidates)?;
    let record = records.iter().find(|record| record.candidate.track_name == best.track_name
        && record.candidate.artist_name == best.artist_name && record.candidate.duration_secs == best.duration_secs)?;
    let lines = lrclib_lines(&record.candidate).filter(|lines| !lines.is_empty())?;
    Some(FoundLyrics::Reference(fetched_lyrics(record, lines, None)))
}

fn lrclib_version_references(hints: &LyricsSearchHints, queries: &[SearchQuery], cancel: &AtomicBool, trace: &Trace, memo: &LookupMemo)
    -> Vec<FetchedLyrics>
{
    let agent = lyrics_agent();
    let (records, _) = search_provider(LyricsProvider::Lrclib, &agent, hints, queries, cancel, Instant::now(), Some(trace), Some(memo));
    let mut result = Vec::new();
    // Covers often use a channel or performer different from the original
    // credit. Keep a small set of distinct exact-title hits from the same
    // response for the existing ASR text verification.
    for record in records.iter().filter(|record| hints.acceptable(&record.candidate)) {
        if let Some(lines) = lrclib_lines(&record.candidate)
            && !lines.is_empty() && !result.iter().any(|found: &FetchedLyrics| found.lines == lines)
        {
            result.push(fetched_lyrics(record, lines, None));
            if result.len() == 3 { break; }
        }
    }
    result
}

fn fetch_provider(provider: LyricsProvider, hints: &LyricsSearchHints, queries: &[SearchQuery],
    cancel: &AtomicBool, trace: &Trace, memo: &LookupMemo) -> Option<FoundLyrics>
{
    let started = Instant::now();
    trace.event("lyrics", "provider_lookup", "started", serde_json::json!({"provider": provider.provenance()}));
    let result = fetch_provider_inner(provider, hints, queries, cancel, trace, memo);
    let outcome = match &result {
        Some(FoundLyrics::Lines(_)) => "found",
        Some(FoundLyrics::Instrumental) => "instrumental",
        Some(FoundLyrics::Reference(_)) => "reference",
        None if memo.cancelled(cancel) => "cancelled",
        None => "no_usable_lyrics",
    };
    trace.event("lyrics", "provider_lookup", outcome, serde_json::json!({"provider": provider.provenance(), "seconds": started.elapsed().as_secs_f64()}));
    result
}

fn netease_record_timing(value: &serde_json::Value) -> Option<serde_json::Value> {
    value.pointer("/yrc/lyric").and_then(|v| v.as_str())
        .filter(|v| !v.trim().is_empty() && v.len() <= 1024 * 1024)
        .map(|v| {
            let mut timing = serde_json::json!({"format": "yrc", "data": v});
            if let Some(lines) = netease_line_timing(value) {
                timing["line_timing"] = lines;
            }
            timing
        })
        .or_else(|| netease_line_timing(value))
}

fn netease_detail(record: &SearchRecord, agent: &ureq::Agent, memo: &LookupMemo, trace: &Trace) -> Result<serde_json::Value, ureq::Error> {
    let url = format!("https://music.163.com/api/song/lyric?id={}&lv=1&yv=1", record.id);
    let cached = memo.details.lock().ok().and_then(|details| details.get(&url).cloned());
    let started = Instant::now();
    let hit = cached.is_some();
    if !hit && let Some(status) = memo.blocked_status(LyricsProvider::Netease) {
        trace.event("lyrics", "provider_detail", "skipped", serde_json::json!({"provider": "netease", "record_id": record.id, "reason": "Provider previously denied or rate-limited this lookup", "status": status}));
        return Err(ureq::Error::StatusCode(status));
    }
    let result = cached.map(Ok).unwrap_or_else(|| provider_json(LyricsProvider::Netease, agent, &url));
    if let Err(error) = &result { memo.remember_denial(LyricsProvider::Netease, error); }
    trace.event("lyrics", "provider_detail", if hit { "cache_hit" } else if result.is_ok() { "completed" } else { "error" },
        serde_json::json!({"provider": "netease", "record_id": record.id, "seconds": started.elapsed().as_secs_f64(), "reason": result.as_ref().err().map(|e| e.to_string().chars().take(300).collect::<String>())}));
    if !hit && let Ok(value) = &result && let Ok(mut details) = memo.details.lock() { details.insert(url, value.clone()); }
    result
}

fn fetch_alternate_reference(record: &SearchRecord, memo: &LookupMemo, trace: &Trace) -> Option<FetchedLyrics> {
    trace.event("lyrics", "reference_candidate", "checking", serde_json::json!({"provider": "netease", "record": record_metadata(record), "reason": "First eligible recording returned no audio; checking the other already eligible record"}));
    let value = netease_detail(record, &provider_agent(LyricsProvider::Netease), memo, trace).ok()?;
    let lines = netease_original_lines(&value)?;
    let mut timing = netease_record_timing(&value);
    if let Some(timing) = timing.as_mut() { timing["duration"] = serde_json::json!(record.candidate.duration_secs); }
    Some(fetched_lyrics(record, lines, timing))
}

fn fetch_provider_inner(provider: LyricsProvider, hints: &LyricsSearchHints, queries: &[SearchQuery],
    cancel: &AtomicBool, trace: &Trace, memo: &LookupMemo) -> Option<FoundLyrics>
{
    let started = Instant::now();
    let agent = provider_agent(provider);
    let (records, references) = search_provider(provider, &agent, hints, queries, cancel, started, Some(trace), Some(memo));
    let candidates: Vec<_> = records.iter().map(|r| r.candidate.clone()).collect();
    let Some(best) = hints.best(&candidates) else {
        for record in records.iter().filter(|record| hints.primary_title_matches(&record.candidate.track_name)).take(5) {
            let candidate = &record.candidate;
            let reason = hints.rejection_reason(candidate);
            trace.event("lyrics", "candidate", "rejected", serde_json::json!({"provider": provider.provenance(), "record": record_metadata(record), "expected_duration": hints.duration, "artist_match": hints.candidate_artist_matches(candidate), "acceptable": hints.acceptable(candidate), "reason": reason}));
            info!(?provider, track=%candidate.track_name, artist=%candidate.artist_name,
                duration=candidate.duration_secs, expected=hints.duration, reason, "[lyrics] Exact-title candidate not selected");
        }
        return lrclib_reference(hints, &references);
    };
    if best.instrumental {
        if let Some(record) = records.iter().find(|r| r.candidate.instrumental && r.candidate.track_name == best.track_name && r.candidate.artist_name == best.artist_name && r.candidate.duration_secs == best.duration_secs) {
            trace.event("lyrics", "candidate", "selected", serde_json::json!({"provider": provider.provenance(), "record": record_metadata(record), "type": "instrumental"}));
        }
        return Some(FoundLyrics::Instrumental);
    }
    // Keep the existing singer/recording matching guard for alternate albums.
    let eligible = records.iter().filter(|r| {
        let c = &r.candidate;
        hints.acceptable(c) && !c.instrumental && track_key(&c.track_name) == track_key(&best.track_name)
            && (hints.remix_fallback || c.duration_unknown || (c.duration_secs - best.duration_secs).abs() <= 8.0)
            && (artist_parts(&c.artist_name).iter().any(|a| artist_parts(&best.artist_name).iter().any(|b| match_key(a) == match_key(b)))
                || (c.artist_name == best.artist_name && c.duration_secs == best.duration_secs))
    });
    let mut timed_reference = None;
    let mut eligible = eligible.take(2);
    while let Some(record) = eligible.next() {
        if memo.cancelled(cancel) { break; }
        let candidate = &record.candidate;
        let mut timing = record.timing.clone();
        let mut retained_reference = false;
        let lines = match provider {
            LyricsProvider::Lrclib => lrclib_lines(candidate),
            LyricsProvider::Netease => {
                if started.elapsed() >= Duration::from_secs(22) { break; }
                let value = match netease_detail(record, &agent, memo, trace) {
                    Ok(value) => value,
                    Err(error) => {
                        if search_try_next_query(&error) { continue; }
                        break;
                    }
                };
                timing = netease_record_timing(&value);
                let lines = netease_original_lines(&value);
                if !hints.short_edit_fallback && !hints.remix_fallback && !hints.version_reference
                    && value.pointer("/lrc/lyric").and_then(|v| v.as_str())
                        .and_then(|v| lrc::parse_lrc(v).ok())
                        .and_then(|v| v.segments.last().map(|seg| seg.start))
                        .is_some_and(|last| last > hints.duration + 4.0) {
                    if timed_reference.is_none()
                        && let Some(lines) = lines.filter(|lines| !lines.is_empty())
                    {
                        info!(?provider, track=%candidate.track_name, "[lyrics] Retaining mismatched timed recording for vocal verification");
                        let mut reference = fetched_lyrics(record, lines, None);
                        reference.metadata["timing_type"] = timing.as_ref().map(|t| t["format"].clone()).unwrap_or_default();
                        trace.event("lyrics", "candidate", "reference", serde_json::json!({"provider": provider.provenance(), "record": reference.metadata, "reason": "Lyric timestamps extend beyond the requested recording"}));
                        timed_reference = Some(FoundLyrics::Reference(reference));
                        retained_reference = true;
                    }
                    None
                } else { lines }
            }
            LyricsProvider::Utaten => {
                if started.elapsed() >= Duration::from_secs(22) { break; }
                let url = format!("https://utaten.com{}", record.id);
                let html = match provider_html(provider, &agent, &url) {
                    Ok(html) => html,
                    Err(e) => {
                        trace.event("lyrics", "provider_request", "error", serde_json::json!({"provider": provider.provenance(), "reason": e.to_string()}));
                        warn!(?provider, "[lyrics] Lyric request failed: {e}");
                        if search_try_next_query(&e) { continue; }
                        break;
                    }
                };
                utaten_original_lines(&html)
            }
        };
        if let Some(lines) = lines.filter(|lines| !lines.is_empty()) {
            info!(?provider, "[lyrics] Matched {} by {}: {} lines", candidate.track_name, candidate.artist_name, lines.len());
            if let Some(timing) = timing.as_mut() {
                timing["duration"] = serde_json::json!(candidate.duration_secs);
            }
            let mut found = fetched_lyrics(record, lines, timing);
            if provider == LyricsProvider::Netease && hints.short_edit_fallback {
                found.alternate_record = eligible.next().cloned();
            }
            trace.event("lyrics", "candidate", "found", serde_json::json!({"provider": provider.provenance(), "record": found.metadata, "lines": found.lines.len(), "reference_search": hints.short_edit_fallback || hints.version_reference || hints.remix_fallback}));
            return Some(FoundLyrics::Lines(found));
        }
        if !retained_reference {
            trace.event("lyrics", "candidate", "rejected", serde_json::json!({"provider": provider.provenance(), "record": record_metadata(record), "reason": "No usable lyric text for the matched recording"}));
        }
    }
    timed_reference.or_else(|| lrclib_reference(hints, &references))
}

// Start all providers before waiting for any of them. Return the first
// usable result in priority order, not the first response to arrive.
// Workers only return data; the coordinator alone is allowed to write cache.
fn collect_provider_results<T: Send, F: Fn(LyricsProvider, &AtomicBool) -> Option<T> + Sync>(
    fetch: F, is_reference: fn(&T) -> bool,
) -> (Option<(LyricsProvider, T)>, Vec<(LyricsProvider, T)>) {
    let cancel = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let fetch = &fetch;
        let cancel = &cancel;
        let workers = [LyricsProvider::Netease, LyricsProvider::Lrclib, LyricsProvider::Utaten]
            .map(|provider| (provider, scope.spawn(move || fetch(provider, cancel))));
        let mut selected = None;
        let mut references = Vec::new();
        for (provider, worker) in workers {
            match worker.join() {
                Ok(Some(found)) if is_reference(&found) => references.push((provider, found)),
                Ok(Some(found)) if selected.is_none() => {
                    selected = Some((provider, found));
                    cancel.store(true, Ordering::Relaxed);
                }
                Err(_) => warn!(?provider, "[lyrics] Provider worker panicked"),
                _ => {}
            }
        }
        (selected, references)
    })
}

#[cfg(test)]
fn parallel_providers<T: Send, F: Fn(LyricsProvider, &AtomicBool) -> Option<T> + Sync>(
    fetch: F, is_reference: fn(&T) -> bool,
) -> Option<(LyricsProvider, T)> {
    let (direct, references) = collect_provider_results(fetch, is_reference);
    direct.or_else(|| references.into_iter().next())
}

fn parallel_lyrics(hints: &LyricsSearchHints, queries: &[SearchQuery], trace: &Trace, memo: &LookupMemo)
    -> (Option<(LyricsProvider, FoundLyrics)>, Vec<(LyricsProvider, FetchedLyrics)>) {
    let (direct, references) = collect_provider_results(|provider, cancel| fetch_provider(provider, hints, queries, cancel, trace, memo),
        |found| matches!(found, FoundLyrics::Reference(_)));
    if let Some((provider, found)) = &direct {
        trace.event("lyrics", "provider_selection", "selected", serde_json::json!({"provider": provider.provenance(),
            "type": match found { FoundLyrics::Instrumental => "instrumental", _ => "lyrics" },
            "record": match found { FoundLyrics::Lines(found) => Some(&found.metadata), _ => None }}));
    }
    let references = references.into_iter().filter_map(|(provider, found)| match found {
        FoundLyrics::Reference(found) => Some((provider, found)), _ => None,
    }).collect();
    (direct, references)
}

fn cache_provider_lyrics(song: &Song, cache: &CacheDir, provider: LyricsProvider, found: FoundLyrics,
    remix: bool) -> Option<AutomaticLyrics>
{
    match found {
        FoundLyrics::Instrumental if !remix => Some(AutomaticLyrics::Instrumental),
        FoundLyrics::Instrumental => None,
        FoundLyrics::Reference(_) => None,
        FoundLyrics::Lines(FetchedLyrics { lines, timing, metadata, .. }) => {
            let path = cache.lyrics_path(&song.file_hash);
            // A remix's original lyrics are a hypothesis, not authoritative.
            // Mark the cache so that retries also verify them against ASR.
            let result = if remix {
                write_song_json_atomic(cache, &path, &serde_json::json!({
                    "lines": lines,
                    "verify_remix": true,
                    "lyrics_provider": provider.provenance(), "lyrics_record": metadata,
                })).map(|()| path)
            } else {
                write_song_json_atomic(cache, &path, &serde_json::json!({
                    "lines": lines, "lyrics_provider": provider.provenance(), "timed_lyrics": timing, "lyrics_record": metadata,
                })).map(|()| path)
            };
            match result {
                Ok(path) => {
                    info!(?provider, remix, "[lyrics] Selected provider");
                    Some(AutomaticLyrics::Lyrics(path))
                }
                Err(e) => {
                    warn!(?provider, "[lyrics] Failed to write lyrics: {e}");
                    None
                }
            }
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
    fn anime_op_parenthetical_credit_and_wrong_database_duration() {
        let raw = "TVアニメ「架空アニメ」 OP映像（Synthetic Test Song／ Example Singer）【OP/ED記念企画】";
        let normal = LyricsSearchHints::new(raw, "Example Channel", "", 90.0, true)
            .with_short_edit_track(raw, None);
        assert_eq!(normal.titles.first().map(String::as_str), Some("Synthetic Test Song"));
        assert!(normal.artist_matches("Example Singer"));
        assert!(normal.acceptable(&candidate("Synthetic Test Song (TV Size)", "Example Singer", 90.0)));
        let mut wrong = candidate("Synthetic Test Song", "Example Singer", 96.0);
        wrong.synced_lyrics = Some("[00:03.00]Test start\n[04:01.00]Test end".into());
        assert!(!lyric_timing_fits(&wrong, 90.0));
        let full = normal.short_edit_hints(raw, "Example Channel", None).unwrap();
        assert!(full.acceptable(&candidate("Synthetic Test Song", "Example Singer", 254.0)));
    }

    #[test]
    fn lrclib_word_sync_payload_is_preserved_only_when_advertised() {
        let data = json!({"hasWordSync": true, "lyricsfile": "version: '1.0'\nlines: []"});
        assert_eq!(lrclib_timing(&data).unwrap()["format"], "lyricsfile");
        assert!(lrclib_timing(&json!({"hasWordSync":false,"lyricsfile":"test"})).is_none());
    }

    #[test]
    fn short_edit_explicit_track_and_artist_keep_normal_duration_gate() {
        let raw = "TVアニメ『Example』 ノンテロップOPムービー | Example Artist「Distinct Song」";
        let normal = LyricsSearchHints::new(raw, "Example Publisher", "", 90.0, true)
            .with_short_edit_track(raw, None);
        assert_eq!(normal.titles[0], "Distinct Song");
        assert!(normal.acceptable(&candidate("Distinct Song", "Example Artist", 90.0)));
        assert!(!normal.acceptable(&candidate("Distinct Song", "Example Artist", 210.0)));
        let short = normal.short_edit_hints(raw, "Example Publisher", None).unwrap();
        assert!(short.acceptable(&candidate("Distinct Song (Full Version)", "Example Artist", 210.0)));
        assert!(!short.acceptable(&candidate("Distinct Song", "Another Artist", 210.0)));
        assert!(!short.acceptable(&candidate("Distinct Song", "Example Artist", 91.0)));
        assert!(!short.acceptable(&candidate("Distinct Song (Live)", "Example Artist", 210.0)));
        let mut instrumental = candidate("Distinct Song", "Example Artist", 210.0);
        instrumental.instrumental = true;
        assert!(!short.acceptable(&instrumental));
        assert!(LyricsSearchHints::new("Ordinary Song", "Artist", "", 90.0, true)
            .short_edit_hints("Ordinary Song", "Artist", None).is_none());
    }

    #[test]
    fn reversed_video_title_with_abbreviated_singer_uses_independent_evidence() {
        let raw = "Neurotoxin - Evil (Official Video)";
        let hints = LyricsSearchHints::new(raw, "Neuro-sama", "", 207.0, true);
        let queries = hints.queries(raw, "Neuro-sama");
        assert_eq!(queries[0], "q=Evil");
        assert_eq!(queries[1], "q=Neurotoxin");
        assert!(queries.iter().any(|q| q == "track_name=Neurotoxin&artist_name=Evil"));
        assert!(queries.iter().any(|q| q == &format!("q={}", urlencoding::encode(raw))));
        assert!(queries.len() <= 8);
        let good = candidate("Neurotoxin", "Evil Neuro", 207.0);
        let mut instrumental = candidate("Neurotoxin", "Sakuzyo", 161.0);
        instrumental.instrumental = true;
        let results = [
            candidate("Neurotoxin", "DEEP-EX-SENSE", 157.0),
            candidate("Neurotoxin", "Ttx", 312.0),
            candidate("Neurotoxin", "Other Singer", 207.0),
            instrumental, candidate("Evil", "Unrelated Artist", 207.0),
            good.clone(),
        ];
        assert_eq!(hints.best(&results).unwrap().artist_name, "Evil Neuro");
        assert_eq!(hints.title_similarity("Neurotoxin"), 100);
        assert!(hints.confident(&good));
        for (artist, duration) in [("Evil Genius", 207.0), ("Evilish Neuro", 207.0),
            ("Evil Neuro Guest", 207.0), ("Neuro-sama", 207.0), ("Evil Neuro", 218.0)] {
            assert!(!hints.acceptable(&candidate("Neurotoxin", artist, duration)), "{artist} {duration}");
        }
        assert!(!hints.acceptable(&candidate("Neurotoxin (Live)", "Evil Neuro", 207.0)));
        let mut instrumental = good.clone();
        instrumental.instrumental = true;
        assert!(!hints.acceptable(&instrumental));
        let unknown = LyricsSearchHints::new(raw, "Unrelated Channel", "", 207.0, true);
        assert!(!unknown.acceptable(&good));
        assert!(unknown.with_vocal_credits(&["Evil Neuro".into()]).acceptable(&good));
        assert!(!hints.with_vocal_credits(&["Another Singer".into()]).acceptable(&good));
    }

    #[test]
    fn both_title_orientations_and_unambiguous_titles_keep_separate_artist_evidence() {
        let hints = LyricsSearchHints::new("Neurotoxin - Evil", "Neuro-sama", "", 207.0, true);
        assert!(hints.best(&[candidate("Neurotoxin", "Evil Neuro", 207.0),
            candidate("Evil", "Neurotoxin", 207.0)]).is_none());
        let forward = LyricsSearchHints::new("Evil - Neurotoxin", "Neuro-sama", "", 207.0, true);
        assert!(forward.confident(&candidate("Neurotoxin", "Evil Neuro", 207.0)));
        let known = LyricsSearchHints::new("Mili - world.execute(me); [Official MV]", "Mili", "", 210.0, true);
        assert!(known.reverse_pair.is_none());
        assert!(!known.acceptable(&candidate("Mili", "world.execute(me);", 210.0)));
        assert!(known.acceptable(&candidate("world.execute(me);", "Mili", 210.0)));
        for raw in ["Artist - Song (Live)", "Artist - One - Two",
            "Artist - 示例曲 / Example Song", "Song - Remix", "Artist - Song (Cover)"] {
            assert!(LyricsSearchHints::new(raw, "Video Channel", "", 210.0, true).reverse_pair.is_none(), "{raw}");
        }
        assert!(LyricsSearchHints::new("Neurotoxin - Evil", "Neuro-sama", "", 207.0, false).reverse_pair.is_none());
    }

    #[test]
    fn noisy_video_title_and_uploader_can_find_a_clean_track() {
        let hints = LyricsSearchHints::new("高捷少女之歌-下一站與你-PV完整版", "Video Channel", "YouTube", 210.0, true);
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
    fn corroborated_vocal_alias_and_collaboration_artists_match_lrclib() {
        let raw = "【official MV】小花依ある - サンダーソニア";
        let uploader = "小花依ある【活動終了】";
        let hints = LyricsSearchHints::new(raw, uploader, "YouTube", 172.0, true)
            .with_vocal_credits(&["小花依ある(omy)".into()]);
        assert_eq!(hints.vocal_credits, ["小花依ある", "小花依ある(omy)"]);
        assert!(hints.confident(&candidate("サンダーソニア", "PIKASONIC, iMeiden & 小花依ある", 172.0)));
        assert!(hints.confident(&candidate("サンダーソニア", "PIKASONIC ＆ 小花依ある", 172.0)));
        assert!(!hints.acceptable(&candidate("サンダーソニア", "Unrelated Vocalist", 172.0)));
        assert!(!LyricsSearchHints::new("Artist - Example Song", "Publisher", "", 172.0, true)
            .with_vocal_credits(&["Different Artist (omy)".into()])
            .acceptable(&candidate("Example Song", "Artist", 172.0)));
    }

    #[test]
    fn cjk_prefix_query_and_mismatched_duration_reference_are_retained() {
        let raw = "高捷少女之歌-下一站與你-PV完整版";
        let hints = LyricsSearchHints::new(raw, "高雄捷運", "YouTube", 210.0, true);
        assert!(hints.search_queries(raw, "高雄捷運").contains(&SearchQuery::Keyword("下一站".into())));
        let mut candidate = candidate("下一站．與你", "KSP + 薛南", 235.0);
        candidate.synced_lyrics = Some("[00:01.45]Test start\n[03:51.52]Test end".into());
        assert!(hints.acceptable(&candidate));
        assert!(!lyric_timing_fits(&candidate, hints.duration));
        assert!(lrclib_needs_reference(&candidate, &hints));
        candidate.synced_lyrics = Some("[00:01.45]Test start\n[03:25.00]Test end".into());
        assert!(lyric_timing_fits(&candidate, hints.duration));
        assert!(lrclib_needs_reference(&candidate, &hints));
        let records = [SearchRecord { id: "test".into(), candidate, timing: None }];
        let Some(FoundLyrics::Reference(reference)) = lrclib_reference(&hints, &records) else {
            panic!("Expected independent vocal verification for mismatched recording");
        };
        assert!(!reference.lines.is_empty());
        assert!(reference.timing.is_none());
    }

    #[test]
    fn structured_metadata_and_corroborated_title_separators() {
        for raw in ["Singer: Example Song", "Example Song / Singer", "Singer：Example Song"] {
            let hints = LyricsSearchHints::new(raw, "Singer (Official Channel)", "", 180.0, true);
            assert_eq!(hints.titles.first().map(String::as_str), Some("Example Song"), "{raw}");
            assert!(hints.confident(&candidate("Example Song", "Singer", 180.0)));
        }
        let hints = LyricsSearchHints::new("New release announcement", "Publisher", "", 180.0, true)
            .with_recording_metadata("New release announcement", Some("Example Song"), &["Singer".into()], true);
        assert_eq!(hints.titles.first().map(String::as_str), Some("Example Song"));
        assert!(hints.confident(&candidate("Example Song", "Singer", 180.0)));
        let cover = LyricsSearchHints::new("Example Song (Cover)", "Performer", "", 180.0, true)
            .with_recording_metadata("Example Song (Cover)", Some("Example Song"), &["Original Singer".into()], true);
        assert!(!cover.acceptable(&candidate("Example Song", "Original Singer", 180.0)));
    }

    #[test]
    fn flexible_title_fields_preserve_literal_titles_and_feature_credits() {
        for raw in ["Example Song by Singer", "“Example Song” by Singer", "Singer (Example Song)",
            "[Singer] Example Song", "Example Song (Singer)", "【Singer】Example Song",
            "Singer / Example Song", "Singer: Example Song", "Singer｜Example Song"] {
            let hints = LyricsSearchHints::new(raw, "Singer", "", 180.0, true);
            assert!(hints.confident(&candidate("Example Song", "Singer", 180.0)), "{raw}: {:?}", hints.titles);
            assert!(hints.titles.iter().any(|title| title == raw));
        }
        let ambiguous = LyricsSearchHints::new("Example Song (Singer)", "Video Publisher", "", 180.0, true);
        assert!(ambiguous.confident(&candidate("Example Song", "Singer", 180.0)));
        assert!(!ambiguous.acceptable(&candidate("Singer", "Unknown", 180.0)));
        let raw = "*Luna - イグニッション (Ignition) feat.ゆある&ねんね";
        let hints = LyricsSearchHints::new(raw, "*Luna", "", 220.0, true);
        for name in ["イグニッション (Ignition)", "イグニッション", "Ignition"] {
            assert!(hints.titles.iter().any(|title| title == name), "{name}");
            assert!(hints.search_queries(raw, "*Luna").contains(&SearchQuery::Keyword(name.into())), "{name}");
        }
        assert!(hints.artist_matches("ゆある ＆ ねんね"));
        assert!(hints.acceptable(&candidate("Ignition", "*Luna & ゆある", 220.0)));
        assert!(!hints.acceptable(&candidate("Ignition", "Different Artist", 220.0)));
        let bilingual = LyricsSearchHints::new("Singer - いつか (某一天)", "Singer", "", 220.0, true);
        assert!(bilingual.acceptable(&candidate("某一天", "Singer", 220.0)));
        assert!(!bilingual.acceptable(&candidate("某一天", "Different Artist", 220.0)));
        let subtitle = LyricsSearchHints::new("Artist - Song (A - B)", "Artist", "", 180.0, true);
        assert_eq!(subtitle.titles.first().map(String::as_str), Some("Song (A - B)"));
        assert!(!subtitle.acceptable(&candidate("Song", "Artist", 180.0)));
    }

    #[test]
    fn media_titles_extract_embedded_track_and_artist() {
        for raw in [
            "映画『作品名』主題歌 Singer「Example Song」",
            "『作品名』Official Trailer - Example Song by Singer",
            "Game Title Opening Movie | Singer - Example Song",
            "作品名 PV第2弾 ♪Singer「Example Song」",
        ] {
            let hints = LyricsSearchHints::new(raw, "Publisher", "", 180.0, true);
            assert_eq!(hints.titles.first().map(String::as_str), Some("Example Song"), "{raw}: {:?}", hints.titles);
            assert!(hints.confident(&candidate("Example Song", "Singer", 180.0)), "{raw}");
        }
    }

    #[test]
    fn alternate_recordings_use_verified_original_text_without_reusing_studio_times() {
        for (raw, uploader) in [
            ("Artist - Example Song (Festival Bootleg)", "Artist"),
            ("Example Song - Club Bootleg", "DJ"),
            ("[Nightcore] Artist - Example Song", "DJ"),
            ("Nightcore - Artist - Example Song", "DJ"),
            ("Artist - [Bootleg] Example Song", "DJ"),
            ("Artist - Example Song (Sped Up)", "DJ"),
            ("Example Song (Cover by Performer)", "Performer"),
            ("【翻唱】Example Song / Performer", "Performer"),
            ("Example Song covered by Performer", "Performer"),
            ("Artist - Example Song (Acoustic)", "Artist"),
        ] {
            let normal = LyricsSearchHints::new(raw, uploader, "YouTube", 180.0, true);
            let original = candidate("Example Song", "Original Singer", 240.0);
            assert!(!normal.acceptable(&original), "{raw}");
            let reference = normal.version_reference_hints(raw).expect(raw);
            assert!(reference.acceptable(&original), "{raw}: {:?}", reference.titles);
            assert!(!reference.acceptable(&candidate("Example Song (Instrumental)", "Original Singer", 240.0)), "{raw}");
            assert!(!reference.acceptable(&candidate("Unrelated Song", "Original Singer", 180.0)));
        }
        for raw in ["Example Song (Medley)", "Example Song (Mashup)", "Example Song (Instrumental)"] {
            let normal = LyricsSearchHints::new(raw, "Performer", "", 180.0, true);
            assert!(normal.version_reference_hints(raw).is_none(), "{raw}");
        }
    }

    #[test]
    fn edge_case_audit_snapshot() {
        let cases = [
            ("slash feat", "Singer feat. Guest / Actual Song", "Singer", "Actual Song", "Singer + Guest", "Singer feat. Other / Different Song", "Singer"),
            ("fullwidth slash ft", "Singer ft. Guest ／ Actual Song", "Singer", "Actual Song", "Singer + Guest", "Singer ft. Other ／ Different Song", "Singer"),
            ("colon featuring", "Singer featuring Guest: Actual Song", "Singer", "Actual Song", "Singer + Guest", "Singer featuring Other: Different Song", "Singer"),
            ("fullwidth colon", "Singer feat. Guest：Actual Song", "Singer", "Actual Song", "Singer + Guest", "Singer feat. Other：Different Song", "Singer"),
            ("quoted sequel", "Singer - 「Actual Song」 Part II [Official MV]", "Singer", "Actual Song Part II", "Singer", "Actual Song", "Singer"),
            ("quoted sequel no dash", "Singer「Actual Song」 Part II 【Official MV】", "Singer", "Actual Song Part II", "Singer", "Actual Song", "Singer"),
            ("quoted version", "Singer「Actual Song」 (Live) [Official MV]", "Singer", "Actual Song (Live)", "Singer", "Actual Song", "Singer"),
            ("quoted embedded slash", "Singer - 「Night / Day」 (Official MV)", "Singer", "Night / Day", "Singer", "Night", "Singer"),
            ("multiple separators", "Singer feat. Guest / Actual Song - Part II", "Singer", "Actual Song - Part II", "Singer + Guest", "Actual Song", "Singer"),
            ("nested decoration", "[Official MV [4K]]【中日字幕】Singer - Actual Song [Official MV / Lyrics]", "Singer", "Actual Song", "Singer", "Different Song", "Singer"),
            ("operator", "Singer - A+B (Official MV)", "Singer", "A+B", "Singer", "A-B", "Singer"),
            ("slash key", "Singer - A/B", "Singer", "A/B", "Singer", "AB", "Singer"),
            ("collaboration conflict", "Singer A & Singer B - Actual Song", "Singer A", "Actual Song", "Singer A + Singer B", "Actual Song", "Singer A + Singer C"),
            ("same title known artist", "Singer - Actual Song (Official MV)", "Singer", "Actual Song", "Singer", "Actual Song", "Unrelated Singer"),
            ("baseline Aiobahn", "Aiobahn +81 feat. ななひら & P丸様。- 天天天国地獄国 (Official Music Video)", "Aiobahn", "天天天国地獄国 (feat. ななひら & P丸様。)", "Aiobahn +81 + ななひら + P丸様。", "aiobahn +81 feat. kotoko - internet overdose (official music video)", "Aiobahn"),
            ("baseline collaborator subset", "PIKASONIC & Tatsunoshin - Lockdown (ft.NEONA) [Official Video]", "PIKASONIC", "Lockdown (feat. NEONA)", "PIKASONIC & Tatsunoshin", "Lockdown (KOTONOHOUSE Remix)", "PIKASONIC"),
            ("baseline punctuation", "高捷少女之歌-下一站與你-PV完整版", "Video Channel", "下一站・與你", "KSP + 薛南", "其他歌曲", "Video Channel"),
            ("baseline translated", "Singer - いつか (某一天)", "Singer", "某一天", "Singer", "某一天", "Different Artist"),
            ("baseline reversed", "Neurotoxin - Evil (Official Video)", "Neuro-sama", "Neurotoxin", "Evil Neuro", "Neurotoxin", "Different Artist"),
        ];
        for (name, raw, artist, good, good_artist, bad, bad_artist) in cases {
            let hints = LyricsSearchHints::new(raw, artist, "YouTube", 210.0, true);
            let good = candidate(good, good_artist, 210.0);
            let bad = candidate(bad, bad_artist, 210.0);
            let records = [good.clone(), bad.clone()];
            println!("AUDIT {}", json!({"case": name, "titles": hints.titles, "queries": hints.queries(raw, artist),
                "good": hints.acceptable(&good), "bad": hints.acceptable(&bad), "good_confident": hints.confident(&good),
                "best": hints.best(&records).map(|r| [&r.track_name, &r.artist_name])}));
            assert!(hints.acceptable(&good), "{name}: correct record rejected");
            assert!(!hints.acceptable(&bad), "{name}: incorrect record accepted");
            assert_eq!(hints.best(&records).map(|r| (&r.track_name, &r.artist_name)), Some((&good.track_name, &good.artist_name)), "{name}");
            let queries = hints.search_queries(raw, artist);
            assert!(queries.len() <= 8, "{name}");
            assert!(queries.iter().any(|query| match query {
                SearchQuery::Keyword(title) | SearchQuery::Track(title, _) => track_key(title) == track_key(&good.track_name),
            }), "{name}: full song query lost: {queries:?}");
        }
        for (raw, expected) in [("Artist - Instrumental", false), ("Artist - Instrumental Dreams", false),
            ("Artist - An Instrumental Story", false), ("Artist - Song (Instrumental)", true), ("[INSTRUMENTAL] Song", true),
            ("Song - Off Vocal", true), ("Artist - Song (No Vocals)", true), ("曲名【伴奏版】", true), ("【純音樂】曲名", true),
            ("Artist - (Instrumental)", false), ("[Instrumental] Song (Vocal Ver.)", false)] {
            println!("AUDIT {}", json!({"instrumental": raw, "value": instrumental_video_title(raw)}));
            assert_eq!(instrumental_video_title(raw), expected, "{raw}");
        }
    }

    #[test]
    fn feature_credits_do_not_consume_bracketed_titles_or_borrow_a_guest() {
        for raw in ["Singer feat. Guest (Actual Song)", "Singer feat. Guest [Actual Song]", "Singer feat. Guest「Actual Song」"] {
            let hints = LyricsSearchHints::new(raw, "Singer", "", 210.0, true);
            assert!(hints.acceptable(&candidate("Actual Song", "Singer + Guest", 210.0)), "{raw}: {:?}", hints.titles);
            assert!(!hints.acceptable(&candidate("Singer feat. Other (Different Song)", "Singer", 210.0)), "{raw}");
        }
        let ambiguous = LyricsSearchHints::new("Song feat. Guest / Other", "Publisher", "", 210.0, true);
        assert!(!ambiguous.acceptable(&candidate("Other", "Guest", 210.0)));
        let unknown_upload = LyricsSearchHints::new("Singer feat. Guest / Actual Song", "Publisher", "", 210.0, true);
        assert!(unknown_upload.acceptable(&candidate("Actual Song", "Singer + Guest", 210.0)));
        let cached = LyricsSearchHints::new("魔法少女ノ魔女裁判 「LaVI-Bavellabion」Lyric Video", "魔法少女ノ魔女裁判", "YouTube", 248.0, true)
            .with_vocal_credits(&["三木谷奈々".into()]);
        assert_eq!(cached.titles[0], "LaVI-Bavellabion");
        assert!(cached.acceptable(&candidate("LaVI-Bavellabion", "三木谷奈々", 250.0)));
        assert!(!cached.acceptable(&candidate("LaVI-Bavellabion", "Unrelated Singer", 250.0)));
    }

    #[test]
    fn stored_music_metadata_keeps_recording_identity_and_legacy_compatibility() {
        let song = |raw: &str, track: &str, artists: &[&str]| -> Song {
            serde_json::from_value(json!({
                "path":"test.mp4", "file_hash":"0123456789abcdef0123456789abcdef", "title":track,
                "artist":artists.join(" + "), "album":"YouTube", "duration_secs":210.0, "is_analyzed":false,
                "is_video":true, "origin":{"kind":"online_video", "platform":"youtube", "video_id":"abcdefghijk",
                    "source_url":"https://www.youtube.com/watch?v=abcdefghijk", "recording_metadata":{
                        "video_title":raw,"track_title":track,"artists":artists,"uploader":"Singer"}}
            })).unwrap()
        };
        for version in ["Remix", "Cover", "Live", "TV Size"] {
            let raw = format!("Singer - Actual Song ({version}) [Official MV]");
            let song = song(&raw, "Actual Song", &["Original Singer"]);
            let hints = LyricsSearchHints::from_song(&song);
            let version_title = format!("Actual Song ({version})");
            assert_eq!(hints.titles[0], version_title);
            assert!(!hints.acceptable(&candidate("Actual Song", "Original Singer", 210.0)), "{version}");
            assert!(hints.acceptable(&candidate(&version_title, "Singer", 210.0)), "{version}");
            assert!(hints.search_queries(&raw, "Singer").contains(&SearchQuery::Keyword(version_title)));
        }
        let promo = LyricsSearchHints::from_song(&song("New release announcement", "Actual Song", &["Singer", "Guest"]));
        assert_eq!(promo.titles[0], "Actual Song");
        assert!(promo.acceptable(&candidate("Actual Song", "Singer + Guest", 210.0)));
        assert!(!promo.acceptable(&candidate("Actual Song", "Unrelated Singer", 210.0)));
        assert!(!promo.acceptable(&candidate("New release announcement", "Singer", 210.0)));
        assert!(promo.search_queries("New release announcement", "Singer").contains(&SearchQuery::Keyword("New release announcement".into())));
        let translated = LyricsSearchHints::from_song(&song("Singer - いつか (某一天)", "いつか", &["Singer"]));
        assert!(translated.acceptable(&candidate("某一天", "Singer", 210.0)));
        let localized = LyricsSearchHints::from_song(&song("Singer - ただ声一つ", "One Voice", &["Singer"]));
        assert!(localized.acceptable(&candidate("ただ声一つ", "Singer", 210.0)));
        assert!(localized.acceptable(&candidate("One Voice", "Singer", 210.0)));
        assert!(!localized.acceptable(&candidate("ただ声一つ", "Unrelated Singer", 210.0)));
        let sequel = LyricsSearchHints::from_song(&song("Singer - 「Actual Song」 Part II", "Actual Song", &["Singer"]));
        assert!(sequel.acceptable(&candidate("Actual Song Part II", "Singer", 210.0)));
        assert!(!sequel.acceptable(&candidate("Actual Song", "Singer", 210.0)));
        let mut old = serde_json::to_value(song("Singer - Song (Remix)", "Song", &["Singer"])).unwrap();
        old["origin"].as_object_mut().unwrap().remove("recording_metadata");
        let legacy = serde_json::from_value::<Song>(old).unwrap();
        assert!(recording_metadata(&legacy).is_none());
        assert!(LyricsSearchHints::from_song(&legacy).acceptable(&candidate("Song", "Singer", 210.0)));
    }

    #[test]
    fn simulated_provider_continues_after_wrong_title_and_stops_on_correct_record() {
        let raw = "Singer feat. Guest / Actual Song";
        let hints = LyricsSearchHints::new(raw, "Singer", "", 210.0, true);
        let queries = hints.search_queries(raw, "Singer");
        let provider = LyricsProvider::Lrclib;
        let response = |id, title, artist| search_records(provider, json!([{
            "id":id, "trackName":title, "artistName":artist, "duration":210.0,
            "plainLyrics":"First line\nSecond line", "syncedLyrics":null
        }]));
        let memo = LookupMemo::default();
        for (index, query) in queries.iter().enumerate() {
            let records = match index {
                0 => response(1, "Singer feat. Other / Different Song", "Singer"),
                1 => response(2, "Actual Song", "Singer + Guest"),
                _ => response(3, "Sentinel", "Singer"),
            };
            memo.searches.lock().unwrap().insert(provider.search_url(query), records);
        }
        let cancel = AtomicBool::new(false);
        let (records, _) = search_provider(provider, &provider_agent(provider), &hints, &queries,
            &cancel, Instant::now(), None, Some(&memo));
        assert_eq!(records.len(), 2);
        assert!(records.iter().any(|r| r.id == "2"));
        assert!(!records.iter().any(|r| r.id == "3"));
        let first = response(2, "Actual Song", "Singer + Guest");
        memo.searches.lock().unwrap().insert(provider.search_url(&queries[0]), first);
        let (records, _) = search_provider(provider, &provider_agent(provider), &hints, &queries,
            &cancel, Instant::now(), None, Some(&memo));
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].id, "2");
    }

    #[test]
    fn instrumental_title_keywords_are_explicit() {
        for raw in ["Artist - Song (Instrumental)", "[INSTRUMENTAL] Song", "Song - Off Vocal",
            "Song (No Vocals)", "曲名【伴奏版】", "【純音樂】曲名"] {
            assert!(instrumental_video_title(raw), "{raw}");
        }
        for raw in ["Artist - Instrumentality", "Song (Cover)", "Song (Vocal Ver.)", "Song (Remix)"] {
            assert!(!instrumental_video_title(raw), "{raw}");
        }
    }

    #[test]
    fn unknown_artist_still_searches_and_ambiguous_versions_do_not_auto_match() {
        let hints = LyricsSearchHints::new("Example Song", "Unknown Artist", "", 180.0, true);
        assert!(!hints.queries("Example Song", "Unknown Artist").is_empty());
        assert!(hints.best(&[candidate("Example Song", "Singer 1", 180.0),
            candidate("Example Song", "Singer 2", 181.0)]).is_none());
        assert!(hints.best(&[candidate("Example Song", "Singer 1", 260.0)]).is_none());
        assert!(hints.best(&[candidate("Example Songs", "Singer 1", 180.0)]).is_none());
    }

    #[test]
    fn artist_and_duration_rank_the_correct_record() {
        let hints = LyricsSearchHints::new("KSP - Example Song (Official MV)", "Upload Channel", "", 235.0, true);
        let results = vec![candidate("Example Song", "Another Artist", 235.0),
            candidate("Example Song", "KSP + Guest", 238.0)];
        assert_eq!(hints.best(&results).unwrap().artist_name, "KSP + Guest");
        let live = LyricsSearchHints::new("Example Song - Live", "KSP", "", 235.0, true);
        assert!(live.best(&[candidate("Live", "Example Song", 235.0)]).is_none());
    }

    #[test]
    fn artist_side_feature_credit_does_not_erase_the_track_identity() {
        let raw = "Aiobahn +81 feat. ななひら & P丸様。- 天天天国地獄国 (Official Music Video)";
        let wrong = "aiobahn +81 feat. kotoko - internet overdose (official music video) [theme for needy girl overdose]";
        let wrong_second = "Aiobahn +81 feat. KOTOKO - INTERNET YAMERO (Official Music Video) [Theme for NEEDY GIRL OVERDOSE]";
        let hints = LyricsSearchHints::new(raw, "Aiobahn", "YouTube", 234.0, true);
        assert_eq!(hints.titles.first().map(String::as_str), Some("天天天国地獄国"));
        assert!(hints.reverse_pair.is_none());
        assert!(!hints.artist_matches("81"));
        assert!(hints.artist_matches("ななひら"));
        assert!(hints.artist_matches("Aiobahn"));
        assert!(hints.confident(&candidate("天天天国地獄国", "Aiobahn +81", 234.0)));
        assert!(hints.confident(&candidate("天天天国地獄国 (feat. ななひら & P丸様。)", "Aiobahn", 234.0)));
        assert!(hints.acceptable(&candidate(raw, "Aiobahn", 234.0)));
        assert!(!hints.acceptable(&candidate(wrong, "aiobahn", 222.0)));
        assert!(!hints.acceptable(&candidate(wrong_second, "Aiobahn", 245.0)));
        assert_ne!(track_key(raw), track_key(wrong));
        assert!(hints.search_queries(raw, "Aiobahn").contains(&SearchQuery::Keyword("天天天国地獄国".into())));
        for raw in ["Artist feat. Guest - Song", "Artist featuring Guest- Song", "Artist ft. Guest -Song", "Artist (feat. Guest) - Song",
            "Artist FEATURING Guest - Song", "Artist Ft.Guest - Song", "Artist　ｆｅａｔ．Guest- Song", "Artist feat Guest - Song",
            "Artist & Guest - Song", "Artist＋Guest - Song", "Artist × Guest - Song"] {
            let hints = LyricsSearchHints::new(raw, "Artist", "", 200.0, true);
            assert_eq!(hints.titles.first().map(String::as_str), Some("Song"), "{raw}");
            assert!(hints.confident(&candidate("Song", "Artist", 200.0)), "{raw}");
            assert!(hints.artist_matches("Guest"), "{raw}");
            assert!(!hints.acceptable(&candidate("Artist feat. Other - Different Song", "Artist", 200.0)), "{raw}");
        }
        assert_eq!(track_key("Song (feat. Guest)"), track_key("Song feat. Guest"));
        assert_ne!(track_key("Artist feat. Guest - Song"), track_key("Artist feat. Guest - Another Song"));
        let subtitle = LyricsSearchHints::new("Artist feat. Guest- Song - Subtitle", "Artist", "", 200.0, true);
        assert_eq!(subtitle.titles.first().map(String::as_str), Some("Song - Subtitle"));
        assert_ne!(track_key("Artist - Song feat. Guest - Subtitle"), track_key("Artist - Song feat. Guest - Different Subtitle"));
    }

    #[test]
    fn mixed_collaboration_markers_preserve_signed_stage_names() {
        let credit = "Aiobahn +81 feat. ななひら & P丸様。＋ Guest C FEATURING Guest D × Guest E";
        let parts = artist_parts(credit);
        for artist in [credit, "Aiobahn +81", "ななひら", "P丸様。", "Guest C", "Guest D", "Guest E"] {
            assert!(parts.iter().any(|p| p == artist), "{artist}: {parts:?}");
        }
        assert!(!parts.iter().any(|p| p == "81" || p == "Aiobahn"));
        let parts = artist_parts("Singer A (Ft. Singer B & Singer C) ＋ Singer D");
        for artist in ["Singer A", "Singer B", "Singer C", "Singer D"] {
            assert!(parts.iter().any(|p| p == artist), "{artist}: {parts:?}");
        }
        for title in ["Song feat. Guest ＆ Other", "Song ft.Guest ＋ Other", "Song FEATURING Guest", "Song（ｆｔ．Guest）", "Song　feat Guest"] {
            assert_eq!(track_key(title), track_key("Song"), "{title}");
        }
        assert_ne!(track_key("Song & Other"), track_key("Song"));
        assert_ne!(track_key("Song + Other"), track_key("Song"));
        assert_ne!(track_key("Song Featuring Memories (Live)"), track_key("Song"));
    }

    #[test]
    fn feature_credit_and_video_label_match_original_not_remix() {
        let hints = LyricsSearchHints::new("PIKASONIC & Tatsunoshin - Lockdown (ft.NEONA) [Official Video]", "PIKASONIC", "", 211.0, true);
        let records = vec![candidate("Lockdown (KOTONOHOUSE Remix)", "PIKASONIC", 186.0),
            candidate("Lockdown (feat. NEONA)", "PIKASONIC & Tatsunoshin", 211.0)];
        assert_eq!(hints.best(&records).unwrap().track_name, "Lockdown (feat. NEONA)");
        assert!(hints.queries("raw", "PIKASONIC").iter().any(|q| q.starts_with("track_name=Lockdown&")));
    }

    #[test]
    fn common_youtube_metadata_is_removed_without_eating_title_punctuation() {
        for (raw, artist, expected) in [
            ("Mili - world.execute(me);", "Mili", "world.execute(me);"),
            ("world.execute(me); - Mili", "Mili - Topic", "world.execute(me);"),
            ("Example Song - Mili & Guest", "Mili", "Example Song"),
            ("[OP] [Official MV] Mili - world.execute(me);", "Video Channel", "world.execute(me);"),
            ("Mili - [ED 2] world.execute(me);", "Mili", "world.execute(me);"),
            ("Mili - world.execute(me); [OP] Official MV", "Mili", "world.execute(me);"),
            ("Mili - world.execute(me); - Official Music Video", "Mili", "world.execute(me);"),
            ("Mili - world.execute(me); [Official MV 4K]", "Mili", "world.execute(me);"),
            ("Mili - world.execute(me); Official MV 4K", "Mili", "world.execute(me);"),
            ("[TVアニメOP1] Mili - world.execute(me);", "Mili", "world.execute(me);"),
            ("【動畫名稱】「Example Song」OP 2", "Video Channel", "Example Song"),
            ("Mili「Example Song」", "Mili", "Example Song"),
            ("Artist - LaVI-Bavellabion 日本語", "Artist", "LaVI-Bavellabion 日本語"),
            ("Artist - One - Two", "Artist", "One - Two"),
            ("Artist - Officially Missing You", "Artist", "Officially Missing You"),
            ("Artist - Alive", "Artist", "Alive"),
            ("Artist - Song (A - B)", "Artist", "Song (A - B)"),
            ("Artist - Song (me)", "Artist", "Song (me)"),
            ("Artist - A-MV", "Artist", "A-MV"),
            ("[2026] Artist - Example Song [HQ Audio]", "Artist", "Example Song"),
            ("Artist - Example Song (320kbps)", "Artist", "Example Song"),
            ("Artist - Example Song #Music", "Artist", "Example Song"),
            ("Artist - Mad", "Artist", "Mad"),
        ] {
            let hints = LyricsSearchHints::new(raw, artist, "", 210.0, true);
            assert_eq!(hints.titles.first().map(String::as_str), Some(expected), "{raw}");
            assert!(hints.titles.iter().any(|t| t == raw), "lost raw title: {raw}");
            let queries = hints.queries(raw, artist);
            assert_eq!(queries.first(), Some(&format!("q={}", urlencoding::encode(expected))), "{raw}");
            assert!(queries.iter().any(|q| q == &format!("q={}", urlencoding::encode(raw))), "{raw}");
            assert!(queries.len() <= 8);
        }
    }

    #[test]
    fn actual_recording_versions_do_not_match_the_original_track() {
        for raw in ["Artist - Song (Live) [Official MV]", "Artist - Song (Remix)",
            "Artist - Song (TV Size)", "Artist - Song (Full Version)", "Artist - Song - Extended Mix",
            "Song - Live", "Song - TV Size", "Song - Full Version", "「Song」 (Acoustic)"] {
            let hints = LyricsSearchHints::new(raw, "Video Channel", "", 210.0, true);
            assert!(!hints.acceptable(&candidate("Song", "Artist", 210.0)), "{raw}");
        }
        let hints = LyricsSearchHints::new("Artist - Song (Live) [Official MV]", "Video Channel", "", 210.0, true);
        assert_eq!(hints.titles.first().map(String::as_str), Some("Song (Live)"));
        assert!(hints.acceptable(&candidate("Song (Live)", "Artist", 210.0)));
        let local = LyricsSearchHints::new("Song [OP]", "Artist", "", 210.0, false);
        assert_eq!(local.titles, ["Song [OP]"]);
    }

    #[test]
    fn bilingual_project_credit_survives_separate_vocalist_credit() {
        let raw = "ロクデナシ「ただ声一つ」/ Rokudenashi - One Voice【Official Music Video】";
        let credits = ["にんじん".into()];
        let hints = LyricsSearchHints::new(raw, "Rokudenashi", "YouTube", 162.0, true)
            .with_vocal_credits(&credits);
        assert_eq!(hints.titles[0], "ただ声一つ");
        assert_eq!(hints.titles[1], "One Voice");
        assert_eq!(hints.parallel_recording_credits, [
            ("ただ声一つ".into(), "ロクデナシ".into()),
            ("One Voice".into(), "Rokudenashi".into()),
        ]);
        assert!(hints.confident(&candidate("ただ声一つ", "ロクデナシ + MIMI", 161.561)));
        assert!(hints.confident(&candidate("ただ声一つ", "ロクデナシ", 162.0)));
        assert!(hints.confident(&candidate("ただ声一つ", "Rokudenashi", 162.0)));
        assert!(hints.confident(&candidate("One Voice", "Rokudenashi", 162.0)));
        assert!(hints.confident(&candidate("ただ声一つ", "にんじん", 162.0)));
        assert!(!hints.acceptable(&candidate("ただ声一つ", "Other Artist", 162.0)));
        assert!(!hints.acceptable(&candidate("ただ声一つ (Live)", "ロクデナシ", 162.0)));
        assert!(!hints.acceptable(&candidate("ただ声一つ", "ロクデナシ", 220.0)));
        let mut instrumental = candidate("ただ声一つ", "ロクデナシ", 162.0);
        instrumental.instrumental = true;
        assert!(!hints.acceptable(&instrumental));
        let queries = hints.search_queries(raw, "Rokudenashi");
        assert!(queries.contains(&SearchQuery::Track("ただ声一つ".into(), Some("ロクデナシ".into()))));
        assert!(queries.contains(&SearchQuery::Track("One Voice".into(), Some("Rokudenashi".into()))));
        assert!(queries.len() <= 8);
        for (title, uploader) in [
            (raw, "Other Channel"),
            ("ロクデナシ「ただ声一つ」/ Rokudenashi - One Voice (Cover)", "Rokudenashi"),
            ("ロクデナシ「ただ声一つ」/ Rokudenashi - One Voice (Remix)", "Rokudenashi"),
            ("ロクデナシ「ただ声一つ」/ Rokudenashi - One Voice (TV Size)", "Rokudenashi"),
            ("ロクデナシ - ただ声一つ / One Voice", "ロクデナシ"),
        ] {
            let other = LyricsSearchHints::new(title, uploader, "YouTube", 162.0, true)
                .with_vocal_credits(&["Different Vocalist".into()]);
            assert!(other.parallel_recording_credits.is_empty(), "{title}");
            assert!(!other.acceptable(&candidate("ただ声一つ", "ロクデナシ", 162.0)), "{title}");
        }
    }

    #[test]
    fn parallel_quoted_credits_allow_slashes_inside_song_names() {
        let raw = "ユニット「夜/朝」 ／ Unit Name - Night and Morning";
        let hints = LyricsSearchHints::new(raw, "Unit Name - Topic", "", 200.0, true)
            .with_vocal_credits(&["Solo Singer".into()]);
        assert!(hints.confident(&candidate("夜/朝", "ユニット", 200.0)));
        assert!(hints.confident(&candidate("Night and Morning", "Unit Name", 200.0)));
    }

    #[test]
    fn bilingual_spellings_are_searchable_but_need_artist_evidence_for_auto_match() {
        let raw = "[OP] Mili - 示例曲 / Example Song [Official MV]";
        let hints = LyricsSearchHints::new(raw, "Video Channel", "", 210.0, true);
        for title in ["示例曲 / Example Song", "示例曲", "Example Song"] {
            assert!(hints.titles.iter().any(|t| t == title));
            assert!(hints.queries(raw, "Video Channel").iter()
                .any(|q| q == &format!("q={}", urlencoding::encode(title))), "{title}");
        }
        assert!(hints.acceptable(&candidate("Example Song", "Mili", 210.0)));
        assert!(!hints.acceptable(&candidate("Example Song", "Other Singer", 210.0)));
        let joint = artist_parts("Artist A x Artist B vs. Artist C");
        assert!(joint.iter().any(|a| a == "Artist A"));
        assert!(joint.iter().any(|a| a == "Artist B"));
        assert!(joint.iter().any(|a| a == "Artist C"));
    }

    #[test]
    fn punctuation_is_kept_in_exact_keyword_and_track_queries() {
        let title = "world.execute(me);";
        for (raw, artist, online) in [
            (title, "Mili", false),
            (title, "Unknown Artist", true),
            ("Mili - world.execute(me); (Official MV)", "Mili", true),
        ] {
            let hints = LyricsSearchHints::new(raw, artist, "", 210.0, online);
            assert_eq!(hints.titles.first().map(String::as_str), Some(title));
            let queries = hints.queries(raw, artist);
            assert_eq!(queries.first(), Some(&"q=world.execute%28me%29%3B".to_owned()));
            assert!(queries.iter().any(|q| q == "track_name=world.execute%28me%29%3B"));
            assert!(queries.iter().any(|q| q == &format!("q={}", urlencoding::encode(raw))));
            assert!(queries.len() <= 8);
            let records = [candidate(title, "Mili", 210.0)];
            assert_eq!(hints.best(&records).map(|r| r.track_name.as_str()), Some(title));
        }
        let hints = LyricsSearchHints::new("world.execute(me)", "Mili", "", 210.0, true);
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

        let mut hints = LyricsSearchHints::new("world.execute(me);", "Unknown Artist", "", 210.0, true);
        hints.titles = titles;
        let queries = hints.queries("world.execute(me);", "Unknown Artist");
        assert!(queries.iter().any(|q| q == "q=world.execute%28me%29"));
        assert!(!hints.acceptable(&candidate("world.execute(me);", "Other Singer", 230.0)));
    }

    #[test]
    fn query_specific_errors_allow_fallback_but_rate_limits_stop_search() {
        for status in [400, 404, 422, 500] {
            assert!(search_try_next_query(&ureq::Error::StatusCode(status)));
        }
        for status in [401, 403, 429, 503] {
            assert!(!search_try_next_query(&ureq::Error::StatusCode(status)));
        }
    }

    #[test]
    fn instrumental_requires_matching_artist_and_duration() {
        let hints = LyricsSearchHints::new("Distinct Song", "Artist", "", 180.0, true);
        let record = |artist: &str, secs: f64| parse_lyric_candidate(serde_json::from_value(json!({
            "trackName": "Distinct Song", "artistName": artist, "duration": secs, "instrumental": true
        })).unwrap()).unwrap();
        assert!(hints.best(&[record("Unknown", 180.0)]).is_none());
        assert!(hints.best(&[record("Artist", 200.0)]).is_none());
        assert!(hints.best(&[record("Artist", 181.0)]).unwrap().instrumental);
        assert!(!hints.best(&[record("Artist", 180.0), candidate("Distinct Song", "Artist", 181.0)]).unwrap().instrumental);
    }

    #[test]
    fn netease_yrc_preserves_independent_lrc_even_when_positions_disagree() {
        let raw = "[0,500](0,500,0)作詞 : Credit\n[500,500](500,500,0)制作人 : Credit\n[2000,1000](2000,1000,0)First lyric line\n[5000,1000](5000,1000,0)Second lyric line";
        let value = serde_json::json!({"code": 200, "yrc": {"lyric": raw}, "lrc": {"lyric":
            "[00:00.00]作詞 : Credit\n[00:00.50]制作人 : Credit\n[00:02.00]First lyric line\n[00:25.00]Second lyric line"}});
        let timing = netease_record_timing(&value).unwrap();
        assert_eq!(timing["format"], "yrc");
        assert_eq!(timing["data"], raw);
        assert_eq!(timing["line_timing"]["data"].as_array().unwrap().len(), 2);
        assert_eq!(timing["line_timing"]["data"][1]["start"], 25.0);
        assert_eq!(timing["line_timing"]["ends_inferred"], true);
    }

    #[test]
    fn netease_supports_simplified_title_and_explicit_vocal_credit() {
        let hints = LyricsSearchHints::new("魔法少女ノ魔女裁判 「LaVI-Bavellabion」 Lyric Video", "Game Channel", "", 248.0, true)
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
    fn shared_query_plan_preserves_symbolic_remix_title_and_original() {
        let raw = "$・¥・€ 〜Death Hardcore Remix〜";
        let hints = LyricsSearchHints::new(raw, "Test Singer", "", 176.0, true);
        assert_eq!(hints.titles.first().map(String::as_str), Some(raw));
        assert_ne!(track_key(raw), track_key("¥・$・€ 〜Death Hardcore Remix〜"));
        assert!(!hints.acceptable(&candidate("$・¥・€", "Test Singer", 176.0)));
        assert!(hints.acceptable(&candidate(raw, "Test Singer", 176.0)));
        let original = hints.original_remix_hints().unwrap();
        assert_eq!(original.titles, ["$・¥・€"]);
        assert!(original.acceptable(&candidate("$・¥・€", "Test Singer", 230.0)));
        assert!(!original.acceptable(&candidate("$・¥・€", "Other Singer", 176.0)));
        assert!(!original.acceptable(&candidate("$・¥・€ (Live)", "Test Singer", 176.0)));
        assert!(!original.acceptable(&candidate("$・€", "Test Singer", 176.0)));
        assert!(LyricsSearchHints::new("Song (Cover)", "Singer", "", 180.0, true).original_remix_hints().is_none());
        assert!(LyricsSearchHints::new(raw, "Unknown Artist", "", 180.0, true).original_remix_hints().is_none());
        for name in ["Artist - Song (Club Remix)", "Song - Club Remix", "Song ～Club Remix～"] {
            let version = LyricsSearchHints::new(name, "Artist", "", 180.0, true);
            assert_eq!(version.original_remix_hints().unwrap().titles, ["Song"], "{name}");
        }
        let queries = original.search_queries("$・¥・€", "Test Singer");
        let query = &queries[0];
        assert_eq!(query.keyword(), "$・¥・€");
        for provider in [LyricsProvider::Netease, LyricsProvider::Lrclib, LyricsProvider::Utaten] {
            assert!(provider.search_url(query).contains(&*urlencoding::encode("$・¥・€")));
        }
        let japanese = LyricsSearchHints::new("リスポーン！！", "角巻わため", "", 207.0, true);
        assert!(japanese.acceptable(&candidate("リスポーン!!", "角巻わため", 210.0)));
    }

    #[test]
    fn anime_special_ed_uses_second_quote_and_checks_both_vocal_credits() {
        let raw = "TVアニメ「FX戦士くるみちゃん」スペシャルED「$・¥・€ 〜Death Hardcore Remix〜」";
        let hints = LyricsSearchHints::new(raw, "KADOKAWAanime", "", 90.0, true)
            .with_vocal_credits(&["福賀くるみ".into(), "鈴木愛奈".into()])
            .with_short_edit_track(raw, None);
        assert_eq!(hints.titles.first().map(String::as_str), Some("$・¥・€ 〜Death Hardcore Remix〜"));
        let original = hints.original_remix_hints().unwrap();
        assert_eq!(original.titles, ["$・¥・€"]);
        assert!(original.acceptable(&candidate("＄・￥・€", "鈴木愛奈", 180.0)));
        assert!(!original.acceptable(&candidate("＄・￥・€", "Other Artist", 180.0)));
        assert!(original.search_queries("$・¥・€", "").iter().any(|q|
            q.keyword().contains("鈴木愛奈")));
        let longer = hints.longer_remix_hints().unwrap();
        assert!(longer.acceptable(&candidate("＄・￥・€ ～Death Hardcore Remix～", "鈴木愛奈", 176.0)));
        assert!(!longer.acceptable(&candidate("＄・￥・€", "鈴木愛奈", 218.0)));
    }


    #[test]
    fn utaten_parses_search_and_lyrics_and_requires_artist_without_duration() {
        let search_html = r#"
<table class="searchResult artistLyricList">
  <tr>
    <td>
      <p class="searchResult__title">
        <a href="/lyric/hw23041229/">
          アイドル(「推しの子」オープニングテーマ)        </a>
      </p>
    </td>
    <td class="searchResult__artist">
      <p><a href="/artist/37708/">YOASOBI</a></p>
      <div class="searchResult__lyricist">
        <p>作詞：<a href="/songWriter/58042/">Ayase</a></p>
      </div>
    </td>
  </tr>
  <tr>
    <td>
      <p class="searchResult__title">
        <a href="/lyric/hw23051901/">Idol (アイドル 英語ver.)</a>
      </p>
    </td>
    <td class="searchResult__artist">
      <p><a href="/artist/37708/">YOASOBI</a></p>
    </td>
  </tr>
  <tr>
    <td>
      <p class="searchResult__title">
        <a href="/lyric/iz18101825/">world.execute(me);</a>
      </p>
    </td>
    <td class="searchResult__artist">
      <p><a href="/artist/1/">Mili</a></p>
    </td>
  </tr>
  <tr>
    <td>
      <p class="searchResult__title">
        <a href="https://evil.example/lyric/bad/">Bad Link</a>
      </p>
    </td>
    <td class="searchResult__artist">
      <p><a href="/artist/2/">Evil</a></p>
    </td>
  </tr>
</table>"#;
        let records = utaten_search_records(search_html);
        assert_eq!(records.len(), 3);
        assert_eq!(records[0].id, "/lyric/hw23041229/");
        assert_eq!(records[0].candidate.track_name, "アイドル");
        assert_eq!(records[0].candidate.artist_name, "YOASOBI");
        assert!(records[0].candidate.duration_unknown);
        assert_eq!(records[1].candidate.track_name, "Idol (アイドル 英語ver.)");
        assert_eq!(records[2].candidate.track_name, "world.execute(me);");
        assert_eq!(utaten_strip_subtitle("アンコール(Google Pixel 5, Pixel 4a(5G) CMソング)"), "アンコール");
        assert_eq!(utaten_strip_subtitle("Song (TV Size)"), "Song (TV Size)");

        let hints = LyricsSearchHints::new("YOASOBI - アイドル (Official MV)", "YOASOBI", "", 213.0, true);
        assert!(hints.acceptable(&records[0].candidate));
        assert!(hints.confident(&records[0].candidate));
        let mut wrong_artist = records[0].candidate.clone();
        wrong_artist.artist_name = "Other Artist".into();
        assert!(!hints.acceptable(&wrong_artist));

        let short_hints = LyricsSearchHints::new("YOASOBI - アイドル (TV Size)", "YOASOBI", "", 90.0, true)
            .with_short_edit_track("YOASOBI - アイドル (TV Size)", None);
        assert!(!short_hints.acceptable(&records[0].candidate));
        let short_ref = short_hints.short_edit_hints("YOASOBI - アイドル (TV Size)", "YOASOBI", None).unwrap();
        assert!(short_ref.acceptable(&records[0].candidate));

        let lyric_html = r#"
<div class="lyricBody ">
  <div class="medium">
    <div class="hiragana">
      <span class="ruby"><span class="rb">無敵</span><span class="rt" data-nosnippet>むてき</span></span>の<span class="ruby"><span class="rb">笑顔</span><span class="rt" data-nosnippet>えがお</span></span>で &amp; &#x266A;<br />
      <span class="ruby"><span class="rb">知</span><span class="rt" data-nosnippet>し</span></span>りたいその<span class="ruby"><span class="rb">秘密</span><span class="rt" data-nosnippet>ひみつ</span></span>ミステリアス<br/>
      <br />
      Don&#39;t stop the music<BR>
    </div>
    <div class="romaji" style="display: none;">muteki no egao</div>
  </div>
</div>"#;
        assert_eq!(
            utaten_original_lines(lyric_html).unwrap(),
            ["無敵の笑顔で & ♪", "知りたいその秘密ミステリアス", "Don't stop the music"]
        );
    }

    #[test]
    fn short_edit_colon_credit_matches_utaten_full_reference() {
        let raw = "TVアニメ『凶乱令嬢ニア・リストン 病弱令嬢に転生した神殺しの武人の華麗なる無双録』オープニング映像　♪オープニングテーマ：角巻わため「リスポーン!!」";
        let channel = "MBS Animation 公式チャンネル";
        assert_eq!(short_edit_credit_pair(raw), Some(("リスポーン!!", "角巻わため")));
        assert_eq!(
            short_edit_credit_pair("TVアニメ『Example』OP | Example Artist「Re:Zero」"),
            Some(("Re:Zero", "Example Artist")),
        );

        let search_html = r#"
<table class="searchResult artistLyricList">
  <tr>
    <td>
      <p class="searchResult__title">
        <a href="/lyric/sz26100741/">
          リスポーン!!(TVアニメ「凶乱令嬢ニア・リストン」オープニングテーマ)        </a>
      </p>
    </td>
    <td class="searchResult__artist">
      <p><a href="/artist/43035/">角巻わため</a></p>
    </td>
  </tr>
</table>"#;
        let records = utaten_search_records(search_html);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].candidate.track_name, "リスポーン!!");
        assert_eq!(records[0].candidate.artist_name, "角巻わため");

        let normal = LyricsSearchHints::new(raw, channel, "", 90.0, true)
            .with_short_edit_track(raw, None);
        assert_eq!(normal.titles[0], "リスポーン!!");
        assert!(normal.artist_matches("角巻わため"));
        assert!(!normal.acceptable(&records[0].candidate));

        let short_ref = normal.short_edit_hints(raw, channel, None).unwrap();
        assert!(short_ref.acceptable(&records[0].candidate));
        assert!(short_ref.confident(&records[0].candidate));
    }

    #[test]
    fn japanese_one_chorus_cover_uses_clean_song_title_for_verified_reference() {
        let title = "【Ado】妄想感傷代償連盟 歌いました【ワンコーラス】";
        let normal = LyricsSearchHints::new(title, "Ado", "", 119.0, true);
        let reference = normal.short_edit_hints(title, "Ado", None).expect("one-chorus reference");
        assert_eq!(reference.titles.first().map(String::as_str), Some("妄想感傷代償連盟"));
        assert!(reference.short_edit_fallback);
    }

    // Opt-in end-to-end probe using a caller-supplied song and isolated cache.
    // The external analyzer can consume the real job-local reference path
    // while this test holds the worker alive, then signal completion.
    #[test]
    #[ignore = "live provider requests and analyzer benchmark"]
    fn live_reference_probe() {
        let input = std::env::var_os("NIGHTINGALE_PROBE_SONG").expect("probe song JSON");
        let output = PathBuf::from(std::env::var_os("NIGHTINGALE_PROBE_CACHE").expect("isolated probe cache"));
        std::fs::create_dir_all(&output).unwrap();
        let song: Song = serde_json::from_slice(&std::fs::read(input).unwrap()).unwrap();
        let cache = CacheDir { path: output.clone() };
        let trace = Trace::new();
        let cancel = Arc::new(AtomicBool::new(false));
        std::fs::write(output.join("lookup.started"), b"ready").unwrap();
        let started = Instant::now();
        let automatic = fetch_automatic_lyrics(&song, &cache, None, &trace, &cancel);
        let mut pending = None;
        let mut result = serde_json::json!({"lookup_seconds": started.elapsed().as_secs_f64()});
        match automatic {
            Some(AutomaticLyrics::ShortEdit(search)) => {
                pending = search.start(&cache, &trace);
                result["references"] = serde_json::json!(pending.as_ref().map(|p| &p.path));
            }
            Some(AutomaticLyrics::Lyrics(path)) => result["lyrics"] = serde_json::json!(path),
            Some(AutomaticLyrics::Instrumental) => result["instrumental"] = serde_json::json!(true),
            None => {}
        }
        std::fs::write(output.join("lookup.tmp"), serde_json::to_vec(&result).unwrap()).unwrap();
        std::fs::rename(output.join("lookup.tmp"), output.join("lookup.json")).unwrap();
        let deadline = Instant::now() + Duration::from_secs(240);
        while !output.join("analysis.done").is_file() && Instant::now() < deadline { std::thread::sleep(Duration::from_millis(50)); }
        drop(pending);
        trace.save(&cache, &song, "reference_probe", None);
    }

    #[test]
    fn alive_prepared_lrclib_reference_still_collects_full_netease_candidate() {
        let title = "TVアニメ『リコリス・リコイル』ノンテロップOPムービー｜ClariS「ALIVE」";
        let artist = "アニプレックス チャンネル";
        let hints = LyricsSearchHints::new(title, artist, "YouTube", 90.0, true)
            .with_recording_metadata(title, Some("ALIVE"), &["ClariS".into()], true)
            .with_short_edit_track(title, Some("ALIVE"));
        let record = SearchRecord { id: "fixture-lrclib".into(), candidate: candidate("ALIVE", "ClariS", 219.0), timing: None };
        let saved = fetched_lyrics(&record, vec!["Retained reference line".into(), "Another reference line".into()], None);
        let memo = Arc::new(LookupMemo::default());
        let search = prepared_reference_search(hints, title, artist, Some("ALIVE"), vec![(LyricsProvider::Lrclib, saved)], memo.clone()).unwrap();
        assert!(search.full_lookup);
        assert!(search.hints.short_edit_fallback);
        let full_record = SearchRecord { id: "fixture-netease".into(), candidate: candidate("ALIVE", "ClariS", 219.0), timing: None };
        assert!(!LyricsSearchHints::new("ALIVE", "ClariS", "", 90.0, true).acceptable(&full_record.candidate));
        assert!(search.hints.acceptable(&full_record.candidate));
        // All search responses and the lyric detail are fixture-cache hits;
        // the nonnumeric ID deliberately cannot trigger a network download.
        for provider in [LyricsProvider::Netease, LyricsProvider::Lrclib, LyricsProvider::Utaten] {
            for query in &search.queries {
                memo.searches.lock().unwrap().insert(provider.search_url(query), if provider == LyricsProvider::Netease { vec![full_record.clone()] } else { vec![] });
            }
        }
        memo.details.lock().unwrap().insert("https://music.163.com/api/song/lyric?id=fixture-netease&lv=1&yv=1".into(),
            serde_json::json!({"code": 200, "lrc": {"lyric": "[00:01.00]Full recording first line\n[02:00.00]Full recording later line"}}));
        let temp = crate::online_import::TempDirGuard::new_in(&std::env::temp_dir(), "reference_fixture").unwrap();
        let cache = CacheDir { path: temp.path().to_path_buf() };
        let trace = Trace::new();
        let pending = search.start(&cache, &trace).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !pending.path.is_file() && Instant::now() < deadline { std::thread::sleep(Duration::from_millis(10)); }
        let references: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&pending.path).unwrap()).unwrap();
        assert_eq!(references.len(), 2);
        assert_eq!(references[0]["provider"], "netease");
        assert_eq!(references[0]["timing"]["format"], "provider_line_windows");
        assert_eq!(references[0]["same_recording"], true);
        assert_eq!(references[1]["provider"], "lrclib");
        assert_eq!(references[1]["lines"][0], "Retained reference line");
        let cancel = pending.cancel.clone();
        let directory = pending.path.parent().unwrap().to_path_buf();
        drop(pending);
        assert!(cancel.load(Ordering::Relaxed));
        let deadline = Instant::now() + Duration::from_secs(1);
        while directory.exists() && Instant::now() < deadline { std::thread::sleep(Duration::from_millis(10)); }
        assert!(!directory.exists());
    }

    #[test]
    fn prepared_reference_survives_empty_additional_search() {
        let title = "ClariS - ALIVE (TV Size)";
        let hints = LyricsSearchHints::new(title, "ClariS", "", 90.0, true);
        let record = SearchRecord { id: "retained".into(), candidate: candidate("ALIVE", "ClariS", 219.0), timing: None };
        let saved = fetched_lyrics(&record, vec!["Retained reference line".into()], None);
        let memo = Arc::new(LookupMemo::default());
        let search = prepared_reference_search(hints, title, "ClariS", Some("ALIVE"), vec![(LyricsProvider::Lrclib, saved)], memo.clone()).unwrap();
        for provider in [LyricsProvider::Netease, LyricsProvider::Lrclib, LyricsProvider::Utaten] {
            for query in &search.queries { memo.searches.lock().unwrap().insert(provider.search_url(query), vec![]); }
        }
        let temp = crate::online_import::TempDirGuard::new_in(&std::env::temp_dir(), "reference_fixture").unwrap();
        let cache = CacheDir { path: temp.path().to_path_buf() };
        let pending = search.start(&cache, &Trace::new()).unwrap();
        let partial = pending.path.with_extension("partial.json");
        assert!(partial.is_file());
        let deadline = Instant::now() + Duration::from_secs(3);
        while !pending.path.is_file() && Instant::now() < deadline { std::thread::sleep(Duration::from_millis(10)); }
        let references: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&pending.path).unwrap()).unwrap();
        assert_eq!(references.len(), 1);
        assert_eq!(references[0]["record_id"], "retained");
    }

    #[test]
    fn rate_limited_provider_reuses_cached_records_without_another_request() {
        let memo = LookupMemo::default();
        let provider = LyricsProvider::Netease;
        memo.remember_denial(provider, &ureq::Error::StatusCode(429));
        let hints = LyricsSearchHints::new("ALIVE", "ClariS", "", 90.0, true);
        let queries = vec![SearchQuery::Keyword("uncached query".into()), SearchQuery::Keyword("ALIVE".into())];
        memo.searches.lock().unwrap().insert(provider.search_url(&queries[1]), vec![SearchRecord {
            id: "cached".into(), candidate: candidate("ALIVE", "ClariS", 90.0), timing: None,
        }]);
        let (records, _) = search_provider(provider, &provider_agent(provider), &hints, &queries,
            &AtomicBool::new(false), Instant::now(), None, Some(&memo));
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].id, "cached");
    }

    #[test]
    fn cancelling_pending_reference_releases_temp_directory_after_worker_exits() {
        let temp = crate::online_import::TempDirGuard::new_in(&std::env::temp_dir(), "reference_cancel_fixture").unwrap();
        let dir = Arc::new(temp);
        let directory = dir.path().to_path_buf();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let worker_dir = dir.clone();
        let worker = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !worker_cancel.load(Ordering::Relaxed) && Instant::now() < deadline { std::thread::sleep(Duration::from_millis(5)); }
            drop(worker_dir);
        });
        let pending = PendingShortEdit { _dir: dir, path: directory.join("references.json"), cancel: cancel.clone(), worker: Some(worker), trace: Trace::new() };
        drop(pending);
        assert!(cancel.load(Ordering::Relaxed));
        let deadline = Instant::now() + Duration::from_secs(1);
        while directory.exists() && Instant::now() < deadline { std::thread::sleep(Duration::from_millis(10)); }
        assert!(!directory.exists());
    }

    #[test]
    fn providers_start_together_and_priority_is_not_completion_order() {
        let ready = std::sync::Barrier::new(3);
        let selected = parallel_providers(|provider, _cancel| {
            ready.wait();
            match provider {
                LyricsProvider::Netease => {
                    std::thread::sleep(Duration::from_millis(30));
                    Some("first priority")
                }
                _ => Some("faster response"),
            }
        }, |_| false);
        assert_eq!(selected, Some((LyricsProvider::Netease, "first priority")));
        let selected = parallel_providers(|provider, _| match provider {
            LyricsProvider::Netease => None,
            LyricsProvider::Lrclib => Some(2),
            LyricsProvider::Utaten => Some(3),
        }, |_| false);
        assert_eq!(selected, Some((LyricsProvider::Lrclib, 2)));
        let selected = parallel_providers(|provider, _| match provider {
            LyricsProvider::Netease | LyricsProvider::Lrclib => None,
            LyricsProvider::Utaten => Some(3),
        }, |_| false);
        assert_eq!(selected, Some((LyricsProvider::Utaten, 3)));
        assert_eq!(parallel_providers::<u8, _>(|_, _| None, |_| false), None);
        let selected = parallel_providers(|provider, _| match provider {
            LyricsProvider::Netease => Some("reference"),
            LyricsProvider::Lrclib => Some("exact"),
            LyricsProvider::Utaten => None,
        }, |found| *found == "reference");
        assert_eq!(selected, Some((LyricsProvider::Lrclib, "exact")));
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
