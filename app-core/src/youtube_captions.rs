//! Optional, original-language YouTube CC inputs to the existing lyric aligner.
//! Never download video again, and never let a caption failure fail analysis.
use std::{fs, path::Path, process::Command, time::Duration};

use serde_json::Value;
use url::Url;

use crate::{
    CacheDir, Song, SongOrigin,
    online_auth::{apply_yt_dlp_auth_args, resolve_yt_dlp_auth_args},
    online_import::{
        OnlineVideoPlatform, ParsedOnlineUrl, TempDirGuard, apply_yt_dlp_js_runtime_args,
        find_yt_dlp, parse_online_url, parse_yt_dlp_metadata_json, run_command_with_timeout,
    },
    vendor::silent_command,
};

const TIMEOUT: Duration = Duration::from_secs(30);
const MAX_CAPTION_BYTES: u64 = 2 * 1024 * 1024;

pub(crate) struct TimedCaptionWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

pub(crate) struct TimedCaptionLine {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub words: Option<Vec<TimedCaptionWord>>,
}

pub(crate) struct YoutubeCaptions {
    video: ParsedOnlineUrl,
    duration: f64,
    manual: Option<String>,
    automatic: Option<String>,
    pub(crate) vocal_credits: Vec<String>,
    pub(crate) track_title: Option<String>,
}

fn command(video: &ParsedOnlineUrl) -> Option<Command> {
    // The media importer has already installed yt-dlp for these songs.
    let mut cmd = silent_command(&find_yt_dlp()?);
    let auth = resolve_yt_dlp_auth_args(video.platform).ok()?;
    cmd.args([
        "--no-config", "--no-exec", "--no-playlist", "--age-limit", "0",
        "--socket-timeout", "10", "--retries", "1", "--extractor-retries", "1",
        "--skip-download",
    ]);
    apply_yt_dlp_auth_args(&mut cmd, &auth);
    let _ = apply_yt_dlp_js_runtime_args(&mut cmd, video.platform);
    Some(cmd)
}

fn safe_language(language: &str) -> bool {
    !language.is_empty()
        && language.len() <= 40
        && language.as_bytes()[0].is_ascii_alphabetic()
        && language.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
        && !language.split('-').any(str::is_empty)
}

fn base_language(language: &str) -> &str {
    language.split('-').next().unwrap_or(language)
}

fn is_original_track(formats: &Value) -> bool {
    formats.as_array().is_some_and(|formats| {
        formats.iter().any(|format| {
            format.get("ext").and_then(Value::as_str) == Some("json3")
                && format.get("url").and_then(Value::as_str)
                    .and_then(|url| Url::parse(url).ok())
                    .is_some_and(|url| {
                        url.scheme() == "https"
                            && !url.query_pairs().any(|(key, _)| key == "tlang")
                    })
        })
    })
}

fn tracks(metadata: &Value, key: &str) -> Vec<String> {
    let mut result: Vec<String> = metadata.get(key).and_then(Value::as_object)
        .into_iter()
        .flat_map(|tracks| tracks.iter())
        .filter(|(language, formats)| safe_language(language) && is_original_track(formats))
        .map(|(language, _)| language.clone())
        .collect();
    result.sort();
    result
}

fn pick_language(tracks: &[String], original: Option<&str>) -> Option<String> {
    if let Some(original) = original {
        let original = original.strip_suffix("-orig").unwrap_or(original);
        let base = base_language(original);
        return tracks.iter()
            .find(|tag| tag.strip_suffix("-orig").unwrap_or(tag).eq_ignore_ascii_case(original))
            .or_else(|| tracks.iter().find(|tag| base_language(tag).eq_ignore_ascii_case(base)))
            .cloned();
    }
    // No reliable language hint: prefer explicitly original tracks, or one
    // unambiguous manually authored language. Do not choose a random translation.
    tracks.iter().find(|tag| tag.ends_with("-orig")).cloned()
        .or_else(|| (tracks.len() == 1).then(|| tracks[0].clone()))
}

fn title_contradicts_auto_lang(title: &str, tag: &str) -> bool {
    let has_kana = title.chars().any(|c| ('ぁ'..='ゖ').contains(&c) || ('ァ'..='ヶ').contains(&c));
    let has_hangul = title.chars().any(|c| ('\u{ac00}'..='\u{d7af}').contains(&c));
    let base = base_language(tag);
    (base.eq_ignore_ascii_case("ko") && has_kana && !has_hangul)
        || (base.eq_ignore_ascii_case("ja") && has_hangul && !has_kana)
}

fn select_tracks(metadata: &Value) -> (Option<String>, Option<String>) {
    let title = metadata.get("title").and_then(Value::as_str).unwrap_or_default();
    let manual = tracks(metadata, "subtitles");
    let automatic: Vec<String> = tracks(metadata, "automatic_captions")
        .into_iter()
        .filter(|tag| !title_contradicts_auto_lang(title, tag))
        .collect();
    let original = automatic.iter().find(|tag| tag.ends_with("-orig")).map(String::as_str)
        .or_else(|| metadata.get("language").and_then(Value::as_str)
            .filter(|tag| safe_language(tag) && !title_contradicts_auto_lang(title, tag)))
        // With no explicit language, a single untranslated ASR track is a
        // better hint than the video's title or the uploader's language.
        .or_else(|| (automatic.len() == 1).then(|| automatic[0].as_str()));
    (pick_language(&manual, original), pick_language(&automatic, original))
}

/// Only use explicitly labeled singer credits, not arbitrary description
/// keywords, composer names, or links promoting other recordings.
fn extract_vocal_credits(description: &str) -> Vec<String> {
    let mut result = Vec::new();
    for line in description.lines().take(100) {
        let Some((label, value)) = line.trim().split_once([':', '：']) else { continue; };
        let label = label.trim().to_ascii_lowercase();
        if !matches!(label.as_str(), "vocal" | "vocals" | "singer" | "sung by" | "歌" | "歌唱" | "歌手" | "演唱" | "主唱" | "ボーカル") {
            continue;
        }
        let value = value.trim().split("https://").next().unwrap_or_default();
        let value = value.split(" / ").next().unwrap_or_default().trim();
        // Character songs often credit both the character and the actual singer.
        let mut names = vec![value];
        for (open, close) in [("(CV:", ')'), ("(CV：", ')'), ("（CV:", '）'), ("（CV：", '）')] {
            if let Some((character, tail)) = value.split_once(open)
                && let Some(performer) = tail.strip_suffix(close) {
                names = vec![character.trim(), performer.trim(), value];
                break;
            }
        }
        for name in names {
            if !name.is_empty() && name.chars().count() <= 80 && !name.starts_with('@')
                && !result.iter().any(|s| s == name) && result.len() < 4 {
                result.push(name.to_owned());
            }
        }
        if result.len() >= 4 { break; }
    }
    result
}

// Music metadata or an explicitly labeled track in the description can
// identify an anime OP whose video title contains only the series name.
// Do not scrape arbitrary description text as a song-search query.
fn extract_track_title(metadata: &Value) -> Option<String> {
    let valid = |value: &str| {
        !value.trim().is_empty() && value.chars().count() <= 160
            && !value.contains("https://") && !value.contains("http://")
    };
    if let Some(track) = metadata.get("track").and_then(Value::as_str).filter(|track| valid(track)) {
        return Some(track.trim().to_owned());
    }
    let mut titles: Vec<String> = Vec::new();
    for line in metadata.get("description").and_then(Value::as_str).unwrap_or_default().lines().take(100) {
        let Some((label, value)) = line.trim().split_once([':', '：']) else { continue; };
        if !matches!(label.trim().to_ascii_lowercase().as_str(), "song" | "track" | "曲名" | "楽曲名"
            | "opテーマ" | "edテーマ" | "オープニングテーマ" | "エンディングテーマ" | "主題歌")
        { continue; }
        let mut value = value.trim();
        for (open, close) in [('「', '」'), ('『', '』'), ('《', '》'), ('“', '”')] {
            if let Some((_, tail)) = value.rsplit_once(open)
                && let Some((name, _)) = tail.split_once(close)
                && valid(name) {
                value = name.trim();
                break;
            }
        }
        if valid(value) && !titles.iter().any(|old| old.as_str() == value) { titles.push(value.to_owned()); }
    }
    if titles.len() == 1 { titles.pop() } else { None }
}

impl YoutubeCaptions {
    pub(crate) fn probe(song: &Song) -> Option<Self> {
        let SongOrigin::OnlineVideo { platform: OnlineVideoPlatform::YouTube, source_url, .. } = &song.origin else {
            return None;
        };
        let video = parse_online_url(source_url).ok()?;
        if video.platform != OnlineVideoPlatform::YouTube {
            return None;
        }
        let mut cmd = command(&video)?;
        cmd.args(["--dump-single-json", "--", &video.canonical_url]);
        let output = run_command_with_timeout(&mut cmd, TIMEOUT).ok()?;
        if !output.status.success() {
            return None;
        }
        let json = std::str::from_utf8(&output.stdout).ok()?;
        // Reapply the same age/duration/live checks as the media importer.
        let checked = parse_yt_dlp_metadata_json(&video, json).ok()?;
        if checked.is_live || checked.duration_secs <= 0.0 {
            return None;
        }
        let metadata: Value = serde_json::from_str(json).ok()?;
        if metadata.get("id").and_then(Value::as_str) != Some(video.video_id.as_str()) {
            return None;
        }
        let (manual, automatic) = select_tracks(&metadata);
        let vocal_credits = metadata.get("description").and_then(Value::as_str).map(extract_vocal_credits).unwrap_or_default();
        let track_title = extract_track_title(&metadata);
        Some(Self { video, duration: checked.duration_secs, manual, automatic, vocal_credits, track_title })
    }

    pub(crate) fn download_payload(&self, cache: &CacheDir, automatic: bool) -> Option<Value> {
        let language = (if automatic { &self.automatic } else { &self.manual }).as_deref()?;
        let timed = self.download_timed(cache, automatic)?;
        Some(caption_payload(&timed, self.duration, language, automatic))
    }

    pub(crate) fn download_timed(&self, cache: &CacheDir, automatic: bool) -> Option<Vec<TimedCaptionLine>> {
        let language = (if automatic { &self.automatic } else { &self.manual }).as_deref()?;
        if !safe_language(language) {
            return None;
        }
        let temp = TempDirGuard::new_in(&cache.path, "captions").ok()?;
        let mut cmd = command(&self.video)?;
        if automatic {
            cmd.args(["--no-write-subs", "--write-auto-subs"]);
        } else {
            cmd.args(["--write-subs", "--no-write-auto-subs"]);
        }
        cmd.args(["--sub-format", "json3", "--sub-langs"])
            // yt-dlp uses regex for language selectors. The validated language
            // tag contains no metacharacters; anchor it to one exact track.
            .arg(format!("^{language}$"))
            .arg("-o").arg(temp.path().join("caption.%(ext)s"))
            .arg("--").arg(&self.video.canonical_url);
        let output = run_command_with_timeout(&mut cmd, TIMEOUT).ok()?;
        if !output.status.success() {
            return None;
        }
        let path = temp.path().join(format!("caption.{language}.json3"));
        let lines = read_caption_timed(&path)?;
        if automatic && sparse_automatic_captions(self.duration, &lines) {
            tracing::info!(language, lines = lines.len(), duration = self.duration,
                "Ignoring sparse automatic captions; checking actual vocals");
            return None;
        }
        tracing::info!(automatic, language, lines = lines.len(), "Using YouTube lyric captions");
        Some(lines)
    }
}

fn caption_payload(timed: &[TimedCaptionLine], duration: f64, language: &str, automatic: bool) -> Value {
    let lines: Vec<_> = timed.iter().map(|line| &line.text).collect();
    let all_words = timed.iter().all(|line| line.words.is_some());
    let data: Vec<_> = timed.iter().map(|line| {
        let mut value = serde_json::json!({"text": line.text, "start": line.start, "end": line.end});
        if let Some(words) = &line.words {
            value["words"] = serde_json::json!(words.iter().map(|w| serde_json::json!({
                "word": w.word, "start": w.start, "end": w.end,
            })).collect::<Vec<_>>());
        }
        value
    }).collect();
    serde_json::json!({
        "lines": lines,
        "lyrics_provider": if automatic { "youtube_auto" } else { "youtube_manual" },
        "timed_lyrics": {
            "format": if all_words { "youtube_cc" } else { "youtube_cc_lines" },
            "duration": duration,
            "language_hint": base_language(language),
            "data": data,
        },
    })
}

fn sparse_automatic_captions(duration: f64, lines: &[TimedCaptionLine]) -> bool {
    if duration >= 60.0 && lines.len() < 3 {
        return true;
    }
    if !duration.is_finite() || duration < 45.0 {
        return false;
    }
    let characters = lines.iter().map(|line| line.text.chars().filter(|c| c.is_alphanumeric()).count()).sum::<usize>();
    if characters as f64 >= duration * 0.65 {
        return false;
    }
    let mut intervals: Vec<_> = lines.iter()
        .filter(|line| line.start.is_finite() && line.end.is_finite() && line.end > line.start)
        .map(|line| (line.start.max(0.0), line.end.min(duration)))
        .collect();
    intervals.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut covered = 0.0;
    let mut previous_end: f64 = 0.0;
    for (start, end) in intervals {
        covered += (end - start.max(previous_end)).max(0.0);
        previous_end = previous_end.max(end);
    }
    // Four brief exclamations in a two-minute performance are usually an
    // incomplete ASR track, even though there are more than three cues.
    covered < duration * 0.25
}

pub(crate) fn sparse_cached_automatic_captions(value: &Value) -> bool {
    if value.get("lyrics_provider").and_then(Value::as_str) != Some("youtube_auto") {
        return false;
    }
    let Some(timing) = value.get("timed_lyrics") else { return false; };
    let Some(duration) = timing.get("duration").and_then(Value::as_f64) else { return false; };
    let Some(data) = timing.get("data").and_then(Value::as_array) else { return false; };
    let lines: Vec<_> = data.iter().filter_map(|line| Some(TimedCaptionLine {
        text: line.get("text")?.as_str()?.to_owned(),
        start: line.get("start")?.as_f64()?,
        end: line.get("end")?.as_f64()?,
        words: None,
    })).collect();
    lines.len() == data.len() && sparse_automatic_captions(duration, &lines)
}

fn read_caption_timed(path: &Path) -> Option<Vec<TimedCaptionLine>> {
    let metadata = fs::symlink_metadata(path).ok()?;
    if !metadata.is_file() || metadata.len() > MAX_CAPTION_BYTES {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    if bytes.len() as u64 > MAX_CAPTION_BYTES {
        return None;
    }
    parse_json3_timed(&serde_json::from_slice(&bytes).ok()?)
}

fn is_parenthetical_cue(inner: &str) -> bool {
    let trimmed = inner
        .trim_matches(|c: char| c.is_whitespace() || matches!(c, '♪' | '♫' | '\u{200b}' | '\u{feff}'));
    if trimmed.is_empty() || !trimmed.chars().any(char::is_alphanumeric) {
        return true;
    }
    let normalized = trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    const EXACT_CUES: &[&str] = &[
        // English
        "music",
        "music playing",
        "instrumental",
        "applause",
        "laughter",
        "laughing",
        "cheering",
        "cheers",
        "singing",
        "humming",
        "sighs",
        "sighing",
        "groans",
        "screaming",
        "silence",
        "inaudible",
        "speaking",
        "chattering",
        "bell rings",
        "intro",
        "outro",
        "interlude",
        "solo",
        "guitar solo",
        "piano solo",
        "drum solo",
        // Japanese
        "音楽",
        "拍手",
        "歓声",
        "笑い",
        "笑い声",
        "間奏",
        "前奏",
        "後奏",
        "イントロ",
        "アウトロ",
        "ギター",
        "ギターソロ",
        "ピアノ",
        "ピアノソロ",
        "ドラム",
        "演奏",
        "歌唱",
        "歌",
        "ハミング",
        "ため息",
        "叫び",
        "効果音",
        "無音",
        "せき",
        "咳",
        "くしゃみ",
        "音楽が流れる",
        "拍手が起きる",
        // Chinese
        "音乐",
        "音樂",
        "掌声",
        "掌聲",
        "笑声",
        "笑聲",
        "欢呼",
        "歡呼",
        "间奏",
        "間奏",
        "前奏",
        "尾奏",
        "伴奏",
        // Korean
        "음악",
        "박수",
        "웃음",
        "환호",
        "간주",
        "전주",
        "반주",
    ];
    if EXACT_CUES.contains(&normalized.as_str()) {
        return true;
    }
    if normalized.is_ascii()
        && normalized.split_whitespace().count() <= 4
        && (normalized.ends_with(" music")
            || normalized.ends_with(" playing")
            || normalized.ends_with(" solo")
            || normalized.ends_with(" applause")
            || normalized.ends_with(" laughter"))
    {
        return true;
    }
    false
}

fn clean_line(line: &str) -> Option<String> {
    let text = line.trim_matches(|c: char| c.is_whitespace() || matches!(c, '♪' | '♫' | '\u{200b}' | '\u{feff}'));
    // Standalone closed captions such as [Music] are not lyrics.
    // Parenthetical text often contains backing vocals or duet lines, so only
    // drop it when it looks like a stage or sound cue.
    if text.is_empty()
        || (text.starts_with('[') && text.ends_with(']'))
        || (text.starts_with('【') && text.ends_with('】'))
        || !text.chars().any(char::is_alphanumeric)
    {
        return None;
    }
    if let Some(inner) = text.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
        && is_parenthetical_cue(inner)
    {
        return None;
    }
    if let Some(inner) = text.strip_prefix('（').and_then(|s| s.strip_suffix('）'))
        && is_parenthetical_cue(inner)
    {
        return None;
    }
    Some(text.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// JSON3 events contain pieces of text, not necessarily complete lyric lines.
/// Strip standalone sound cues, keep repeated lyrics at different times, and
/// collapse repeated/extended rolling caption events when their times overlap.
fn parse_event_words(
    segments: &[Value],
    start_ms: u64,
    end_ms: u64,
    line_text: &str,
) -> Option<Vec<TimedCaptionWord>> {
    let mut raw: Vec<(u64, String)> = Vec::new();
    let mut prev_offset: Option<u64> = None;
    for (idx, seg) in segments.iter().enumerate() {
        let utf8 = seg.get("utf8").and_then(Value::as_str)?;
        if utf8.is_empty() || utf8.contains('\n') {
            return None;
        }
        let offset = match seg.get("tOffsetMs").and_then(Value::as_u64) {
            Some(off) => off,
            None if idx == 0 => 0,
            None => return None,
        };
        if prev_offset.is_some_and(|prev| offset < prev) {
            return None;
        }
        prev_offset = Some(offset);
        raw.push((offset, utf8.to_owned()));
    }
    if raw.len() < 2 {
        return None;
    }
    let first_offset = raw[0].0;
    if !raw.iter().any(|(off, _)| *off != first_offset) {
        return None;
    }
    let joined: String = raw.iter().map(|(_, text)| text.as_str()).collect();
    let cleaned_joined = clean_line(&joined)?;
    if !cleaned_joined.eq_ignore_ascii_case(line_text) {
        return None;
    }
    let mut words = Vec::with_capacity(raw.len());
    for (idx, (offset, text)) in raw.iter().enumerate() {
        let w_start_ms = start_ms.saturating_add(*offset);
        let w_end_ms = raw
            .get(idx + 1)
            .map(|(next_off, _)| start_ms.saturating_add(*next_off))
            .unwrap_or(end_ms);
        if w_end_ms <= w_start_ms {
            return None;
        }
        let word = text.trim();
        if word.is_empty() {
            if let Some(last) = words.last_mut() {
                let last_word: &mut TimedCaptionWord = last;
                last_word.end = w_end_ms as f64 / 1000.0;
            }
            continue;
        }
        words.push(TimedCaptionWord {
            word: if text.ends_with(' ') && idx + 1 < raw.len() {
                format!("{word} ")
            } else {
                word.to_owned()
            },
            start: w_start_ms as f64 / 1000.0,
            end: w_end_ms as f64 / 1000.0,
        });
    }
    (words.len() >= 2).then_some(words)
}

fn parse_json3_timed(value: &Value) -> Option<Vec<TimedCaptionLine>> {
    let mut lines: Vec<(String, u64, u64, Option<Vec<TimedCaptionWord>>)> = Vec::new();
    for event in value.get("events")?.as_array()? {
        let Some(segments) = event.get("segs").and_then(Value::as_array) else { continue; };
        let Some(start) = event.get("tStartMs").and_then(Value::as_u64) else { continue; };
        let end = start.saturating_add(event.get("dDurationMs").and_then(Value::as_u64).unwrap_or(0));
        let text: String = segments.iter().filter_map(|segment| segment.get("utf8").and_then(Value::as_str)).collect();
        let cleaned_lines: Vec<String> = text.lines().filter_map(clean_line).collect();
        let mut event_words = if cleaned_lines.len() == 1 {
            parse_event_words(segments, start, end, &cleaned_lines[0])
        } else {
            None
        };
        for (line_idx, line) in cleaned_lines.into_iter().enumerate() {
            if let Some((previous, last_start, last_end, last_words)) = lines.last_mut()
                && start < *last_end
                && start >= *last_start
            {
                if previous.as_str() == line.as_str() || previous.starts_with(line.as_str()) {
                    *last_end = (*last_end).max(end);
                    *last_words = None;
                    continue;
                }
                if line.starts_with(previous.as_str()) {
                    *previous = line;
                    *last_end = (*last_end).max(end);
                    *last_words = None;
                    continue;
                }
            }
            let words = if line_idx == 0 { event_words.take() } else { None };
            lines.push((line, start, end, words));
        }
    }
    for i in 0..lines.len() {
        if lines[i].2 <= lines[i].1
            && let Some((_, next_start, _, _)) = lines.get(i + 1)
            && *next_start > lines[i].1
        {
            lines[i].2 = *next_start;
        }
    }
    let result: Vec<TimedCaptionLine> = lines
        .into_iter()
        .map(|(text, start, end, words)| TimedCaptionLine {
            text,
            start: start as f64 / 1000.0,
            end: end as f64 / 1000.0,
            words,
        })
        .collect();
    // Sparse/empty CC frequently consists of an intro or a music label. Let
    // the next lyric source handle those rather than suppressing transcription.
    if result.len() < 2 || result.iter().map(|line| line.text.chars().count()).sum::<usize>() < 12 {
        return None;
    }
    Some(result)
}

#[cfg(test)]
fn parse_json3(value: &Value) -> Option<Vec<String>> {
    Some(parse_json3_timed(value)?.into_iter().map(|line| line.text).collect())
}

#[cfg(test)]
mod online_search_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn choose_original_language_and_exclude_translated_tracks() {
        let original = json!([{"ext":"json3", "url":"https://www.youtube.com/api/timedtext?lang=ja"}]);
        let translated = json!([{"ext":"json3", "url":"https://www.youtube.com/api/timedtext?lang=ja&tlang=en"}]);
        let metadata = json!({
            "language":"en",
            "subtitles":{"ja":original.clone(),"en":translated.clone(),"live_chat":original.clone()},
            "automatic_captions":{"ja-orig":original,"en":translated}
        });
        assert_eq!(select_tracks(&metadata), (Some("ja".into()), Some("ja-orig".into())));
    }

    #[test]
    fn parse_captions_and_keep_later_repetitions() {
        let captions = json!({"events":[
            {"tStartMs":0,"dDurationMs":1000,"segs":[{"utf8":"[Music]"}]},
            {"tStartMs":1000,"dDurationMs":2000,"segs":[{"utf8":"A sample "},{"utf8":"line"}]},
            {"tStartMs":1500,"dDurationMs":2000,"segs":[{"utf8":"A sample line extended"}]},
            {"tStartMs":5000,"dDurationMs":1000,"segs":[{"utf8":"A sample line extended"}]}
        ]});
        assert_eq!(parse_json3(&captions).unwrap(), vec!["A sample line extended", "A sample line extended"]);
        assert!(parse_json3(&json!({"events":[]})).is_none());
    }

    #[test]
    fn parse_captions_timed_preserves_seconds_and_merges_rolling_events() {
        let captions = json!({"events":[
            {"tStartMs":1000,"dDurationMs":2000,"segs":[{"utf8":"A sample "},{"utf8":"line"}]},
            {"tStartMs":1500,"dDurationMs":2000,"segs":[{"utf8":"A sample line extended"}]},
            {"tStartMs":5000,"dDurationMs":0,"segs":[{"utf8":"Next timed lyric line"}]},
            {"tStartMs":8000,"dDurationMs":1500,"segs":[{"utf8":"Final timed lyric line"}]}
        ]});
        let timed = parse_json3_timed(&captions).unwrap();
        assert_eq!(timed.len(), 3);
        assert_eq!(timed[0].text, "A sample line extended");
        assert!((timed[0].start - 1.0).abs() < 1e-6);
        assert!((timed[0].end - 3.5).abs() < 1e-6);
        assert!((timed[1].start - 5.0).abs() < 1e-6);
        assert!((timed[1].end - 8.0).abs() < 1e-6);
        assert!((timed[2].start - 8.0).abs() < 1e-6);
        assert!((timed[2].end - 9.5).abs() < 1e-6);
        assert!(timed[0].words.is_none());
        assert!(timed[1].words.is_none());
    }

    #[test]
    fn parse_captions_timed_extracts_word_offsets_when_present() {
        let captions = json!({"events":[
            {"tStartMs":1000,"dDurationMs":2000,"segs":[
                {"utf8":"Hello ","tOffsetMs":0},
                {"utf8":"world","tOffsetMs":800}
            ]},
            {"tStartMs":4000,"dDurationMs":1500,"segs":[
                {"utf8":"Plain line event"}
            ]}
        ]});
        let timed = parse_json3_timed(&captions).unwrap();
        assert_eq!(timed.len(), 2);
        let words = timed[0].words.as_ref().unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "Hello ");
        assert!((words[0].start - 1.0).abs() < 1e-6);
        assert!((words[0].end - 1.8).abs() < 1e-6);
        assert_eq!(words[1].word, "world");
        assert!((words[1].start - 1.8).abs() < 1e-6);
        assert!((words[1].end - 3.0).abs() < 1e-6);
        assert!(timed[1].words.is_none());
        let payload = caption_payload(&timed, 10.0, "en-orig", true);
        assert_eq!(payload["timed_lyrics"]["format"], "youtube_cc_lines");
        assert_eq!(payload["timed_lyrics"]["language_hint"], "en");
        assert_eq!(payload["timed_lyrics"]["data"][0]["words"][1]["start"], 1.8);
        assert!(payload["timed_lyrics"]["data"][1].get("words").is_none());
    }

    #[test]
    fn reject_auto_caption_contradicting_title_script() {
        let original = json!([{"ext":"json3", "url":"https://www.youtube.com/api/timedtext?lang=ko"}]);
        let ja_title_bad_ko = json!({
            "title": "TVアニメ「FX戦士くるみちゃん」スペシャルED「$・¥・€ 〜Death Hardcore Remix〜」",
            "automatic_captions": {"ko-orig": original.clone()}
        });
        assert_eq!(select_tracks(&ja_title_bad_ko), (None, None));

        let ja_title_good_ja = json!({
            "title": "TVアニメ「FX戦士くるみちゃん」スペシャルED",
            "automatic_captions": {"ja-orig": original.clone(), "ko-orig": original.clone()}
        });
        assert_eq!(select_tracks(&ja_title_good_ja), (None, Some("ja-orig".into())));

        let ko_title_bad_ja = json!({
            "title": "한국어 노래 공식 뮤직비디오",
            "automatic_captions": {"ja-orig": original}
        });
        assert_eq!(select_tracks(&ko_title_bad_ja), (None, None));
    }

    #[test]
    fn incorrect_auto_language_does_not_hide_manual_japanese_track() {
        let metadata = json!({
            "title": "TVアニメ「FX戦士くるみちゃん」スペシャルED",
            "language": "ko",
            "subtitles": {"ja": [{"ext":"json3", "url":"https://www.youtube.com/api/timedtext?lang=ja"}]},
            "automatic_captions": {"ko-orig": [{"ext":"json3", "url":"https://www.youtube.com/api/timedtext?lang=ko"}]}
        });
        assert_eq!(select_tracks(&metadata), (Some("ja".into()), None));
        assert_eq!(extract_vocal_credits("歌:福賀くるみ(CV:鈴木愛奈)\n作曲：早田仁知\n歌:福賀くるみ(CV:鈴木愛奈)"),
            ["福賀くるみ", "鈴木愛奈", "福賀くるみ(CV:鈴木愛奈)"]);
        let sparse = vec![TimedCaptionLine { text: "Oh".into(), start: 1.0, end: 2.0, words: None },
                          TimedCaptionLine { text: "Ah".into(), start: 7.0, end: 8.0, words: None }];
        assert!(sparse_automatic_captions(243.4, &sparse));
        let dense: Vec<_> = (0..13).map(|index| TimedCaptionLine {
            text: "An actual lyric line".into(), start: index as f64 * 5.0,
            end: index as f64 * 5.0 + 4.0, words: None,
        }).collect();
        assert!(!sparse_automatic_captions(90.0, &dense));
    }

    #[test]
    fn rejects_fragmentary_auto_caption_track_even_with_four_cues() {
        let data = json!([
            {"text":"Oh", "start":48.28, "end":50.28},
            {"text":"Oh", "start":63.96, "end":67.23},
            {"text":"ricca-san", "start":67.23, "end":69.68},
            {"text":"ah", "start":77.61, "end":79.64},
        ]);
        let value = json!({"lyrics_provider":"youtube_auto", "timed_lyrics":{"duration":119.0, "data":data}});
        assert!(sparse_cached_automatic_captions(&value));
        let mut manual = value;
        manual["lyrics_provider"] = json!("youtube_manual");
        assert!(!sparse_cached_automatic_captions(&manual));
    }

    #[test]
    fn keep_parenthetical_backing_lyrics_but_drop_sound_cues() {
        let captions = json!({"events":[
            {"tStartMs":0,"dDurationMs":1000,"segs":[{"utf8":"[Music]"}]},
            {"tStartMs":1000,"dDurationMs":1000,"segs":[{"utf8":"【拍手】"}]},
            {"tStartMs":2000,"dDurationMs":1000,"segs":[{"utf8":"(Music)"}]},
            {"tStartMs":3000,"dDurationMs":1000,"segs":[{"utf8":"(upbeat music)"}]},
            {"tStartMs":4000,"dDurationMs":1000,"segs":[{"utf8":"(音楽)"}]},
            {"tStartMs":5000,"dDurationMs":1000,"segs":[{"utf8":"(間奏)"}]},
            {"tStartMs":129940,"dDurationMs":2440,"segs":[{"utf8":"(何度だって感動が)"}]},
            {"tStartMs":132540,"dDurationMs":3070,"segs":[{"utf8":"(僕らの日々を灯したんだ)"}]},
            {"tStartMs":136000,"dDurationMs":2000,"segs":[{"utf8":"（君を待ってる）"}]},
            {"tStartMs":138500,"dDurationMs":1500,"segs":[{"utf8":"(Yeah, yeah)"}]}
        ]});
        let timed = parse_json3_timed(&captions).unwrap();
        let texts: Vec<&str> = timed.iter().map(|line| line.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![
                "(何度だって感動が)",
                "(僕らの日々を灯したんだ)",
                "（君を待ってる）",
                "(Yeah, yeah)",
            ]
        );
        assert!((timed[0].start - 129.94).abs() < 1e-6);
        assert!((timed[0].end - 132.38).abs() < 1e-6);
        assert!((timed[1].start - 132.54).abs() < 1e-6);
        assert!((timed[1].end - 135.61).abs() < 1e-6);
        assert!((timed[2].start - 136.0).abs() < 1e-6);
        assert!((timed[3].start - 138.5).abs() < 1e-6);
    }
}
