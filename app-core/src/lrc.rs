//! Parser for Standard LRC (line-level timestamps) and Enhanced LRC
//! (word-level timestamps) into the transcript segment shape used by playback.
//!
//! Standard:  `[00:12.00]First line of lyrics`
//! Enhanced:  `[00:12.00]<00:12.00>I <00:12.30>see <00:12.60>trees`
//!
//! Word-level lines produce one token per `<mm:ss.xx>` tag with exact timing.
//! Line-level lines produce a single token spanning the whole line, so the
//! renderer highlights the line as a unit.

use serde::Serialize;

/// Fallback duration (seconds) for the final segment, whose end cannot be
/// derived from a following line.
const LAST_SEGMENT_SECS: f64 = 4.0;

/// Prefixes that identify non-sung metadata / credit lines commonly embedded in
/// NetEase / QQ / LRCLIB synced lyrics.
const CREDIT_PREFIXES: &[&str] = &[
    "作词",
    "作詞",
    "作曲",
    "编曲",
    "編曲",
    "词",
    "詞",
    "曲",
    "演唱",
    "原唱",
    "翻唱",
    "制作人",
    "製作人",
    "监制",
    "監製",
    "混音",
    "母带",
    "母帶",
    "录音",
    "錄音",
    "和声",
    "和聲",
    "吉他",
    "贝斯",
    "貝斯",
    "鼓",
    "钢琴",
    "鋼琴",
    "弦乐",
    "弦樂",
    "统筹",
    "統籌",
    "企划",
    "企劃",
    "出品",
    "发行",
    "發行",
    "op",
    "sp",
    "lyrics by",
    "composed by",
    "arranged by",
    "produced by",
    "producer",
    "mixing",
    "mastering",
    "vocal",
    "vocals",
];

/// Returns `true` when a lyric line is a non-sung credit or NetEase JSON
/// metadata line (e.g. `作词 : 周杰伦`, `{"t":0,"c":[...]}`).
pub(crate) fn is_credit_line(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.starts_with('{') && trimmed.ends_with('}') && trimmed.contains("\"c\"") {
        return true;
    }
    let lowered = trimmed.to_lowercase();
    for prefix in CREDIT_PREFIXES {
        if let Some(rest) = lowered.strip_prefix(prefix) {
            let rest = rest.trim_start();
            if rest.starts_with(':')
                || rest.starts_with('：')
                || rest.starts_with('/')
                || rest.starts_with('-')
            {
                return true;
            }
        }
    }
    false
}

/// Remove leading and trailing non-sung credit lines while preserving interior
/// lyric lines (so a line in the middle of a song is not accidentally dropped).
/// Strip NetEase JSON lines and leading/trailing credit lines from raw LRC text.
pub(crate) fn clean_lrc_text_credits(raw: &str) -> String {
    let kept: Vec<&str> = raw
        .lines()
        .filter(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() || (trimmed.starts_with('{') && trimmed.ends_with('}')) {
                return false;
            }
            let (_, content, _) = split_line(trimmed);
            !content.trim().is_empty() && !is_credit_line(&content)
        })
        .collect();
    kept.join("\n")
}

pub(crate) fn clean_lrc_credits(lines: Vec<String>) -> Vec<String> {
    let mut start = 0;
    while start < lines.len() && is_credit_line(&lines[start]) {
        start += 1;
    }
    let mut end = lines.len();
    while end > start && is_credit_line(&lines[end - 1]) {
        end -= 1;
    }
    lines[start..end].to_vec()
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct LrcWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct LrcSegment {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub words: Vec<LrcWord>,
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedLrc {
    pub segments: Vec<LrcSegment>,
}

/// Intermediate per-timestamp entry before segment ends are resolved.
struct RawEntry {
    start: f64,
    text: String,
    /// `Some` when the line was enhanced (word tokens parsed from `<...>` tags).
    word_tokens: Option<Vec<(f64, String)>>,
}

/// Parse a fractional part expressed as decimal digits (e.g. `"45"` -> 0.45).
fn parse_fraction(frac: &str) -> Option<f64> {
    if frac.is_empty() {
        return Some(0.0);
    }
    if !frac.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n: f64 = frac.parse().ok()?;
    let denom = 10f64.powi(frac.len() as i32);
    Some(n / denom)
}

/// Parse a timestamp body like `mm:ss.xx`, `mm:ss`, `mm:ss.xxx` or `mm:ss:xx`
/// into seconds.
fn parse_timestamp(body: &str) -> Option<f64> {
    let body = body.trim();
    let first_colon = body.find(':')?;
    let minutes: f64 = body[..first_colon].trim().parse().ok()?;
    let rest = &body[first_colon + 1..];

    let seconds = if let Some(second_colon) = rest.find(':') {
        // `mm:ss:xx` colon-decimal form.
        let ss: f64 = rest[..second_colon].trim().parse().ok()?;
        ss + parse_fraction(rest[second_colon + 1..].trim())?
    } else {
        rest.trim().parse::<f64>().ok()?
    };

    Some(minutes * 60.0 + seconds)
}

/// Split enhanced-line content on `<mm:ss.xx>` tags into `(start, text)` tokens.
/// Text before the first tag (rare) is discarded, matching common LRC tooling.
fn parse_word_tokens(content: &str) -> Vec<(f64, String)> {
    let mut tokens: Vec<(f64, String)> = Vec::new();
    let mut cur_ts: Option<f64> = None;
    let mut cur_text = String::new();
    let mut i = 0;

    while i < content.len() {
        if content[i..].starts_with('<')
            && let Some(close_rel) = content[i..].find('>')
        {
            let inner = &content[i + 1..i + close_rel];
            if let Some(ts) = parse_timestamp(inner) {
                if let Some(prev_ts) = cur_ts {
                    let text = cur_text.trim().to_string();
                    if !text.is_empty() {
                        tokens.push((prev_ts, text));
                    }
                }
                cur_text.clear();
                cur_ts = Some(ts);
                i += close_rel + 1;
                continue;
            }
        }
        let Some(ch) = content[i..].chars().next() else {
            break;
        };
        cur_text.push(ch);
        i += ch.len_utf8();
    }

    if let Some(ts) = cur_ts {
        let text = cur_text.trim().to_string();
        if !text.is_empty() {
            tokens.push((ts, text));
        }
    }

    tokens
}

/// Extract leading `[...]` tags from a line, returning the parsed line-level
/// timestamps, the remaining content, and any `[offset:...]` in milliseconds.
fn split_line(line: &str) -> (Vec<f64>, String, Option<f64>) {
    let mut timestamps = Vec::new();
    let mut offset_ms = None;
    let mut rest = line.trim();

    while rest.starts_with('[') {
        let Some(close) = rest.find(']') else {
            break;
        };
        let inner = &rest[1..close];
        let after = rest[close + 1..].trim_start();

        // Timestamp tags begin with a digit; metadata tags (ar/ti/offset/...)
        // begin with a letter.
        if inner.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            if let Some(ts) = parse_timestamp(inner) {
                timestamps.push(ts);
            }
        } else if let Some(value) = inner.strip_prefix("offset:").or_else(|| {
            inner
                .split_once(':')
                .filter(|(k, _)| k.eq_ignore_ascii_case("offset"))
                .map(|(_, v)| v)
        }) {
            offset_ms = value.trim().parse::<f64>().ok();
        }

        rest = after;
    }

    (timestamps, rest.to_string(), offset_ms)
}

/// Parse LRC / Enhanced LRC text into ordered segments. Returns an error when
/// no timestamped lyric lines are found.
pub(crate) fn parse_lrc(text: &str) -> Result<ParsedLrc, String> {
    let mut entries: Vec<RawEntry> = Vec::new();
    // Timestamps on empty lines (e.g. a trailing `[mm:ss.xx]`) don't produce a
    // segment; they mark where the previous line's highlight should stop.
    let mut breaks: Vec<f64> = Vec::new();
    let mut offset_secs = 0.0;

    for raw_line in text.lines() {
        let trimmed_raw = raw_line.trim();
        if trimmed_raw.starts_with('{') && trimmed_raw.ends_with('}') {
            // NetEase sometimes embeds JSON credit objects directly in LRC text.
            continue;
        }
        let (timestamps, content, offset_ms) = split_line(raw_line);
        if let Some(ms) = offset_ms {
            offset_secs = ms / 1000.0;
        }
        if timestamps.is_empty() {
            continue;
        }
        if content.trim().is_empty() {
            for ts in &timestamps {
                breaks.push((ts + offset_secs).max(0.0));
            }
            continue;
        }

        let word_tokens = if content.contains('<') {
            let tokens = parse_word_tokens(&content);
            if tokens.is_empty() {
                None
            } else {
                Some(tokens)
            }
        } else {
            None
        };

        // Plain display text (word tags stripped) for the segment label.
        let display_text = match &word_tokens {
            Some(tokens) => tokens
                .iter()
                .map(|(_, w)| w.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            None => content.trim().to_string(),
        };

        for ts in timestamps {
            entries.push(RawEntry {
                start: (ts + offset_secs).max(0.0),
                text: display_text.clone(),
                word_tokens: word_tokens.clone(),
            });
        }
    }

    // Strip leading/trailing credit entries (e.g. 作词/作曲/Producer) while
    // keeping interior lyrics intact.
    let mut start_idx = 0;
    while start_idx < entries.len() && is_credit_line(&entries[start_idx].text) {
        start_idx += 1;
    }
    let mut end_idx = entries.len();
    while end_idx > start_idx && is_credit_line(&entries[end_idx - 1].text) {
        end_idx -= 1;
    }
    let mut entries = entries
        .into_iter()
        .skip(start_idx)
        .take(end_idx.saturating_sub(start_idx))
        .collect::<Vec<_>>();

    if entries.is_empty() {
        return Err("No timestamped lyric lines found in the provided LRC".to_string());
    }

    entries.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // A segment's highlight ends at the earliest boundary after its start: the
    // next line's start or an empty-timestamp marker, whichever comes first.
    let mut boundaries: Vec<f64> = entries.iter().map(|e| e.start).collect();
    boundaries.extend(breaks.iter().copied());
    boundaries.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut segments = Vec::with_capacity(entries.len());

    for entry in &entries {
        let seg_start = entry.start;
        let seg_end = boundaries
            .iter()
            .copied()
            .find(|&b| b > seg_start + 1e-6)
            .unwrap_or(seg_start + LAST_SEGMENT_SECS);

        let words = match &entry.word_tokens {
            Some(tokens) => {
                let mut words = Vec::with_capacity(tokens.len());
                for (i, (start, word)) in tokens.iter().enumerate() {
                    let start = (start + offset_secs).max(0.0);
                    let end = tokens
                        .get(i + 1)
                        .map(|(next, _)| (next + offset_secs).max(start))
                        .unwrap_or(seg_end.max(start));
                    words.push(LrcWord {
                        word: word.clone(),
                        start,
                        end,
                    });
                }
                words
            }
            None => vec![LrcWord {
                word: entry.text.clone(),
                start: seg_start,
                end: seg_end,
            }],
        };

        segments.push(LrcSegment {
            text: entry.text.clone(),
            start: seg_start,
            end: seg_end,
            words,
        });
    }

    Ok(ParsedLrc { segments })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_netease_json_and_leading_credits() {
        let lrc = r#"{"t":0,"c":[{"tx":"作词: "},{"tx":"方文山"}]}
[00:00.00]作词 : 方文山
[00:01.00]作曲 : 周杰伦
[00:12.00]天青色等烟雨
[00:16.00]而我在等你
[03:45.00]混音 : 某人
"#;
        let parsed = parse_lrc(lrc).expect("should parse lyrics");
        assert_eq!(parsed.segments.len(), 2);
        assert_eq!(parsed.segments[0].text, "天青色等烟雨");
        assert_eq!(parsed.segments[1].text, "而我在等你");
    }

    #[test]
    fn clean_lrc_credits_preserves_middle_lines() {
        let lines = vec![
            "Producer: Someone".to_string(),
            "First lyric line".to_string(),
            "Second lyric line".to_string(),
            "编曲：某人".to_string(),
        ];
        assert_eq!(
            clean_lrc_credits(lines),
            vec!["First lyric line", "Second lyric line"]
        );
    }
}
