//! Parser for NetEase Cloud Music word-timed YRC lyrics into Nightingale's
//! internal `ParsedLrc` (`LrcSegment` + `LrcWord`) representation.
//!
//! Example YRC line:
//! `[12340,3420](12340,420,0)櫻(12760,310,0)の(13070,680,0)詩`
//!
//! Inline JSON metadata lines (`{"t":0,"c":[...]}`) and credit lines are
//! skipped cleanly.

use crate::lrc::{LrcSegment, LrcWord, ParsedLrc, is_credit_line};

fn parse_line_header(line: &str) -> Option<(f64, f64, &str)> {
    let trimmed = line.trim();
    if !trimmed.starts_with('[') {
        return None;
    }
    let close = trimmed.find(']')?;
    let header = &trimmed[1..close];
    let (start_str, dur_str) = header.split_once(',')?;
    let start_ms: f64 = start_str.trim().parse().ok()?;
    let dur_ms: f64 = dur_str.trim().parse().ok()?;
    if !start_ms.is_finite() || !dur_ms.is_finite() || start_ms < 0.0 || dur_ms < 0.0 {
        return None;
    }
    Some((start_ms / 1000.0, (start_ms + dur_ms) / 1000.0, &trimmed[close + 1..]))
}

fn parse_word_spans(mut rest: &str) -> Vec<LrcWord> {
    let mut words = Vec::new();
    while let Some(open) = rest.find('(') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find(')') else {
            break;
        };
        let meta = &rest[..close];
        rest = &rest[close + 1..];

        let next_open = rest.find('(').unwrap_or(rest.len());
        let token_text = &rest[..next_open];
        rest = &rest[next_open..];

        let mut parts = meta.split(',');
        let start_ms = parts.next().and_then(|s| s.trim().parse::<f64>().ok());
        let dur_ms = parts.next().and_then(|s| s.trim().parse::<f64>().ok());
        let (Some(start_ms), Some(dur_ms)) = (start_ms, dur_ms) else {
            continue;
        };
        if !start_ms.is_finite() || !dur_ms.is_finite() || start_ms < 0.0 || dur_ms < 0.0 {
            continue;
        }
        let text = token_text.trim();
        if text.is_empty() {
            continue;
        }
        let start = start_ms / 1000.0;
        let end = (start_ms + dur_ms).max(start_ms) / 1000.0;
        words.push(LrcWord {
            word: text.to_string(),
            start,
            end,
        });
    }
    words
}

/// Parse NetEase YRC text into `ParsedLrc` segments with word-level timing.
pub(crate) fn parse_yrc(text: &str) -> Result<ParsedLrc, String> {
    let mut segments = Vec::new();

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('{') {
            continue;
        }
        let Some((seg_start, seg_end, body)) = parse_line_header(trimmed) else {
            continue;
        };
        let words = parse_word_spans(body);
        if words.is_empty() {
            continue;
        }
        let full_text: String = words.iter().map(|w| w.word.as_str()).collect();
        if full_text.trim().is_empty() || is_credit_line(&full_text) {
            continue;
        }
        segments.push(LrcSegment {
            text: full_text,
            start: seg_start,
            end: seg_end.max(seg_start),
            words,
        });
    }

    if segments.is_empty() {
        return Err("No valid YRC timed lines found".to_string());
    }

    segments.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(ParsedLrc { segments })
}


fn format_lrc_ts(secs: f64) -> String {
    let clamped = secs.max(0.0);
    let mins = (clamped / 60.0).floor() as u32;
    let rem = clamped - f64::from(mins) * 60.0;
    format!("{mins:02}:{rem:05.2}")
}

/// Convert a parsed YRC into Enhanced LRC (`[mm:ss.xx]<mm:ss.xx>word ...`) text.
pub(crate) fn yrc_to_lrc(parsed: &ParsedLrc) -> String {
    let mut lines = Vec::with_capacity(parsed.segments.len());
    for seg in &parsed.segments {
        let mut line = format!("[{}]", format_lrc_ts(seg.start));
        for word in &seg.words {
            line.push('<');
            line.push_str(&format_lrc_ts(word.start));
            line.push('>');
            line.push_str(&word.word);
            line.push(' ');
        }
        lines.push(line.trim_end().to_string());
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_yrc_word_timings_and_skips_json_credits() {
        let sample = r#"{"t":0,"c":[{"tx":"作词: テスト"}]}
[1000,1000](1000,500,0)作词：(1500,500,0)测试
[12340,3420](12340,420,0)櫻(12760,310,0)の(13070,680,0)詩
[16000,2000](16000,1000,0)Hello (17000,1000,0)world"#;

        let parsed = parse_yrc(sample);
        assert!(parsed.is_ok());
        if let Ok(p) = parsed {
            assert_eq!(p.segments.len(), 2);
            assert_eq!(p.segments[0].text, "櫻の詩");
            assert_eq!(p.segments[0].words.len(), 3);
            assert!((p.segments[0].words[0].start - 12.34).abs() < 1e-6);
            assert!((p.segments[0].words[0].end - 12.76).abs() < 1e-6);
            assert_eq!(p.segments[1].words.len(), 2);
            assert_eq!(p.segments[1].words[1].word, "world");
        }
    }

    #[test]
    fn rejects_empty_or_non_yrc_input() {
        assert!(parse_yrc(r#"{"t":0,"c":[]}"#).is_err());
        assert!(parse_yrc("[00:10.00]Standard LRC").is_err());
    }
}
