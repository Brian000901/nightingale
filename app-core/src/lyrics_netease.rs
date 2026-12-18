//! Unauthenticated NetEase Cloud Music (`music.163.com`) lyrics provider.
//!
//! Uses ONLY NetEase's public unauthenticated legacy `/api` endpoints:
//! - Search: `POST https://music.163.com/api/search/get/web`
//! - Lyric:  `GET  https://music.163.com/api/song/lyric?id=<id>&lv=-1&kv=-1&tv=-1&yv=-1`
//!
//! No account, cookies (`MUSIC_U`), or credential bypass is used or supported.
//! Includes strict timeouts, response validation, an in-memory rate limiter,
//! and a transient in-memory circuit breaker on `-460` / `403` / `429` (with
//! strictly no negative caching on disk).

use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::Value;

const NETEASE_SEARCH_URL: &str = "https://music.163.com/api/search/get/web";
const NETEASE_LYRIC_URL: &str = "https://music.163.com/api/song/lyric";
const NETEASE_USER_AGENT: &str = "Nightingale/1.5 (unauthenticated lyrics lookup)";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(6);
const MIN_REQUEST_INTERVAL: Duration = Duration::from_millis(900);
const CIRCUIT_BREAKER_COOLDOWN: Duration = Duration::from_secs(15 * 60);

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NetEaseSongHit {
    pub id: u64,
    pub track_name: String,
    pub artist_name: String,
    pub album_name: String,
    pub duration_secs: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NetEaseLyricResult {
    pub synced_lrc: Option<String>,
    pub yrc_lyrics: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NetEaseError {
    RateLimited,
    Timeout,
    HttpStatus(u16),
    InvalidResponse(String),
    CircuitOpen,
    NoLyrics,
}

struct NetEaseLimiterState {
    last_request: Option<Instant>,
    circuit_open_until: Option<Instant>,
}

static LIMITER: Mutex<NetEaseLimiterState> = Mutex::new(NetEaseLimiterState {
    last_request: None,
    circuit_open_until: None,
});

fn check_circuit_and_pace() -> Result<(), NetEaseError> {
    let now = Instant::now();
    let sleep_for = {
        let mut guard = LIMITER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(until) = guard.circuit_open_until {
            if now < until {
                return Err(NetEaseError::CircuitOpen);
            }
            guard.circuit_open_until = None;
        }
        let wait = guard
            .last_request
            .and_then(|prev| MIN_REQUEST_INTERVAL.checked_sub(now.saturating_duration_since(prev)));
        guard.last_request = Some(now + wait.unwrap_or(Duration::ZERO));
        wait
    };
    if let Some(dur) = sleep_for {
        std::thread::sleep(dur);
    }
    Ok(())
}

fn trip_circuit_breaker() {
    let mut guard = LIMITER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.circuit_open_until = Some(Instant::now() + CIRCUIT_BREAKER_COOLDOWN);
}


/// Search NetEase unauthenticated endpoints and fetch lyrics for the best
/// matching non-cover candidate within a reasonable duration window.
pub(crate) fn search_and_fetch_best_netease(
    title: &str,
    artist: &str,
    duration_secs: f64,
    allow_cover: bool,
) -> Result<Option<(NetEaseSongHit, NetEaseLyricResult)>, NetEaseError> {
    let query = if artist.trim().is_empty() {
        title.trim().to_string()
    } else {
        format!("{} {}", title.trim(), artist.trim())
    };
    let hits = search_netease(&query)?;
    let best = hits.into_iter().find(|hit| {
        if !allow_cover
            && crate::lyrics::is_cover_version(&hit.track_name, &hit.artist_name, &hit.album_name)
        {
            return false;
        }
        if duration_secs.is_finite() && duration_secs > 0.0 && hit.duration_secs > 0.0 {
            (hit.duration_secs - duration_secs).abs() <= 15.0
        } else {
            true
        }
    });
    let Some(hit) = best else {
        return Ok(None);
    };
    match fetch_netease_lyric(hit.id) {
        Ok(lyric) => Ok(Some((hit, lyric))),
        Err(NetEaseError::NoLyrics) => Ok(None),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn reset_circuit_breaker_for_test() {
    let mut guard = LIMITER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.last_request = None;
    guard.circuit_open_until = None;
}

/// Validate and parse a NetEase `/api/search/get/web` JSON response.
pub(crate) fn parse_netease_search_response(body: &str) -> Result<Vec<NetEaseSongHit>, NetEaseError> {
    let root: Value = serde_json::from_str(body)
        .map_err(|e| NetEaseError::InvalidResponse(format!("malformed json: {e}")))?;
    let Some(obj) = root.as_object() else {
        return Err(NetEaseError::InvalidResponse("root is not an object".to_string()));
    };
    let code = obj.get("code").and_then(Value::as_i64).unwrap_or(0);
    if code == -460 || code == 405 || code == 429 {
        return Err(NetEaseError::RateLimited);
    }
    if code != 200 {
        return Err(NetEaseError::InvalidResponse(format!("unexpected code {code}")));
    }

    let Some(songs) = obj
        .get("result")
        .and_then(Value::as_object)
        .and_then(|r| r.get("songs"))
        .and_then(Value::as_array)
    else {
        return Ok(Vec::new());
    };

    let mut hits = Vec::with_capacity(songs.len());
    for song in songs {
        let Some(id) = song.get("id").and_then(Value::as_u64) else {
            continue;
        };
        let track_name = song
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if track_name.is_empty() {
            continue;
        }
        let artists_arr = song
            .get("artists")
            .or_else(|| song.get("ar"))
            .and_then(Value::as_array);
        let artist_name = artists_arr
            .map(|arr| {
                arr.iter()
                    .filter_map(|a| a.get("name").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" / ")
            })
            .unwrap_or_default();
        let album_name = song
            .get("album")
            .or_else(|| song.get("al"))
            .and_then(|al| al.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let duration_ms = song
            .get("duration")
            .or_else(|| song.get("dt"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let duration_secs = if duration_ms.is_finite() && duration_ms > 0.0 {
            duration_ms / 1000.0
        } else {
            0.0
        };
        hits.push(NetEaseSongHit {
            id,
            track_name,
            artist_name,
            album_name,
            duration_secs,
        });
    }
    Ok(hits)
}

/// Validate and parse a NetEase `/api/song/lyric` JSON response.
pub(crate) fn parse_netease_lyric_response(body: &str) -> Result<NetEaseLyricResult, NetEaseError> {
    let root: Value = serde_json::from_str(body)
        .map_err(|e| NetEaseError::InvalidResponse(format!("malformed json: {e}")))?;
    let Some(obj) = root.as_object() else {
        return Err(NetEaseError::InvalidResponse("root is not an object".to_string()));
    };
    let code = obj.get("code").and_then(Value::as_i64).unwrap_or(200);
    if code == -460 || code == 405 || code == 429 {
        return Err(NetEaseError::RateLimited);
    }
    if code != 200 {
        return Err(NetEaseError::InvalidResponse(format!("unexpected code {code}")));
    }
    if obj.get("nolyric").and_then(Value::as_bool).unwrap_or(false)
        || obj
            .get("uncollected")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    {
        return Err(NetEaseError::NoLyrics);
    }

    let raw_lrc = obj
        .get("lrc")
        .and_then(|v| v.get("lyric"))
        .and_then(Value::as_str)
        .map(crate::lrc::clean_lrc_text_credits)
        .filter(|s| !s.trim().is_empty());

    let raw_yrc = obj
        .get("yrc")
        .and_then(|v| v.get("lyric"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    if raw_lrc.is_none() && raw_yrc.is_none() {
        return Err(NetEaseError::NoLyrics);
    }

    Ok(NetEaseLyricResult {
        synced_lrc: raw_lrc,
        yrc_lyrics: raw_yrc,
    })
}

fn build_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(REQUEST_TIMEOUT))
        .http_status_as_error(false)
        .build();
    config.into()
}

/// Search NetEase using an injectable transport function (used for unit tests
/// and wrapped by `search_netease`).
pub(crate) fn search_netease_with_transport<F>(
    query: &str,
    transport: F,
) -> Result<Vec<NetEaseSongHit>, NetEaseError>
where
    F: FnOnce(&str) -> Result<(u16, String), NetEaseError>,
{
    let q = query.trim();
    if q.is_empty() {
        return Ok(Vec::new());
    }
    let (status, body) = transport(q)?;
    if status == 403 || status == 405 || status == 429 {
        return Err(NetEaseError::RateLimited);
    }
    if status != 200 {
        return Err(NetEaseError::HttpStatus(status));
    }
    parse_netease_search_response(&body)
}

/// Fetch lyrics for a NetEase song ID using an injectable transport function.
pub(crate) fn fetch_netease_lyric_with_transport<F>(
    song_id: u64,
    transport: F,
) -> Result<NetEaseLyricResult, NetEaseError>
where
    F: FnOnce(u64) -> Result<(u16, String), NetEaseError>,
{
    let (status, body) = transport(song_id)?;
    if status == 403 || status == 405 || status == 429 {
        return Err(NetEaseError::RateLimited);
    }
    if status != 200 {
        return Err(NetEaseError::HttpStatus(status));
    }
    parse_netease_lyric_response(&body)
}

/// Live unauthenticated NetEase song search with rate limiting and circuit breaker.
pub(crate) fn search_netease(query: &str) -> Result<Vec<NetEaseSongHit>, NetEaseError> {
    check_circuit_and_pace()?;
    let res = search_netease_with_transport(query, |q| {
        let agent = build_agent();
        let response = agent
            .post(NETEASE_SEARCH_URL)
            .header("User-Agent", NETEASE_USER_AGENT)
            .send_form([("s", q), ("type", "1"), ("limit", "8"), ("offset", "0")]);
        match response {
            Ok(mut resp) => {
                let status = resp.status().as_u16();
                let body = resp
                    .body_mut()
                    .read_to_string()
                    .map_err(|e| NetEaseError::InvalidResponse(e.to_string()))?;
                Ok((status, body))
            }
            Err(ureq::Error::Timeout(_)) => Err(NetEaseError::Timeout),
            Err(e) => Err(NetEaseError::InvalidResponse(e.to_string())),
        }
    });
    if matches!(res, Err(NetEaseError::RateLimited)) {
        trip_circuit_breaker();
    }
    res
}

/// Live unauthenticated NetEase lyric fetch with rate limiting and circuit breaker.
pub(crate) fn fetch_netease_lyric(song_id: u64) -> Result<NetEaseLyricResult, NetEaseError> {
    check_circuit_and_pace()?;
    let res = fetch_netease_lyric_with_transport(song_id, |id| {
        let agent = build_agent();
        let url = format!("{NETEASE_LYRIC_URL}?id={id}&lv=-1&kv=-1&tv=-1&yv=-1");
        let response = agent
            .get(&url)
            .header("User-Agent", NETEASE_USER_AGENT)
            .call();
        match response {
            Ok(mut resp) => {
                let status = resp.status().as_u16();
                let body = resp
                    .body_mut()
                    .read_to_string()
                    .map_err(|e| NetEaseError::InvalidResponse(e.to_string()))?;
                Ok((status, body))
            }
            Err(ureq::Error::Timeout(_)) => Err(NetEaseError::Timeout),
            Err(e) => Err(NetEaseError::InvalidResponse(e.to_string())),
        }
    });
    if matches!(res, Err(NetEaseError::RateLimited)) {
        trip_circuit_breaker();
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_search_and_lyric_responses() {
        let search_json = r#"{
            "code": 200,
            "result": {
                "songs": [
                    {
                        "id": 186016,
                        "name": "晴天",
                        "artists": [{"name": "周杰伦"}],
                        "album": {"name": "叶惠美"},
                        "duration": 269000
                    }
                ]
            }
        }"#;
        let hits = search_netease_with_transport("晴天 周杰伦", |_| {
            Ok((200, search_json.to_string()))
        });
        assert!(hits.is_ok());
        if let Ok(list) = hits {
            assert_eq!(list.len(), 1);
            assert_eq!(list[0].id, 186016);
            assert_eq!(list[0].track_name, "晴天");
            assert_eq!(list[0].artist_name, "周杰伦");
            assert_eq!(list[0].album_name, "叶惠美");
            assert!((list[0].duration_secs - 269.0).abs() < 1e-6);
        }

        let lyric_json = r#"{
            "code": 200,
            "lrc": {
                "lyric": "{\"t\":0,\"c\":[{\"tx\":\"作词: 周杰伦\"}]}\n[00:00.00]作词：周杰伦\n[00:28.50]故事的小黄花"
            }
        }"#;
        let lyric = fetch_netease_lyric_with_transport(186016, |_| {
            Ok((200, lyric_json.to_string()))
        });
        assert!(lyric.is_ok());
        if let Ok(res) = lyric {
            let lrc = res.synced_lrc.unwrap_or_default();
            assert!(!lrc.contains("作词"));
            assert!(lrc.contains("[00:28.50]故事的小黄花"));
        }
    }

    #[test]
    fn validates_errors_timeouts_and_antibot_codes() {
        let antibot = r#"{"code": -460, "message": "Cheating"}"#;
        assert_eq!(
            parse_netease_search_response(antibot),
            Err(NetEaseError::RateLimited)
        );
        assert_eq!(
            parse_netease_lyric_response(r#"{"code": 200, "nolyric": true}"#),
            Err(NetEaseError::NoLyrics)
        );
        assert!(matches!(
            parse_netease_search_response("not json"),
            Err(NetEaseError::InvalidResponse(_))
        ));
        assert_eq!(
            search_netease_with_transport("test", |_| Err(NetEaseError::Timeout)),
            Err(NetEaseError::Timeout)
        );
        assert_eq!(
            search_netease_with_transport("test", |_| Ok((429, String::new()))),
            Err(NetEaseError::RateLimited)
        );
    }
}
