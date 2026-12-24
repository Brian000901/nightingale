//! Restricted remote administration: only application-level settings are
//! writable. Paths, credentials, executable overrides and host window state
//! never cross the desktop LAN boundary through this API.
use super::{ApiError, CmdResult, EventEmitter, SongTarget, deserialize, serde_err};
use app_core::AppConfig;
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Mutex;

pub(super) static SETTINGS_LOCK: Mutex<()> = Mutex::new(());

pub(super) fn settings(config: &AppConfig) -> Value {
    json!({
        "master_volume": config.master_volume.unwrap_or(1.0),
        "mic_monitor_gain": config.mic_monitor_gain(),
        "mic_latency_compensation_sec": config.mic_latency_compensation_sec(),
        "separator": config.separator(),
        "asr_engine": config.asr_engine(),
        "align_backend": config.align_backend(),
        "vocal_detection_threshold_pct": config.vocal_detection_threshold_pct(),
        "auto_analyze": config.auto_analyze(),
        "auto_continue_queue": config.auto_continue_queue.unwrap_or(true),
        "auto_continue_delay_secs": config.auto_continue_delay_secs(),
        "background_fit": config.background_fit.unwrap_or_default(),
        "lyrics_vertical_position": config.lyrics_vertical_position.as_deref().unwrap_or("bottom"),
        "lyrics_horizontal_position": config.lyrics_horizontal_position.as_deref().unwrap_or("center"),
        "lyrics_romanize_ja": config.lyrics_romanize_ja.unwrap_or(true),
        "lyrics_romanize_zh": config.lyrics_romanize_zh.unwrap_or(false),
        "lyrics_romanize_yue": config.lyrics_romanize_yue.unwrap_or(false),
        "lyrics_romanize_ko": config.lyrics_romanize_ko.unwrap_or(false),
        "lyrics_chinese_script": config.lyrics_chinese_script.unwrap_or_default(),
    })
}

fn valid(key: &str, value: &Value) -> bool {
    match key {
        "master_volume" => number(value, 0.0, 1.0),
        "mic_monitor_gain" => number(value, 0.0, 2.0),
        "mic_latency_compensation_sec" => number(value, 0.0, 0.5),
        "vocal_detection_threshold_pct" => number(value, 0.0, 0.6),
        "auto_analyze" | "auto_continue_queue" => value.is_boolean(),
        "auto_continue_delay_secs" => value.as_u64().is_some_and(|seconds| (1..=60).contains(&seconds)),
        "separator" => choice(value, &["anvuew", "demucs"]),
        "align_backend" => choice(value, &["wav2vec2", "ctc", "whisperx", "qwen", "wav2vec2_bert_2pass"]),
        "background_fit" => choice(value, &["contain", "cover", "fill"]),
        "lyrics_vertical_position" => choice(value, &["bottom", "center", "top"]),
        "lyrics_horizontal_position" => choice(value, &["left", "center", "right"]),
        "lyrics_romanize_ja" | "lyrics_romanize_zh" | "lyrics_romanize_yue" | "lyrics_romanize_ko" => value.is_boolean(),
        "lyrics_chinese_script" => choice(value, &["original", "traditional", "simplified"]),
        _ => false,
    }
}
fn number(value: &Value, min: f64, max: f64) -> bool {
    value.as_f64().is_some_and(|v| (min..=max).contains(&v))
}
fn choice(value: &Value, choices: &[&str]) -> bool {
    value.as_str().is_some_and(|v| choices.contains(&v))
}
pub(super) fn patch(events: EventEmitter, payload: Value) -> CmdResult {
    #[derive(Deserialize)]
    struct Args { patch: serde_json::Map<String, Value> }
    let args: Args = deserialize(payload)?;
    if args.patch.is_empty() || args.patch.iter().any(|(key, value)| !valid(key, value)) {
        return Err(ApiError::bad_request("Invalid or host-only setting"));
    }
    // Read the latest config for every patch, instead of writing a client's
    // stale full config (especially important with multiple admin devices).
    let _guard = SETTINGS_LOCK.lock().map_err(|_| ApiError::internal("Settings unavailable"))?;
    let current = AppConfig::load();
    let mut value = serde_json::to_value(&current).map_err(serde_err)?;
    for (key, field) in args.patch {
        value[&key] = field;
    }
    let config: AppConfig = serde_json::from_value(value).map_err(serde_err)?;
    config.save();
    events.0.set_monitor_gain(config.mic_monitor_gain());
    if config.auto_analyze() && !current.auto_analyze() {
        let _ = app_core::enqueue(SongTarget::Filter {
            filters: Box::new(app_core::LibraryMenuFilters::default()),
        });
    }
    events.emit("remote-admin-settings-changed", &());
    Ok(settings(&config))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn settings_allowlist_rejects_host_paths_and_invalid_values() {
        assert!(valid("separator", &json!("demucs")));
        assert!(valid("separator", &json!("anvuew")));
        assert!(!valid("separator", &json!("karaoke")));
        assert!(!valid("overlap", &json!(2)));
        assert!(valid("master_volume", &json!(0.5)));
        assert_eq!(settings(&AppConfig::default())["asr_engine"], json!("qwen"));
        for key in ["asr_engine", "whisper_model", "beam_size", "batch_size"] {
            assert!(!valid(key, &json!("whisper")));
            assert!(!valid(key, &json!(8)));
        }
        assert!(valid("auto_analyze", &json!(true)));
        assert_eq!(settings(&AppConfig::default())["auto_continue_delay_secs"], json!(5));
        for seconds in [1, 5, 10, 60] {
            assert!(valid("auto_continue_delay_secs", &json!(seconds)));
        }
        for invalid in [json!(0), json!(61), json!(-1), json!(5.5), json!("5")] {
            assert!(!valid("auto_continue_delay_secs", &invalid));
        }
        let mut legacy = serde_json::to_value(AppConfig::default()).unwrap();
        legacy.as_object_mut().unwrap().remove("auto_continue_delay_secs");
        let legacy: AppConfig = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy.auto_continue_delay_secs(), 5);
        let defaults = settings(&AppConfig::default());
        assert_eq!(defaults["align_backend"], json!("wav2vec2"));
        assert_eq!(defaults["lyrics_romanize_ja"], json!(true));
        for key in ["lyrics_romanize_zh", "lyrics_romanize_yue", "lyrics_romanize_ko"] {
            assert_eq!(defaults[key], json!(false));
            assert!(valid(key, &json!(true)));
            assert!(!valid(key, &json!("enabled")));
        }
        for backend in ["wav2vec2", "ctc", "whisperx", "qwen", "wav2vec2_bert_2pass"] {
            assert!(valid("align_backend", &json!(backend)));
        }
        assert!(!valid("align_backend", &json!("invalid")));
        for script in ["original", "traditional", "simplified"] {
            assert!(valid("lyrics_chinese_script", &json!(script)));
            let mut config = serde_json::to_value(AppConfig::default()).unwrap();
            config["lyrics_chinese_script"] = json!(script);
            let config: AppConfig = serde_json::from_value(config).unwrap();
            assert_eq!(settings(&config)["lyrics_chinese_script"], json!(script));
        }
        assert_eq!(settings(&AppConfig::default())["lyrics_chinese_script"], json!("traditional"));
        assert!(!valid("lyrics_chinese_script", &json!("invalid")));
        for fit in ["contain", "cover", "fill"] {
            assert!(valid("background_fit", &json!(fit)));
            let mut config = serde_json::to_value(AppConfig::default()).unwrap();
            config["background_fit"] = json!(fit);
            let config: AppConfig = serde_json::from_value(config).unwrap();
            assert_eq!(settings(&config)["background_fit"], json!(fit));
        }
        assert_eq!(settings(&AppConfig::default())["background_fit"], json!("cover"));
        assert!(!valid("background_fit", &json!("none")));
        assert!(!valid("background_fit", &json!(null)));
        for key in ["data_path", "cache_paths", "library_sources", "tool_paths", "desktop_window", "admin_password"] {
            assert!(!valid(key, &json!("anything")));
        }
        assert!(!valid("master_volume", &json!(42)));
        assert!(!valid("separator", &json!("arbitrary")));
        assert!(!valid("auto_analyze", &json!("true")));
    }
}
