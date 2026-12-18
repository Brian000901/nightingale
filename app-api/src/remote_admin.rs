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
        "whisper_model": config.whisper_model(),
        "beam_size": config.beam_size(),
        "batch_size": config.batch_size(),
        "vocal_detection_threshold_pct": config.vocal_detection_threshold_pct(),
        "auto_analyze": config.auto_analyze(),
        "auto_continue_queue": config.auto_continue_queue.unwrap_or(true),
        "background_fit": config.background_fit.unwrap_or_default(),
        "lyrics_vertical_position": config.lyrics_vertical_position.as_deref().unwrap_or("bottom"),
        "lyrics_horizontal_position": config.lyrics_horizontal_position.as_deref().unwrap_or("center"),
        "lyrics_romanization_mode": config.lyrics_romanization_mode.as_deref().unwrap_or("enabled"),
        "lyrics_chinese_script": config.lyrics_chinese_script.unwrap_or_default(),
    })
}

fn valid(key: &str, value: &Value) -> bool {
    match key {
        "master_volume" => number(value, 0.0, 1.0),
        "mic_monitor_gain" => number(value, 0.0, 2.0),
        "mic_latency_compensation_sec" => number(value, 0.0, 0.5),
        "vocal_detection_threshold_pct" => number(value, 0.0, 0.6),
        "beam_size" | "batch_size" => value.as_u64().is_some_and(|n| (1..=16).contains(&n)),
        "auto_analyze" | "auto_continue_queue" => value.is_boolean(),
        "separator" => choice(value, &["karaoke", "demucs"]),
        "asr_engine" => choice(value, &["whisper", "parakeet"]),
        "align_backend" => choice(value, &["whisperx", "ctc", "qwen", "wav2vec2_bert_2pass"]),
        "whisper_model" => choice(value, &["large-v3", "large-v3-turbo", "medium", "small", "base", "tiny"]),
        "background_fit" => choice(value, &["contain", "cover", "fill"]),
        "lyrics_vertical_position" => choice(value, &["bottom", "center", "top"]),
        "lyrics_horizontal_position" => choice(value, &["left", "center", "right"]),
        "lyrics_romanization_mode" => choice(value, &["enabled", "disabled"]),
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
        assert!(valid("master_volume", &json!(0.5)));
        assert!(valid("whisper_model", &json!("small")));
        assert!(valid("auto_analyze", &json!(true)));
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
