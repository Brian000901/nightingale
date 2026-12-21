use std::path::Path;

const ANALYZE_PY: &str = include_str!("../analyzer/analyze.py");
const SERVER_PY: &str = include_str!("../analyzer/server.py");
const PIPELINE_PY: &str = include_str!("../analyzer/pipeline.py");
const KEY_DETECT_PY: &str = include_str!("../analyzer/key_detect.py");
const STEMS_PY: &str = include_str!("../analyzer/stems.py");
const MODEL_DOWNLOAD_PY: &str = include_str!("../analyzer/model_download.py");
const QWEN_ASR_PY: &str = include_str!("../analyzer/qwen_asr.py");
const PROVIDER_TIMING_PY: &str = include_str!("../analyzer/provider_timing.py");
const SHORT_EDIT_PY: &str = include_str!("../analyzer/short_edit.py");
const TRANSCRIBE_PY: &str = include_str!("../analyzer/transcribe.py");
const QWEN_ALIGN_PY: &str = include_str!("../analyzer/qwen_align.py");
const BERT_ALIGN_PY: &str = include_str!("../analyzer/wav2vec2_bert_align.py");
const BERT_2PASS_PY: &str = include_str!("../analyzer/wav2vec2_bert_2pass.py");
const CHINESE_CHARACTERS: &str = include_str!("../data/zh-title-fold.txt");
const CHINESE_LICENSE: &str = include_str!("../data/OPENCC-LICENSE.txt");
const ALIGN_PY: &str = include_str!("../analyzer/align.py");
const CTC_ALIGN_PY: &str = include_str!("../analyzer/ctc_align.py");
const WAV2VEC2_ALIGN_PY: &str = include_str!("../analyzer/wav2vec2_align.py");
const AUDIO_PY: &str = include_str!("../analyzer/audio.py");
const HALLUCINATION_PY: &str = include_str!("../analyzer/hallucination.py");
const ANALYZER_COMPAT_PY: &str = include_str!("../analyzer/analyzer_compat.py");
const GPU_PY: &str = include_str!("../analyzer/gpu.py");
const CJK_PY: &str = include_str!("../analyzer/cjk.py");
const MULTILINGUAL_PY: &str = include_str!("../analyzer/multilingual.py");

const FILES: &[(&str, &str)] = &[
    ("analyze.py", ANALYZE_PY),
    ("server.py", SERVER_PY),
    ("pipeline.py", PIPELINE_PY),
    ("diagnostics.py", include_str!("../analyzer/diagnostics.py")),
    ("key_detect.py", KEY_DETECT_PY),
    ("stems.py", STEMS_PY),
    ("model_download.py", MODEL_DOWNLOAD_PY),
    ("transcribe.py", TRANSCRIBE_PY),
    ("short_edit.py", SHORT_EDIT_PY),
    ("provider_timing.py", PROVIDER_TIMING_PY),
    ("cue_windows.py", include_str!("../analyzer/cue_windows.py")),
    ("qwen_asr.py", QWEN_ASR_PY),
    ("align.py", ALIGN_PY),
    ("qwen_align.py", QWEN_ALIGN_PY),
    ("wav2vec2_bert_align.py", BERT_ALIGN_PY),
    ("wav2vec2_bert_2pass.py", BERT_2PASS_PY),
    ("zh-title-fold.txt", CHINESE_CHARACTERS),
    ("OPENCC-LICENSE.txt", CHINESE_LICENSE),
    ("ctc_align.py", CTC_ALIGN_PY),
    ("wav2vec2_align.py", WAV2VEC2_ALIGN_PY),
    ("audio.py", AUDIO_PY),
    ("hallucination.py", HALLUCINATION_PY),
    ("analyzer_compat.py", ANALYZER_COMPAT_PY),
    ("gpu.py", GPU_PY),
    ("cjk.py", CJK_PY),
    ("multilingual.py", MULTILINGUAL_PY),
];

pub(crate) fn write_scripts(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;

    for (name, content) in FILES {
        std::fs::write(dir.join(name), content)?;
    }

    // The compatibility module has been renamed; model caches are untouched.
    let _ = std::fs::remove_file(dir.join("whisper_compat.py"));

    Ok(())
}
