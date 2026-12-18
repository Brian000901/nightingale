"""Qwen3-ASR-1.7B lyrics verification and quiet-chunked transcription fallback.

Verifies provider lyrics (LRCLIB / NetEase) line-by-line against the isolated
lead vocal before forced alignment, preventing wrong-song alignments while
never silently overwriting good or plausible provider lyrics. When provider
lyrics are absent or strongly rejected (`wrong_song`), falls back to chunked
Qwen3-ASR-1.7B transcription (and returns None if Qwen3-ASR is unavailable so
the pipeline degrades cleanly to Whisper / Parakeet).
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any, Callable

import numpy as np

from models import ModelDownloadCancelledError, ModelManager, ModelUnavailableError
from progress_tracker import compute_percent, emit_model_loading, emit_stage_progress

ASR_MODEL_ID = "qwen3_asr"
ASR_DISPLAY_NAME = "qwen3-asr-1.7b"

MATCHED_THRESHOLD = 0.75
UNCERTAIN_THRESHOLD = 0.50
KEEP_SHARE = 0.50
WRONG_SHARE = 0.20

WINDOW_LEAD_S = 0.5
WINDOW_TRAIL_S = 0.3
MAX_WINDOW_S = 12.0

CHUNK_MIN_S = 20.0
CHUNK_MAX_S = 30.0

# Compact Traditional -> Simplified Chinese normalization table for ASR comparison
# when OpenCC is not installed.
_TRAD_TO_SIMP = str.maketrans(
    "臺灣倫櫻詩夢愛聲樂風雲聽說讓遺戀華麗紅藍門問開關時間機氣國學歡飛鳥魚龍鳳歲傷淚願遠還過這個們為與無來對錯變覺邊點頭髮臉眼雙離難總終經給結線網羅藝節葉語誰謝詞廣應懷憶戲戰擁擇擊斷書會東樣橋樹殘溫滿漢燈燒獨現畫盡眾睜禮稱積穩窮窗簡紙細絕綿綠緣縫繽聯舉舊舞艦蒼藏蝶裝觀觸許設試話詳誤課調談請諾讀讚貝負財貧貨責貴買費貼賀資賦質賣賞賢賴贈贊贏趕趙躍車軌軍軒軟較載輕輝輩輪轉轟辦辭達違遙適遲遷邁鄰鄭醉醒釋鐘鐵鑑長閃閉閏閒閣閱闡隊陽陰陳陸際隨險隱隻雜雞電霧靈靜響頁頂項順須預頑頓領頻顆題額顏顛類顧顯飄飲飯飾飽養餘館馬駐駕駿騎騙騷驅驕驗驚體鬆鬧鬱魚魯鮮鳴鴉鴻鵝鶴鷹鹽麥麵黃黨齊齒齡龜",
    "台湾伦樱诗梦爱声乐风云听说让遗恋华丽红蓝门问开关时间机气国学欢飞鸟鱼龙凤岁伤泪愿远还过这个们为与无来对错变觉边点头发脸眼双离难总终经给结线网罗艺节叶语谁谢词广应怀忆戏战拥择击断书会东样桥树残温满汉灯烧独现画尽众睁礼称积稳穷窗简纸细绝绵绿缘缝缤联举旧舞舰苍藏蝶装观触许设试话详误课调谈请诺读赞贝负财贫货责贵买费贴贺资赋质卖赏贤赖赠赞赢赶赵跃车轨军轩软较载轻辉辈轮转轰办辞达违遥适迟迁迈邻郑醉醒释钟铁鉴长闪闭闰闲阁阅阐队阳阴陈陆际随险隐只杂鸡电雾灵静响页顶项顺须预顽顿领频颗题额颜颠类顾显飘饮饭饰饱养余馆马驻驾骏骑骗骚驱骄验惊体松闹郁鱼鲁鲜鸣鸦鸿鹅鹤鹰盐麦面黄党齐齿龄龟",
)

_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)


def _katakana_to_hiragana(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _to_simplified(text: str) -> str:
    try:
        import opencc  # type: ignore[import-not-found]

        converter = opencc.OpenCC("t2s")
        return converter.convert(text)
    except Exception:
        return text.translate(_TRAD_TO_SIMP)


def normalize_for_comparison(text: str) -> str:
    """Normalize text for cross-script lyric/ASR comparison."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text).casefold()
    norm = _katakana_to_hiragana(norm)
    norm = _to_simplified(norm)
    return _NON_WORD_RE.sub("", norm)


def line_coverage(reference_text: str, heard_text: str) -> float:
    """Compute normalized SequenceMatcher similarity between reference and heard text."""
    ref_norm = normalize_for_comparison(reference_text)
    heard_norm = normalize_for_comparison(heard_text)
    if not ref_norm or not heard_norm:
        return 0.0
    if ref_norm == heard_norm:
        return 1.0
    ratio = difflib.SequenceMatcher(None, ref_norm, heard_norm).ratio()
    short, long_ = (ref_norm, heard_norm) if len(ref_norm) <= len(heard_norm) else (heard_norm, ref_norm)
    if len(short) >= 2 and short in long_:
        ratio = max(ratio, 0.60 + 0.35 * (len(short) / len(long_)))
    return float(max(0.0, min(1.0, ratio)))


def classify_line(similarity: float) -> str:
    """Classify a single line verification result."""
    if similarity >= MATCHED_THRESHOLD:
        return "matched"
    if similarity >= UNCERTAIN_THRESHOLD:
        return "uncertain"
    return "failed"


def classify_song_verdict(statuses: list[str]) -> str:
    """Aggregate per-line statuses into a song-level verification verdict."""
    if not statuses:
        return "unchecked"
    matched_share = sum(1 for s in statuses if s == "matched") / len(statuses)
    if matched_share >= KEEP_SHARE:
        return "kept"
    if matched_share >= WRONG_SHARE:
        return "doubtful"
    return "wrong_song"


def build_line_windows(
    lines: list[str],
    windows: list[dict[str, Any]] | None,
    duration_s: float,
) -> list[tuple[float, float]]:
    """Build verification audio windows `[start - 0.5s, next_start + 0.3s]` capped at 12s."""
    count = len(lines)
    if count == 0 or duration_s <= 0.0:
        return []

    out: list[tuple[float, float]] = []
    if windows and len(windows) == count:
        for i, win in enumerate(windows):
            raw_start = float(win.get("start", 0.0))
            if i + 1 < count:
                next_start = float(windows[i + 1].get("start", win.get("end", raw_start + 4.0)))
            else:
                next_start = float(win.get("end", min(duration_s, raw_start + 6.0)))
            start = max(0.0, raw_start - WINDOW_LEAD_S)
            end = min(duration_s, max(start + 0.5, next_start + WINDOW_TRAIL_S))
            if end - start > MAX_WINDOW_S:
                end = start + MAX_WINDOW_S
            out.append((round(start, 3), round(end, 3)))
        return out

    # Fallback evenly distributed windows if no line timestamps are available.
    step = duration_s / count
    for i in range(count):
        start = max(0.0, i * step - WINDOW_LEAD_S)
        end = min(duration_s, (i + 1) * step + WINDOW_TRAIL_S)
        if end - start > MAX_WINDOW_S:
            end = start + MAX_WINDOW_S
        out.append((round(start, 3), round(end, 3)))
    return out


def split_quiet_chunks(
    audio_16k: np.ndarray,
    sr: int = 16000,
    min_s: float = CHUNK_MIN_S,
    max_s: float = CHUNK_MAX_S,
) -> list[tuple[float, float]]:
    """Split mono 16 kHz audio into 20-30 s chunks at local RMS energy minima."""
    samples = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    total_samples = samples.shape[0]
    if total_samples == 0 or sr <= 0:
        return []

    duration_s = total_samples / float(sr)
    if duration_s <= max_s:
        return [(0.0, round(duration_s, 3))]

    frame_samples = max(1, int(0.1 * sr))  # 100 ms RMS energy grid
    num_frames = max(1, total_samples // frame_samples)
    trimmed = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)

    chunks: list[tuple[float, float]] = []
    cursor_s = 0.0
    while cursor_s < duration_s:
        remaining = duration_s - cursor_s
        if remaining <= max_s:
            chunks.append((round(cursor_s, 3), round(duration_s, 3)))
            break

        lo_frame = int((cursor_s + min_s) * 10)
        hi_frame = min(num_frames - 1, int((cursor_s + max_s) * 10))
        if hi_frame <= lo_frame:
            split_s = min(duration_s, cursor_s + max_s)
        else:
            best_rel = int(np.argmin(rms[lo_frame : hi_frame + 1]))
            split_s = (lo_frame + best_rel) / 10.0

        split_s = max(cursor_s + 1.0, min(duration_s, split_s))
        chunks.append((round(cursor_s, 3), round(split_s, 3)))
        cursor_s = split_s

    return chunks


def _default_qwen_transcriber(
    device: str,
    model_manager: ModelManager | None,
) -> Callable[[np.ndarray, int, str | None], str] | None:
    """Attempt to load Qwen3-ASR-1.7B via qwen-asr or transformers; return None if unavailable."""
    if model_manager is None:
        return None
    try:
        model_dir = model_manager.ensure_model(ASR_MODEL_ID, stage="lyrics")
    except ModelDownloadCancelledError:
        raise
    except (ModelUnavailableError, Exception):
        return None
    spec = model_manager.get_spec(ASR_MODEL_ID)
    emit_model_loading(spec.id, spec.name, stage="lyrics")

    # Attempt qwen_asr package first (matches Miyoria), then native transformers.
    try:
        from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        dtype = torch.float16 if device == "cuda" else torch.float32
        model = Qwen3ASRModel.from_pretrained(
            str(model_dir),
            dtype=dtype,
            device_map=device if device != "mps" else "cpu",
        )

        def _run_qwen_asr(chunk: np.ndarray, sr: int, language: str | None) -> str:
            res = model.transcribe(audio=(chunk, sr), language=language)
            if isinstance(res, list) and res:
                item = res[0]
                return str(getattr(item, "text", item) or "")
            return str(getattr(res, "text", res) or "")

        return _run_qwen_asr
    except Exception:
        pass

    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        run_device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if run_device == "cuda" else torch.float32
        processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(model_dir),
            torch_dtype=dtype,
            local_files_only=True,
        ).to(run_device)

        def _run_transformers(chunk: np.ndarray, sr: int, language: str | None) -> str:
            inputs = processor(chunk, sampling_rate=sr, return_tensors="pt")
            inputs = {k: v.to(run_device) for k, v in inputs.items()}
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=256)
            decoded = processor.batch_decode(generated, skip_special_tokens=True)
            return str(decoded[0]) if decoded else ""

        return _run_transformers
    except Exception:
        return None


def verify_provider_lyrics(
    audio_16k: np.ndarray,
    lines: list[str],
    windows: list[dict[str, Any]] | None,
    *,
    sr: int = 16000,
    language: str | None = None,
    device: str = "cpu",
    transcribe_fn: Callable[[np.ndarray, int, str | None], str] | None = None,
    model_manager: ModelManager | None = None,
) -> dict[str, Any]:
    """Verify provider lyrics line-by-line with Qwen3-ASR-1.7B.

    Preserves provider lyrics (`should_use_provider=True`) for `kept`,
    `doubtful`, and `unchecked` states; rejects only on `wrong_song`.
    """
    non_empty_indices = [i for i, line in enumerate(lines) if line.strip()]
    if not non_empty_indices:
        return {
            "verdict": "unchecked",
            "should_use_provider": True,
            "matched": 0,
            "uncertain": 0,
            "failed": 0,
            "lines": [],
            "asr_model": ASR_DISPLAY_NAME,
        }

    runner = transcribe_fn or _default_qwen_transcriber(device, model_manager)
    if runner is None:
        return {
            "verdict": "unchecked",
            "should_use_provider": True,
            "matched": 0,
            "uncertain": 0,
            "failed": 0,
            "lines": [],
            "asr_model": ASR_DISPLAY_NAME,
            "reason": "qwen3_asr_unavailable",
        }

    samples = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    duration_s = samples.shape[0] / float(sr) if sr > 0 else 0.0
    line_windows = build_line_windows(lines, windows, duration_s)

    line_results: list[dict[str, Any]] = []
    statuses: list[str] = []
    total_verify = len(non_empty_indices)
    emit_stage_progress(
        "lyrics",
        f"Verifying lyrics (0/{total_verify} lines)...",
        stage_pct=0.0,
        indeterminate=False,
        items_done=0,
        items_total=total_verify,
        substage="processing",
    )
    for done_idx, i in enumerate(non_empty_indices):
        if model_manager is not None and model_manager.default_cancel_event is not None and model_manager.default_cancel_event.is_set():
            raise ModelDownloadCancelledError(ASR_MODEL_ID)
        text = lines[i]
        start_s, end_s = line_windows[i]
        s_idx = max(0, int(round(start_s * sr)))
        e_idx = min(samples.shape[0], int(round(end_s * sr)))
        chunk = samples[s_idx:e_idx]
        if chunk.size == 0:
            heard = ""
        else:
            try:
                heard = str(runner(chunk, sr, language) or "").strip()
            except Exception:
                return {
                    "verdict": "unchecked",
                    "should_use_provider": True,
                    "matched": 0,
                    "uncertain": 0,
                    "failed": 0,
                    "lines": [],
                    "asr_model": ASR_DISPLAY_NAME,
                    "reason": "qwen3_asr_runtime_error",
                }
        sim = line_coverage(text, heard)
        status = classify_line(sim)
        statuses.append(status)
        line_results.append(
            {
                "index": i,
                "text": text,
                "heard": heard,
                "similarity": round(sim, 4),
                "status": status,
            }
        )
        emit_stage_progress(
            "lyrics",
            f"Verifying lyrics ({done_idx + 1}/{total_verify} lines)...",
            stage_pct=compute_percent(done_idx + 1, total_verify),
            indeterminate=False,
            items_done=done_idx + 1,
            items_total=total_verify,
            substage="processing",
        )

    verdict = classify_song_verdict(statuses)
    matched = sum(1 for s in statuses if s == "matched")
    uncertain = sum(1 for s in statuses if s == "uncertain")
    failed = sum(1 for s in statuses if s == "failed")

    # Never silently overwrite good or plausible provider lyrics.
    should_use_provider = verdict != "wrong_song"

    return {
        "verdict": verdict,
        "should_use_provider": should_use_provider,
        "matched": matched,
        "uncertain": uncertain,
        "failed": failed,
        "lines": line_results,
        "asr_model": ASR_DISPLAY_NAME,
    }


def transcribe_quiet_chunks(
    audio_16k: np.ndarray,
    *,
    sr: int = 16000,
    language: str | None = None,
    device: str = "cpu",
    transcribe_fn: Callable[[np.ndarray, int, str | None], str] | None = None,
    model_manager: ModelManager | None = None,
) -> dict[str, Any] | None:
    """Transcribe audio in 20-30 s quiet-split chunks via Qwen3-ASR-1.7B.

    Returns a Nightingale-compatible transcript dict or None if unavailable so
    the caller can fall back to Whisper / Parakeet.
    """
    runner = transcribe_fn or _default_qwen_transcriber(device, model_manager)
    if runner is None:
        return None

    samples = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    chunks = split_quiet_chunks(samples, sr=sr)
    if not chunks:
        return None

    segments: list[dict[str, Any]] = []
    total_chunks = len(chunks)
    emit_stage_progress(
        "lyrics",
        f"Transcribing lyrics (0/{total_chunks} chunks)...",
        stage_pct=0.0,
        indeterminate=False,
        items_done=0,
        items_total=total_chunks,
        substage="processing",
    )
    for chunk_idx, (start_s, end_s) in enumerate(chunks):
        if model_manager is not None and model_manager.default_cancel_event is not None and model_manager.default_cancel_event.is_set():
            raise ModelDownloadCancelledError(ASR_MODEL_ID)
        s_idx = max(0, int(round(start_s * sr)))
        e_idx = min(samples.shape[0], int(round(end_s * sr)))
        chunk = samples[s_idx:e_idx]
        if chunk.size == 0:
            continue
        try:
            text = str(runner(chunk, sr, language) or "").strip()
        except ModelDownloadCancelledError:
            raise
        except Exception:
            return None
        emit_stage_progress(
            "lyrics",
            f"Transcribing lyrics ({chunk_idx + 1}/{total_chunks} chunks)...",
            stage_pct=compute_percent(chunk_idx + 1, total_chunks),
            indeterminate=False,
            items_done=chunk_idx + 1,
            items_total=total_chunks,
            substage="processing",
        )
        if not text:
            continue
        segments.append(
            {
                "text": text,
                "start": round(start_s, 3),
                "end": round(end_s, 3),
                "words": [],
            }
        )

    if not segments:
        return None

    return {
        "language": language or "unknown",
        "segments": segments,
        "source": "qwen3_asr",
        "asr_model": ASR_DISPLAY_NAME,
    }
