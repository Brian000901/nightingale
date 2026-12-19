"""Qwen3-ASR inference with bounded audio chunks and sequential GPU residency."""

from collections import Counter
import numpy as np

from audio import ALIGNMENT_SAMPLE_RATE, detect_pause_chunks

MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"
MAX_CHUNK_SECONDS = 24
LANGUAGES = dict(zip(
    "Chinese English Cantonese Arabic German French Spanish Portuguese Indonesian Italian Korean Russian Thai Vietnamese Japanese Turkish Hindi Malay Dutch Swedish Danish Finnish Polish Czech Filipino Persian Greek Hungarian Macedonian Romanian".lower().split(),
    "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs fil fa el hu mk ro".split(),
))


def language_code(value):
    name = str(value or "").strip().lower()
    if name in LANGUAGES.values():
        return name
    if name in ("zh-cn", "zh-tw", "zh-hans", "zh-hant", "mandarin"):
        return "zh"
    return LANGUAGES.get(name)


def _rms(samples):
    return float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0


def vocal_chunks(audio, sr=ALIGNMENT_SAMPLE_RATE):
    """Prefer actual pauses; bound continuous singing at a quiet nearby cut.

    Return sample-index ranges, never synthetic timestamps inferred from text.
    All non-silent audio stays in its original absolute position.
    """
    if not len(audio):
        return []
    frame = max(1, sr // 4)
    peak = max(_rms(audio[i:i + frame]) for i in range(0, len(audio), frame))
    if peak < 1e-5:
        return []
    pause_chunks = detect_pause_chunks(
        audio, 0.0, len(audio) / sr, sr=sr,
        win_secs=0.25, threshold_pct=0.04, min_pause_secs=0.75,
    )
    max_samples = MAX_CHUNK_SECONDS * sr
    chunks = []
    for start, end in pause_chunks:
        pos = round(start * sr)
        stop = min(len(audio), round(end * sr))
        while stop - pos > max_samples:
            # Restrict cut to the last few seconds so a long continuous phrase
            # is not cut into tiny blocks. Prefer a little silence to a word.
            candidates = range(pos + max_samples - 4 * sr, pos + max_samples + 1, frame)
            cut = min(candidates, key=lambda i: (_rms(audio[max(pos, i-frame//2):min(stop, i+frame//2)]), -i))
            chunks.append((pos, cut))
            pos = cut
        if stop > pos:
            chunks.append((pos, stop))
    return [(s, e) for s, e in chunks if max(
        (_rms(audio[i:min(e, i+frame)]) for i in range(s, e, frame)), default=0.0
    ) >= max(1e-5, peak * 0.02)]


def _recognize(processor, model, samples, language):
    import torch

    inputs = processor.apply_transcription_request(audio=samples, language=language)
    inputs = inputs.to(model.device, model.dtype)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    output = output[:, inputs["input_ids"].shape[1]:].cpu()
    # Forced language is already in the prompt, so the generated ids contain
    # only the transcription rather than a generated language marker.
    if language:
        value = processor.decode(output, return_format="transcription_only")[0]
        return str(value).strip(), language
    value = processor.decode(output, return_format="parsed")[0]
    return str(value.get("transcription") or "").strip(), language_code(value.get("language"))


def _run(audio, chunks, device, language_override, *, language_only=False):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from gpu import gpu_model
    from analyzer_compat import progress

    hint = language_code(language_override)
    if language_override and not hint and str(language_override).lower() not in ("unknown", "und", "auto"):
        print(f"[nightingale:LOG] Qwen will auto-detect unsupported language hint: {language_override}", flush=True)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    if device == "mps":
        dtype = torch.float16
    progress(59, "Loading Qwen3-ASR-1.7B (first use downloads model)...")
    with gpu_model("qwen3_asr") as held:
        from model_download import report_hf_downloads
        with report_hf_downloads(MODEL_ID):
            processor = AutoProcessor.from_pretrained(MODEL_ID)
            model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=dtype)
        held.append(model)
        model.to(device).eval()
        progress(58 if language_only else 60,
                 "Detecting language..." if language_only else "Transcribing vocals...")
        votes = Counter()
        segments = []
        for index, (start, end) in enumerate(chunks):
            text, code = _recognize(processor, model, audio[start:end], hint)
            if text and code:
                # Sample counts represent audio duration at the fixed sample rate,
                # unlike text lengths, which vary by writing system.
                votes[code] += end - start
            if text:
                segments.append({
                    "text": text,
                    "start": start / ALIGNMENT_SAMPLE_RATE,
                    "end": end / ALIGNMENT_SAMPLE_RATE,
                })
            if language_only and code and text:
                return [], code
            if not language_only:
                progress(60 + int(14 * (index+1) / len(chunks)),
                         f"Qwen3-ASR: {index+1}/{len(chunks)} audio chunks")
        if hint:
            return segments, hint
        if votes:
            return segments, votes.most_common(1)[0][0]
        if segments or language_only:
            raise RuntimeError("Qwen3-ASR could not identify the language; set the song language manually.")
        return [], "unknown"


def _with_cpu_retry(audio, chunks, device, language, *, language_only=False):
    from gpu import hard_free_gpu
    from analyzer_compat import is_oom
    try:
        return _run(audio, chunks, device, language, language_only=language_only)
    except Exception as exc:
        # Retry the SAME ASR model on CPU if GPU memory is insufficient.
        # Do not hide download, decoding, or configuration failures.
        if device == "cpu" or not is_oom(exc):
            raise
        print("[nightingale:LOG] Qwen3-ASR GPU out of memory; retrying on CPU", flush=True)
    hard_free_gpu("qwen3_asr_oom")
    return _run(audio, chunks, "cpu", language, language_only=language_only)


def transcribe(audio, device, language_override=None):
    chunks = vocal_chunks(audio)
    if not chunks:
        return [], language_code(language_override) or "unknown"
    return _with_cpu_retry(audio, chunks, device, language_override)


def detect_language(audio, device):
    # A supplied lyric file does not need a new transcription. Only probe
    # the strongest vocal chunks until the model identifies its language.
    chunks = vocal_chunks(audio)
    if not chunks:
        raise RuntimeError("No vocals found to detect language; set the song language manually.")
    chunks.sort(key=lambda span: _rms(audio[span[0]:span[1]]), reverse=True)
    return _with_cpu_retry(audio, chunks[:3], device, None, language_only=True)[1]
