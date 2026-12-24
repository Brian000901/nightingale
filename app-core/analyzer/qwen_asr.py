"""Qwen3-ASR inference with bounded audio chunks and sequential GPU residency."""

from collections import Counter
import time
import unicodedata
import numpy as np

from audio import ALIGNMENT_SAMPLE_RATE, detect_pause_chunks

MODEL_ID = "Qwen/Qwen3-ASR-1.7B-hf"
MAX_CHUNK_SECONDS = 24
JAPANESE_CODE_SWITCH_MIN_SHARE = 0.25
LANGUAGES = dict(zip(
    "Chinese English Cantonese Arabic German French Spanish Portuguese Indonesian Italian Korean Russian Thai Vietnamese Japanese Turkish Hindi Malay Dutch Swedish Danish Finnish Polish Czech Filipino Persian Greek Hungarian Macedonian Romanian".lower().split(),
    "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs fil fa el hu mk ro".split(),
))


class NoRecognizedLanguageError(RuntimeError):
    pass


def language_code(value):
    name = str(value or "").strip().lower()
    if name in LANGUAGES.values():
        return name
    if name in ("zh-cn", "zh-tw", "zh-hans", "zh-hant", "mandarin"):
        return "zh"
    return LANGUAGES.get(name)


def _language_from_text(text, code):
    """Corroborate a language marker using distinctive writing systems.

    Kana are evidence for Japanese; Han alone cannot distinguish Chinese
    from Japanese. Do not let a tiny Japanese aside override an otherwise
    Latin-script chunk. Text is evidence for the label, never the vote weight.
    """
    text = unicodedata.normalize("NFKC", text)
    kana = sum("ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヶ" for ch in text)
    han = sum("\u3400" <= ch <= "\u9fff" or "\U00020000" <= ch <= "\U0002fa1f"
              for ch in text)
    letters = sum(ch.isalpha() for ch in text)
    if kana >= 3 and kana >= 0.15 * (kana + han) and kana + han >= 0.5 * letters:
        return "ja"
    return code


def _japanese_title(title):
    # Publisher titles often include Latin artist names and version labels.
    # A meaningful run of kana still warrants a second acoustic opinion.
    title = unicodedata.normalize("NFKC", title or "")
    kana = sum("ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヶ" for ch in title)
    letters = sum(ch.isalpha() for ch in title)
    return kana >= 5 and kana >= 0.25 * letters


def _choose_song_language(votes, kana_chunks, chunks):
    """Resolve the English/Japanese ambiguity in mixed-language songs.

    Keep duration-weighted votes as the default. In Japanese songs English
    refrains are common, so two separate regions with predominantly Japanese
    text can outweigh a longer English refrain. Require substantial,
    script-corroborated vocal duration, not just a Japanese word or name.
    Never apply the prior to Chinese or another language.
    """
    dominant = votes.most_common(1)[0][0]
    if dominant != "en" or set(votes) != {"en", "ja"} or len(kana_chunks) < 2:
        return dominant

    first = min(start for start, _ in chunks)
    last = max(end for _, end in chunks)
    span = max(1, last - first)
    regions = {min(2, int(3 * ((start + end) / 2 - first) / span))
               for start, end in kana_chunks}
    kana_duration = sum(end - start for start, end in kana_chunks)
    share = kana_duration / sum(votes.values())
    if len(regions) >= 2 and share >= JAPANESE_CODE_SWITCH_MIN_SHARE:
        print(f"[nightingale:LOG] Japanese code-switch prior: {len(kana_chunks)} kana-confirmed chunks "
              f"in {len(regions)} regions, {share:.0%} of recognized duration; en -> ja", flush=True)
        return "ja"
    return dominant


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


def _run(audio, chunks, device, language_override, *, language_only=False, song_title=None):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from gpu import cached_model
    from diagnostics import event
    from analyzer_compat import progress

    hint = language_code(language_override)
    if language_override and not hint and str(language_override).lower() not in ("unknown", "und", "auto"):
        print(f"[nightingale:LOG] Qwen will auto-detect unsupported language hint: {language_override}", flush=True)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    if device == "mps":
        dtype = torch.float16

    def load():
        progress(59, "Loading Qwen3-ASR-1.7B (first use downloads model)...")
        from model_download import report_hf_downloads
        with report_hf_downloads(MODEL_ID):
            processor = AutoProcessor.from_pretrained(MODEL_ID)
            model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=dtype)
        return processor, model

    with cached_model(("qwen3_asr", device, str(dtype)), device, load, lambda value: value[1],
                      loading_bytes=int(1.7e9) * (4 if device == "cpu" else 2)) as (processor, model):
        progress(58 if language_only else 60,
                 "Detecting language..." if language_only else "Transcribing vocals...")
        votes = Counter()
        kana_chunks = []
        segments = []
        english_chunks = []
        non_japanese_chunks = []
        for index, (start, end) in enumerate(chunks):
            text, code = _recognize(processor, model, audio[start:end], hint)
            marker = code
            if text and not hint:
                script = _language_from_text(text, None)
                if script == "ja":
                    kana_chunks.append((start, end))
                corrected = script or code
                if corrected != code:
                    print(f"[nightingale:LOG] Qwen language marker {code!r} corrected to {corrected!r} by kana evidence", flush=True)
                code = corrected
            if language_only:
                event("asr", "language_probe_chunk", "voted" if text and code else "abstained",
                      index=index, start_seconds=start / ALIGNMENT_SAMPLE_RATE,
                      end_seconds=end / ALIGNMENT_SAMPLE_RATE, marker=marker, language=code,
                      reason="empty transcription" if not text else "unrecognized marker" if not code
                      else "kana evidence" if code != marker else "model marker")
            if text and code:
                # Sample counts represent audio duration at the fixed sample rate,
                # unlike text lengths, which vary by writing system.
                votes[code] += end - start
            if text and not language_only:
                segment = {
                    "text": text,
                    "start": start / ALIGNMENT_SAMPLE_RATE,
                    "end": end / ALIGNMENT_SAMPLE_RATE,
                }
                segments.append(segment)
                if code == "en":
                    english_chunks.append((segment, start, end))
                if code != "ja":
                    non_japanese_chunks.append((segment, start, end))
            if not language_only:
                progress(60 + int(14 * (index+1) / len(chunks)),
                         f"Qwen3-ASR: {index+1}/{len(chunks)} audio chunks")
        if hint:
            return segments, hint
        if votes:
            totals = ", ".join(f"{code}={count / ALIGNMENT_SAMPLE_RATE:.1f}s"
                               for code, count in votes.most_common())
            print(f"[nightingale:LOG] Qwen3-ASR language votes: {totals}", flush=True)
            language = _choose_song_language(votes, kana_chunks, chunks)
            if language_only:
                event("asr", "language_vote", "selected", language=language,
                      votes_seconds={key: value / ALIGNMENT_SAMPLE_RATE for key, value in votes.items()},
                      reason="distributed kana evidence" if language != votes.most_common(1)[0][0]
                      else "duration-weighted vote")
            title_suggests_ja = _japanese_title(song_title)
            check_conflict = title_suggests_ja and language in ("en", "zh", "yue", "ko")
            retry_chunks = non_japanese_chunks if check_conflict else english_chunks
            if retry_chunks and not language_only and (language == "ja" or check_conflict):
                # An English marker may mean misrecognized Japanese singing,
                # or a genuine English/mixed refrain. Retry in the same model
                # residency, without changing the original time windows.
                from hallucination import is_hallucination
                accepted = []
                for segment, start, end in retry_chunks:
                    progress(74, "Checking possible Japanese vocal recognition...")
                    retry_text, _ = _recognize(processor, model, audio[start:end], "ja")
                    normalized = unicodedata.normalize("NFKC", retry_text)
                    # Also accept substantial hiragana in a mixed refrain,
                    # even if English letters outnumber Japanese characters.
                    # A bare katakana rendering of English is not sufficient.
                    hiragana = sum("ぁ" <= ch <= "ゖ" for ch in normalized)
                    if (hiragana >= 6 or (_language_from_text(normalized, None) == "ja" and hiragana >= 3)) \
                            and not is_hallucination({"text": retry_text}):
                        accepted.append((segment, start, end, retry_text))
                if check_conflict:
                    # A title is only a reason to probe again. Require substantial
                    # kana-bearing results across independent vocal chunks before
                    # changing the audio-derived language or replacing its text.
                    evidence = kana_chunks + [(s, e) for _, s, e, _ in accepted]
                    share = sum(e - s for s, e in evidence) / sum(e - s for s, e in chunks)
                    if len(evidence) >= min(2, len(chunks)) and share >= 0.5:
                        print(f"[nightingale:LOG] Japanese title/audio retry: {language} -> ja "
                              f"({share:.0%} script-confirmed duration)", flush=True)
                        language = "ja"
                if language == "ja":
                    for segment, _, _, retry_text in accepted:
                        segment["text"] = retry_text
                print(f"[nightingale:LOG] Japanese ASR retry: accepted "
                      f"{len(accepted) if language == 'ja' else 0}/{len(retry_chunks)} "
                      "chunks; other text retained", flush=True)
            return segments, language
        if language_only:
            raise NoRecognizedLanguageError("Qwen3-ASR could not identify the language; set the song language manually.")
        if segments:
            print("[nightingale:LOG] Ignoring ASR fragments without a recognized language", flush=True)
        return [], "unknown"


def _with_cpu_retry(audio, chunks, device, language, *, language_only=False, song_title=None):
    from gpu import hard_free_gpu
    from analyzer_compat import is_oom
    try:
        return _run(audio, chunks, device, language, language_only=language_only, song_title=song_title)
    except Exception as exc:
        # Retry the SAME ASR model on CPU if GPU memory is insufficient.
        # Do not hide download, decoding, or configuration failures.
        if device == "cpu" or not is_oom(exc):
            raise
        from diagnostics import event
        event("asr", "fallback", "retry", reason="GPU out of memory", device="cpu")
        print("[nightingale:LOG] Qwen3-ASR GPU out of memory; retrying on CPU", flush=True)
    hard_free_gpu("qwen3_asr_oom")
    return _run(audio, chunks, "cpu", language, language_only=language_only, song_title=song_title)


def transcribe(audio, device, language_override=None, *, song_title=None):
    from diagnostics import event
    event("asr", "transcription", "started", model=MODEL_ID, device=device, language_override=language_override)
    chunks = vocal_chunks(audio)
    if not chunks:
        event("asr", "transcription", "skipped", reason="No vocal chunks")
        return [], language_code(language_override) or "unknown"
    started = time.perf_counter()
    result = _with_cpu_retry(audio, chunks, device, language_override, song_title=song_title)
    elapsed = time.perf_counter() - started
    seconds = sum(end - start for start, end in chunks) / ALIGNMENT_SAMPLE_RATE
    event("asr", "transcription", "completed", model=MODEL_ID, seconds=elapsed, audio_seconds=seconds, language=result[1], chunks=len(chunks))
    print(f"[nightingale:LOG] Qwen3-ASR transcription: {elapsed:.2f}s for {seconds:.2f}s audio (RTF={elapsed / seconds:.3f})", flush=True)
    return result


def _language_probe_chunks(audio, chunks):
    """Sample strong vocal chunks from separate regions without extra models.

    Prefer vocal energy (not just peak loudness or chunk length); take one
    per temporal third before filling the remaining three-probe budget.
    This avoids deciding the song language from one loud English refrain.
    """
    if not chunks:
        return []
    first = min(start for start, _ in chunks)
    last = max(end for _, end in chunks)
    span = max(1, last - first)
    ranked = sorted(chunks, key=lambda pair: (
        _rms(audio[pair[0]:pair[1]]) ** 2 * (pair[1] - pair[0])), reverse=True)
    selected = []
    regions = set()
    for start, end in ranked:
        region = min(2, int(3 * ((start + end) / 2 - first) / span))
        if region not in regions:
            selected.append((start, end))
            regions.add(region)
        if len(selected) == 3:
            break
    selected.extend(pair for pair in ranked if pair not in selected)

    # Language identification does not require a full transcription of each
    # region. Keep the strongest twelve seconds of each sampled vocal chunk.
    window = 12 * ALIGNMENT_SAMPLE_RATE
    probes = []
    for start, end in selected[:3]:
        if end - start > window:
            positions = list(range(start, end - window + 1, ALIGNMENT_SAMPLE_RATE))
            positions.append(end - window)
            start = max(positions, key=lambda pos: _rms(audio[pos:pos + window]))
            end = start + window
        probes.append((start, end))
    return probes


def detect_language(audio, device):
    # Supplied lyrics need only a bounded language probe, never a second
    # whole-song transcription. Vote over every selected region.
    from diagnostics import event
    event("asr", "language_probe", "started", model=MODEL_ID, device=device)
    chunks = _language_probe_chunks(audio, vocal_chunks(audio))
    if not chunks:
        event("asr", "language_probe", "inconclusive", chunks=0, reason="No vocal windows")
        raise NoRecognizedLanguageError("No vocals found to detect language; set the song language manually.")
    started = time.perf_counter()
    try:
        language = _with_cpu_retry(audio, chunks, device, None, language_only=True)[1]
    except NoRecognizedLanguageError:
        event("asr", "language_probe", "inconclusive", chunks=len(chunks),
              seconds=time.perf_counter() - started, reason="No recognized language votes")
        raise
    elapsed = time.perf_counter() - started
    seconds = sum(end - start for start, end in chunks) / ALIGNMENT_SAMPLE_RATE
    event("asr", "language_probe", "completed", model=MODEL_ID, seconds=elapsed, audio_seconds=seconds, language=language, chunks=len(chunks))
    print(f"[nightingale:LOG] Qwen3-ASR language probe: {elapsed:.2f}s for {seconds:.2f}s audio (RTF={elapsed / seconds:.3f})", flush=True)
    return language
