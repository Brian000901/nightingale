"""Direct wav2vec2 CTC acoustic inference and word/character alignment."""
import re
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
import numpy as np

from audio import ALIGNMENT_SAMPLE_RATE as SR
from ctc_align import forced_align_segment, viterbi_spans

# Language-specific CTC checkpoints (no WhisperX model loader).
MODELS = {
    "en": "facebook/wav2vec2-large-960h-lv60-self",
    "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
    "ja": "vumichien/wav2vec2-large-xlsr-japanese-hiragana",
    "ko": "kresnik/wav2vec2-large-xlsr-korean",
    "fr": "facebook/wav2vec2-base-10k-voxpopuli-fr",
    "de": "facebook/wav2vec2-base-10k-voxpopuli-de",
    "es": "facebook/wav2vec2-base-10k-voxpopuli-es",
    "it": "facebook/wav2vec2-base-10k-voxpopuli-it",
    "pt": "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese",
    "ru": "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
    "nl": "jonatasgrosman/wav2vec2-large-xlsr-53-dutch",
    "ar": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    "pl": "jonatasgrosman/wav2vec2-large-xlsr-53-polish",
    "hu": "jonatasgrosman/wav2vec2-large-xlsr-53-hungarian",
    "fi": "jonatasgrosman/wav2vec2-large-xlsr-53-finnish",
    "fa": "jonatasgrosman/wav2vec2-large-xlsr-53-persian",
    "el": "jonatasgrosman/wav2vec2-large-xlsr-53-greek",
    "cs": "comodoro/wav2vec2-xls-r-300m-cs-250",
    "tr": "mpoyraz/wav2vec2-xls-r-300m-cv7-turkish",
    "da": "saattrupdan/wav2vec2-xls-r-300m-ftspeech",
    "vi": "nguyenvulebinh/wav2vec2-base-vi-vlsp2020",
    "hi": "theainerd/Wav2Vec2-large-xlsr-hindi",
    "ro": "gigant/romanian-wav2vec2",
    "sv": "KBLab/wav2vec2-large-voxrex-swedish",
    "id": "cahya/wav2vec2-large-xlsr-indonesian",
    "fil": "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official",
    "th": "airesearch/wav2vec2-large-xlsr-53-th",
}
# Other languages use the wav2vec2 family MMS multilingual checkpoint.
MMS_LANG = {"ms": "zlm", "mk": "mkd"}
CORE_SAMPLES = 24 * SR
CONTEXT_SAMPLES = 2 * SR


class NoAlignmentError(RuntimeError):
    """No acoustic timing could be recovered from the supplied segments."""

    def __init__(self, message, matched_tokens=0):
        super().__init__(message)
        self.matched_tokens = matched_tokens


def _japanese_lookup(ch):
    ch = unicodedata.normalize("NFKC", ch)
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in ch)


@lru_cache(maxsize=1)
def _simplifier():
    """Use Nightingale’s bundled OpenCC character map; no extra pip package."""
    for path in (Path(__file__).with_name("zh-title-fold.txt"),
                 Path(__file__).parent.parent / "data" / "zh-title-fold.txt"):
        if path.is_file():
            return {line[0]: line[1] for line in path.read_text(encoding="utf-8").splitlines()
                    if len(line) == 2 and not line.startswith("#")}
    print("[nightingale:LOG] Chinese alignment dictionary missing; using original characters", flush=True)
    return {}


def token_positions(text, vocab, blank, delimiter, language):
    """Preserve original text indices; only normalize characters for lookup."""
    tokens, positions = [], []
    any_non_space = False
    for i, ch in enumerate(text):
        is_space = ch.isspace()
        if is_space:
            if language in ("zh", "ja") or not delimiter:
                continue
            candidate = delimiter
        else:
            candidate = _japanese_lookup(ch) if language == "ja" else ch.lower()
            if language == "zh" and candidate not in vocab:
                # A simplified Chinese checkpoint may not contain the written
                # traditional character. Conversion must never alter display text.
                candidate = _simplifier().get(candidate, candidate)
        token = vocab.get(candidate)
        if token is not None and token != blank:
            tokens.append(token)
            positions.append(i)
            if not is_space:
                any_non_space = True
    if not any_non_space:
        return [], []
    return tokens, positions


def _units(text, language):
    if language in ("ja", "zh"):
        return [(i, i + 1) for i, char in enumerate(text) if not char.isspace()]
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _emission(audio, model, processor, device, columns):
    """Bound attention memory and stitch central emissions using real sample positions."""
    import torch
    pieces, centers = [], []
    for start in range(0, len(audio), CORE_SAMPLES):
        end = min(len(audio), start + CORE_SAMPLES)
        left = max(0, start - CONTEXT_SAMPLES)
        right = min(len(audio), end + CONTEXT_SAMPLES)
        chunk = audio[left:right]
        if len(chunk) < 400:
            continue
        inputs = processor(chunk, sampling_rate=SR, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**{k: v.to(device) for k, v in inputs.items()}).logits[0]
            ids = torch.tensor(columns, device=logits.device, dtype=torch.long)
            log_probs = logits.float().log_softmax(-1).index_select(-1, ids).cpu().numpy()
        pos = left + (np.arange(len(log_probs)) + 0.5) * (right - left) / len(log_probs)
        keep = (pos >= start) & (pos < end)
        pieces.append(log_probs[keep])
        centers.append(pos[keep] / SR)
    if not pieces:
        return np.empty((0, len(columns)), dtype=np.float32), np.empty(0)
    return np.concatenate(pieces), np.concatenate(centers)


def _align_segment(segment, audio, model, processor, vocab, blank, delimiter, language, device, algorithm="auto"):
    text = segment["text"]
    begin = max(0, int(segment["start"] * SR))
    end = min(len(audio), int(segment["end"] * SR))
    result = {"text": text, "start": segment["start"], "end": segment["end"], "words": []}
    if "avg_logprob" in segment:
        result["avg_logprob"] = segment["avg_logprob"]
    groups = _units(text, language)
    tokens, positions = token_positions(text, vocab, blank, delimiter, language)
    timed = {}
    required = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
    diagnostic = {"matched": len(tokens), "required_frames": required,
                  "frames": 0, "reason": "no vocabulary matches"}

    def try_window(left, right):
        diagnostic["acoustic_window"] = [round(left / SR, 3), round(right / SR, 3)]
        if right - left < 400:
            diagnostic["reason"] = "audio window empty or too short"
            return {}
        # Keep only target/blank columns after full-vocabulary log-softmax.
        columns = [blank, *sorted(set(tokens))]
        remap = {token: i for i, token in enumerate(columns)}
        emission, centers = _emission(audio[left:right], model, processor, device, columns)
        diagnostic["frames"] = len(emission)
        if len(emission) < required:
            diagnostic["reason"] = "insufficient acoustic frames for CTC targets"
            return {}
        if np.isnan(emission).any() or np.isposinf(emission).any():
            diagnostic["reason"] = "non-finite acoustic logits"
            return {}
        target = [remap[t] for t in tokens]
        aligner = viterbi_spans if algorithm == "viterbi" else forced_align_segment
        spans = aligner(emission, target, 0)
        if not spans:
            diagnostic["reason"] = "no valid CTC path"
            return {}
        diagnostic["reason"] = "aligned"
        edges = np.r_[0.0, (centers[1:] + centers[:-1]) / 2, (right - left) / SR]
        return {
            pos: (left / SR + edges[span["start"]],
                  left / SR + edges[span["end"]], span["score"])
            for pos, span in zip(positions, spans)
        }

    if tokens:
        timed = try_window(begin, end)
        if not timed and language == "ja" and begin < end:
            # Japanese readings can require many more CTC frames than the
            # written kanji count. LRC cues can also precede the sung phrase.
            # Retry only failed windows with real surrounding audio.
            pad = int(SR * min(5.0, max(1.5, required * 0.025)))
            left, right = max(0, begin - pad), min(len(audio), end + pad)
            if (left, right) != (begin, end):
                print(f"[nightingale:LOG] Japanese CTC retry: {diagnostic['reason']}; "
                      f"expanding {begin/SR:.2f}-{end/SR:.2f}s to {left/SR:.2f}-{right/SR:.2f}s",
                      flush=True)
                diagnostic["retry_reason"] = diagnostic["reason"]
                timed = try_window(left, right)
    if not timed and groups:
        print(f"[nightingale:LOG] wav2vec2 {language} window "
              f"{begin/SR:.2f}-{end/SR:.2f}s: {diagnostic}", flush=True)
    result["_ctc"] = diagnostic
    # Always preserve one output entry per input unit. A failed line cannot
    # shift every following line; unknown characters never consume a frame.
    for a, b in groups:
        word = {"word": text[a:b]}
        hits = [timed[i] for i in range(a, b) if i in timed]
        if hits:
            word.update(start=round(hits[0][0], 3), end=round(hits[-1][1], 3),
                        score=round(float(np.mean([h[2] for h in hits])), 3))
        result["words"].append(word)
    return result


def align(transcript, audio, language, device, model_name=None, algorithm="auto"):
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    from analyzer_compat import progress
    from gpu import cached_model

    from diagnostics import event
    started = time.perf_counter()
    model_id = model_name or MODELS.get(language)
    options = {}
    if model_id is None and language in MMS_LANG:
        model_id = "facebook/mms-1b-all"
        options = {"target_lang": MMS_LANG[language]}
    if model_id is None:
        raise RuntimeError(f"No wav2vec2 CTC checkpoint configured for language {language}")

    def load():
        progress(80, f"Loading wav2vec2 alignment model ({language})...")
        print(f"[nightingale:LOG] wav2vec2 CTC model={model_id} language={language} device={device}", flush=True)
        from model_download import report_hf_downloads
        with report_hf_downloads(model_id):
            processor = AutoProcessor.from_pretrained(model_id, **options)
            model = Wav2Vec2ForCTC.from_pretrained(
                model_id, **options, **({"ignore_mismatched_sizes": True} if options else {}),
            )
        return processor, model

    event("alignment", "wav2vec2", "model_selected", model=model_id, language=language, device=device, algorithm=algorithm)
    with cached_model((f"wav2vec2:{model_id}", language, device, tuple(options.items())), device, load,
                      lambda value: value[1], loading_bytes=int((4 if options else 1.3) * 1024 ** 3)) as (processor, model):
        return _align_loaded(transcript, audio, language, device, model_id, algorithm, model, processor, started)


def _align_loaded(transcript, audio, language, device, model_id, algorithm, model, processor, started):
    from analyzer_compat import progress

    vocab = {k.lower(): v for k, v in processor.tokenizer.get_vocab().items()}
    blank = model.config.pad_token_id
    if blank is None:
        blank = processor.tokenizer.pad_token_id
    if blank is None:
        raise RuntimeError("CTC model has no blank token")
    delimiter = getattr(processor.tokenizer, "word_delimiter_token", None)
    # Restrict dictionary to the actual CTC output head. Added tokenizer
    # special tokens may exist outside the model's output dimensions.
    vocab = {k: v for k, v in vocab.items() if 0 <= v < model.config.vocab_size}
    if not 0 <= blank < model.config.vocab_size:
        raise RuntimeError(f"CTC blank id {blank} is outside the model output head")
    if language == "ja":
        kana_count = sum(len(k) == 1 and "ぁ" <= k <= "ゖ" for k in vocab)
        print(f"[nightingale:LOG] Japanese CTC vocab: {len(vocab)} entries, "
              f"{kana_count} hiragana, blank={blank}, tokenizer_pad={processor.tokenizer.pad_token_id}",
              flush=True)

    progress(81, f"Aligning lyric timestamps ({language})...")
    work_started = time.perf_counter()
    segments = [
        _align_segment(seg, audio, model, processor, vocab, blank, delimiter,
                       language, device, algorithm) for seg in transcript
    ]
    words = [word for seg in segments for word in seg["words"]]
    diagnostics = [seg.pop("_ctc") for seg in segments]
    audio_seconds = sum(max(0.0, min(len(audio) / SR, seg["end"]) - max(0.0, seg["start"])) for seg in transcript)
    from diagnostics import alignment_windows
    alignment_windows(model_id, language, transcript, segments, metrics=diagnostics,
                      seconds=time.perf_counter()-work_started, audio_seconds=audio_seconds)
    if audio_seconds > 0:
        elapsed = time.perf_counter() - started
        print(f"[nightingale:LOG] wav2vec2 {language} alignment: {elapsed:.2f}s for {audio_seconds:.2f}s cue audio (RTF={elapsed / audio_seconds:.3f})", flush=True)
    if transcript and not any("start" in word for word in words):
        matched = sum(d["matched"] for d in diagnostics)
        reasons = ", ".join(sorted({d["reason"] for d in diagnostics}))
        raise NoAlignmentError(
            f"wav2vec2 ({language}, {model_id}) could not align any lyric tokens: "
            f"{matched} vocabulary matches across {len(segments)} windows; {reasons}",
            matched_tokens=matched,
        )
    return {"segments": segments, "word_segments": words}
