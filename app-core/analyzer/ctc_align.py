"""Standalone CTC Viterbi forced alignment, with no WhisperX dependency."""
import numpy as np


def viterbi_spans(emission, tokens, blank=0):
    """Align token ids against frame log probabilities.

    Returns one score/start/end per target (end exclusive). Repeated target
    tokens require an intervening blank. Only backpointers are kept for all
    frames, so a full song does not allocate a dense float trellis.
    """
    emission = np.asarray(emission, dtype=np.float32)
    tokens = np.asarray(tokens, dtype=np.int64)
    frames, vocab = emission.shape
    n = len(tokens)
    if not n:
        return []
    if np.any(tokens == blank) or np.any(tokens < 0) or np.any(tokens >= vocab):
        raise ValueError("Invalid CTC target")
    if frames < n + np.count_nonzero(tokens[1:] == tokens[:-1]):
        return None

    states = np.full(n * 2 + 1, blank, dtype=np.int64)
    states[1::2] = tokens
    size = len(states)
    if frames * size > 160_000_000:
        raise RuntimeError("CTC alignment is too long; provide line timings or split the song")
    skip = np.zeros(size, dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    path = np.zeros((frames, size), dtype=np.uint8)
    prev = np.full(size, -np.inf, dtype=np.float32)
    prev[:2] = emission[0, states[:2]]
    for t in range(1, frames):
        current = prev.copy()
        step = np.zeros(size, dtype=np.uint8)
        one = prev[:-1] > current[1:]
        current[1:] = np.maximum(current[1:], prev[:-1])
        step[1:][one] = 1
        two = skip[2:] & (prev[:-2] > current[2:])
        current[2:][two] = prev[:-2][two]
        step[2:][two] = 2
        path[t] = step
        prev = current + emission[t, states]

    state = size - 1 if prev[-1] >= prev[-2] else size - 2
    if not np.isfinite(prev[state]):
        return None
    trajectory = np.empty(frames, dtype=np.int32)
    for t in range(frames - 1, -1, -1):
        trajectory[t] = state
        state -= int(path[t, state])

    starts = np.flatnonzero(np.r_[True, trajectory[1:] != trajectory[:-1]])
    ends = np.r_[starts[1:], frames]
    spans = []
    for start, end in zip(starts, ends):
        state = trajectory[start]
        if state % 2:
            token = states[state]
            score = float(np.exp(emission[start:end, token]).mean())
            spans.append({"start": int(start), "end": int(end), "score": score})
    return spans if len(spans) == n else None


def forced_align_segment(emission, tokens, blank_id):
    """Use the native CTC kernel if available; otherwise use standalone Viterbi.

    Only the dynamic-programming algorithm falls back to CPU. The logits still
    come from the same wav2vec2 model, never another alignment model.
    """
    try:
        import torch
        from torchaudio.functional import forced_align, merge_tokens
        log_probs = torch.from_numpy(np.ascontiguousarray(emission, dtype=np.float32))
        targets = torch.tensor([tokens], dtype=torch.int32)
        labels, scores = forced_align(log_probs.unsqueeze(0), targets, blank=blank_id)
        spans = merge_tokens(labels[0], scores[0].exp(), blank=blank_id)
        if len(spans) == len(tokens):
            return [{"start": s.start, "end": s.end, "score": s.score} for s in spans]
    except (ImportError, RuntimeError, OSError, AttributeError, ValueError):
        pass
    return viterbi_spans(emission, tokens, blank_id)


def add_wildcard_column(emission, blank_id: int):
    """Append a synthetic wildcard class to ``emission`` (the per-frame max
    logit across every non-blank class) so a character outside the model's
    dictionary can still be used as a forced_align target instead of
    aborting the whole segment. Returns ``(expanded_emission, wildcard_id)``.
    Shared with :func:`wav2vec2_bert_align.wav2vec2_bert_align`, which has
    the same out-of-vocabulary problem against a different model/dictionary.
    """
    import torch
    non_blank_mask = torch.ones(emission.size(1), dtype=torch.bool, device=emission.device)
    non_blank_mask[blank_id] = False
    wildcard_col = emission[:, non_blank_mask].max(dim=1).values
    expanded = torch.cat([emission, wildcard_col.unsqueeze(1)], dim=1)
    return expanded, expanded.size(1) - 1

