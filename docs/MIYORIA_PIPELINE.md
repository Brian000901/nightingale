# Miyoria Karaoke Pipeline in Nightingale

This document describes the end-to-end Miyoria-inspired karaoke analysis, lyrics, alignment, and scoring pipeline integrated into Nightingale (`feature/miyoria-karaoke`), including fallback chains, settings, model management, cache layout, and backward-compatibility guarantees.

## Architecture & Fallback Order

Every new stage is optional, GPU-aware (CUDA -> MPS -> CPU), and degrades cleanly to Nightingale's existing pipeline if a model, GPU, or external provider is unavailable:

### 1. Stem Separation (`app-core/analyzer/roformer_split.py`)
- **Stage 1 (Vocals vs Instrumental):**
  1. `Mel-Band RoFormer` (`KimberleyJSN/melbandroformer`, MIT) — default when `separator = "roformer_2stage"`.
  2. `Demucs` (`htdemucs`, MIT) — automatic fallback if Mel-Band RoFormer is unavailable or fails.
  3. `UVR` (`audio-separator`, MIT) — existing separator preserved as selectable option (`separator = "karaoke"`) and final fallback.
- **Stage 2 (Lead Vocal vs Backing Harmonies):**
  1. `BS-RoFormer Karaoke` (`becruily/bs-roformer-karaoke`, unstated license — on-demand download only) when `backing_vocals_in_karaoke = true`.
  2. Computes `backing = vocals - lead` after aligning sample rate, channel count, and exact sample length.
  3. Mixes `karaoke = instrumental + backing`, normalizes to `-16 dB` loudness target with peak limiting `<= 0.89`, and encodes `<hash>_karaoke.m4a` plus standard `<hash>_instrumental.mp3` and `<hash>_vocals.mp3` so existing playback continues unchanged.
  4. **Non-destructive fallback:** If Stage 2 fails or its weights are unavailable, Stage 1 `instrumental` and `vocals` are preserved intact without failing the song.

### 2. Pitch Reference & Official Scoring (`app-core/analyzer/rmvpe_pitch.py`, `client/src/features/playback/lib/pitch/score-engine.ts`)
- **Extraction (`rmvpe_pitch_enabled = true`):**
  - Runs RMVPE on the isolated lead vocal (100 Hz internal -> `-30 dB` RMS gate -> `clean_f0` 40 ms gap bridge, 500 ms octave-jump folding, 5-frame median spike filter -> downsampled to **50 Hz / 20 ms frames**).
  - Never invents pitch in unvoiced regions (`null` MIDI + `voicing[i] = false`).
  - Falls back to CPU or `autocorr_fallback` when RMVPE weights or GPU are unavailable.
  - Persists `<hash>_pitch_ref.json` alongside the transcript.
- **Scoring:**
  - **Realtime microphone singing:** `PlaybackMicProvider` loads `<hash>_pitch_ref.json` via `load_pitch_reference` and feeds `LiveRmvpeScorer` inside `usePitchScoring` (octave-invariant, key-offset-aware, frame-deduplicated). Legacy analyzed songs without `<hash>_pitch_ref.json` transparently fall back to Nightingale's existing `pitchy` reference-buffer scorer.
  - **Recorded performances & streaming chunks:** Exposed via `score_voice_recording` and `score_voice_stream_chunk` IPC commands (`app-api` -> `app-core` -> Python analyzer `server.py`).

### 3. Lyrics Providers & ASR Verification (`app-core/src/lyrics.rs`, `lyrics_netease.rs`, `lyrics_cache.rs`, `yrc.rs`, `qwen_asr_verify.py`)
- **Providers:**
  1. **LRCLIB** (`https://lrclib.net/api/search`, 5 s per-request timeout, 18 s total budget).
  2. **NetEase Cloud Music** (`music.163.com`, optional via `netease_lyrics_enabled = true`): uses **public unauthenticated legacy endpoints only** (`/api/search/get/web`, `/api/song/lyric`) — **no account, cookies (`MUSIC_U`), or credential bypass**. Includes 6 s timeout, strict JSON validation, `-460`/`403`/`429` in-memory circuit breaker, YRC word-timed parsing (`yrc.rs`), and credit-line stripping (`lrc.rs`).
- **Matching & Caching:**
  - Traditional -> Simplified Chinese folding + Katakana -> Hiragana folding + NFKC normalization.
  - Cover-version filtering (`cover`, `翻唱`, `歌ってみた`, `tribute`, etc.) unless the song itself requests a cover.
  - **Positive-only disk cache** (`<songs_cache_dir>/lyrics_provider_cache/`, 30-day TTL, never exported into `.nge` bundles). **No negative caching:** misses, `nolyric`, timeouts, and rate limits are never written to disk so they remain retryable later.
- **ASR Verification & Fallback (`asr_verify_lyrics = true`):**
  - `Qwen/Qwen3-ASR-1.7B` (Apache-2.0) checks provider lyrics line-by-line (`matched >= 0.75`, `uncertain >= 0.50`) and produces song-level verdicts (`kept`, `doubtful`, `wrong_song`, `unchecked`).
  - Good provider lyrics (`kept` / `doubtful` / `unchecked`) are **never** silently overwritten.
  - When provider lyrics are missing or `wrong_song`, Qwen3-ASR runs 20–30 s quiet-chunked transcription, falling back to Nightingale's existing Whisper / Parakeet engines if unavailable.

### 4. Forced Alignment & Per-Character Pitch (`app-core/analyzer/mms_align.py`)
- **Fallback Chain:**
  1. **MMS-300M Forced Aligner** (`MahmoudAshraf/mms-300m-1130-forced-aligner`, **CC-BY-NC-4.0**, default when `align_backend = "mms"`).
  2. **wav2vec2** (`jonatasgrosman/wav2vec2-large-xlsr-53-*` / `facebook/wav2vec2-base-960h`, **Apache-2.0**, selectable via `align_backend = "wav2vec2"` for commercial-safe setups).
  3. **CTC / WhisperX** — existing alignment backends preserved as fallback.
- **Timing & Pitch Slicing:**
  - Estimates ±45 s vocal offset (`best_vocal_offset`), runs exact NumPy CTC Viterbi forced alignment, validates lines (`line_sanity_check`), emits word-level and character-level timings, and slices the 50 Hz RMVPE pitch contour per character (`slice_pitch_by_character`, explicitly handling spaces, punctuation, unvoiced frames, unreliable pitch, and melisma runs).

## Managed Model Downloads & Cache Layout

- All new models are managed on demand by `app-core/analyzer/models.py` with pinned Hugging Face revisions, optional SHA-256 verification, atomic `.part` downloads, cancellation, and offline error reporting.
- **No model weights are committed to Git or bundled into release archives.**
- Models are stored under Nightingale's configured `models_dir()` (`~/.nightingale/models/` by default).
- Query/download IPC commands: `list_karaoke_models` and `download_karaoke_model`.

## Settings & Persisted Config Migration

- `AppConfig` schema version bumped to `CONFIG_SCHEMA_VERSION = 2` and `ANALYZER_SETUP_REFRESH_VERSION = 2`.
- New persisted fields (all optional with safe defaults):
  - `config_schema_version`: `2`
  - `separator`: default `"roformer_2stage"` (`"karaoke"` and `"demucs"` preserved)
  - `backing_vocals_in_karaoke`: default `true`
  - `rmvpe_pitch_enabled`: default `true`
  - `asr_verify_lyrics`: default `true`
  - `netease_lyrics_enabled`: default `true`
  - `align_backend`: default `"mms"` (`"wav2vec2"`, `"whisperx"`, `"ctc"`, `"qwen"`, `"wav2vec2_bert_2pass"` preserved)
- `AppConfig::migrate_settings()` preserves any explicit legacy user overrides (`separator`, `align_backend`, `asr_engine`) while populating safe defaults for newly added toggles.
- Existing analyzed songs in SQLite and `<songs_cache_dir>` load without re-analysis; users can explicitly re-analyze individual songs whenever they want the upgraded stems/pitch/alignment.
