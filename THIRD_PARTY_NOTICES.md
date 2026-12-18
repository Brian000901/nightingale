# Third-Party Notices & Model License Boundaries

Nightingale integrates adapters for external open-source models and public lyrics services. **No model weights or proprietary third-party lyrics datasets are bundled or redistributed in Nightingale's source repository or deliverable packages.** All ML weights are downloaded on demand by the user at runtime into the local `models` cache directory.

## ML Models (On-Demand Download Only — Never Bundled)

| Component | Upstream Repository / Source | Pinned Revision | License | Commercial Use | Distribution Policy in Nightingale |
| --- | --- | --- | --- | --- | --- |
| Mel-Band RoFormer (Vocal/Instrumental) | `KimberleyJSN/melbandroformer` | `ac9b0614ab3cd7f77219e18ba494dfd93956c348` | MIT | Permitted | On-demand download; Demucs (`htdemucs`, MIT) fallback |
| BS-RoFormer Karaoke (Lead/Backing) | `becruily/bs-roformer-karaoke` | `0d66103c6b79c0dd0e9efd38ca70db7042f6f695` | **Unstated** | **Unclear / User Responsibility** | Optional adapter only; downloaded on demand; never bundled; disabling `backing_vocals_in_karaoke` skips it cleanly |
| RMVPE (50 Hz Vocal Pitch) | `lj1995/VoiceConversionWebUI` (`rmvpe.pt`) | `rmvpe.pt` | Code: MIT / **Weights: Unstated** | **Unclear / User Responsibility** | Optional adapter only; downloaded on demand; never bundled; autocorrelation CPU fallback available |
| Qwen3-ASR-1.7B (Lyrics Verify & Fallback ASR) | `Qwen/Qwen3-ASR-1.7B` | `7278e1e70fe206f11671096ffdd38061171dd6e5` | Apache-2.0 | Permitted | On-demand download; Whisper (MIT) fallback |
| MMS-300M Forced Aligner | `MahmoudAshraf/mms-300m-1130-forced-aligner` (derived from Meta MMS) | `49402e9577b1158620820667c218cd494cc44486` | **CC-BY-NC-4.0 (Non-Commercial Only)** | **Not Permitted** | Default for personal/non-commercial use; downloaded on demand, never bundled. For commercial deployments, select the Apache-2.0 `wav2vec2` aligner in Settings |
| wav2vec2 Forced Aligners (JA / ZH / EN) | `jonatasgrosman/wav2vec2-large-xlsr-53-japanese`, `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, `facebook/wav2vec2-base-960h` | Upstream default | Apache-2.0 | Permitted | Selectable Apache-2.0 alternative (`align_backend = "wav2vec2"`); on-demand download |
| Demucs (`htdemucs`) | `facebookresearch/demucs` | PyPI `demucs>=4.0.0` | MIT | Permitted | Existing fallback separator |
| Whisper / WhisperX | `openai/whisper`, `m-bain/whisperX` | PyPI `whisperx` | MIT / BSD-4-Clause | Permitted | Existing fallback ASR & alignment |

## External Lyrics Providers

| Provider | Endpoints Used | Authentication | Caching & Redistribution Policy |
| --- | --- | --- | --- |
| **LRCLIB** (`lrclib.net`) | `GET https://lrclib.net/api/search` | None (public API) | Positive-only local cache (30-day TTL); no negative caching; never bundled into `.nge` exports |
| **NetEase Cloud Music** (`music.163.com`) | `POST https://music.163.com/api/search/get/web`, `GET https://music.163.com/api/song/lyric` | **None** (strictly unauthenticated public legacy endpoints; no accounts, cookies, `MUSIC_U`, or credential bypass) | Optional toggle (`netease_lyrics_enabled`); positive-only local cache; no negative caching; strict timeouts & `-460`/`429` circuit breaker; unofficial public endpoint subject to upstream availability and terms |

## Clean-Room Attribution

The pipeline architecture, signal-processing parameters (50 Hz RMVPE framing, octave-folded scoring, two-stage karaoke backing mix, positive-only lyrics caching, and MMS/wav2vec2 forced alignment) are informed by the architectural design documented in `docs/research/miyoria-karaoke.md` and implemented from scratch for Nightingale's Rust (`app-core`/`app-api`), Python (`app-core/analyzer`), and TypeScript/React (`client/src`) codebase. No third-party proprietary or GPL/AGPL source code was copied into this repository.
