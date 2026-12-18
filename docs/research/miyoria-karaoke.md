# Miyoria Karaoke Forensic Research & Nightingale Integration Design

**Audit Date:** 2026-12-18  
**Target Repository (Verified):** [`owenliu0924/Miyoria`](https://github.com/owenliu0924/Miyoria) (HEAD `76588fb67949219e278c8dfe3c6591d3f409df24`, pushed `2026-12-13T00:49:39Z`)  
**Note on Original Repository Name:** `owen0924/miyoria` does **not** exist on GitHub (`GET https://api.github.com/repos/owen0924/miyoria` returns **HTTP 404 Not Found**). The verified owner and repository name is **`owenliu0924/Miyoria`**. The user-attached archive (`Miyoria-76588fb67949219e278c8dfe3c6591d3f409df24/`) matches `main` HEAD `76588fb67949219e278c8dfe3c6591d3f409df24` (post-removal).  
**Integration Base Repository:** [`Brian000901/nightingale`](https://github.com/Brian000901/nightingale) (HEAD `48e29116e1913cbd63cdb456982320b5dd637339`, `2026-12-18 18:12:43 +0800`)

---

## Executive Summary

1. **Two Distinct Singing Systems Exist(ed) in Miyoria:**
   - **AI Cover Singing (`packages/sing/` + `workers/sing/`) — STILL PRESENT AT HEAD.** Miyoria herself sings covers of requested songs using `yt-dlp`, Mel-Band RoFormer / BS-RoFormer Karaoke stem splitting, and RVC/Seed-VC voice conversion, played into Discord voice and OBS.
   - **Online User-Sings Karaoke (`packages/play/karaoke/` + `workers/sing/karaoke*.py` + `apps/panel/src/pages/public/karaoke/` + `apps/overlay/src/karaoke*.ts`) — REMOVED IN PR #138.** Built over 5 days (2026-11-17 to 2026-11-22, ~40,000+ lines including tests) across PRs #71–#98, and cleanly removed on **2026-12-12** in **PR #138 (`cut-karaoke-threads-watch`, merge SHA `526a70b046e741e63b0280f53fd2c21685cc5cd4`)** to refocus Miyoria on its core AI VTuber streaming scope.
2. **100% of the Deleted Karaoke Implementation Is Publicly Reachable in Git History:**
   - No force-push or history rewrite occurred. The last `main` commit containing the complete online karaoke stack is **`f7ddf556748f020fdbfb526210988979ae245617`** (`2026-12-01 07:02:38 +0800`), and the pre-removal branch commit **`44d7ca5c8d1a66444b689d4dd8f0ffbb9cad13eb`** (`2026-12-12 16:43:54 +0800`) additionally contains Owen Liu's 560-line engineering postmortem (`docs/archive/karaoke.md`), which remains at HEAD alongside `docs/design/karaoke.md` and a minimal SQLite schema stub in `packages/play/karaoke/src/store.ts`.
3. **All 5 Clues from the User's Screenshot Are Verified Against Primary Source Code:**
   - Every single model, repo ID, file name, scoring mechanism, and license note matches the pre-removal Miyoria implementation verbatim (with two subtle nuances documented in Goal 2: `becruily/bs-roformer-karaoke` runs on the **whole mix** by default rather than the vocals stem, and `aligner` defaulted to `w2v` in Step 2 before being switched to `mms` in commit `b80c073aa`).
4. **High-Leverage Integration into `Brian000901/nightingale`:**
   - Nightingale already has a mature Rust + Tauri/Axum + React + persistent Python analyzer architecture (`app-core/analyzer/server.py`, `stems.py`, `align.py`, `cjk.py`, `qwen_align.py`, `ctc_align.py`, `wav2vec2_bert_2pass.py`).
   - Integrating Miyoria's pipeline into Nightingale does **not** require a rewrite: Nightingale should **upgrade** its single-pass `aufr33/viperx` UVR model to Miyoria's 2-stage `KimberleyJSN/melbandroformer` + `becruily/bs-roformer-karaoke` (`karaoke.m4a` + clean lead stem), **add** server-side 50 Hz RMVPE reference pitch extraction + deterministic 4-component `scoreSinging`, **add** Qwen3-ASR-1.7B lyric verification (fixing blind LRCLIB trust and Whisper hallucinations) + NetEase fallback, and **add** MMS-300M (opt-in non-commercial) / `w2v` (Apache-2.0 default) CTC forced alignment alongside Nightingale's existing aligners.

---

## GOAL 1 — Forensic Git History & Removal Audit

### 1.1 Repository & Reachability Verification

All public GitHub API routes and full git refs were audited (raw JSON saved in `evidence/github_api_audit.json`):

| Check | Endpoint / Command | Result |
|---|---|---|
| Original prompt slug | `GET /repos/owen0924/miyoria` | **HTTP 404 Not Found** (`{"message":"Not Found"}`) |
| Verified repository | `GET /repos/owenliu0924/Miyoria` | **HTTP 200 OK** — `default_branch: "main"`, 97 stars, 3 forks, 27 remote branches, 2,407 total commits across all refs |
| Attached user zip | `user_uploaded/miyoria` | Snapshot of `Miyoria-76588fb67949219e278c8dfe3c6591d3f409df24/` (3,418 entries; post-removal HEAD, containing only 12 remaining `karaoke`-named paths) |
| Removal PR | `GET /repos/owenliu0924/Miyoria/pulls/138` | **Merged** `2026-12-12T09:40:06Z` (`17:40:06 +0800`), title: `refactor(core): remove online karaoke, the watch feature and the Threads extension`, `merge_commit_sha: 526a70b046e741e63b0280f53fd2c21685cc5cd4` |
| Remote branch retention | `git show-ref` | `refs/remotes/origin/cut-karaoke-threads-watch` points to `5c6ac19c4fa9e1c4347c53354f83975734065c85` (PR #138 head). No unreachable/dangling commit recovery was needed because full history is intact on `main`. |

### 1.2 Chronological Lifecycle of Online Karaoke (Implementation → Removal)

Full commit list exported to `evidence/miyoria_karaoke_commits.txt`. Key milestones:

| Phase | Date (+08:00) | PR / Branch | Key Commit SHA(s) | Author | Summary |
|---|---|---|---|---|---|
| **Vocal/Lead Split Foundation** | 2026-11-08 to 2026-11-09 | `main` | `3140009edf69cb892445973c85cb68c260314379`, `816ea7c439ed25febf43de27ac87846d6765576a`, `7b9c4d66e75f9929830253433469823b83701ff8` | Owen Liu | Added Kim's Mel-Band RoFormer (replacing `htdemucs`), then `becruily/bs-roformer-karaoke` reading the whole mix for lead/backing separation (still live at HEAD). |
| **Lyrics Search (LRCLIB + NetEase + LLM)** | 2026-11-09 | `main` | `321f91960cb65a4e4fda528add220419481c3aa0`, `aab42f353b6709f39eb66d61fea8c2d7604c579d` | Owen Liu | Added LRCLIB + NetEase public API + LLM fallback + fit checks (`workers/sing/lyrics.py`, still live at HEAD). |
| **Design & Owner Decisions** | 2026-11-17 | `main` | `f32072e07b71a5515f82cd0818efb9f136708fcc`, `fcdba3084a63860de12af229b2a327d26cb64896` | Owen Liu | Authored `docs/design/karaoke.md` (1,110 lines): curve-based scoring (not note-based), two-layer pitch (fast browser + accurate server), lyric-driven notes. |
| **Step 1: Solo Web Karaoke** | 2026-11-18 | PR #71 (`v5p5d`) | `a2540d7482845e6814c17443ca101eae5f94c176`, `14b9682ef5a1976732c3cfa026d651f02ae97a16`, `19955f3e056b7923ae58acc6612ad4b471988ea7`, `7fe8e038b40a907bb03c3d25af21059eda6cbd0a`, `99f4a28e192103b088b685dd3916df3a98ab180a` | Owen Liu | Added `purpose: "karaoke"` worker pipeline (`karaoke.py`, `melody.py`), shared TypeScript `scoreSinging`, `packages/play/karaoke`, member page + `pitchy` AudioWorklet. |
| **Step 2: ASR Verification & Forced Alignment** | 2026-11-18 | PR #75 (`v5p5h`) | `886393cd76f97307e8c564f452455fe90c6e64a1`, `ec2c3617ed6214589fa433de21140e5f57fda830`, `010fd82b8f3c3b77adbb65da3cf8b459c5bd0fe7` | Owen Liu | Added `lyricstage.py`, `lyricsync.py`, `readings.py`, `alignenv.py`, `workers/sing/align/run.py` (Qwen3-ASR-1.7B + wav2vec2/MMS), `reference.json` v2, key shifting (`rubberband`). |
| **Step 3: KTV UI, Video & Recorded Official Score** | 2026-11-18 | PR #77 (`v5p5i`) | `0c8f5d2589f1b64a49349319e741b755789e16cc`, `55523f3330b1ebd8362f455502ca5ce20bd310c0`, `3b7b563d270e495ab242bfa842e08e61f1a82dbe` | Owen Liu | Added `video.mp4` background generation, `POST /karaoke/voice` RMVPE official scoring of recorded audio, `placeRecording` alignment. |
| **Step 4: Multiplayer Rooms & Live Streaming RMVPE** | 2026-11-18 | PR #78 (`v5p5j`) | `26c223504078c09368efb060fb13bc1e67b9980f`, `e5ef0bd00e0740247902e7840b02a7498b102049`, `87d42a9bda155ad39f381ca419551bf8794cb123` | Owen Liu | Added `karaoke_stream.py` (`POST /karaoke/stream`), 16 kHz µ-law streaming from AudioWorklet, `rooms.ts` (up to 8 singers), SSE events, fish-coin wallet. |
| **Step 5: OBS Stream Karaoke Scene** | 2026-11-18 | PR #79 (`v5p5k`) | `59327d03f39be12fab500ee267cdf2de68f0d8f4`, `2c6dd63a131eded811342f0b4826eb6907c57ac4`, `21c13de04848a6930b85e5a79cdaf395171a04d6` | Owen Liu | Added `play_karaoke.pcm`, fixed 2,000 ms stream delay, `AirPicker` single-singer voice relay, OBS overlay self-playback (`reroute_audio`). |
| **Step 6: Reference Editor** | 2026-11-18 | PR #80 (`v5p5l`) | `7421c5b6b307a1bc16fd63bd9bed94a5c336f557`, `603da7a92ac8891645bb9afde4b51ea1d9f2ca8`, `6c2b60dbd1500b1f98520e2ae39ce021c48f1d72` | Owen Liu | Added admin reference editor (`src/edit/`, `karaoke_references` DB table with optimistic concurrency). |
| **MMS Default + Room Fixes** | 2026-11-18 to 2026-11-22 | PRs #81, #82, #92, #98 | `b80c073aa4cf0fda923ea6b0cefee22ed93d09de`, `8f320993568f9b7afe75fd761bb2aef95ad05e7a`, `1d0e02b76fb55fd9ceb8980a6ff218a8b15c389b`, `94641c963facbe67bfd2043d19651098eb1b02f7` | Owen Liu | Switched default `aligner` to `mms` (`b80c073aa`), added `/me play karaoke`, fixed background-tab submission, added spectator cheers & per-Space rooms. |
| **Last Complete Pre-Removal Main Commit** | 2026-12-01 | PR #136 | `f7ddf556748f020fdbfb526210988979ae245617` | Owen Liu | Final `main` commit with full online karaoke intact (explicitly cited in `docs/archive/karaoke.md`). |
| **REMOVAL (PR #138)** | 2026-12-12 | PR #138 (`cut-karaoke-threads-watch`) | `44d7ca5c8d1a66444b689d4dd8f0ffbb9cad13eb`, `0844bdfe32af672781b1665a211910d6fa12aa9e`, `2e646cd319f29914214a316f5fd1c67d98299dde`, `12c954672be4ed64b8cf86cac13cbb957d8b330f`, `5c6ac19c4fa9e1c4347c53354f83975734065c85`, `526a70b046e741e63b0280f53fd2c21685cc5cd4` | Owen Liu | Archived postmortem (`docs/archive/karaoke.md`), deleted 63,095 lines across Core/panel/overlay/API/contracts (`0844bdfe`) and 10,445 lines across `workers/sing` (`2e646cd3`). |

### 1.3 Current Code vs. Deleted Code vs. Docs-Only at HEAD (`76588fb6`)

| Category | Exact Paths | Status at HEAD (`76588fb6`) |
|---|---|---|
| **CURRENT (Active AI Cover Pipeline)** | `workers/sing/engine.py`, `melband.py`, `bsroformer.py`, `leadsplit.py`, `pitch.py`, `lyrics.py`, `lyrics_align.py`, `lyricsllm.py`, `songs.py`, `cache.py`, `gpu.py`, `lease.py`, `server.py`, `service.toml`; `packages/sing/src/*` | **LIVE.** Still runs yt-dlp, `KimberleyJSN/melbandroformer` (fallback `htdemucs`), `becruily/bs-roformer-karaoke`, RMVPE (`seedvc_runtime.PitchExtractor` for RVC/Seed-VC conversion), and LRCLIB + NetEase + LLM lyrics lookup. |
| **CURRENT (Database Compatibility Stub)** | `packages/play/karaoke/src/{index,migrations,schema,store}.ts`, `packages/play/karaoke/test/store.test.ts`, `packages/contracts/events/src/karaoke.ts`, `packages/types/src/karaoke.ts` | **STUB ONLY.** Kept strictly so SQLite migrations 1–6 and historical event/ledger types do not break existing databases. No runtime routes, UI, or worker endpoints remain. |
| **DOCS / ARCHIVE ONLY** | `docs/archive/karaoke.md` (560 lines), `docs/design/karaoke.md` (1,110 lines) | **DOCS ONLY.** `docs/archive/karaoke.md` documents the exact final implementation and recovery command (`git restore --source=f7ddf556 -- ...`). |
| **DELETED (Removed in `0844bdfe` & `2e646cd3`)** | **Worker (`2e646cd3`):** `workers/sing/{karaoke.py, karaoke_stream.py, melody.py, lyricstage.py, lyricsync.py, readings.py, alignenv.py, align/run.py, align/pyproject.toml, align/uv.lock}`, `packages/contracts/workers/src/karaoke.ts`, 4 worker test suites.<br>**Core/API/UI/Overlay (`0844bdfe`):** `packages/play/karaoke/src/{service.ts, rooms.ts, air.ts, commands.ts, score/*, lyrics/*, edit/*}`, `packages/api/src/karaoke-routes.ts`, `packages/economy/src/karaoke-wallet.ts`, `apps/panel/src/pages/public/karaoke/*` (~12,000 lines), `apps/overlay/src/{karaoke*.ts, lanes*.ts, song-clock.ts, qr.ts}`. | **DELETED from HEAD**, 100% recoverable from `f7ddf556748f020fdbfb526210988979ae245617` or `44d7ca5c8d1a66444b689d4dd8f0ffbb9cad13eb`. |

---

## GOAL 2 — Verification Against User's Pipeline Clue

Every row below is verified directly against source files at pre-removal commit `44d7ca5c8d1a66444b689d4dd8f0ffbb9cad13eb` (identical to `f7ddf556` for all code) and cross-checked against current HEAD `76588fb6`.

| # | User Clue | Verdict | Current vs. Deleted | Primary File, Function & Manifest Evidence | Nuances / Exact Details |
|---|---|---|---|---|---|
| **1** | **Vocal/Instrumental Split:** Mel-Band RoFormer (`KimberleyJSN/melbandroformer`, fallback Demucs) | **CONFIRMED** | **CURRENT** (shared with AI covers; untouched by PR #138) | `workers/sing/service.toml:38-47` (`hf = "KimberleyJSN/melbandroformer"`, `file = "MelBandRoformer.ckpt"`, `revision = "ac9b0614ab3cd7f77219e18ba494dfd93956c348"`, 913 MB, `licence = "MIT"`); `workers/sing/melband.py:276` (`class MelBandRoformer`); `workers/sing/engine.py:41,94-102,628-706` (`default_separator`, `RealBackend._separate_melband`, `RealBackend._separate_on` using `demucs.pretrained.get_model("htdemucs")`). | Falls back to `htdemucs` automatically when `MelBandRoformer.ckpt` or `MelBandRoformer.yaml` is absent, or when `SING_SEPARATOR_MODEL` overrides it. Added in `816ea7c4` (2026-11-09). |
| **2** | **Lead vs Backing:** BS-RoFormer Karaoke (`becruily/bs-roformer-karaoke`) producing `karaoke.m4a` KTV track | **CONFIRMED** | **Split:** Lead split is **CURRENT**; `karaoke.m4a` encode is **DELETED** (`2e646cd3`) | `workers/sing/service.toml:50-70` (`hf = "becruily/bs-roformer-karaoke"`, `file = "bs_roformer_karaoke_frazer_becruily.ckpt"` + `config_karaoke_frazer_becruily.yaml`, `revision = "0d66103c6b79c0dd0e9efd38ca70db7042f6f695"`, 204 MB, license unstated); `workers/sing/bsroformer.py:52` (`class BSRoformer`); `workers/sing/leadsplit.py:35,46-98` (`LeadSplitter`); `workers/sing/karaoke.py:40,187-248` (`BACKING_FILE = "karaoke.m4a"`, `mix_parts`, `encode_backing`); `workers/sing/server.py:2056-2068,2219` (`_karaoke_parts`, `_run_karaoke`). | **Important nuance:** By default (`SING_LEAD_INPUT="mix"`), `becruily/bs-roformer-karaoke` runs on the **full song mix** (not just `vocals.wav`), because it was trained on mixes (10.06–10.10 dB MVSep SDR vs 8.90 dB for older `aufr33/viperx` on vocals). Backing vocal stem is computed as `backing = vocals - lead`, then `encode_backing` mixes `instrumental.wav + backing.wav` into `karaoke.m4a` (AAC 128 kbps, 48 kHz stereo, `+faststart`, -16 LUFS, peak ≤ 0.89). |
| **3** | **Pitch Extraction & Official Scoring:** RMVPE on `workers/sing` GPU, 50Hz MIDI reference curve from lead vocal, scores recorded/realtime mic | **CONFIRMED** | **DELETED** (`2e646cd3` & `0844bdfe`); `pitch.py` (`clean_f0`) & `seedvc_runtime.PitchExtractor` remain **CURRENT** | `workers/sing/engine.py:879-933` (`karaoke_f0`, `karaoke_f0_audio`, `karaoke_stream_release` via `seedvc_runtime.PitchExtractor`); `workers/sing/melody.py:28-140` (`CURVE_HZ = 50`, `RMS_GATE_DB = 30.0`, `gate_by_loudness`, `downsample`, `curve`); `workers/sing/karaoke.py:520-564` (`decode_voice`, `voice_pitch`); `workers/sing/karaoke_stream.py:255-350` (`Streams`, `provisional`, `final`); `workers/sing/server.py:2832,3022` (`POST /karaoke/voice`, `POST /karaoke/stream`); `packages/play/karaoke/src/score/score.ts` (`scoreSinging`). | RMVPE runs at 100 Hz (10 ms hop, 16 kHz), gated at -30 dB below voiced median RMS, cleaned via `pitch.clean_f0`, then downsampled 2:1 to **50 Hz MIDI** (2 decimals). **Scoring runs in Core (TypeScript `scoreSinging`)**, not on the Python worker: the worker returns 50 Hz MIDI + `level_db` + `floor_db`, and Core scores it against `reference.json`'s 50 Hz lead curve. Supports both recorded solo audio (`/karaoke/voice`) and 16 kHz µ-law realtime room streams (`/karaoke/stream`). |
| **4** | **Lyric Verification:** `Qwen3-ASR-1.7B` verifies LRCLIB/NetEase lyrics line-by-line or transcribes | **CONFIRMED** | **Split:** LRCLIB/NetEase lookup (`lyrics.py`) is **CURRENT**; Qwen3-ASR-1.7B verification/transcription is **DELETED** (`2e646cd3`) | `workers/sing/lyrics.py:48-49,292-340,584` (`search_lrclib`, `search_netease`, `fetch_netease_lyrics`, `find_lyrics`); `workers/sing/service.toml:85-192` (`hf = "Qwen/Qwen3-ASR-1.7B"`, `revision = "7278e1e70fe206f11671096ffdd38061171dd6e5"`, ~4.7 GB, `Apache-2.0`); `workers/sing/align/run.py:57-108` (`Recogniser`, `asr_step`); `workers/sing/lyricstage.py:29,154` (`ASR_NAME = "qwen3-asr-1.7b"`, `build`); `workers/sing/lyricsync.py:33-36,83-148` (`MATCHED = 0.75`, `UNCERTAIN = 0.5`, `KEEP_SHARE = 0.5`, `WRONG_SHARE = 0.2`, `coverage`, `windows`, `quiet_chunks`). | Runs in isolated subprocess (`workers/sing/align/.venv`, `qwen-asr==0.0.6`, `transformers==4.57.6`). Line-by-line window: `[start - 0.5s, next_start + 0.3s]` capped at 12s. If `matched < 20%` (`wrong_song`) or no lyrics found, falls back to full-song transcription in 20–30s quiet-split chunks. |
| **5** | **Forced Alignment:** MMS-300M (`MahmoudAshraf/mms-300m-1130-forced-aligner`), word/char timing, slicing pitch notes by character, CC-BY-NC-4.0 licence note; wav2vec2 Apache-2.0 alternative per-language | **CONFIRMED** | **DELETED** (`2e646cd3`) | `workers/sing/service.toml:76-83,195-434` (`hf = "MahmoudAshraf/mms-300m-1130-forced-aligner"`, `revision = "49402e9577b1158620820667c218cd494cc44486"`, 1.26 GB, `licence = "CC-BY-NC-4.0(只能非商業使用)"`; `w2v` alternatives: `jonatasgrosman/wav2vec2-large-xlsr-53-japanese`, `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`, `facebook/wav2vec2-base-960h`, all `Apache-2.0`); `workers/sing/align/run.py:109-194` (`CtcAligner`, `align_step`); `workers/sing/lyricsync.py:149-416` (`ctc_align`, `bars`, `line_check`, `unit_notes`, `merge_notes`); `workers/sing/readings.py` (`Lang`). | Default `aligner` was initially `w2v` in PR #75, then switched to **`mms`** in commit `b80c073aa` (2026-11-18) after `align-lab` benchmarks showed MMS passed 95.7% of lines on *Sakura no Uta* vs 13% for `w2v` and 0% for `Qwen3-ForcedAligner`. Slices pitch notes per aligned piece (`lyric-units-1`), splitting melismas ≥ 0.15s, with pitch-only (`pitch-runs-1`) fallback for unaligned lines. |

---

## GOAL 3 — End-to-End Miyoria Karaoke Architecture (From Evidence)

### 3.1 User-Sings Karaoke vs. AI Singing (Explicit Clarification)

- **Online Karaoke (`packages/play/karaoke`, deleted in PR #138) is 100% User-Sings Karaoke.** There is **no** singing synthesis, RVC, Seed-VC, or TTS model invoked during a karaoke song or round. Miyoria acts purely as a **host/commentator**: Core sends her an `Observation` (`game.karaoke`) after a round finishes, and her normal LLM turn posts a commentary line in the designated comment channel.
- **AI Cover Singing (`packages/sing`, still live at HEAD)** is a separate feature that shares the first half of `workers/sing` (`resolve` → `download` → `separate` → `lead`), then runs RVC (Applio) or Seed-VC (`rvcpass.py` / `seedvc_runtime.py`) to convert the lead vocal into Miyoria's voice and mixes it back with the instrumental.

### 3.2 Song Request & Preparation Pipeline (`workers/sing`)

1. **Request Intake:**
   - Solo: Member submits `POST /api/member/karaoke/songs { text }` (URL or search query; deduplicated by `url:<normalized>` or `query:<lower>`; capped at `daily_songs = 10`).
   - Discord: `/me play karaoke` opens a room (with fish-coin confirmation), `/me play karaoke song:` queues a song in the room or requests it.
   - Core (`KaraokeService` in `packages/play/karaoke/src/service.ts`) dispatches `POST /jobs { purpose: "karaoke", karaoke_lyrics, karaoke_video }` to the highest-ranked `sing` worker via `KaraokeWorkerKey` (`packages/sing/src/failover.ts`), polling every 3 s (`TICK_MS`).
2. **Download (`workers/sing/songs.py` + `engine.py`):**
   - `yt-dlp` resolves URLs against an allowlist (YouTube, Bilibili including `b23.tv`, etc.) or runs search; supports optional YouTube cookies (`82f10b6b`) and enforces `SING_MAX_SECONDS` (default 480 s).
   - Video download runs in parallel (`_start_video`) with audio stages, later transcoded/remuxed to muted H.264 `yuv420p` ≤ 720p, ≤ 1500 kbps, GOP 60, `+faststart` (`karaoke.py:make_video`).
3. **2-Stage Vocal Separation & Caching (`engine.py`, `leadsplit.py`, `cache.py`):**
   - **Stage 1 (`separate`, weight 0.32):** `KimberleyJSN/melbandroformer` (via `LeadSplitter` / `MelBandRoformer`, fp16 on CUDA) splits `source.wav` into `vocals.wav` + `instrumental.wav`. Falls back to `htdemucs` if weights/config are missing. Stems are cached under `<data>/<source_key>/` tagged by separator name (`c1916349`).
   - **Stage 2 (`lead`, weight 0.11):** `becruily/bs-roformer-karaoke` runs on the **whole mix** (`SING_LEAD_INPUT=mix`) to extract `lead.wav`; `backing.wav = vocals - lead`. If unavailable, falls back to `vocals.wav` (`lead.used = false`).
   - **Backing Encode (`encode`, weight 0.05):** `karaoke.py:encode_backing` mixes `instrumental.wav + backing.wav` (preserving harmonies like a KTV track), loudness-normalizes to **-16 LUFS** with peak ceiling **0.89** (-1 dBFS), and encodes `karaoke.m4a` (48 kHz stereo AAC 128 kbps, `+faststart`).
   - **On-Demand Key Shift (`POST /karaoke/{id}/keys`):** Uses FFmpeg `rubberband` filter (`pitch=2^(n/12):pitchq=quality:channels=together`) for ±6 semitones (`karaoke.k±N.m4a`), falling back to `asetrate + aresample + atempo` if `librubberband` is absent.
   - **Worker Cache (`cache.py`):** Karaoke outputs live in `<data>/_karaoke/k-<source_key>/` (`karaoke.m4a`, `reference.json`, `video.mp4`, `meta.json` written atomically last; plus on-demand `karaoke.k±N.m4a` and `play_karaoke[.k±N].pcm`). Evicted LRU alongside cover caches; Core caches fetched files in `cache_dir/<song>/` for `max(24h, video_keep_hours)`.
4. **Reference Pitch Curve (`reference`, weight 0.08 — `melody.py`):**
   - `RealBackend.karaoke_f0` runs RMVPE (`seedvc_runtime.PitchExtractor`) on mono `lead.wav` at 16 kHz / 10 ms hop (100 Hz).
   - `melody.gate_by_loudness` mutes frames > **30 dB** (`RMS_GATE_DB`) below the voiced median RMS (eliminating stem bleed).
   - `pitch.clean_f0` bridges unvoiced gaps ≤ 40 ms (log-linear), folds ±12 / ±24 semitone octave jumps within 3 semitones of a 500 ms running median, and applies a 5-frame median spike filter.
   - Downsampled 2:1 to **50 Hz MIDI** (rounded to 2 decimals, `null` for unvoiced).
   - Fallback pitch-only notes (`pitch-runs-1`) are sliced by 0.10 s smoothing, 0.65-semitone / 60 ms split threshold, 120 ms gap bridging, 80 ms min / 4.0 s max duration.
   - **Quality Gate:** Fails (`quality.ok = false`) if voiced ratio < 15% (`SING_KARAOKE_MIN_VOICED`) or note count < 30 (`SING_KARAOKE_MIN_NOTES`).
5. **Lyrics Fetching, Verification & Forced Alignment (`lyrics.py`, `lyricstage.py`, `lyricsync.py`, `readings.py`, `align/run.py`):**
   - **Lookup (`lyrics`, weight 0.03, parallel with `reference`):** Queries `lrclib.net/api/search` and `music.163.com/api/search/get/web` (NetEase), with LLM title-guessing fallback if direct queries miss.
   - **Isolated Subprocess (`alignenv.py` + `workers/sing/align/.venv`):** Because `qwen-asr==0.0.6` requires `transformers==4.57.6` while Seed-VC requires `transformers==4.46.3`, each ASR/alignment step spawns `workers/sing/align/run.py job.json out.json` with `HF_HUB_OFFLINE=1` (900 s timeout). Process exit immediately frees VRAM.
   - **Verification (`lyrics_asr`, weight 0.14, ~5.2 GB VRAM):** `Qwen/Qwen3-ASR-1.7B` transcribes each looked-up line window (`[start-0.5s, next_start+0.3s]`, max 12 s). Normalized `difflib` coverage classifies lines: `matched >= 0.75`, `uncertain >= 0.50`, `failed < 0.50`. Song verdict: `kept` (≥ 50% matched), `doubtful` (20–50%), `wrong_song` (< 20%). On missing lyrics or `wrong_song`, `quiet_chunks` splits `lead.wav` into 20–30 s chunks at energy minima and transcribes the entire song (`source: "heard"`).
   - **Forced Alignment (`lyrics_align`, weight 0.06, ~4.1 GB VRAM):** Runs on `matched` lines or `heard` chunks using custom NumPy CTC Viterbi (`lyricsync.ctc_align`):
     - `mms` (default since `b80c073aa`, CC-BY-NC-4.0): `MahmoudAshraf/mms-300m-1130-forced-aligner` with romanized inputs (pypinyin toneless / pykakasi Hepburn) + star token.
     - `w2v` (Apache-2.0): per-language `jonatasgrosman/wav2vec2-large-xlsr-53-{japanese,chinese-zh-cn}` and `facebook/wav2vec2-base-960h` with kana stand-ins (`KANA_STANDINS`).
   - **Line Sanity Check & Character-Sliced Notes:** Rejects bad alignments (bar > 6 s, voiced frames < max(2, 25%), > 25% bars < 60 ms, first unit > 1 s off line start). Valid aligned lines slice notes per piece (`lyric-units-1`), splitting melismas ≥ 0.15 s; unaligned lines keep `pitch-runs-1`. Any failure degrades gracefully to the previous stage ("Never worse than that").

### 3.3 Scoring, Mic Capture & Multiplayer Rooms

- **Browser Realtime Layer (`apps/panel/src/pages/public/karaoke/`):**
  - `getUserMedia` with `echoCancellation: false, noiseSuppression: false, autoGainControl: false` into `AudioContext({ latencyHint: 0 })`.
  - `pitch.worklet.ts` runs `pitchy` 4.1.0 (McLeod Pitch Method, 2048-sample window, 100 Hz hop) stamped with exact audio-clock midpoint time. Voiced hysteresis: `clarity >= 0.9` to enter (0.75 + ≤ 1 semitone to stay), RMS > `2 × noise_floor` (25th-percentile floor), 60–1400 Hz. Cleaned via `score/clean.ts` and packed as 50 Hz 1-byte quarter-semitone base64 (`track.ts`, ~12 KB per 4 min song).
  - Latency calibration (`Calibration.tsx` / `latency.ts`): 8 beeps at 1,320 Hz every 0.75 s, clap/sing onset detection, median offset stored per device in `localStorage`.
- **Server-Side Official Pitch Layer (`workers/sing`):**
  - **Solo (`POST /karaoke/voice`):** Browser records mono Opus/MP4 (32 kbps, ≤ 8 MiB) via `MediaRecorder` and uploads after singing. Worker decodes to 16 kHz WAV, runs RMVPE, deletes recording immediately, returns 50 Hz MIDI + `level_db` + `floor_db`. Core aligns recording start offset within ±500 ms against the browser's McLeod track (`placeRecording`).
  - **Multiplayer Rooms (`POST /karaoke/stream`):** `stream.worklet.ts` downsamples 48 → 16 kHz (windowed sinc, 16-tap Blackman) and encodes G.711 µ-law (128 kbps/singer). Sent in 0.4 s chunks to Core, which batches all singers in the room (up to 8) every 0.5 s to a **pinned** worker. Worker runs RMVPE over 1.0 s context + 0.15 s lookahead windows in memory only; on `end`, runs full-track `voice_pitch` so final score is **bit-identical** to whole-file scoring.
- **Shared Deterministic Scoring (`packages/play/karaoke/src/score/score.ts`):**
  - Pure TypeScript (no DOM/Node), shared by Browser (`RunningScore`), Core (`scoreSinging`, `StreamScore`), and Overlay.
  - Compares singer's 50 Hz curve directly against `reference.json`'s 50 Hz lead curve (notes are visual guide only). Per-phrase octave folding (median difference rounded to multiples of 12 semitones).
  - **4 Components (100 pts total):**
    1. **Pitch (60 pts):** `frameCredit` = 1.0 within `tolerance_cents` (50 ¢), linear decay to 0 at 100 ¢; ramped from `hit = 0.15` (0) to `0.90` (60).
    2. **Stability (15 pts):** Held reference spans (≥ 0.4 s within 0.6 semitones); 9-frame moving-average wobble std-dev ramped 12–60 ¢.
    3. **Rhythm (15 pts):** Onset offset median & MAD (`1.4826 × MAD`) across reference onsets after ≥ 60 ms rest; requires `calibrated: true` and ≥ 3 matched onsets (otherwise mirrors pitch ratio).
    4. **Expression (10 pts bonus, scaled by `min(1, hit / 0.6)`):** Vibrato (4.5–8 Hz, 15–100 ¢, ≥ 60% sinusoidal energy; max 4), Long Tone (≥ 1 s, 90% in-tolerance; max 3), Shakuri scoop (max 1.5), Fall (max 1.5).
  - **Anti-Cheat & Bleed Checks (`voiceChecks`):** Flags `bleed` (> 40% voiced during ≥ 5 s of unvoiced reference spans), `quiet` (< -48 dBFS or < 8 dB above floor), and `too_perfect` (> 90% frames ≤ 15 ¢). Flagged runs still display scores but are `unranked` and earn no prize.

### 3.4 Discord Voice / Go Live / Stage & OBS Rendering

- **Architectural Pivot (2026-11-18):** Originally designed to mix audio in Core and push into Discord Voice via `voice-node`. Changed before Step 5 so **the OBS Browser Source overlay (`apps/overlay/src/karaoke-player.ts` + `karaoke-audio.ts`) acts as the audio/video player**, routed through OBS (`reroute_audio: true` via `stage obs-setup`) into Discord Go Live. Miyoria's Discord voice channel remains strictly for her live hosting voice.
- **Fixed 2,000 ms Stream Delay (`stream_delay_ms`):** Core buffers singer µ-law chunks and emits `karaoke.stage` (1 Hz state/board/lanes), `karaoke.stage.lyrics` (round start), and `karaoke.stage.voice` (single singer selected by `AirPicker` — solo opt-in or leading singer with 4 s hold + 200 ms crossfade) over the event bus → Stage Link → overlay WebSocket. Late voice packets are dropped (replaced with silence) so backing never drifts.
- **Backing Playback on Overlay:** Core fetches `play_karaoke.pcm` (48 kHz mono s16le) from the worker so OBS Browser Source plays it directly via Web Audio `AudioBuffer` without relying on OBS Chromium's AAC codec support. Ducks to `0.35×` when Miyoria speaks.
- **Room Presence Guard:** Rooms can only open/start while Miyoria is in that server's Discord voice channel (`presence.ts`); leaving voice closes the room.

### 3.5 GPU Worker Topology, Arbitration & Fallbacks

- **Cluster Topology:** Multiple `workers/sing` nodes (e.g., friend's GPU PC primary + streaming PC fallback) register with Core via `hostd`.
- **GPU Arbitration (`gpu.py`, `lease.py`):** Karaoke preparation jobs always run as `share_only` (non-urgent) — they **never** evict TTS/ASR off the GPU (`POST /offload`). Voice scoring (`/karaoke/voice` waits ≤ 5 s; `/karaoke/stream` waits ≤ 0.3 s) acquires `voice_lock` opportunistically and immediately falls back to **CPU RMVPE** if a song job is active or GPU is busy.
- **Failure Fallbacks:**
  - Mel-Band RoFormer missing → `htdemucs`.
  - BS-RoFormer Karaoke missing → `vocals.wav` (no lead/backing split).
  - `align/.venv` or models missing / OOM → `unchecked` line-level lyrics + `pitch-runs-1` notes.
  - Video download/transcode fails → audio-only karaoke.
  - Worker live stream fails (3 consecutive failures or > 4 s lag) → room degrades to browser `RunningScore` estimate + post-song recording upload.

### 3.6 End-to-End Data-Flow Diagram

```mermaid
flowchart TD
    U["Member Browser (/karaoke) or Discord (/me play karaoke)"] -->|"POST /songs or /rooms"| CORE["Core (packages/play/karaoke + API)"]
    CORE -->|"POST /jobs {purpose: karaoke}"| W["workers/sing (GPU Worker)"]

    subgraph PREP["Song Preparation Pipeline (workers/sing)"]
        W --> YTDLP["yt-dlp: audio + parallel video"]
        YTDLP --> SEP1["Stage 1: Mel-Band RoFormer (fallback: htdemucs) -> vocals + inst"]
        YTDLP --> SEP2["Stage 2: BS-RoFormer Karaoke (on mix) -> lead; backing = vocals - lead"]
        SEP1 --> ENC["encode_backing: inst + backing -> karaoke.m4a (-16 LUFS, AAC 128k)"]
        SEP2 --> ENC
        SEP2 --> RMVPE["RMVPE (100Hz) -> RMS gate (-30dB) -> clean_f0 -> 50Hz MIDI curve"]
        YTDLP --> LYR["LyricsLookup: LRCLIB + NetEase + LLM"]
        LYR --> ASR["Subprocess align/.venv: Qwen3-ASR-1.7B line check / transcribe"]
        ASR --> FA["Subprocess align/.venv: MMS-300M (or wav2vec2) CTC align -> char notes"]
        RMVPE --> REF["reference.json v2 + video.mp4 + meta.json"]
        FA --> REF
    end

    REF -->|"Signed URLs (HMAC-SHA256)"| BROWSER["Singer Browser (Web Audio + Canvas Lanes)"]
    ENC -->|"karaoke.m4a"| BROWSER

    subgraph SING["Live Singing & Scoring"]
        BROWSER -->|"AudioWorklet: pitchy (McLeod 100Hz)"| EST["Live Estimate (scoreSinging)"]
        BROWSER -->|"Solo: MediaRecorder Opus -> POST /voice"| WVOICE["workers/sing: RMVPE (/karaoke/voice)"]
        BROWSER -->|"Room: AudioWorklet 16kHz u-law -> POST /audio"| CORE
        CORE -->|"Batched 0.5s -> POST /karaoke/stream"| WSTREAM["workers/sing: Windowed RMVPE (CPU fallback)"]
        WVOICE -->|"50Hz MIDI + level/floor"| SCORE["Core: scoreSinging + voiceChecks (bleed/quiet/too_perfect)"]
        WSTREAM -->|"Provisional & Final 50Hz MIDI"| SCORE
    end

    SCORE -->|"SQLite + Fish Coins + SSE Board"| BROWSER
    SCORE -->|"Observation (game.karaoke)"| AGENT["Miyoria LLM Host (Commentary)"]
    CORE -->|"karaoke.stage / lyrics / AirPicker voice (+2s delay)"| STAGE["Stage Link -> OBS Overlay (play_karaoke.pcm + Canvas)"]
    STAGE -->|"OBS Audio + Video"| DISCORD["Discord Go Live"]
```

---

## GOAL 4 — Nightingale (`Brian000901/nightingale`) Integration Design

### 4.1 Nightingale Baseline Architecture Audit (HEAD `48e29116`)

`Brian000901/nightingale` is a cross-platform **Rust (`app-core`, `app-api`) + Tauri / Axum Web Server + React (`client/src`) + persistent local Python analyzer (`app-core/analyzer/`)** karaoke application (licensed **GPL-3.0-or-later**). Brian's fork adds KTV Admin/User QR pairing (`docs/KTV.md`), online video import (`app-core/src/online_import.rs`), and multi-backend alignment.

Key existing components in Nightingale:
- **Analyzer Server (`app-core/analyzer/server.py`, `pipeline.py`):** Persistent loopback IPC worker spawned by Rust (`app-core/src/analyzer.rs`), using BLAKE3 `file_hash` caching in `CacheDir` (`app-core/src/cache.rs`).
- **Python Environment (`app-core/src/vendor.rs`):** Bootstraps `uv`, Python, and a single venv with `torch==2.10.0` (cu128/cu126/cpu), `torchaudio==2.10.0`, `demucs>=4.0.0`, `audio-separator[gpu]>=0.25`, `whisperx>=3.8.7rc1`, and `transformers>=5.13.0`. Analyzer scripts are embedded in the Rust binary via `include_str!` (`app-core/src/vendor_scripts.rs`).
- **Stem Separation (`app-core/analyzer/stems.py`):**
  - Default `separator="karaoke"` runs `audio-separator` with **`mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`** (single pass, outputs `{hash}_vocals_{key}_{tempo}.mp3` and `{hash}_instrumental_{key}_{tempo}.mp3`).
  - Fallback `separator="demucs"` runs `htdemucs`.
- **Lyrics & Alignment (`app-core/src/lyrics.rs`, `app-core/analyzer/align.py`, `transcribe.py`, `cjk.py`, `qwen_align.py`, `ctc_align.py`, `wav2vec2_bert_2pass.py`):**
  - Rust fetches LRCLIB (`lrclib_candidates`) with **no NetEase fallback** and **no ASR verification** — if LRCLIB returns wrong-song or mismatched lyrics, Nightingale aligns them blindly.
  - Transcription uses WhisperX (`large-v3`) or Parakeet TDT 0.6B v3 (`parakeet.py`).
  - Alignment supports 4 backends (`align_backend`): `whisperx` (Python Viterbi), `ctc` (`torchaudio.functional.forced_align`), `qwen` (`Qwen/Qwen3-ForcedAligner-0.6B-hf`), and `wav2vec2_bert_2pass` (English `hf-audio/wav2vec2-bert-CV16-en`). CJK tokenization (`cjk.py`) already bundles `fugashi`, `pykakasi`, `pypinyin`, `jieba`, `vumichien/wav2vec2-large-xlsr-japanese-hiragana`, and `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`.
- **Pitch Detection & Scoring (`client/src/features/playback/hooks/use-pitch-scoring.ts`, `lib/pitch/detect.ts`, `state.ts`, `microphone/hooks/use-mic-pitch.ts`):**
  - **100% client-side `pitchy` (McLeod Pitch Method)**! Nightingale decodes the MP3 `vocals` stem into an `AudioBuffer` in the browser and runs `pitchy` on *both* the reference vocals and the user's mic (2048 window, clarity ≥ 0.4, RMS ≥ 0.005, 80–1000 Hz) with simple semitone similarity (`SEMITONE_TOLERANCE = 6`). There is **no** RMVPE reference curve, **no** recorded/streaming server-side RMVPE official scoring, **no** 4-component breakdown (Pitch/Stability/Rhythm/Expression), and **no** bleed/anti-cheat check.

### 4.2 Conflict & Overlap Matrix (Nightingale vs. Miyoria)

| Capability | Existing Nightingale Implementation | Miyoria Equivalent | Decision | Rationale |
|---|---|---|---|---|
| **Vocal/Instrumental Split** | `stems.py:separate_stems_uvr` (`aufr33/viperx` via `audio-separator`) & `separate_stems` (`htdemucs`) | `KimberleyJSN/melbandroformer` + `becruily/bs-roformer-karaoke` (on mix) | **AUGMENT / UPGRADE** (`roformer_2stage` mode; keep `karaoke` UVR & `demucs` as fallbacks) | `becruily` BS-RoFormer achieves 10.06–10.10 dB lead SDR vs 8.90 dB for Nightingale's `aufr33/viperx` (which drops words on loud harmonies). Producing a clean `lead` stem dramatically improves RMVPE pitch and CTC alignment while keeping harmonies in the KTV backing track. |
| **Audio Output Format (`karaoke.m4a`)** | `pipeline.py:convert_to_mp3` → `{hash}_vocals_{key}_{tempo}.mp3` + `{hash}_instrumental_{key}_{tempo}.mp3` | `karaoke.m4a` (AAC 128k, 48 kHz, -16 LUFS, `+faststart`) | **COEXIST / ADD** (keep separate `vocals` guide track for Nightingale's guide-vocal mixer slider; optionally emit `karaoke.m4a` for KTV/web export & faststart streaming) | Nightingale has a live **guide-vocal volume slider** (`playback-volume-control.tsx`) that mixes `vocals` + `instrumental` in real time. Replacing separate stems with *only* `karaoke.m4a` would break guide-vocal mixing! Instead, store `{hash}_lead_{key}_{tempo}.m4a` (or `.mp3`) + `{hash}_karaoke_{key}_{tempo}.m4a` (inst + backing, -16 LUFS, `+faststart`). |
| **Reference Pitch Extraction** | Client-side `pitchy` over decoded `vocals` `AudioBuffer` (`use-pitch-scoring.ts`, `state.ts:analyzeReferencePitches`) | Server-side RMVPE 100 Hz → -30 dB RMS gate → `clean_f0` → 50 Hz MIDI (`melody.py`) | **REPLACE** (keep client `pitchy` fallback for legacy cached songs lacking `{hash}_pitch_ref.json`) | Eliminates browser CPU spike on song load, removes octave jumps/bleed in reference pitch, and yields accurate pitch guide bars. |
| **Live & Official Scoring** | Client-side `PitchScoring` (`state.ts`, `pitchSimilarity` with 6-semitone tolerance) | Shared deterministic `scoreSinging` (Pitch 60 + Stability 15 + Rhythm 15 + Expression 10) + optional server RMVPE (`/karaoke/voice` or `/karaoke/stream`) | **REPLACE scoring math; ADD optional post-song RMVPE official score** | Keeps Nightingale's zero-latency live pitch graph (using client `pitchy` + hysteresis + `clean.ts`), upgrades scoring math to Miyoria's 4-component curve-vs-curve model, and adds an opt-in "Official RMVPE Score" pass at song end via the local analyzer IPC. |
| **Lyrics Fetching** | Rust `app-core/src/lyrics.rs` (LRCLIB only) | LRCLIB + NetEase Cloud Music (`music.163.com`) + LLM fallback | **AUGMENT** (add NetEase provider in `app-core/src/lyrics.rs`) | Dramatically improves CJK/Mandopop/Anime coverage where LRCLIB lacks synced lyrics. |
| **Lyrics Verification & Transcription** | Blindly trusts LRCLIB; transcribes with WhisperX `large-v3` or Parakeet TDT v3 (`transcribe.py`, `parakeet.py`) | `Qwen/Qwen3-ASR-1.7B` line-by-line verification (`kept`/`doubtful`/`wrong_song`) + chunked transcription | **ADD** (`qwen3_asr` verification gate + `engine="qwen3_asr"` option; keep Parakeet/WhisperX as fallbacks) | Catches wrong-song LRCLIB matches before alignment and eliminates Whisper's Japanese outro hallucinations ("ご視聴ありがとうございました"). |
| **Forced Alignment** | `whisperx`, `ctc` (`torchaudio`), `qwen` (`Qwen3-ForcedAligner-0.6B`), `wav2vec2_bert_2pass` | `mms` (`MahmoudAshraf/mms-300m-1130-forced-aligner`, CC-BY-NC-4.0) + `w2v` (Apache-2.0 per-language) + `line_check` sanity gate | **ADD `mms` (opt-in non-commercial) + `line_check` gate; REUSE Nightingale's `ctc_align.py` & `cjk.py`** | Nightingale already has `ctc_align.py` (`torchaudio.functional.forced_align`) and `cjk.py` (`fugashi`, `pykakasi`, `pypinyin`, `vumichien` JA, `jonatasgrosman` ZH). Adding MMS-300M as an opt-in backend + Miyoria's `line_check` quality gate + character-sliced pitch notes gives the best of both worlds. |

### 4.3 Concrete Target Architecture & Exact File Map for Nightingale

#### A. New Files to Create

| File Path | Responsibility |
|---|---|
| `app-core/analyzer/roformer_split.py` | 2-stage vocal/lead separator: `KimberleyJSN/melbandroformer` (Stage 1) + `becruily/bs-roformer-karaoke` on mix (Stage 2) using `audio-separator` or bundled lightweight `melband.py`/`bsroformer.py` + safe YAML tuple loader (`load_config`), producing `lead.wav`, `backing.wav`, `instrumental.wav`, and mixing `karaoke.m4a` (-16 LUFS, 48 kHz AAC 128k, `+faststart`). |
| `app-core/analyzer/rmvpe_pitch.py` | Standalone RMVPE pitch extractor (16 kHz, 10 ms hop), RMS loudness gate (`-30 dB`), `clean_f0` (40 ms gap bridge, 500 ms octave folding, 5-frame median), 50 Hz MIDI downsampling, pitch-run note slicing (`pitch-runs-1`), and `score_voice_recording(audio_path)` for official post-song scoring. |
| `app-core/analyzer/qwen_asr_verify.py` | `Qwen/Qwen3-ASR-1.7B` loader & line-by-line LRCLIB/NetEase verifier (`matched ≥ 0.75`, `uncertain ≥ 0.50`, song verdict `kept`/`doubtful`/`wrong_song`) + 20–30 s quiet-chunked full transcription fallback. |
| `app-core/analyzer/mms_align.py` | `MahmoudAshraf/mms-300m-1130-forced-aligner` backend (romanization via existing `cjk.py` `pykakasi`/`pypinyin` + star token + existing `ctc_align.forced_align_segment`) + Miyoria's `line_check` sanity gate and character-sliced pitch note builder (`lyric-units-1`). |
| `client/src/features/playback/lib/pitch/score-engine.ts` | Port of Miyoria's pure TypeScript `scoreSinging` (Pitch 60 / Stability 15 / Rhythm 15 / Expression 10, per-phrase octave folding, `clean.ts`, `voiceChecks` bleed/quiet/`too_perfect`). |

#### B. Existing Nightingale Files to Modify

| File Path | Exact Functions / Structs to Modify | Change Summary |
|---|---|---|
| `app-core/src/vendor.rs` | `step_install_packages()`, add `step_download_karaoke_models()` | Add `opencc-python-reimplemented`, `qwen-asr` (or native `transformers>=5.13.0` Qwen3-ASR support — see §4.5), RMVPE checkpoint download with SHA-256 verification, and opt-in model downloader for `KimberleyJSN/melbandroformer`, `becruily/bs-roformer-karaoke`, `Qwen/Qwen3-ASR-1.7B`, and `MahmoudAshraf/mms-300m-1130-forced-aligner`. |
| `app-core/src/vendor_scripts.rs` | `FILES` constant array | Embed the 4 new Python modules (`roformer_split.py`, `rmvpe_pitch.py`, `qwen_asr_verify.py`, `mms_align.py`) via `include_str!`. |
| `app-core/src/config.rs` | `AppConfig` | Add fields: `separator` enum (`"roformer_2stage" | "karaoke" | "demucs"`), `verify_lyrics_with_asr: bool`, `allow_noncommercial_mms: bool` (default `false` for license safety), `enable_rmvpe_official_score: bool`. |
| `app-core/src/cache.rs` | `CacheDir` | Add `pitch_ref_path(&self, hash)` (`{hash}_pitch_ref.json`) and `karaoke_m4a_path(&self, hash, key, tempo)` (`{hash}_karaoke_{key}_{tempo}.m4a`); include in `delete_song_cache` and `CacheStats`. |
| `app-core/src/lyrics.rs` | `lrclib_candidates()`, `fetch_lrclib_lyrics()` | Add `netease_candidates()` fallback (`music.163.com/api/search/get/web` + `/api/song/lyric`) and pass provider metadata + synced line timestamps to the analyzer for Qwen3-ASR verification. |
| `app-core/src/analyzer.rs` | IPC command builder (`process_song` payload) + new `score_voice` IPC command | Pass `verify_lyrics`, `allow_mms`, `extract_pitch_ref` flags; add lightweight `score_voice` command to run `rmvpe_pitch.score_voice_recording` on a temp mic recording and return 50 Hz MIDI + `level_db` + `floor_db`. |
| `app-core/analyzer/server.py` | `process_song()`, `main()` command dispatcher | Add `"cmd": "score_voice"` handler alongside `"analyze"` so RMVPE official scoring reuses the persistent analyzer process without cold-start latency. |
| `app-core/analyzer/pipeline.py` | `separate_and_cache()`, `run_pipeline()` | Wire `roformer_2stage` → `rmvpe_pitch.extract_reference()` → `qwen_asr_verify` → `mms_align` / fallback aligner → write `{hash}_pitch_ref.json` + `{hash}_transcript.json` (with `lyrics_check` verdict and `notes`). |
| `app-core/analyzer/whisper_compat.py` | `set_align_backend()` | Register `"mms"` as a valid `align_backend` option (gated by `allow_noncommercial_mms`). |
| `app-api/src/lib.rs` & `client/src-server/src/commands.rs` | Command enum & HTTP/WS routes | Expose `get_pitch_reference(file_hash)` and `submit_voice_for_official_score(file_hash, audio_bytes, offset_ms)`. |
| `client/src/features/playback/hooks/use-pitch-scoring.ts` & `client/src/features/playback/components/dialogs/result.tsx` | `usePitchScoring`, `ResultDialog` | Load `{hash}_pitch_ref.json` (50 Hz RMVPE curve) instead of running `pitchy` on `AudioBuffer`; compute live & final 4-component scores via `score-engine.ts`; optionally record mono Opus mic audio during playback and display Official RMVPE Score + breakdown + bleed/quiet badges. |

### 4.4 Data Schemas & Artifacts Passed Between Stages

1. **`{file_hash}_karaoke_{key}_{tempo}.m4a` + `{file_hash}_vocals_{key}_{tempo}.mp3` (Guide Track):**
   - `karaoke.m4a`: Instrumental + backing vocals mixed at **-16 LUFS**, peak ≤ **0.89**, 48 kHz stereo AAC 128 kbps, `-movflags +faststart`.
   - `vocals`: Isolated **lead vocal** from `becruily/bs-roformer-karaoke` (used both for RMVPE/ASR/alignment AND for Nightingale's live guide-vocal slider).
2. **`{file_hash}_pitch_ref.json` (New Artifact, Modeled on Miyoria `reference.json` v2):**
   ```json
   {
     "format": "nightingale.pitch.reference",
     "version": 1,
     "duration_s": 237.4,
     "pitch": { "hz": 50, "start": 0.0, "midi": [null, 62.14, 62.30] },
     "notes": [{ "start": 12.40, "end": 12.75, "midi": 62.2, "source": "lyric", "line": 0, "char": 0 }],
     "quality": { "ok": true, "voiced_ratio": 0.64, "notes": 312, "lead_split": true },
     "made": { "separator": "melband+becruily-bs", "pitch": "rmvpe", "asr": "qwen3-asr-1.7b", "aligner": "mms" }
   }
   ```
3. **`{file_hash}_transcript.json` (Backward-Compatible Extension):**
   - Preserves Nightingale's existing `{ language, key, tempo, source, segments: [{ text, start, end, words: [{ word, start, end, score, reading }] }] }`.
   - Adds optional `verification: { provider, verdict: "kept"|"doubtful"|"wrong_song"|"unchecked", matched, uncertain, failed }` and per-segment `status`, `similarity`, `aligned`.
4. **Analyzer IPC `score_voice` Request / Response (`server.py`):**
   - Request: `{ "cmd": "score_voice", "audio_path": "<temp.webm|wav>", "duration_s": 237.4 }`
   - Response: `{ "ok": true, "hz": 50, "midi": [...], "level_db": -18.4, "floor_db": -52.1, "device": "cuda" }`

### 4.5 Dependency, VRAM & GPU/CPU Placement Strategy

- **Solving the `transformers` Version Conflict:** Miyoria required a second `uv` venv (`workers/sing/align/.venv`) strictly because Seed-VC pinned `transformers==4.46.3` while `qwen-asr==0.0.6` needed `transformers==4.57.6`. Nightingale **does not use Seed-VC** and already installs `transformers>=5.13.0` (`app-core/src/vendor.rs:713`) with `Qwen3ASRForTokenClassification` (`qwen_align.py`). Verify in Phase 1 whether `Qwen/Qwen3-ASR-1.7B` loads natively via `transformers>=5.13.0` `AutoModelForSpeechSeq2Seq` / `Qwen3ASRForConditionalGeneration` (zero extra venv!), or if `qwen-asr` conflicts with `transformers 5.x`, isolate `qwen_asr_verify.py` in a lightweight `uv` sub-venv following Miyoria's `alignenv.py` subprocess pattern.
- **Sequential VRAM Budgeting (`app-core/analyzer/gpu.py`):** Nightingale already enforces strict single-model GPU occupancy via `with gpu_model(name) as held:` + `hard_free_gpu()`. Run stages strictly sequentially so peak VRAM stays ≤ **5.2 GB** (fits comfortably on 6–8 GB consumer GPUs):
  1. Stage 1 `KimberleyJSN/melbandroformer` (~2.0 GB fp16) → `hard_free_gpu()`
  2. Stage 2 `becruily/bs-roformer-karaoke` (~1.8 GB fp16) → `hard_free_gpu()`
  3. RMVPE reference pitch (~0.4 GB fp16; runs fast on CPU too if GPU busy) → `hard_free_gpu()`
  4. `Qwen/Qwen3-ASR-1.7B` (~4.8 GB fp16; CPU int8/bf16 fallback if < 6 GB VRAM) → `hard_free_gpu()`
  5. `MMS-300M` (~1.8–2.9 GB fp16) or `wav2vec2` (~2.8–3.9 GB fp32) → `hard_free_gpu()`
- **Live vs. Official Scoring Placement:** Keep live 30–100 Hz pitch tracking on **Client CPU** (`pitchy` AudioWorklet) for zero network/IPC latency; run post-song RMVPE official scoring on **Local Analyzer GPU** (or CPU fallback if analysis queue is active, ~2–4 s for a 4-min song).

### 4.6 Licensing Risks & Compliance Matrix

Nightingale is licensed **`GPL-3.0-or-later`** (`LICENSE`). Distributing or bundling incompatible model weights requires strict separation of **code** vs **user-downloaded weights**:

| Component / Model | License | Risk Level | Mitigation in Nightingale |
|---|---|---|---|
| **MMS-300M** (`MahmoudAshraf/mms-300m-1130-forced-aligner`) | **CC-BY-NC-4.0** (Non-Commercial Only) | **HIGH** if bundled or enabled by default in commercial KTV venues | **Never bundle.** Keep `allow_noncommercial_mms = false` by default. Require an explicit opt-in toggle in Settings with a clear non-commercial disclaimer ("Personal/non-commercial use only; commercial KTV venues must use Apache-2.0 `w2v` / `ctc` / `qwen`"). |
| **wav2vec2 XLSR-53 (JA/ZH) & Base-960h (EN)** (`jonatasgrosman/*`, `facebook/*`, `vumichien/*`) | **Apache-2.0** | **LOW** | Default commercial-safe forced aligner (`ctc` / `whisperx` backend). Note: `jonatasgrosman` repos only ship pickle weights on `main`; pin safetensors PR revisions (as Miyoria did in `service.toml:76`). |
| **Qwen3-ASR-1.7B** (`Qwen/Qwen3-ASR-1.7B`) | **Apache-2.0** | **LOW** | Safe for both personal and commercial self-hosted deployments. |
| **KimberleyJSN Mel-Band RoFormer** (`KimberleyJSN/melbandroformer`) | **MIT** | **LOW** | Compatible with GPL-3.0; downloaded on demand to `models/`. |
| **becruily BS-RoFormer Karaoke** (`becruily/bs-roformer-karaoke`) | **Unstated on HuggingFace** | **MEDIUM** | Do not redistribute weights in Nightingale releases or Docker images; fetch directly from HuggingFace on user opt-in/setup with fallback to `audio-separator` / `htdemucs`. |
| **RMVPE** (code & `rmvpe.pt` weights) | Code: **MIT / Apache-2.0**; Weights: **Unstated** | **MEDIUM** | Implement/vendor MIT/Apache inference wrapper; download `rmvpe.pt` at runtime into `models/rmvpe/` (never bake into release binaries). |

### 4.7 Phased Implementation Checklist (For Follow-Up Coding Round)

- [ ] **Phase 1 — 2-Stage RoFormer Separation & `karaoke.m4a` Backing:**
  - Create `app-core/analyzer/roformer_split.py` (Stage 1 `KimberleyJSN/melbandroformer` + Stage 2 `becruily/bs-roformer-karaoke` on mix + `-16 LUFS` `karaoke.m4a` encoder).
  - Modify `app-core/analyzer/pipeline.py`, `app-core/src/cache.rs`, `app-core/src/config.rs`, `app-core/src/vendor.rs`, `app-core/src/vendor_scripts.rs`.
  - Verify: Unit test on a song with loud harmonies confirms `lead` stem cleanly drops backing harmonies while `karaoke.m4a` preserves them at -16 LUFS.
- [ ] **Phase 2 — RMVPE 50 Hz Reference Curve & Deterministic 4-Component Scoring:**
  - Create `app-core/analyzer/rmvpe_pitch.py` and `client/src/features/playback/lib/pitch/score-engine.ts`.
  - Modify `app-core/analyzer/pipeline.py` (emit `{hash}_pitch_ref.json`), `app-core/analyzer/server.py` (add `score_voice` IPC), `app-core/src/analyzer.rs`, `app-api/src/lib.rs`, `client/src/features/playback/hooks/use-pitch-scoring.ts`, `client/src/features/playback/components/dialogs/result.tsx`.
  - Verify: Port Miyoria's synthetic scoring invariants (`score.test.ts`: good singer ≥ 85, ±1 octave ≤ 1 pt delta, +1 semitone < 40, `too_perfect` flagged, bleed flagged).
- [ ] **Phase 3 — Qwen3-ASR-1.7B Lyric Verification & NetEase Fallback:**
  - Create `app-core/analyzer/qwen_asr_verify.py`.
  - Modify `app-core/src/lyrics.rs` (add NetEase search/fetch), `app-core/analyzer/pipeline.py`, `app-core/analyzer/align.py`.
  - Verify: Wrong-song LRC triggers `verdict: "wrong_song"` and falls back to chunked Qwen3-ASR-1.7B transcription without Whisper outro hallucinations.
- [ ] **Phase 4 — MMS-300M Opt-In Aligner, `line_check` Sanity Gate & Character-Sliced Notes:**
  - Create `app-core/analyzer/mms_align.py` reusing `ctc_align.py` and `cjk.py`.
  - Modify `app-core/analyzer/align.py`, `app-core/analyzer/whisper_compat.py`, `app-core/src/config.rs`, `client/src/features/settings/` (add non-commercial opt-in toggle + license notice).
  - Verify: Hard Japanese vocal track passes `line_check` with < 25% short (< 60 ms) bars; character-sliced notes (`lyric-units-1`) render cleanly on `pitch-guide-canvas.ts`.
- [ ] **Phase 5 — Real-Voice Calibration & End-to-End QA:**
  - Heeding Miyoria's postmortem lesson §7.12: record 3–5 real human vocal takes (headphone + speaker bleed) before finalizing `CLARITY_MIN`, `bleed`, `quiet`, and `too_perfect` thresholds in Nightingale.


---

## Addendum (v2): Deep Dive — NetEase Cloud Music (`網易雲音樂`) Lyrics Fetching in Miyoria & Nightingale Integration

> **Version note:** This v2 addendum preserves 100% of the v1 report above and adds (a) a primary-source forensic analysis of Miyoria's NetEase Cloud Music (`網易雲音樂`) lyrics pipeline across both current `HEAD` and the deleted karaoke era, and (b) an extended integration design for adding NetEase as a lyrics provider alongside LRCLIB in `Brian000901/nightingale`.

---

## 5. Miyoria NetEase Cloud Music (`網易雲音樂`) Lyrics Fetching — Forensic Audit

### 5.1 Current `HEAD` vs. Deleted Karaoke-Era Code & Commit History

**Verified fact:** Running `git diff 44d7ca5c8d1a66444b689d4dd8f0ffbb9cad13eb..HEAD -- workers/sing/lyrics.py workers/sing/lyrics_remote.py workers/sing/lyricsllm.py` produces **0 bytes of diff**. When PR #138 (`526a70b046e741e63b0280f53fd2c21685cc5cd4`, merged `2026-12-12`) removed online karaoke (`karaoke.py`, `lyricstage.py`, `readings.py`), it kept the AI-cover song worker (`workers/sing/`) and its entire NetEase/LRCLIB/LLM lyrics lookup stack intact. Thus, the NetEase implementation in current `HEAD` (`76588fb67949219e278c8dfe3c6591d3f409df24`) is **100% identical** to the deleted karaoke-era implementation.

| Commit SHA | Date (UTC+8) | Author | Role in NetEase / Lyrics Pipeline |
|---|---|---|---|
| `eb37482eac0ca612f7521e9430a0d331f834da4f` | 2026-11-02 21:10 | Owen Liu | Initial song worker (`workers/sing/lyrics.py`, LRCLIB-only baseline). |
| `321f91960cb65a4e4fda528add220419481c3aa0` | 2026-11-09 18:23 | Owen Liu | **`feat(sing): find lyrics with title readings, NetEase, an LLM fallback and fit checks`** (merged in `aab42f353b6709f39eb66d61fea8c2d7604c579d`). Introduced `NETEASE_URL`, `search_netease()`, `fetch_netease_lyrics()`, `lyricsllm.py`, `lrc_fit()`, and ASR spot-check. |
| `003a8c67d588cbe653e4a86c1ba6050292dd97ad` | 2026-11-12 23:20 | Owen Liu | Added standalone `workers/lyrics/server.py` (port `8007`) and `workers/sing/lyrics_remote.py` delegating `lyrics.search()` over HTTP. |
| `86cdc37e17f9928e04aeb918f6dbb7fe48c1b9f5` | 2026-11-13 04:07 | SQL1024 | Parallel wave waits and ASR gating during song conversion. |
| `0792313f956fa619737da0a091eeb50209e4560c` / `a35080fd37d639d2eb4cd15f5aef110a4148697b` | 2026-11-16 | Owen Liu | Routed LLM proposer and ASR spot-check through `hostd` (`cluster.llm` / `cluster.fetch`). |
| `86844a0260ac4dc1d1994aea978d95075f2d4c35` | 2026-11-18 21:28 | Owen Liu | `fix(sing): a song's artist is never the uploader's own channel name` — refined query construction so YouTube cover channel names do not pollute artist matching. |

### 5.2 Exact Endpoints, API Style, Headers, Auth & Configuration

Miyoria uses NetEase's **plain legacy `/api` endpoints** — **no `weapi`, no `eapi`, no `linuxapi`, no AES/RSA `params`/`encSecKey` encryption, no request signing, no `Referer` header, and no cookies (`MUSIC_U` or anonymous token)**.

| Parameter | Verified Implementation (`workers/sing/lyrics.py`) |
|---|---|
| **Base Host** | `NETEASE_URL = "https://music.163.com"` (`lyrics.py:49`) |
| **HTTP Client** | `http_json(method, url, *, params=None, data=None, timeout=8.0)` (`lyrics.py:234-247`) using `httpx.request(..., follow_redirects=True)` |
| **Headers** | `{"User-Agent": "Miyoria song worker (https://github.com/miyoria)"}` (`lyrics.py:50, 240`). **No `Referer`, `Origin`, `Cookie`, or `X-Real-IP`.** |
| **Cookies / Auth** | **None.** Completely unauthenticated; no `MUSIC_U` env var or cookie jar exists anywhere in the repository. |
| **Search Endpoint** | `POST https://music.163.com/api/search/get/web` (`search_netease`, `lyrics.py:306-321`) with form-encoded body `data={"s": q, "type": 1, "limit": 8, "offset": 0}` (`type=1` = songs). |
| **Lyric Endpoint** | `GET https://music.163.com/api/song/lyric` (`fetch_netease_lyrics`, `lyrics.py:324-336`) with query `params={"id": c.ref, "lv": -1, "kv": -1, "tv": -1}`. |
| **Env Vars / Config** | `SING_LYRICS=1` (master toggle), `SING_LYRICS_NETEASE=1` (`0` disables NetEase), `SING_LYRICS_BUDGET_S=45` (total search budget), `SING_LYRICS_LLM=1`, `SING_LYRICS_LLM_TIMEOUT_S=20`, `SING_LYRICS_LLM_ATTEMPTS=2`, `SING_LYRICS_ASR=auto\|1\|0`, `SING_LYRICS_ASR_URL`, `SING_LYRICS_URL` (optional remote `workers/lyrics` on port `8007`), `SING_LYRICS_REMOTE_TIMEOUT_S=90`, `LYRICS_CACHE_DIR` (default `data/songs/_lyrics`). |

**Key code excerpt (`workers/sing/lyrics.py:306-336`):**
```python
def search_netease(q: Query, *, timeout: float = 8.0) -> list[Candidate]:
    text = f"{q.title} {q.artist}" if q.artist else q.title
    r = http_json("POST", f"{NETEASE_URL}/api/search/get/web",
                  data={"s": text, "type": 1, "limit": 8, "offset": 0}, timeout=timeout)
    songs = (r.get("result") or {}).get("songs") if isinstance(r, dict) else None
    if not isinstance(songs, list):
        return []
    out: list[Candidate] = []
    for s in songs:
        artists = " / ".join(a["name"] for a in (s.get("artists") or s.get("ar") or []) if a.get("name"))
        dur = s.get("duration") or s.get("dt")
        out.append(Candidate("netease", str(s.get("name") or ""), artists,
                             float(dur) / 1000.0 if dur else None, None, None, q, s.get("id")))
    return out

def fetch_netease_lyrics(c: Candidate, *, timeout: float = 8.0) -> None:
    if c.provider != "netease" or c.ref is None or c.lrc or c.plain:
        return
    r = http_json("GET", f"{NETEASE_URL}/api/song/lyric",
                  params={"id": c.ref, "lv": -1, "kv": -1, "tv": -1}, timeout=timeout)
    if not isinstance(r, dict) or r.get("nolyric") or r.get("uncollected"):
        return
    lrc = (r.get("lrc") or {}).get("lyric")
    if isinstance(lrc, str) and lrc.strip():
        c.lrc = lrc
```

### 5.3 Search Query Construction, Candidate Scoring, Duration Tolerance & Alias Handling

1. **Query Generation (`direct_queries`, `lyrics.py:354-404`, capped at 12 deduplicated `(norm(title), norm(artist))` pairs):**
   - Priority 1: Structured `yt-dlp` music metadata (`track`, `meta_artist`, `alt_title`).
   - Priority 2: Resolved `(title, artist)` and swapped `(artist, title)`.
   - Priority 3: `clean_title` + `strip_noise` (removes `[MV]`, `(Official Video)`, `(cover)`, etc.) split on `_SEPARATORS` (`-`, `–`, `—`, `/`, `|`, `by`, etc.) in both `(left, right)` and `(right, left)` orders, plus channel-name artist variants (filtered so a cover uploader's own channel name is not treated as the original artist, per `86844a02`).
   - Priority 4: Bracketed/quoted substrings (`「…」`, `【…】`, `"…"`).
   - Priority 5: Raw noise-stripped free-text query with `artist=None`.
2. **Normalization (`norm`, `lyrics.py:140-146`):**
   - Applies Unicode `NFKC`, `.casefold()`, converts Katakana (`\u30a1-\u30f6`) → Hiragana (`chr(ord(c) - 0x60)`), and strips all non-alphanumeric characters.
   - **Important finding on Simplified/Traditional Chinese:** There is **no OpenCC or Simplified↔Traditional conversion** inside `workers/sing/lyrics.py`! (OpenCC exists only in `workers/sing/readings.py` for karaoke ASR verification.) Instead, Miyoria delegates Simplified/Traditional, romaji, and English alias generation to the LLM fallback (`workers/sing/lyricsllm.py:48-51`), whose system prompt explicitly asks for `"other spellings (romaji, translation, simplified/traditional, English title) as alt_titles"` (up to 4 `alt_titles` per proposed song).
3. **Similarity & Scoring (`sim`, `duration_score`, `score`, `acceptable`, `lyrics.py:149-160, 412-436`):**
   - `sim(a, b)`: exact `norm` equality → `1.0`; else `difflib.SequenceMatcher(None, a, b).ratio()`, boosted to `max(ratio, 0.6 + 0.35 * len(short) / len(long))` when `short` (`len >= 2`) is a substring of `long`.
   - `duration_score(diff)`: `1.0` when `diff <= 3.0 s`; linear falloff `(20.0 - diff) / 17.0` down to `0.0` at `20.0 s`; `0.5` when duration is unknown.
   - Composite `confidence`:
     - With artist: `0.4 * title_sim + 0.2 * artist_sim + 0.4 * dur_score`
     - Without artist: `0.55 * title_sim + 0.45 * dur_score`
   - Acceptance gate (`acceptable`): `title_sim >= 0.5`, `confidence >= 0.6`, and `duration_diff is None or duration_diff <= 15.0 s`.
4. **Song ID Selection (Lazy Lyric Fetch):**
   - `search_netease` does **not** fetch lyrics for all 8 returned hits; it stores `ref = s.get("id")` with `lrc=None, plain=None`.
   - In `settle()` (`lyrics.py:617-627`), acceptable candidates are sorted by `confidence` descending, and `fetch_netease_lyrics()` is called **only on the top 4 candidates** before re-ranking.

### 5.4 Lyric Response Fields, LRC vs. YRC/QRC Formats, Credits & Translations

| NetEase Response Field | Requested in Params? | Used or Ignored by Miyoria? | Exact Code Path |
|---|---|---|---|
| `nolyric` / `uncollected` | Implicit | **Checked** — aborts immediately if truthy | `lyrics.py:331-332` |
| `lrc.lyric` | Yes (`lv=-1`) | **Used** — stored in `c.lrc` and parsed as standard LRC | `lyrics.py:333-335` |
| `tlyric.lyric` (translation) | Yes (`tv=-1`) | **Completely ignored / discarded** | Not read anywhere |
| `klyric.lyric` (legacy karaoke) | Yes (`kv=-1`) | **Completely ignored / discarded** | Not read anywhere |
| `romalrc.lyric` (romanization) | No | **Completely ignored / discarded** | Not read anywhere |
| `yrc.lyric` (word-timed YRC) | No (not `/api/song/lyric/new`, no `yv=-1`) | **Absent / not parsed** | No YRC/QRC parser anywhere in repo |

- **LRC Parser & Regexes (`lyrics.py:165-208`):**
  - Timestamp regex: `_TIME = re.compile(r"\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]")` — supports centiseconds (2 digits) and milliseconds (3 digits), plus multi-timestamp lines (`[00:12.00][01:30.00]chorus`) expanded into separate entries and sorted chronologically.
  - Offset tag: `_OFFSET = re.compile(r"\[offset:\s*([+-]?\d+)\s*\]", re.I)` — converts ms to seconds and **subtracts** it from every timestamp (`max(0.0, t - offset)`).
  - NetEase JSON metadata & credit cleaning (`clean_lrc`, `lyrics.py:173-190`):
    - Explicitly drops any line not starting with `[` — this strips NetEase's inline JSON credit headers (e.g. `{"t":0,"c":[{"tx":"作词: ..."}]}`).
    - Strips leading/metadata lines matching `_CREDIT` (`作词|作詞|作曲|编曲|編曲|演唱|混音|原唱|翻译|翻譯|词|詞|曲|lyrics|composer|arranged|vocal|mix...` followed by `:` / `：`).
    - Preserves empty timestamped lines (`[01:23.45]`) as instrumental/phrase breaks.
- **Translation & Romanization:** NetEase `tlyric` and `romalrc` are **never** merged or displayed. In the deleted karaoke pipeline, Japanese furigana/romaji and Chinese pinyin were synthesized locally from the base lyrics by `workers/sing/readings.py` (`fugashi`/`pykakasi` + `pypinyin`).
- **Post-Fetch Constant-Offset Alignment (`workers/sing/lyrics_align.py`):** After a synced LRC is chosen for an AI cover, `best_offset()` computes 10 FPS vocal RMS activity (within 25 dB of 95th percentile) and rising-edge onsets vs. LRC line activity/onsets across `±45.0 s`, shifting all timestamps if `|shift| >= 0.5 s` and cosine gain `>= 0.15`.

### 5.5 Error Handling, Rate Limits, Fallback Order, Winner Resolution & Qwen3-ASR Interplay

- **Timeouts, Retries & IP/Region Blocks:** `http_json` uses a flat `8.0 s` per-request timeout inside a `45.0 s` total lookup budget (`SING_LYRICS_BUDGET_S`). There are **no retries, no exponential backoff, no rate-limit/429 handling, and no proxy/IP-block workarounds** — any non-200 HTTP status or exception silently returns `None`. `workers/README.md:563` explicitly warns that NetEase is an unofficial endpoint with no public ToS that can block or break at any time, and must only be cached locally and never redistributed.
- **Provider Order & Winner Selection (`find_lyrics`, `lyrics.py:584-709`):**
  1. Queries execute in parallel waves of `WAVE = 4` (`ThreadPoolExecutor`).
  2. Within each query, **LRCLIB is searched first**, then **NetEase** (if `SING_LYRICS_NETEASE != "0"` and budget remains).
  3. **Wave early-stop** triggers **only** on a "sure" **LRCLIB** synced hit (`provider == "lrclib" and c.lrc and confidence >= 0.9 and title_sim >= 0.9`). Otherwise, all LRCLIB and NetEase results accumulate in the same `cands` list.
  4. In `settle()`: top 4 acceptable candidates by `confidence` get lazy `fetch_netease_lyrics()` calls. All candidates are then sorted by **`(bool(c.lrc), confidence)` descending**.
     - **Who wins when both return:** Synced LRC always beats plain lyrics; when both LRCLIB and NetEase return synced LRC, **the higher `confidence` score wins** (ties preserve list order, favoring LRCLIB because it was queried first).
  5. **Validation gates on top 6:**
     - `lrc_fit()`: requires `>= 4` non-empty sung lines and last sung line falling between **55% and 103%** of track duration.
     - Plain lyrics are capped at `confidence <= 0.7`.
     - **ASR spot-check** (`SING_LYRICS_ASR=1`, or `auto` when `confidence < 0.85`): transcribes 3 sampled line windows; mean token coverage `< 0.35` **rejects** the candidate; `>= 0.6` boosts confidence by `+0.1`.
  6. **LLM Fallback:** If no candidate passes or `confidence < 0.72` (`min_confident`), `lyricsllm.py` proposes up to 3 canonical songs (+ up to 4 `alt_titles` each, including simplified/traditional/romaji) for up to `2` attempts, re-running LRCLIB+NetEase waves (plus bare-title waves).
- **Interplay with Karaoke Qwen3-ASR (`lyricstage.py`, deleted in `2e646cd3`):**
  - During karaoke prep, `LyricsLookup` ran `lyrics.search()` (LRCLIB + NetEase + LLM), then `kara.found_lines()` handed the LRC line windows to `lyricstage.build()`.
  - `lyricstage.build()` ran **Qwen3-ASR-1.7B** line-by-line against the separated lead vocal (`matched >= 0.75`, `uncertain >= 0.50`) to classify the whole NetEase/LRCLIB lyric sheet as `kept`, `doubtful`, or `wrong_song`. If `wrong_song` (or no lyrics found), Miyoria discarded the NetEase/LRCLIB result and fell back to chunked Qwen3-ASR-1.7B transcription.

### 5.6 Caching Architecture (Keys, TTL, Negative Caching, Invalidation)

Miyoria has **no provider-level HTTP cache** (no SQLite DB, no TTL, no per-track-ID NetEase cache). Only two filesystem caches exist:

| Cache Layer | Path / Key | Stored Payload | TTL / Expiration | Negative Caching | Invalidation |
|---|---|---|---|---|---|
| **Song Lyrics Cache** (`workers/sing/server.py:1473-1495, 2030-2079`) | `data/songs/<sid>/lyrics.lrc` + `meta.json` (`lyrics`, `lyrics_input`) | Final aligned LRC + provider metadata (`provider`, `confidence`, `offset_s`, `title`, `artist`) | **Infinite** (persists with song directory) | **No** (if refetch fails, `old` lyrics are kept untouched) | Manual `POST /songs/{sid}/lyrics` (`{"title"?, "artist"?, "fresh"?}`) |
| **LLM Proposer Cache** (`workers/sing/lyricsllm.py:162-180`) | `data/songs/_lyrics/<sanitized_key[:96]>.json` (`LYRICS_CACHE_DIR`) | `{"model": "<id>", "songs": [...]}` — **Attempt 1 only** (`not tried`); Attempt 2 is never cached | **Infinite** (no TTL) | **Yes** — caches `songs: []` if LLM says `is_song: false` or unknown | Pass `fresh=True` (from `POST /songs/{sid}/lyrics` with `fresh: true`) |

---

## 6. Extended Nightingale Integration Design: Adding NetEase Cloud Music Alongside LRCLIB

### 6.1 Current Nightingale Lyrics Architecture (`Brian000901/nightingale` @ `48e29116`)

Inspecting `app-core/src/lyrics.rs`, `app-core/src/lrc.rs`, `app-core/src/cache.rs`, `app-core/src/config.rs`, `app-core/src/secret.rs`, and `app-core/analyzer/align.py` reveals three major structural advantages already in Brian's codebase:
1. **Fallback chain already exists** (`app-core/src/lyrics.rs:747-765`): existing `{hash}_lyrics.json` sidecar → YouTube original-language human CC (`from_cc(false)`) → **LRCLIB (`fetch_lrclib_lyrics`)** → YouTube auto CC (`from_cc(true)`) → Analyzer ASR.
2. **Word-level LRC data structures already exist** (`app-core/src/lrc.rs:1-267`): `ParsedLrc { segments: Vec<LrcSegment> }` already models `LrcWord { word, start, end }` for Enhanced LRC (`<mm:ss.xx>`) and feeds `LyricsFile { lines, windows }` into `align.py:42` (`_line_windows()`).
3. **Encrypted-at-rest secret storage already exists** (`app-core/src/secret.rs`): ChaCha20-Poly1305 AEAD (`enc:v1:...`) is already used in `config.rs` for Jellyfin/Navidrome/Plex credentials — ideal for an optional user-supplied `MUSIC_U` cookie.

However, Nightingale's current `lyrics.rs` has two key limitations for CJK/anime/Mandopop tracks: (a) it queries **only** `https://lrclib.net/api/search`, and (b) its `acceptable()` gate requires an exact `match_key` equality, which misses Simplified↔Traditional Chinese variants and subtitle/bracketed JP/CN titles common on NetEase.

### 6.2 Exact File Map (Create & Modify)

| Action | File Path in `Brian000901/nightingale` | Responsibility |
|---|---|---|
| **CREATE** | `app-core/src/lyrics_netease.rs` | NetEase client (`ureq` with 6 s timeout, rate limiter + circuit breaker): `search_netease()`, `fetch_netease_lyric()` (supporting both legacy `/api/song/lyric` and `/api/song/lyric/new` `yrc` field), NetEase JSON credit-line stripper, and `NetEaseCandidate` → unified `LyricCandidate` mapping. |
| **CREATE** | `app-core/src/yrc.rs` | Parser for NetEase YRC word-timed format (`[lineStartMs,lineDurMs](wordStartMs,wordDurMs,0)char`) converting directly into Nightingale's existing `lrc::ParsedLrc` (`LrcSegment` + `Vec<LrcWord>`). |
| **CREATE** | `app-core/tests/fixtures/netease_search_sample.json`, `netease_lyric_yrc.json`, `netease_lyric_lrc_credits.json` | Offline deterministic fixtures for CI (`cargo test --locked -p app-core`). |
| **MODIFY** | `app-core/src/lyrics.rs` | Refactor `LrclibCandidate` → provider-tagged `LyricCandidate { provider: LyricsProvider, ... }` (preserving IPC JSON compatibility via `#[serde(default)]`); add `LyricsProvider::{Lrclib, NetEase}`; integrate NetEase into `fetch_automatic_lyrics()` and manual search; port Miyoria's `sim()` substring boost, katakana→hiragana `norm()`, continuous `duration_score()`, and simp↔trad canonicalization. |
| **MODIFY** | `app-core/src/lrc.rs` | Expose `LrcSegment` / `LrcWord` constructors to `yrc.rs`; add `clean_lrc_credits()` (strips NetEase `{"t":0,"c":[...]}` JSON lines and CJK/EN credit headers like `作词/作詞/作曲/编曲`); support `[offset:±ms]`. |
| **MODIFY** | `app-core/src/config.rs` | Add `LyricsSettings { netease_enabled: bool, provider_order: Vec<LyricsProvider>, netease_music_u: String }` (`netease_music_u` encrypted at rest via `secret::encrypt_string` / `decrypt_string`, default `netease_enabled = false` or opt-in with disclaimer). |
| **MODIFY** | `app-core/src/cache.rs` & `app-core/src/library_db/` | Add SQLite `lyrics_provider_cache` migration (or JSON cache in `CacheDir`) for positive/negative/backoff caching so repeated scans never hammer NetEase. |
| **MODIFY** | `app-core/src/lib.rs` & `app-api/src/lib.rs` | Export `LyricsProvider`, `search_online_lyrics_for_hash` (keeping `search_lrclib_for_hash` as alias/wrapper for backwards compatibility). |
| **MODIFY** | `app-core/analyzer/align.py` & `app-core/analyzer/pipeline.py` | Accept optional `word_timings` (from YRC) and `provider` metadata in `{hash}_lyrics.json`. Use YRC line windows to bound CTC/MMS forced alignment (eliminating full-song search drift) and use YRC word timings as a low-confidence fallback after `best_offset()` vocal-energy shift + Qwen3-ASR verification. |
| **MODIFY** | `app-core/src/song_export.rs` | Ensure raw NetEase API payloads / cache entries are **never** bundled into `.nge` export archives (local cache only). |
| **MODIFY** | `.github/workflows/fork-build.yml` | Extend line 166 `cargo test --locked -p app-core --lib` to run `lrclib_search_tests`, `netease_search_tests`, and `yrc_tests`. |

### 6.3 Provider Ordering, Fallback Chain & Matching Logic Port

```text
fetch_automatic_lyrics(song, cache, config)
  1. Existing {hash}_lyrics.json sidecar (manual edits / prior run) ──► return
  2. YouTube original-language human CC (from_cc(false))            ──► return
  3. Online Lyrics Pool (LRCLIB + optional NetEase):
     a. Query LRCLIB (existing LrclibHints queries, 5s/req)
        └─ Early-stop if synced LRCLIB hit has title_sim >= 0.90 && confidence >= 0.90
     b. If not early-stopped AND config.lyrics.netease_enabled:
        └─ Query NetEase POST /api/search/get/web (max 4 queries, 1 req/s limiter)
        └─ Score LRCLIB + NetEase together:
             confidence = 0.40 * title_sim + 0.20 * artist_sim + 0.40 * dur_score
             (or 0.55 * title_sim + 0.45 * dur_score when artist is empty)
             gate: title_sim >= 0.50, confidence >= 0.60, |Δdur| <= 15.0s
        └─ Lazily fetch NetEase lyrics ONLY for top-2 NetEase candidates in top-4 overall
     c. Rank by (has_yrc_or_enhanced, has_synced_lrc, confidence) — ties favor LRCLIB
     d. Run lrc_fit() (≥4 lines, last line 55%–103% duration)
  4. YouTube original-language auto CC (from_cc(true))              ──► return
  5. Analyzer ASR fallback (Qwen3-ASR-1.7B / WhisperX)
```

- **Matching upgrades over Miyoria:** Unlike Miyoria (which relied on an LLM call for Simplified↔Traditional Chinese), Nightingale is a local desktop app without a guaranteed LLM backend. Adding a compact static Trad→Simp character normalization table (or `opencc-rs` / `zhconv` crate) inside `lyrics.rs` `norm()` allows Traditional Chinese filenames (e.g. `周杰倫 - 晴天` or `櫻ノ詩`) to match NetEase Simplified Chinese catalog titles deterministically in < 0.1 ms with zero LLM cost.

### 6.4 YRC Word-Timing Benefits for Alignment & Scoring

NetEase's newer lyric endpoint (`GET https://music.163.com/api/song/lyric/new?id=<id>&lv=-1&tv=-1&rv=-1&yv=-1` — or `POST /api/song/lyric` with `yv=-1`, subject to live availability and fallback to `lrc.lyric`) returns a `yrc.lyric` field with millisecond character/word spans:
```text
[12340,3420](12340,420,0)櫻(12760,310,0)の(13070,680,0)詩...
```
1. **Direct fit with Nightingale's `lrc.rs`:** `parse_yrc()` emits the exact same `ParsedLrc { segments: Vec<LrcSegment> }` struct (populating `segment.words: Vec<LrcWord>`).
2. **Tighter Forced Alignment Windows:** Writing YRC/LRC line start/end bounds into `{hash}_lyrics.json` (`windows: Vec<LineWindow>`) activates Nightingale's existing windowed alignment path (`align.py:57-62`), cutting MMS/CTC alignment search space by > 90% and preventing chorus-swap misalignments.
3. **Word-Level Prior & Offset Safety:** Because a YouTube MV or cover may have a different intro length than the NetEase studio release, YRC timestamps **must never be trusted raw** — `align.py` should first run Miyoria's `lyrics_align.best_offset()` (`±45 s` vocal-energy shift) and Qwen3-ASR line verification (`qwen_asr_verify.py`), then use CTC/MMS for exact audio-locked word boundaries (falling back to offset-shifted YRC word spans only on lines where CTC fails `line_check`).

### 6.5 Caching Schema, Auth/Cookie Config & ToS/Rate-Limit Risks

- **SQLite Caching Schema (`lyrics_provider_cache` in `app-core/src/library_db/`):**
  ```sql
  CREATE TABLE lyrics_provider_cache (
      cache_key    TEXT PRIMARY KEY, -- "{provider}:{norm_title}:{norm_artist}:{dur_bucket_5s}" or "netease:id:{song_id}"
      provider     TEXT NOT NULL,    -- "lrclib" | "netease"
      external_id  TEXT,             -- NetEase numeric song ID
      status       TEXT NOT NULL,    -- "ok" | "not_found" | "nolyric" | "rate_limited"
      payload_json TEXT,             -- raw lrc/yrc + parsed metadata (local-only, never exported)
      fetched_at   INTEGER NOT NULL, -- unix timestamp
      expires_at   INTEGER NOT NULL  -- +30d for ok, +24h for not_found/nolyric, +15m for rate_limited
  );
  ```
- **Auth / Cookie Config:** Default to **anonymous unauthenticated requests** (same as Miyoria). Provide an optional advanced setting `netease_music_u` in `config.rs`, encrypted on disk with `secret::encrypt_string()` (`enc:v1:...`), sent only as `Cookie: MUSIC_U=<val>; os=pc` when non-empty, and never logged.
- **ToS, Region-Block & Anti-Bot Risks:**
  - NetEase's `/api/*` endpoints are **unofficial** and carry no public API license/ToS; NetEase frequently returns `{"code": -460, "message": "Cheating"}` or HTTP `403`/`405`/`429` on burst traffic or datacenter IPs.
  - **Mitigations:** (1) Keep NetEase **opt-in** in Settings with an explicit "Unofficial third-party lyrics source; local cache only" notice; (2) enforce a token-bucket rate limiter (`<= 1 req/s`, max 4 search queries/song); (3) trip a 15-minute circuit breaker on `-460`/`403`/`429` and seamlessly fall back to LRCLIB → YouTube CC → Qwen3-ASR; (4) never redistribute fetched lyrics in `.nge` exports.

### 6.6 Updated Phased Implementation Checklist (Replaces Phase 3 in §4.7)

- [ ] **Phase 3A — NetEase Provider, YRC Parser & Local Cache (Rust `app-core`):**
  - Create `app-core/src/lyrics_netease.rs` (plain `/api` search + lyric/YRC fetch, 1 req/s limiter, `-460`/`429` circuit breaker) and `app-core/src/yrc.rs` (YRC → `ParsedLrc`).
  - Modify `app-core/src/lrc.rs` (strip NetEase `{"t":0,"c":[...]}` JSON metadata lines, strip CJK/EN credit lines, support `[offset:±ms]`).
  - Modify `app-core/src/lyrics.rs` (unified `LyricCandidate` scoring with Miyoria's `0.4/0.2/0.4` weights, substring `sim()`, katakana→hiragana + Trad→Simp `norm()`, LRCLIB early-stop + NetEase top-4 lazy fetch).
  - Modify `app-core/src/config.rs` (opt-in `netease_enabled`, optional `secret.rs`-encrypted `netease_music_u`), `app-core/src/library_db/` (`lyrics_provider_cache` migration), `app-core/src/song_export.rs` (exclude NetEase cache), and `app-api/src/lib.rs`.
  - Add offline fixtures (`netease_search_sample.json`, `netease_lyric_yrc.json`, `netease_lyric_lrc_credits.json`) and wire unit tests (`netease_search_tests`, `yrc_tests`) into `.github/workflows/fork-build.yml`.
- [ ] **Phase 3B — Qwen3-ASR-1.7B Verification & Offset-Safe Alignment (Python `analyzer`):**
  - Create `app-core/analyzer/qwen_asr_verify.py` (line-by-line verification + `kept`/`doubtful`/`wrong_song` gate + chunked Qwen3-ASR fallback).
  - Modify `app-core/analyzer/align.py` and `app-core/analyzer/pipeline.py` to apply Miyoria's `lyrics_align.best_offset()` (`±45 s`) to NetEase/LRCLIB/YRC windows before CTC/MMS alignment, using offset-shifted YRC word spans as a low-confidence fallback.
  - Verify: (1) Traditional Chinese track title matches NetEase Simplified Chinese entry; (2) YRC JSON parses into `LrcWord` spans; (3) `-460` triggers circuit breaker cleanly to LRCLIB/ASR; (4) wrong-song NetEase LRC is caught as `verdict: "wrong_song"` by Qwen3-ASR-1.7B.
