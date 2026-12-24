<p align="center">
  <img src="client/src/assets/images/logo.png" alt="Nightingale" width="400">
</p>

<p align="center">
  Local AI-powered karaoke with a shared song queue, online video imports, and multilingual lyrics.
</p>

<p align="center">
  <a href="https://github.com/Brian000901/nightingale/actions/workflows/fork-build.yml"><img alt="Build" src="https://img.shields.io/github/actions/workflow/status/Brian000901/nightingale/fork-build.yml?branch=master&style=flat-square"></a>
  <a href="https://github.com/Brian000901/nightingale/releases"><img alt="Pre-releases" src="https://img.shields.io/github/v/release/Brian000901/nightingale?include_prereleases&style=flat-square"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://github.com/Brian000901/nightingale/releases">Downloads</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="docs/KTV.md#admin-setup">Admin setup</a> ·
  <a href="https://github.com/rzru/nightingale">Upstream project</a>
</p>

Nightingale turns your music collection into a karaoke library. This fork of [Nightingale by rzru](https://github.com/rzru/nightingale) extends the desktop and self-hosted experience with online song requests, role-based remote controls, improved lyric resolution and alignment, and detailed analysis diagnostics. Audio separation and recognition run on the host. Phones and browsers can browse songs and join the queue while the host prepares tracks and plays karaoke.

## Features

| Feature | What you can do |
| --- | --- |
| Music library | Scan local audio, video and UltraStar files, or connect Plex, Jellyfin and Navidrome. Search and filter the library, and reuse cached songs. |
| Online songs | Search YouTube or Bilibili, paste video links, import tracks into the library, or request them for playback. The host handles downloads and preparation. |
| Karaoke playback | Sing with synchronized line or word highlighting, source video, guide vocals, key and tempo controls, microphone pitch scoring, and local multiplayer. |
| Multilingual lyrics | Display Japanese romanization, Chinese pronunciation and Simplified/Traditional conversion, Korean readings, and mixed-language lyrics. Romanization preferences are configurable by language. |
| Remote queue | Share a QR code for guests to add songs and manage their own requests. See preparation status and the selected lyric source. |
| Admin management | Manage queue, playback, backgrounds, library and host settings. Edit lyrics, realign, refetch lyrics, force transcription, cancel analysis, refresh metadata, and delete analysis caches. |
| Analysis Details | Inspect the selected lyric provider and recording, model and alignment paths, timestamps, fallbacks, errors, cache use and measured performance. Copy diagnostics for troubleshooting. |

Playback supports desktop, touch, keyboard and gamepad input. Lyrics and pitch graph placement, backgrounds, and audio controls can be adjusted for the display and karaoke setup.

## Downloads and setup

Download the fork's [calendar-versioned beta releases](https://github.com/Brian000901/nightingale/releases) or the corresponding [GitHub Actions builds](https://github.com/Brian000901/nightingale/actions/workflows/fork-build.yml).

| Distribution | Files |
| --- | --- |
| Windows x64 desktop | Standalone EXE, NSIS setup EXE, or MSI installer |
| Linux x64 self-hosted | `nightingale-server-linux-x64.tar.gz` |

Windows installers are unsigned. Updates to the fork are installed manually. The shared codebase also retains upstream desktop platform support; the fork's automated release artifacts currently target the platforms listed above.

First launch prepares managed FFmpeg, Python, analyzer dependencies and selected AI models. An internet connection and several gigabytes of available storage may be required on first use. NVIDIA CUDA is supported, and the analyzer also has CPU and platform-dependent acceleration paths. Actual performance depends on the song, models, available RAM/VRAM and competing workloads. Model downloads and provider network requests can increase preparation time.

### Desktop

Launch Nightingale, complete setup, add a local library or import a video, and select a song to analyze or queue. Previously prepared tracks can be played from cache. If an online service requires authentication, configure it in the host's settings. YouTube supports browser cookies and exported cookie files; available Bilibili login options are shown in the platform settings. Sessions can expire and may require renewed authentication.

### Self-hosted server

Extract the Linux archive and run the server with an admin password supplied through the host environment.

```bash
export NIGHTINGALE_ADMIN_PASSWORD='replace-with-your-own-strong-password'
./nightingale
```

Open `http://localhost:8080` on the host. For deployment options run `./nightingale --help`. Set `NIGHTINGALE_REMOTE_URL` to the public HTTPS origin when using a reverse proxy. See the [deployment notes](docs/KTV.md#deployment) for WebSocket forwarding and LAN security.

### Remote karaoke sessions

The desktop LAN server uses port **64449** by default. The Linux server uses **8080**.

- **Admin** — open `/admin` and sign in with the host password. Multiple signed-in browsers may manage the session independently. The admin library includes per-song Analysis Details.
- **Guest** — scan the shared queue QR code to pair the browser and open `/q`. Each browser has its own paired session and may add songs or remove its own requests.
- **Host** — keep the playback view open on the karaoke display. The host prepares media and controls playback.

On desktop, the first-run admin setup lets you choose a password. The server accepts `NIGHTINGALE_ADMIN_PASSWORD` or a pre-provisioned local password file. See [Admin setup](docs/KTV.md#admin-setup) and [User pairing](docs/KTV.md#user-pairing). Guest sessions use browser cookies. The queue is session-local, while imported library tracks and their analysis caches persist.

Online queue requests are prepared asynchronously. A successful request clears the input and starts a 10-second request cooldown. Queue-only downloads are disposable after pending requests, queue entries and playback references are released. Importing a song into the library retains it permanently.

## How analysis works

### Audio and models

| Stage | Implementation |
| --- | --- |
| Stem separation | Demucs `htdemucs` (default) or [Anvuew Karaoke BS-RoFormer](https://huggingface.co/anvuew/karaoke_bs_roformer) (GPL-3.0, downloaded on first use) |
| Speech recognition | Qwen3-ASR 1.7B |
| Forced alignment | Language-specific wav2vec2 CTC models (default), with Qwen3-ForcedAligner and supported alternative alignment modes |
| Text and readings | Script-aware language routing, contextual Japanese readings, multilingual lyric handling and Chinese script conversion |

The Rust host orchestrates the local Python analyzer. Analyzer startup overlaps lyric lookup when possible. Models are reused within the existing GPU and host-memory budget, and cached stems and transcripts are reused on later analyses.

### Lyrics resolution

The analysis pipeline respects supplied lyrics and compatible cached lyrics. For YouTube it tries manually authored captions and checks their language against the vocals. Caption cue times from the same video are retained, with word alignment attempted within suitable cues. Automatic YouTube captions are excluded from lyric resolution.

External lyric providers are queried concurrently with ordered preference for **NetEase Cloud Music, LRCLIB and Utaten**. Search accounts for multilingual titles, artist ordering, featured artists, video labels, covers, remixes and short versions. Candidate eligibility considers recording identity, duration and textual evidence.

- Provider word timing is validated before reuse. For NetEase, independent LRC is retained alongside YRC; conflicting or invalid word timing can fall back to acoustically corroborated line timing. Long instrumental breaks can constrain inferred line windows.
- Overlapping cues retain independent text and time windows. Native word timing is preserved; ambiguous overlaps can remain line-timed.
- A longer recording can supply reference lyrics for a short edit. Recording-excerpt verification checks waveform consistency before reusing its timebase. Otherwise, existing ASR text verification can establish the applicable excerpt or remix lyrics.
- If supplied lyrics cannot be verified or aligned, the analyzer can transcribe the vocals using Qwen3-ASR. Pure instrumental recordings and tracks whose lyric processing fails have playable outcomes, with the original media available without lyrics. Complete analysis errors are reported separately.

Word highlighting depends on the acoustic evidence. Some lines use estimated or line-level timing, particularly when vocals overlap or the available reference differs from the recording. Lyrics providers and online video services can fail or change their content or access requirements.

### Analysis status and diagnostics

The queue shows the active preparation stage, lyric source and playable result. Administrators can open **Analysis Details** from the library to inspect recent attempts, including provider matching and rejection reasons, references, cache hits, performed stages, backend/model selection, alignment windows, available quality metrics, errors and measured real-time factor (RTF).

Analysis histories are bounded, with sample limits to avoid recording full lyrics or audio. The performance view uses a shared wall-clock timeline for background work and waiting. RTF is elapsed analysis time divided by audio duration; overlapping stage durations are inclusive measurements. Older cached songs without diagnostics remain playable.

### Cache and reanalysis

Analysis artifacts are keyed by the source hash. Existing stems can be reused for lyric editing, realignment and retranscription. Providing timed lyrics, forcing transcription, fetching a new lyric source and reanalyzing serve different workflows; the Admin library exposes the applicable operations per song. A legacy NetEase YRC cache that retains a provider record ID can retrieve the matching LRC during reanalysis, subject to validation.

## Architecture

```mermaid
flowchart LR
    UI[React interface] --> API[Shared app-api contract]
    UI --> Remote[LAN and web sessions]
    Remote --> API
    API --> Core[Rust app-core]
    Core --> Sources[Local and online media sources]
    Core --> DB[SQLite library and analysis cache]
    Core --> Providers[Lyrics and reference lookup]
    Core --> Python[Persistent local Python analyzer]
    Providers --> Python
    Python --> DB
```

Both the Tauri desktop app and Axum web server share the same core and frontend. The analyzer communicates with the host over authenticated loopback IPC. Remote sessions use the host's authorization checks for library operations and diagnostics.

| Path | Purpose |
| --- | --- |
| `app-core/` | Media sources, library/cache, lyrics search, analysis orchestration and Python analyzer |
| `app-api/` | Shared API contracts, state, events and dispatch |
| `client/src/` | React UI, playback, remote control, library and administration |
| `client/src-tauri/` | Native desktop adapter |
| `client/src-server/` | Self-hosted HTTP/WebSocket server |
| `site/` | Upstream-derived website and user guide |
| `docker/`, `scripts/` | Self-hosted distribution tooling |

## Development

Prerequisites are Rust 1.94.1 (pinned in `rust-toolchain.toml`), Node.js 22.12 or newer, and pnpm 11.2.2. Platform-specific packages, including WebKit on Linux and the ASIO SDK for Windows audio builds, are covered in the upstream [build guide](https://nightingale.cafe/docs/building.html) and this fork's [build workflow](.github/workflows/fork-build.yml).

```bash
git clone https://github.com/Brian000901/nightingale.git
cd nightingale
pnpm --dir client install --frozen-lockfile
cargo desktop dev
```

Build the desktop app or Linux server:

```bash
cargo desktop build
pnpm --dir client build
cargo build --release --locked -p server
```

### Regression checks

```bash
cargo test -p app-core -p app-api -p server --lib
python -m pip install numpy pyyaml scipy "fugashi[unidic-lite]>=1.3" "pykakasi>=2.3"
python -m unittest discover -s app-core/analyzer/tests
node --experimental-strip-types --test client/tests/*.test.mjs
pnpm --dir client typecheck
pnpm --dir client build
```

The Python unit tests run without model downloads. Real-song precision and RTF checks require the corresponding media, downloaded models and a suitable GPU. See [CONTRIBUTING.md](CONTRIBUTING.md) for repository conventions.

## Releasing

This fork uses calendar versions `YY.M.D` with numbered beta tags such as `v26.12.21-beta.1`. [Fork build](.github/workflows/fork-build.yml) builds the Windows desktop and Linux server artifacts. A deliberately named `release(beta): vYY.M.D-beta.N` commit on `master` or a manual workflow dispatch with `beta_tag` set publishes a GitHub pre-release after both build jobs succeed and the versions and artifacts are verified. GitHub displays the SHA-256 digest for each release asset. See [CHANGELOG.md](CHANGELOG.md) for release history.

## Credits and license

Nightingale is based on the open-source [upstream Nightingale project](https://github.com/rzru/nightingale). Its [website](https://nightingale.cafe/), [user guide](https://nightingale.cafe/docs/) and community resources remain useful for the shared karaoke features. Support upstream development through [Patreon](https://www.patreon.com/cw/nightingalekaraoke) or [Ko-fi](https://ko-fi.com/nightingalekaraoke).

Licensed under GPL-3.0-or-later. See [LICENSE](LICENSE).

Chinese title normalization incorporates character-mapping data derived from [OpenCC](https://github.com/BYVoid/OpenCC), licensed under Apache-2.0. See the [included OpenCC license](app-core/data/OPENCC-LICENSE.txt). Model checkpoints and provider content are subject to their respective licenses and terms. Lyrics and imported media remain the property of their respective rights holders.
