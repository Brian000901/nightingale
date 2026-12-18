# KTV fork: Admin and User

Both Tauri's LAN server (port 64449) and the self-hosted web server use the
same session and permission checks. Native desktop IPC remains the trusted
host and does not require a web login.

## Admin setup

Set `NIGHTINGALE_ADMIN_PASSWORD` in the host process environment before
starting it. The previous `NIGHTINGALE_OPERATOR_PASSWORD` is accepted as a
fallback. On first desktop startup, if neither an environment password nor a
local password file is configured, the host prompts you to choose and confirm
an Admin password (8–256 characters). It is stored in admin-password.txt
in the default Nightingale data directory. No password is generated automatically.
Existing passwords remain valid. The headless server requires the environment
variable or a pre-provisioned password file before it starts. Setup cannot be
performed from a remote browser. Restart after manually changing the password.

Open `http://HOST:64449/admin` for Tauri or
`http://HOST:8080/admin` for a default self-hosted deployment. Enter the
password. There is no username field or admin account list: one shared Admin password allows multiple phones and computers to sign in independently. Signing out only revokes the current browser session. Admin sessions last eight hours. The self-hosted admin can also open
the full host library/settings at `/`. Keep the host playback window open.

### Set the password before starting the host

PowerShell (current terminal and its child processes):

```powershell
$env:NIGHTINGALE_ADMIN_PASSWORD = 'replace-with-your-own-strong-password'
# launch the desktop EXE or cargo desktop dev from this terminal
```

For a persistent Windows user environment variable, set NIGHTINGALE_ADMIN_PASSWORD
in the Windows Environment Variables settings, then launch Nightingale again.
On Linux, configure the same environment variable for the server process (or a
systemd EnvironmentFile readable only by the service account). Do not commit
your real password to Git or a public Compose file. Changes require a host
restart. When no environment variable is configured, the host can edit its
local admin-password.txt file and restart.

## Test builds

The Fork build workflow produces unsigned Windows NSIS/MSI installers and a
Linux x64 server archive in the successful run's Artifacts section. It does
not use the upstream updater signing key. Desktop updates are manual; do not
replace this fork with the upstream build. Download from:
https://github.com/Brian000901/nightingale/actions

## User pairing

Scan the existing shared QR code or open its full link once. It creates an
individual browser session (not an account), redirects to `/q`, and removes
the pairing token from the URL. Refreshing or reconnecting in the same browser
preserves ownership while the session is valid. Different browser profiles
get different owners. Users can search local or supported online sources, append analyzed songs,
request online videos for download and analysis, delete their own queue
entries and read playback status/progress. They cannot reorder,
skip, clear, move songs, change settings, upload backgrounds or send control
WebSocket messages. The user page never offers admin login. Admin and user
cookies are separate; the user page explicitly chooses the user session.

User sessions last seven days or until the server restarts. Queue state is
still in memory. Clearing cookies loses the anonymous identity. Use the same
QR to join again.

## Backgrounds

The admin panel's Background button allows direct image/video upload and
selection of existing backgrounds via the existing remote background API.

## Deployment

Use a trusted HTTPS reverse proxy for access outside a trusted LAN, forward
WebSockets, Host and X-Forwarded-Proto, and set NIGHTINGALE_REMOTE_URL to
the HTTPS origin. Do not expose the plaintext backend publicly. The admin
password is shared; this is intentionally not an account-management system.
The server rate-limits failed admin logins.

## Verification checklist (both server modes)

1. Build the frontend and Rust targets.
2. Open admin and two separate browser profiles; pair both users via the same QR.
3. Add from both users simultaneously; verify the queue converges, with no
   duplicate entries. Refresh and reconnect Wi-Fi; verify ownership remains.
4. Try removing another user's queue entry via the API (403); try moving,
   clearing, requesting playback control, uploading, reading config, and
   injecting WebSocket control frames as User (must not change host state).
5. Verify Admin can remove any item, reorder, play/pause, upload and select a
   photo/video. Confirm playback continues during background changes.
6. Log out admin while another admin tab's WebSocket is open; verify revoked
   sessions cannot issue commands. Test expiry and restart.
7. Test invalid upload extensions, corruption and oversized files.

Actual live-platform search/import, physical multi-device load testing, and
durable queue persistence remain follow-up verification/work.

## Unified search and online requests

The host library and both remote pages offer one search input with a Library,
YouTube or Bilibili source selector. Local search is live; online search runs
when submitted, with a bounded result count and no account credentials used
for search. Bilibili results require additional metadata extraction, so they
can be slower. The normal import path revalidates each selected video.
The host imports to its library; Admin may choose Import or Add to queue.
User may only request queue additions.

Admin and User may also submit a supported YouTube or Bilibili video link using the search field. Requests are tracked in memory, downloaded on the host and analyzed before they enter the playable queue; completion order may differ from submission order. Users may remove their own pending requests. A removed request does not cancel a shared download or analysis already in progress. Quick backgrounds are a session-only overlay, not a saved theme; source videos or the base theme return when it is cleared. Windows may defer removal of locked temporary media files until the next startup.



## Remote administration

The Admin panel provides queue/playback controls, background upload/selection/
removal and a separate Manage host dialog. The dialog includes:

- Library search and analysis-status filters, rescan, analyzing and canceling
  analysis, reanalysis, lyric editing/realignment, metadata refresh, deleting
  song analysis caches, and queuing ready songs.
- Application settings: master volume, monitoring gain and latency, lyrics
  placement and romanization, auto-continue, AI separation/transcription/
  alignment models, beam size, batch size, vocal threshold and auto-analysis.
- Singer profile creation, selection and removal. Profile operations are
  serialized; remote settings patch only the edited fields.

The desktop LAN router explicitly allowlists remote commands; host filesystem
paths, tool executable overrides, browser credential access, and native window
controls remain host-only. The separately authenticated self-hosted full host
page at / retains the existing full host interface.

## Online queue defaults

* Users can submit queue requests by default. Auto-continue to the next ready
  song is enabled unless the host/admin explicitly turns it off.

* Online imports/downloads share five concurrent host-wide slots. New requests
  wait when all slots are in use (up to 32 pending requests total).
* The existing single analysis worker runs only one AI song analysis (including
  vocal separation) at a time. Downloaded songs waiting for that worker show
  "Waiting for AI analysis".
* Download format selection never exceeds 1080p video height. The default
  online-video duration limit is 600 seconds, including previously imported
  online videos when queued. Local music files are not restricted by this
  setting. The host can override the online duration default using
  NIGHTINGALE_IMPORT_MAX_DURATION_SECS.
* Newly downloaded queue-only videos are marked disposable. When no pending,
  queued or active playback references remain, the host removes the downloaded
  media and unshared derived analysis files. A manually imported library song
  is permanent, including when explicitly imported while already queued.
  Files are retained through the result screen; busy imports, analysis or
  Windows file locks can postpone cleanup. Startup cleans remaining marked
  temporary downloads because the queue is not persisted. Existing imports
  from older versions are treated as permanent rather than guessing whether
  they are safe to remove.


## Automatic lyric sources

New analysis preserves already supplied lyrics. For YouTube video imports it
then tries original-language manually authored CC, NetEase Cloud Music, LRCLIB, original-language
automatic CC, and finally the configured speech-recognition engine. Captions
are retrieved as optional JSON3 text and aligned against separated vocals;
translated tracks, empty captions, and standalone sound cues are excluded.
Caption downloads use the host's existing yt-dlp authentication and bounded
timeouts. A failed caption fetch falls through to the next source. Bilibili
and local songs use the NetEase/LRCLIB/speech-recognition path. Existing analyses
are not overwritten. Explicit force-transcription still bypasses supplied
lyrics and online lyric lookups.

Provider matches use cleaned video titles, featured-artist suffixes, explicit
video-description vocal credits when available, a Traditional/Simplified
character fold (OpenCC, Apache-2.0; see app-core/data/OPENCC-LICENSE.txt),
artist overlap and recording duration. Ambiguous recordings and version
mismatches fall through. NetEase public endpoints have bounded timeouts and
may be unavailable; only original lyrics are used, never a translated track.
All provider lines are aligned to the actual recording.

For confident LRCLIB instrumental records with matching artist and duration,
analysis skips stem separation and transcription. If no lyrics are found and
the separated vocal stem is almost silent throughout compared with the mix,
ASR is skipped conservatively. All clients can explicitly queue a song using
the Instrumental button; this request plays the original mix without AI
analysis, lyrics, or scoring and does not alter the shared library analysis.
A simultaneous ordinary karaoke request for the same media remains independent.


## Bilibili media downloads

Bilibili media transfers use yt-dlp's native chunked HTTP downloader with a
10 MiB chunk size and two HTTP/fragment retries. This provides bounded standard
byte ranges without modifying extraction/API headers. The host retains the
original duration, filesize, resolution and overall download-time limits.
Terminal media HTTP 403 and 567 failures are displayed separately from login,
membership and generic network failures; the response does not establish that
an IP address has been blocked. No proxy, alternate account or access-policy
override is selected automatically.

## Lyrics transcription

The sole transcription model is Qwen3-ASR-1.7B (Hugging Face Transformers).
Whisper and Parakeet are no longer selectable or used as ASR fallbacks.
Existing manual lyrics, human YouTube CC, matched provider lyrics and automatic
CC retain their existing priority. If no lyrics are found, Qwen transcribes
the separated vocal stem in bounded, pause-aware audio chunks. Word timestamps
are still produced by the selected existing forced aligner (WhisperX/wav2vec2
by default, not the Whisper transcription model). Model weights download on
first use (about 4.1 GB). CUDA uses BF16 where supported and FP16 otherwise;
an out-of-memory error retries the same model on CPU. The single analysis
worker and sequential eviction of model weights are unchanged. Previously
downloaded model files and cached song transcripts are not automatically
deleted; use reanalysis to regenerate a song with Qwen.
