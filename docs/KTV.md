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
get different owners. Users can search, append analyzed songs, delete their
own queue entries and read playback status/progress. They cannot reorder,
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

YouTube/Bilibili ingest, AI job integration, durable queue persistence and
actual multi-device load testing remain follow-up work.

## Remote URL requests and backgrounds

Admin and User may submit a supported YouTube or Bilibili video link using the search field. Requests are tracked in memory, downloaded on the host and analyzed before they enter the playable queue; completion order may differ from submission order. Users may remove their own pending requests. A removed request does not cancel a shared download or analysis already in progress. Quick backgrounds are a session-only overlay, not a saved theme; source videos or the base theme return when it is cleared. Windows may defer removal of locked temporary media files until the next startup.
