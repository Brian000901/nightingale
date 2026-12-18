# KTV fork: first iteration

This change focuses on the existing phone remote page, not a replacement player.

## Protected self-hosted room

Set the server process environment variable `NIGHTINGALE_OPERATOR_PASSWORD` to
a strong private password. For Docker, pass the variable into the server
container rather than committing it to Compose or Git. The password is optional
for compatibility with existing deployments; without it the original
self-hosted API is still unrestricted. An explicitly empty password fails closed.

Use a trusted HTTPS reverse proxy (including WebSockets) and do not expose the
backend directly. HTTP Basic credentials and guest pairing tokens must not be
sent over an untrusted plaintext network. Set `NIGHTINGALE_REMOTE_URL` to the
HTTPS origin so the QR points to it.

* Host/DJ: open the server root, sign in with username `operator` and the
  configured password. The authenticated browser can then open the phone page
  at `/q` on the same origin.
* Guest: scan the existing QR code in a browser that has not signed in as
  operator. Guests can search and append analyzed songs only; they cannot
  reorder, clear, skip, change settings, upload backgrounds, or submit
  WebSocket control frames.
* This is a two-tier shared-password mode, not individual accounts or a full
  RBAC system. Native desktop LAN mode retains its existing pairing policy.

## Backgrounds

On the operator phone page, click Background, then Upload & apply. Pick a JPEG,
PNG, WebP, MP4 or WebM. The upload uses existing size/signature validation, and
the server selects the imported asset without restarting the current song.
Existing background choices are listed in the same dialog. No configuration
secrets are returned by the phone background API.

## Manual verification

1. Build frontend and Rust server using the upstream instructions.
2. In protected self-hosted mode, sign in on the host, pair two guest phones
   and one operator phone; check guest requests to privileged endpoints fail.
3. Add songs simultaneously on both guests; each item must appear once and
   maintain append-only ordering. Check after refreshing and disconnecting Wi-Fi.
4. Start playback on the host, upload a photo on the operator phone, select a
   previous background, then upload a muted video. Audio and lyrics should
   continue uninterrupted. Repeat while idle and start the next song.
5. Try invalid extensions, corrupted files and oversized uploads; ensure the
   original background remains and an error is visible.

YouTube/Bilibili ingest, pending AI jobs, per-user accounts, queue persistence,
and full-scale multi-client testing remain follow-up work.
