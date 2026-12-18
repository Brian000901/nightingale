# Local LAN & Plain HTTP Guide

This guide covers running Nightingale on a local area network (LAN) over plain HTTP so phones, tablets, and other laptops on the same Wi-Fi/subnet can use:

- Self-hosted Web UI (`http://<LAN-IP>:8080`)
- Desktop phone queue & QR background upload (`http://<LAN-IP>:64449`)
- Mobile background image upload (`/bg-upload?token=...`)
- Bilibili QR login, `cookies.txt` upload, and YouTube / Bilibili online import from LAN browsers

## 1. Self-Hosted Server Host & Port Binding

The self-hosted server (`server`) binds **`0.0.0.0:8080`** by default so LAN devices can reach it immediately. You can customize the bind address via CLI flags or environment variables:

| Setting | CLI Flag | Environment Variable | Default |
| --- | --- | --- | --- |
| Full bind address | `--bind <IP:PORT>` | `NIGHTINGALE_BIND` | `0.0.0.0:8080` |
| Host / IP override | `--host <IP>` | `NIGHTINGALE_HOST` | *(from `--bind`)* |
| Port override | `--port <PORT>` | `NIGHTINGALE_PORT` | *(from `--bind`)* |
| Explicit QR base URL | `--remote-url <URL>` | `NIGHTINGALE_REMOTE_URL` | *(auto-detected)* |
| Explicit LAN IP only | *(env only)* | `NIGHTINGALE_LAN_IP` | *(auto-detected)* |

Examples:

```bash
# Default: listen on all interfaces, port 8080
server

# Custom port on all interfaces
NIGHTINGALE_PORT=9090 server
# or:
server --host 0.0.0.0 --port 9090

# Bind only to a specific LAN NIC
server --bind 192.168.1.50:8080
```

### What Is Exposed vs. Kept Local

- **Desktop app (`Nightingale`)**:
  - `0.0.0.0:64449` serves **only** `remote_router` (the pairing-token-protected phone queue `/q` and short-lived scoped `/bg-upload` routes).
  - The internal desktop media server binds `127.0.0.1` only and is **not** exposed to the LAN.
- **Self-hosted server (`server`)**:
  - Serves the full web UI and API on the configured bind address (`0.0.0.0:8080` by default).
  - Local browser cookie reading (`--cookies-from-browser`) is **disabled by default** on self-hosted servers unless `NIGHTINGALE_ALLOW_SERVER_BROWSER_COOKIES=1` is explicitly set.

## 2. QR Code URL & Multi-NIC / VPN Overrides

QR codes for both **Queue From Your Phone** (`/q?t=...`) and **Mobile Background Upload** (`/bg-upload?token=...`) automatically use a reachable plain-HTTP LAN URL (`http://<LAN-IP>:<port>/...`), never `localhost` or `127.0.0.1` (even when the host browser opened `http://127.0.0.1:8080`).

Auto-detection probes private RFC 1918 routes (`192.168.0.0/16`, `172.16.0.0/12`, `10.0.0.0/8`) ahead of VPN/CGNAT (`100.64.0.0/10`) and public routes. If your host has multiple network adapters, Docker NAT, or an active VPN and auto-detection picks the wrong IP, override it explicitly:

```bash
# Pin only the LAN IP (keeps the server/desktop port automatically):
NIGHTINGALE_LAN_IP=192.168.1.50

# Or pin the full base URL (works for Docker port mappings and reverse proxies):
NIGHTINGALE_REMOTE_URL=http://192.168.1.50:8080
```

## 3. Network & Firewall Requirements

1. **Same LAN / Subnet**: The host PC and phones/clients must be connected to the same local network. Disable Wi-Fi **AP / Client Isolation** (often enabled on guest Wi-Fi networks) and turn off VPNs on the phone if LAN traffic is routed away.
2. **Windows Firewall**: Allow inbound TCP traffic on the port you use (`8080` for self-hosted server, `64449` for desktop remote/QR upload). When Windows Defender Firewall prompts on first launch, allow access on **Private networks**, or add a rule in an elevated PowerShell:

   ```powershell
   # Desktop QR queue & mobile background upload (port 64449)
   New-NetFirewallRule -DisplayName "Nightingale LAN Remote (64449)" -Direction Inbound -Protocol TCP -LocalPort 64449 -Action Allow -Profile Private

   # Self-hosted web server (default port 8080)
   New-NetFirewallRule -DisplayName "Nightingale Self-Hosted HTTP (8080)" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -Profile Private
   ```

3. **Linux Firewall**:
   - `ufw`: `sudo ufw allow 8080/tcp` (or `64449/tcp` for desktop)
   - `firewalld`: `sudo firewall-cmd --permanent --add-port=8080/tcp && sudo firewall-cmd --reload`

## 4. Plain-HTTP Compatibility Notes

- **Cookies**: The phone pairing cookie (`nightingale_remote`) uses `HttpOnly; SameSite=Lax` and omits `Secure` on plain HTTP LAN so mobile browsers persist and send it. When behind an HTTPS reverse proxy (`X-Forwarded-Proto: https` or `Forwarded: proto=https`), `Secure` is added automatically.
- **CORS**: Private/local origins (`192.168.x.x`, `10.x.x.x`, `172.16-31.x.x`, `100.64.x.x`, `localhost`, `*.local`) and same-origin requests are allowed with credentials (echoing the matched `Origin`, never `*` with credentials). Public cross-origin sites remain blocked.
- **Clipboard & Mobile Upload**: Copy buttons automatically fall back from `navigator.clipboard.writeText` to `document.execCommand('copy')` on plain HTTP LAN origins; mobile background upload uses relative HTTP endpoints (`/api/remote-bg/session`, `/api/remote-bg/upload`) with no secure-context-only API requirements.
- **Bilibili QR, `cookies.txt`, YouTube & Bilibili Import**: All commands, WebSocket progress (`/ws`), and `cookies.txt` multipart uploads (`/api/online-auth/cookies/upload`) use relative paths derived from the current origin (`http://<LAN-IP>:<port>` / `ws://<LAN-IP>:<port>`).
- **Browser Microphone Note**: Browsers still restrict `navigator.mediaDevices.getUserMedia` to HTTPS or `localhost` on non-host web clients. Host audio/mic capture in the Desktop app and playback/queue/import/upload from LAN browsers all work over plain HTTP.

## 5. Plain-HTTP Security Notices

- Plain HTTP traffic on a LAN is **unencrypted**. Only expose Nightingale on trusted private/home networks, and never port-forward the plain-HTTP port directly to the public internet.
- Uploading `cookies.txt` or signing in via Bilibili QR sends session data between your LAN browser and the Nightingale host over HTTP if TLS is not configured. If you access Nightingale over untrusted Wi-Fi or the internet, place it behind an HTTPS reverse proxy (e.g., Caddy or Nginx) with a trusted certificate.
- Pairing links (`/q?t=...`) grant queue and playback-control access; delete `remote-control.json` in the data folder and restart Nightingale to rotate the pairing token. Mobile background upload links (`/bg-upload?token=...`) are short-lived, scope-limited, and revocable from the upload dialog.
