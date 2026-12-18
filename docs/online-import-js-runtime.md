# Online Import JavaScript Runtime (`yt-dlp` EJS)

## Why YouTube Requires a JavaScript Runtime

Recent `yt-dlp` releases solve YouTube's JavaScript signature and `n`-parameter challenges using an external JavaScript runtime (EJS). Without a supported JavaScript runtime, YouTube extraction degrades: `yt-dlp` emits warnings and may omit higher-quality video/audio formats or fail to resolve playable streams.

- **Bilibili** does not require a JavaScript runtime; Nightingale never passes `--js-runtimes` flags when invoking `yt-dlp` for Bilibili URLs.
- **YouTube** invokes `yt-dlp` with explicit, discrete arguments whenever a runtime is discovered:

```text
--no-js-runtimes --js-runtimes deno:/path/to/deno
```

or, when falling back to Node.js:

```text
--no-js-runtimes --js-runtimes node:/path/to/node
```

Per the `yt-dlp` EJS specification and Issue #14867, `--no-js-runtimes` clears `yt-dlp`'s default `deno`-only list so the subsequent `--js-runtimes <kind>:<path>` argument deterministically selects the exact binary Nightingale resolved.

## Recommended Minimum Versions

Nightingale probes the selected binary via `<bin> --version` (with a 3-second timeout):

| Runtime | Role | Recommended Minimum |
| --- | --- | --- |
| **Deno** | Preferred | `2.3.0+` (older `2.0.0+` may work on older `yt-dlp`, but surfaces a version warning) |
| **Node.js** | Fallback | `22.0.0+` |

If the detected binary is older than the recommended minimum (or its version cannot be determined), Nightingale still passes it to `yt-dlp` and surfaces a non-blocking warning in the UI.

## Deterministic Resolution Order & Environment Overrides

`app_core::online_import::detect_js_runtime()` resolves a runtime in deterministic order:

1. **Environment variable overrides**
   - `NIGHTINGALE_JS_RUNTIME`: Optional (`"deno"` or `"node"`). Defaults to preferring Deno. When set to `"node"`, Nightingale checks Node.js overrides and locations before Deno.
   - `NIGHTINGALE_DENO_PATH`: Explicit path to a `deno` / `deno.exe` executable (`source: "env_override"`).
   - `NIGHTINGALE_NODE_PATH`: Explicit path to a `node` / `node.exe` executable (`source: "env_override"`).
2. **Bundled near the Nightingale executable** (`source: "bundled"`)
   - Same directory as the running executable
   - `<exe_dir>/resources/`
   - `<exe_dir>/../Resources/` on macOS
3. **Nightingale vendor directory** (`source: "vendor"`)
   - `<data_dir>/vendor/deno` (or `deno.exe` on Windows)
4. **System / User Deno**
   - `PATH` (`deno` / `deno.exe`, `source: "path"`)
   - `~/.deno/bin/deno` on Unix or `%USERPROFILE%\.deno\bin\deno.exe` on Windows (`source: "user_install"`)
5. **Node.js fallback** (if no Deno binary is found)
   - Bundled near executable (`source: "bundled"`)
   - Vendor directory (`source: "vendor"`)
   - `PATH` (`node` / `node.exe`, `source: "path"`)
   - Common system install paths (`source: "system"`):
     - Unix: `/usr/local/bin/node`, `/opt/homebrew/bin/node`, `/usr/bin/node`
     - Windows: `C:\Program Files\nodejs\node.exe`

## Packaging & Deployment

### Tauri Desktop

To ship zero-setup YouTube extraction in desktop builds, bundle the official `deno` binary in one of the bundled or vendor locations:

- **Tauri resources / sidecar**: place `deno` (or `deno.exe`) alongside the executable, in `resources/`, or in `Contents/Resources/` on macOS.
- **Vendor directory**: place `deno` (or `deno.exe`) inside Nightingale's vendor directory (`<data_dir>/vendor/`).
- Users can always override the bundled binary via `NIGHTINGALE_DENO_PATH`, `NIGHTINGALE_NODE_PATH`, or `NIGHTINGALE_JS_RUNTIME=node`.

### Self-Hosted Docker

`docker/Dockerfile` bundles the official Deno binary directly into the runtime image:

```dockerfile
ARG DENO_VERSION=2.3.5
FROM denoland/deno:bin-${DENO_VERSION} AS deno
...
COPY --from=deno /deno /usr/local/bin/deno
```

You can pin a newer version at build time with `--build-arg DENO_VERSION=2.x.y`, or override the runtime at container launch via `NIGHTINGALE_DENO_PATH`, `NIGHTINGALE_NODE_PATH`, or `NIGHTINGALE_JS_RUNTIME`.

### Bare-Metal Linux Servers

Install Deno 2.3+ (recommended) or Node.js 22+ on the host and ensure it is on `PATH`, in `~/.deno/bin/deno`, in `<data_dir>/vendor/deno`, or pointed to explicitly via `NIGHTINGALE_DENO_PATH` / `NIGHTINGALE_NODE_PATH` in your systemd unit or service environment.

## Graceful Degradation & In-App Warnings

If no JavaScript runtime is available (or if `yt-dlp` emits a JS runtime / EJS warning on `stderr` such as `"No supported JavaScript runtime"` or `"some formats may be missing"` even when exiting with status `0`):

- Nightingale **does not abort** the import or auth test — it degrades gracefully and logs a `tracing::warn!` message.
- Warnings are never dropped silently:
  - `OnlineAuthCapabilities.js_runtime` (`JsRuntimeStatus`) exposes `available`, `selected`, and `warning` so Settings / Online Accounts can display runtime health up front.
  - `OnlineImportResult.warnings` and `OnlineAuthTestResult.warnings` return deduplicated warning messages directly to the UI whenever a YouTube import or auth check ran without a recommended JS runtime or triggered a `yt-dlp` EJS warning.
