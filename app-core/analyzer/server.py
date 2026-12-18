#!/usr/bin/env python3
"""Persistent analyzer server for Nightingale.

Binds a TCP loopback socket and exchanges newline-delimited JSON with the
Rust client. Stdout/stderr are reserved for plain logs aside from one
handshake line emitted on startup.

Handshake (stdout, single line):
  {"event":"ready","port":N,"token":"...","device":"..."}

Wire protocol (NDJSON over TCP, one JSON object per line):
  Client -> server:
    {"type":"hello","token":"..."}
    {"type":"analyze","hash":"...","audio_path":"...","cache_path":"...", ...}
    {"type":"cancel","hash":"..."}
    {"type":"score_voice","audio_path":"..."}
    {"type":"score_voice_chunk","pcm_b64":"...","sample_rate":16000,"start_time_s":0.0}
    {"type":"model_status"}
    {"type":"download_model","model_id":"..."}
    {"type":"quit"}
  Server -> client:
    {"type":"hello_ack"}
    {"type":"progress","pct":N|null,"msg":"...","stage":"...","substage":"...", ...}
    {"type":"done","hash":"..."}
    {"type":"cancelled","hash":"..."}
    {"type":"voice_score","ok":true,"hz":50,"midi":[...],"level_db":...,"floor_db":...,"device":"..."}
    {"type":"voice_chunk_score","ok":true,"hz":50,"start_time_s":0.0,"midi":[...],"device":"..."}
    {"type":"model_status","models":[...]}
    {"type":"model_downloaded","model_id":"...","ok":true,"path":"..."}
    {"type":"error","kind":"oom"|"generic","msg":"...","error_stage":...,"error_model":...}

Stdin is not a command channel: the server exits when its parent dies.
"""

import base64
import json
import os
import secrets
import socket
import sys
import threading
import traceback

if os.name == "nt":
    import huggingface_hub.file_download as _hf_dl
    _hf_dl.are_symlinks_supported = lambda *_a, **_kw: False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from gpu import end_of_song_cleanup, hard_free_gpu, log_vram, reset_peak_stats, vram_snapshot
from whisper_compat import detect_device, is_oom, set_align_backend, set_progress_sink
from audio import set_vocal_threshold_pct
from models import ModelDownloadCancelledError, ModelManager
from pipeline import run_pipeline
from progress_tracker import JobProgressContext, set_active_progress_context
import rmvpe_pitch

_SEND_LOCK = threading.Lock()


def _models_dir():
    torch_home = os.environ.get("TORCH_HOME", "")
    if torch_home:
        return os.path.dirname(torch_home)
    return os.path.join(os.path.expanduser("~"), ".nightingale", "models")


def process_song(cmd, device, *, cancel_event=None):
    audio_path = os.path.abspath(cmd["audio_path"])
    output_dir = os.path.abspath(cmd["cache_path"])
    file_hash = cmd["hash"]
    model_name = cmd.get("model", "large-v3")
    beam_size = cmd.get("beam_size", 8)
    batch_size = cmd.get("batch_size", 8)
    separator = cmd.get("separator", "roformer_2stage")
    engine = cmd.get("engine", "whisper")
    lyrics_path = cmd.get("lyrics")
    language_override = cmd.get("language")
    skip_transcription = bool(cmd.get("skip_transcription", False))
    skip_separation = bool(cmd.get("skip_separation", False))
    backing_vocals_in_karaoke = bool(cmd.get("backing_vocals_in_karaoke", True))
    rmvpe_pitch_enabled = bool(cmd.get("rmvpe_pitch_enabled", True))
    asr_verify_lyrics = bool(cmd.get("asr_verify_lyrics", True))

    set_align_backend(cmd.get("align_backend", "mms"))
    set_vocal_threshold_pct(cmd.get("vocal_detection_threshold_pct"))

    reset_peak_stats()
    log_vram("song_start")
    try:
        run_pipeline(
            audio_path, output_dir, file_hash, device,
            model_name=model_name,
            beam_size=beam_size,
            batch_size=batch_size,
            separator=separator,
            engine=engine,
            lyrics_path=lyrics_path,
            language_override=language_override,
            whisper_model=None,
            pre_align_cleanup=end_of_song_cleanup,
            free_gpu_fn=hard_free_gpu,
            skip_transcription=skip_transcription,
            skip_separation=skip_separation,
            backing_vocals_in_karaoke=backing_vocals_in_karaoke,
            rmvpe_pitch_enabled=rmvpe_pitch_enabled,
            asr_verify_lyrics=asr_verify_lyrics,
            cancel_event=cancel_event,
        )
    finally:
        end_of_song_cleanup()
        log_vram("song_end")


MAX_ERROR_MSG_CHARS = 4000


def _clip_error(msg):
    """Keep the tail of a traceback: that is where the actual error sits."""
    if len(msg) <= MAX_ERROR_MSG_CHARS:
        return msg
    return "… (truncated)\n" + msg[-MAX_ERROR_MSG_CHARS:]


def _send(wfile, payload):
    with _SEND_LOCK:
        try:
            wfile.write(json.dumps(payload, ensure_ascii=False) + "\n")
            wfile.flush()
        except (BrokenPipeError, OSError) as e:
            print(f"[nightingale:LOG] Failed to send message: {e}", file=sys.stderr, flush=True)
            os._exit(1)


SYNCHRONIZE = 0x00100000
WAIT_INFINITE = 0xFFFFFFFF


def _exit_with_parent():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        parent = kernel32.OpenProcess(SYNCHRONIZE, False, os.getppid())
        if not parent:
            os._exit(0)
        kernel32.WaitForSingleObject(wintypes.HANDLE(parent), WAIT_INFINITE)
        os._exit(0)
    try:
        sys.stdin.buffer.read()
    finally:
        os._exit(0)


def main():
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    device = detect_device()
    token = secrets.token_hex(16)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    print(
        json.dumps({"event": "ready", "port": port, "token": token, "device": device}),
        flush=True,
    )

    srv.settimeout(60.0)
    try:
        conn, _addr = srv.accept()
    except socket.timeout:
        print("[nightingale:LOG] Timed out waiting for client connection", file=sys.stderr, flush=True)
        return
    finally:
        srv.close()

    conn.settimeout(None)
    rfile = conn.makefile("r", encoding="utf-8", newline="\n")
    wfile = conn.makefile("w", encoding="utf-8", newline="\n")

    hello_line = rfile.readline()
    if not hello_line:
        return
    try:
        hello = json.loads(hello_line)
    except json.JSONDecodeError:
        return
    if hello.get("type") != "hello" or hello.get("token") != token:
        print("[nightingale:LOG] Auth failed, closing connection", file=sys.stderr, flush=True)
        return
    _send(wfile, {"type": "hello_ack"})

    set_progress_sink(lambda pct, msg: _send(wfile, {"type": "progress", "pct": int(pct), "msg": str(msg)}))

    active_lock = threading.Lock()
    active_thread: threading.Thread | None = None
    active_cancel: threading.Event | None = None
    active_hash: str | None = None

    def _wait_active():
        nonlocal active_thread
        t = active_thread
        if t is not None and t.is_alive():
            t.join()

    def _start_analyze_worker(cmd):
        nonlocal active_thread, active_cancel, active_hash
        _wait_active()
        cancel_ev = threading.Event()
        job_hash = str(cmd.get("hash", ""))
        with active_lock:
            active_cancel = cancel_ev
            active_hash = job_hash

        def _run():
            nonlocal active_cancel, active_hash
            ctx = JobProgressContext(lambda payload: _send(wfile, payload), heartbeat_interval_s=1.0)
            set_active_progress_context(ctx)
            ctx.start_heartbeat()
            try:
                process_song(cmd, device, cancel_event=cancel_ev)
                if cancel_ev.is_set():
                    ctx.emit(
                        status="cancelled",
                        msg="Analysis cancelled",
                        stage=ctx.current_stage,
                        indeterminate=False,
                    )
                    _send(wfile, {"type": "cancelled", "hash": job_hash})
                else:
                    ctx.emit(
                        status="completed",
                        pct=100,
                        msg="Analysis complete",
                        stage="finalizing",
                        stage_status="completed",
                        stage_pct=100.0,
                        indeterminate=False,
                    )
                    _send(wfile, {"type": "done", "hash": job_hash})
            except ModelDownloadCancelledError:
                ctx.emit(
                    status="cancelled",
                    msg="Analysis cancelled",
                    stage=ctx.current_stage,
                    model_name=ctx.current_model,
                    indeterminate=False,
                )
                _send(wfile, {"type": "cancelled", "hash": job_hash})
            except Exception as e:
                traceback.print_exc(file=sys.stderr)
                err_str = str(e)
                if is_oom(err_str):
                    snap = vram_snapshot()
                    if snap:
                        print(
                            f"[nightingale:LOG] OOM in process_song; vram={snap}",
                            file=sys.stderr, flush=True,
                        )
                    end_of_song_cleanup()
                    kind = "oom"
                else:
                    kind = "generic"
                msg = _clip_error(traceback.format_exc())
                err_stage = ctx.current_stage
                err_model = ctx.current_model
                ctx.emit(
                    status="failed",
                    msg=err_str or "Analysis failed",
                    stage=err_stage,
                    model_name=err_model,
                    indeterminate=False,
                    error=err_str or msg,
                    error_stage=err_stage,
                    error_model=err_model,
                )
                _send(
                    wfile,
                    {
                        "type": "error",
                        "kind": kind,
                        "msg": msg,
                        "error_stage": err_stage,
                        "error_model": err_model,
                    },
                )
            finally:
                ctx.stop_heartbeat()
                set_active_progress_context(None)
                with active_lock:
                    if active_cancel is cancel_ev:
                        active_cancel = None
                        active_hash = None

        t = threading.Thread(target=_run, name=f"nightingale-analyze-{job_hash[:8]}", daemon=True)
        active_thread = t
        t.start()

    try:
        for line in rfile:
            line = line.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
            except json.JSONDecodeError as e:
                _send(wfile, {"type": "error", "kind": "generic", "msg": f"Invalid JSON: {e}"})
                continue

            ctype = cmd.get("type")
            if ctype == "quit":
                with active_lock:
                    if active_cancel is not None:
                        active_cancel.set()
                _wait_active()
                break
            if ctype == "cancel":
                req_hash = cmd.get("hash")
                with active_lock:
                    if active_cancel is not None and (not req_hash or req_hash == active_hash):
                        active_cancel.set()
                continue
            if ctype == "analyze":
                _start_analyze_worker(cmd)
            elif ctype == "score_voice":
                _wait_active()
                try:
                    audio_path = os.path.abspath(cmd.get("audio_path") or cmd.get("voice_path", ""))
                    result = rmvpe_pitch.score_voice_recording(
                        audio_path,
                        device=device,
                        models_dir=_models_dir(),
                    )
                    _send(wfile, {"type": "voice_score", **result})
                except Exception:
                    traceback.print_exc(file=sys.stderr)
                    _send(wfile, {"type": "error", "kind": "generic", "msg": _clip_error(traceback.format_exc())})
            elif ctype == "score_voice_chunk":
                _wait_active()
                try:
                    if "pcm_b64" in cmd:
                        raw = base64.b64decode(cmd.get("pcm_b64", ""))
                        pcm = np.frombuffer(raw, dtype=np.float32)
                    else:
                        pcm = np.asarray(cmd.get("pcm_f32", []), dtype=np.float32)
                    start_time_s = float(cmd.get("start_time_s", cmd.get("start_sec", 0.0)))
                    result = rmvpe_pitch.score_voice_chunk(
                        pcm,
                        start_time_s=start_time_s,
                        device=device,
                        models_dir=_models_dir(),
                    )
                    _send(wfile, {"type": "voice_chunk_score", **result})
                except Exception:
                    traceback.print_exc(file=sys.stderr)
                    _send(wfile, {"type": "error", "kind": "generic", "msg": _clip_error(traceback.format_exc())})
            elif ctype == "model_status":
                _wait_active()
                try:
                    mgr = ModelManager(cmd.get("models_dir") or _models_dir())
                    _send(wfile, {"type": "model_status", "models": mgr.list_statuses()})
                except Exception:
                    traceback.print_exc(file=sys.stderr)
                    _send(wfile, {"type": "error", "kind": "generic", "msg": _clip_error(traceback.format_exc())})
            elif ctype == "download_model":
                _wait_active()
                ctx = JobProgressContext(lambda payload: _send(wfile, payload), heartbeat_interval_s=1.0)
                set_active_progress_context(ctx)
                ctx.start_heartbeat()
                cancel_ev = threading.Event()
                with active_lock:
                    active_cancel = cancel_ev
                    active_hash = str(cmd.get("model_id", ""))
                try:
                    model_id = str(cmd.get("model_id", ""))
                    mgr = ModelManager(cmd.get("models_dir") or _models_dir(), cancel_event=cancel_ev)
                    path = mgr.ensure_model(model_id, cancel_event=cancel_ev, stage="model")
                    _send(wfile, {"type": "model_downloaded", "model_id": model_id, "ok": True, "path": str(path)})
                except ModelDownloadCancelledError:
                    _send(wfile, {"type": "cancelled", "hash": str(cmd.get("model_id", ""))})
                except Exception as e:
                    _send(
                        wfile,
                        {
                            "type": "error",
                            "kind": "generic",
                            "msg": str(e),
                            "error_stage": ctx.current_stage or "model",
                            "error_model": ctx.current_model or str(cmd.get("model_id", "")),
                        },
                    )
                finally:
                    ctx.stop_heartbeat()
                    set_active_progress_context(None)
                    with active_lock:
                        if active_cancel is cancel_ev:
                            active_cancel = None
                            active_hash = None
            else:
                _send(wfile, {"type": "error", "kind": "generic", "msg": f"Unknown command: {ctype!r}"})
    finally:
        with active_lock:
            if active_cancel is not None:
                active_cancel.set()
        _wait_active()
        for handle in (wfile, rfile, conn):
            try:
                handle.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
