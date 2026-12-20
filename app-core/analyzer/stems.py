"""Stem separation: lead vocals + instrumental."""

import importlib
import os
import time

import numpy as np
import soundfile as sf
import torch

from audio import run_ffmpeg
from gpu import gpu_model
from model_download import report_separator_download, report_torch_downloads
from analyzer_compat import progress

KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"


def _ensure_wav(audio_path: str, work_dir: str) -> str:
    """Convert input audio to WAV so plain `soundfile` can decode it.

    We deliberately avoid `torchaudio.load`/`torchaudio.save` here: in
    torchaudio >= 2.9 those go through `torchcodec`, which `dlopen`s the
    FFmpeg shared libraries (`libavcodec.so.X`, ...). Our vendor dir only
    ships a static `ffmpeg` binary, and target machines aren't guaranteed to
    have the FFmpeg shared libs installed, so torchcodec fails to load.
    """
    if audio_path.lower().endswith(".wav"):
        return audio_path
    wav_path = os.path.join(work_dir, "input.wav")
    run_ffmpeg(["-y", "-i", audio_path, "-ar", "44100", "-ac", "2", wav_path], "Audio decode")
    return wav_path


def _load_wav_as_tensor(path: str) -> tuple[torch.Tensor, int]:
    """Load a WAV file as a (channels, frames) float32 tensor via soundfile."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    tensor = torch.from_numpy(np.ascontiguousarray(data.T))
    return tensor, sr


def _save_wav_pcm16(wav: torch.Tensor, path: str, samplerate: int) -> None:
    """Save a (channels, frames) tensor as 16-bit PCM WAV with rescale clipping."""
    wav = wav.detach().cpu().to(torch.float32)
    peak = float(wav.abs().max().item())
    if peak > 1.0:
        wav = wav / (1.01 * peak)
    sf.write(path, wav.numpy().T, samplerate, subtype="PCM_16")


def separate_stems(audio_path: str, work_dir: str, device: str) -> tuple[str, str]:
    """Run Demucs to separate vocals and instrumental stems.

    Returns (vocals_path, instrumental_path).
    """
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    vocals_path = os.path.join(work_dir, "vocals.wav")
    instrumental_path = os.path.join(work_dir, "instrumental.wav")
    actual_device = torch.device(device if device != "mps" else "cpu")
    started = time.perf_counter()

    with gpu_model("demucs") as held:
        progress(5, "Loading Demucs model...")
        with report_torch_downloads(torch.hub, "Demucs htdemucs"):
            model = get_model("htdemucs")
        held.append(model)
        model.to(actual_device)

        progress(10, "Loading audio file...")
        load_path = _ensure_wav(audio_path, work_dir)
        wav, sr = _load_wav_as_tensor(load_path)
        audio_seconds = wav.shape[-1] / sr
        wav = wav.to(actual_device)

        ref = wav.mean(0)
        wav_centered = wav - ref.mean()
        wav_scaled = wav_centered / ref.abs().max().clamp(min=1e-8)

        progress(20, "Separating vocals from instrumentals...")
        sources = apply_model(
            model, wav_scaled[None], device=actual_device, shifts=1, overlap=0.25,
        )[0]

        source_names = model.sources
        vocals_idx = source_names.index("vocals")

        vocals = sources[vocals_idx] * ref.abs().max() + ref.mean()
        instrumental = wav - vocals

        progress(45, "Saving separated stems...")
        vocals_cpu = vocals.detach().cpu()
        instrumental_cpu = instrumental.detach().cpu()

        del wav, sources, wav_centered, wav_scaled, ref, vocals, instrumental

        _save_wav_pcm16(vocals_cpu, vocals_path, sr)
        _save_wav_pcm16(instrumental_cpu, instrumental_path, sr)
        del vocals_cpu, instrumental_cpu

    progress(50, "Stem separation complete")
    elapsed = time.perf_counter() - started
    if audio_seconds > 0:
        print(f"[nightingale:LOG] Demucs separation: {elapsed:.2f}s for {audio_seconds:.2f}s audio (RTF={elapsed / audio_seconds:.3f})", flush=True)
    return vocals_path, instrumental_path


def _resolve_separator_output(output_files: list[str], work_dir: str, stem_tag: str) -> str | None:
    """Find an output file matching the given stem tag (e.g. '(Vocals)')."""
    for f in output_files:
        full = f if os.path.isabs(f) else os.path.join(work_dir, f)
        if os.path.isfile(full) and stem_tag in f:
            return full
    return None


def separate_stems_uvr(audio_path: str, work_dir: str, models_dir: str) -> tuple[str, str]:
    """Separate lead vocals from everything else using the UVR karaoke model.

    The karaoke model isolates lead vocals, leaving backing vocals in the
    instrumental stem — ideal for karaoke playback and cleaner alignment.

    Returns (vocals_path, instrumental_path).
    """
    from audio_separator.separator import Separator

    separator_module = importlib.import_module(Separator.__module__)
    started = time.perf_counter()

    class ReportingSeparator(Separator):
        def download_file_if_not_exists(self, url, output_path, *args, **kwargs):
            with report_separator_download(separator_module, "MelBand Roformer (Karaoke)", output_path):
                return super().download_file_if_not_exists(url, output_path, *args, **kwargs)

    with gpu_model("uvr-karaoke") as held:
        progress(5, "Loading karaoke separation model...")
        separator = ReportingSeparator(
            model_file_dir=models_dir,
            output_dir=work_dir,
        )
        held.append(separator)
        separator.load_model(KARAOKE_MODEL)

        progress(15, "Preparing audio for stem separation...")
        load_path = _ensure_wav(audio_path, work_dir)
        try:
            audio_seconds = sf.info(load_path).duration
        except (OSError, RuntimeError):
            audio_seconds = 0.0
        progress(20, "Separating vocals from instrumentals...")
        output_files = separator.separate(load_path)

    print(f"[nightingale:LOG] Separator outputs: {output_files}", flush=True)

    vocals = _resolve_separator_output(output_files, work_dir, "(Vocals)")
    instrumental = _resolve_separator_output(output_files, work_dir, "(Instrumental)")

    if not vocals or not instrumental:
        raise RuntimeError(f"Expected Vocals and Instrumental stems, got: {output_files}")

    progress(50, "Stem separation complete")
    elapsed = time.perf_counter() - started
    if audio_seconds > 0:
        print(f"[nightingale:LOG] Karaoke separation: {elapsed:.2f}s for {audio_seconds:.2f}s audio (RTF={elapsed / audio_seconds:.3f})", flush=True)
    return vocals, instrumental
