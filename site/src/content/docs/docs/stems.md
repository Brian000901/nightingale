---
title: Stem Separation
---

Nightingale separates lead vocals from instrumentals so you can sing along to the backing track.

## Models

### Demucs (Default)

[Demucs](https://github.com/facebookresearch/demucs) by Facebook Research is the default separator, using the `htdemucs` model. It offers faster separation. You can switch to Anvuew in Settings.

### Anvuew Karaoke BS-RoFormer

[Anvuew Karaoke BS-RoFormer](https://huggingface.co/anvuew/karaoke_bs_roformer) separates lead vocals and can leave backing vocals in the accompaniment. Audio Separator downloads the checkpoint and configuration on first use. Nightingale uses a fixed 50% overlap for regular windows. On Intel Macs, the legacy PyTorch environment does not support this preset.

The [weights and configuration by anvuew](https://huggingface.co/anvuew/karaoke_bs_roformer/blob/main/README.md) are licensed under [GPL-3.0](https://www.gnu.org/licenses/gpl-3.0.html). Nightingale downloads them separately and applies the inference override in memory. The app uses [Audio Separator](https://github.com/nomadkaraoke/python-audio-separator) for inference.

Existing Karaoke settings migrate to Anvuew. Previously analyzed songs keep their playable stems. Use full reanalysis to replace them with the selected model.

## Video Files

When processing video files (`.mp4`, `.mkv`, etc.), Nightingale first extracts the audio track using ffmpeg, then runs stem separation on the extracted audio. During playback, Nightingale uses the source video when available and falls back to a playable converted video when needed.

## Guide Vocals

After separation, you can control how much of the lead vocals bleed through the instrumental:

- **Toggle**: Press `G` to turn guide vocals on/off
- **Volume**: Press `+` / `-` to adjust the guide vocal level

This is useful for learning new songs or for singers who want a reference pitch.

## UltraStar Bundles Skip Stem Separation

UltraStar Deluxe songs that ship with `#VOCALS` and `#INSTRUMENTAL` files are used directly during playback — no stem separation is run. If only `#AUDIO` is provided, Nightingale falls back to running the configured separator on that file. See [UltraStar Deluxe](/docs/usdx/) for the supported tags.
