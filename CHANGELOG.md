# Changelog

## 0.1.0 (not tagged yet)

First version.

### Added
- Colab notebooks for the Wav2Lip baseline and for your own photo and audio.
- An idempotent patch that lets a pinned Wav2Lip run on current libraries.
- A one-command runner (`python -m src.inference.run`, or `echoface run`) with `--dry-run`,
  `--smooth`, `--auto-crop`, `--normalize`, `--filter one-euro` and `--feather`.
- Photo and audio checks that warn about weak inputs.
- Fixed-blend and one-euro smoothing, a feathered blend and a seam metric.
- A local Gradio demo (`echoface demo`).
- A doctor command and an optional `echoface.toml` config file.
- An evaluation harness with jitter, acceleration, motion and a lip-sync proxy.
- A contact sheet script and a public-readiness check.
- CPU-only tests and a GitHub Actions workflow.

### Known limits
- The Wav2Lip checkpoint is not included. `--filter` and `--feather` have not been through a
  full run with it.
- The lip-sync proxy is not SyncNet, and showed no signal on the sample video.
- The default mouth box assumes a face that fills the frame.
- `--auto-crop` needs an OpenCV build with the Haar cascade (4.x has it).
- The audio check reads WAV files only.
- `src/models/` is adapted from Wav2Lip and is for non-commercial use only.
