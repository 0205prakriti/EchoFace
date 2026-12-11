# EchoFace

Turn one photo and one audio clip into a lip-synced talking video.

EchoFace wraps a pretrained [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) model with a
one-command runner, input checks and mouth smoothing. The longer-term goal is a custom
audio-visual model with its own lip-sync discriminator, built up in stages.

**Status:** early. The Wav2Lip baseline runs end to end. Everything else below is marked as
working, partly working or not started.

## What works today

| Part | State | Where |
|---|---|---|
| Wav2Lip baseline on a Colab T4 | Works. Result video is in the repo. | `notebooks/01_wav2lip_baseline.ipynb`, `samples/wav2lip_baseline_result.mp4` |
| Own photo and audio on current Colab | Works. Patches four lines in Wav2Lip instead of pinning old `numpy` and `librosa`. | `notebooks/02_wav2lip_own_photo.ipynb` |
| Idempotent Wav2Lip patch | Works. Fails loudly if Wav2Lip's code is not what it expects. | `src/inference/patch_wav2lip.py` |
| One-command runner | Works up to the Wav2Lip call (dry run and input cleaning are tested). The full run needs the checkpoint, which is not in the repo. | `src/inference/run.py` |
| Audio check | Works as a heuristic: warns about long, quiet, clipped, noise-like or music-like audio. | `src/preprocess/audio_check.py` |
| Audio prepare (`--normalize`) | Wired into the runner. Trims silence at both ends and evens the loudness. Tested with synthetic signals only. | `src/preprocess/audio_prepare.py` |
| Photo check | Works as a heuristic: warns about small, blurry, dark or overexposed photos, and no face or several faces. | `src/preprocess/photo_check.py` |
| Photo auto-crop (`--auto-crop`) | Wired into the runner. Tested with synthetic images and a mocked detector only. Needs OpenCV 4.x for face detection. | `src/preprocess/photo_prepare.py` |
| Fixed blend (`--smooth`) | Works, wired into the runner. | `src/inference/patch_wav2lip.py` |
| One-euro smoothing (`--filter one-euro`) | Wired into the runner as a post-process on the finished video. Tested on synthetic videos and measured on the sample video, not in a full run. | `src/inference/smooth_video.py` |
| Feathered seam (`--feather N`) | Wired into the runner as a post-process on the finished video. Tested and measured on synthetic videos only, not in a full run. | `src/inference/feather_video.py` |
| Feathered mouth blend | Module, seam metric and comparison script only. Not wired into the Wav2Lip patch. | `src/inference/blend.py` |
| Local demo app | Page starts and answers on its port. Making a video from it needs the checkpoint. | `src/app/demo.py` |
| Evaluation harness | Works on finished videos (`--measure-only`). Making videos from pairs needs the checkpoint. | `src/eval/harness.py` |
| Lip-sync proxy | A rough proxy, not SyncNet. It showed no signal on the sample video (see Results). | `src/eval/sync_proxy.py` |
| Doctor and config file | Work. | `src/doctor.py`, `src/config.py` |
| Tests and CI | Tests run on CPU without model weights, on every push. | `tests/`, `.github/workflows/tests.yml` |

Not started: a better generator, a trained sync discriminator and real-time inference (see the
roadmap).

## Quick start

You need Python 3.10 or newer, `git` and `ffmpeg`. On a machine without a GPU the Wav2Lip
step is slow but works.

```bash
git clone https://github.com/0205prakriti/echoface
cd echoface
pip install -r requirements.txt
```

Download the `wav2lip_gan.pth` checkpoint (the steps are in
`notebooks/02_wav2lip_own_photo.ipynb`) and place it at `Wav2Lip/checkpoints/wav2lip_gan.pth`.
Then:

```bash
# Print every command without running anything
python -m src.inference.run --photo face.jpg --audio talk.m4a --out result.mp4 --dry-run

# Run it. Clones Wav2Lip at a pinned commit if the folder is missing.
python -m src.inference.run --photo face.jpg --audio talk.m4a --out result.mp4 --smooth 0.7
```

You can also install the project and use the `echoface` command. It takes the same flags:

```bash
pip install -e .              # add ".[demo]" for the demo page, ".[dev]" for pytest
echoface run --photo face.jpg --audio talk.m4a --out result.mp4
echoface doctor
echoface demo
```

`run` is the default, so `echoface --photo face.jpg ...` works as well. The Wav2Lip folder and
checkpoint are still found relative to where you run it (or through `echoface.toml`).

`--smooth` is the blend weight of the new mouth patch: `1.0` is off, `0.7` is the default,
`0.5` is very steady. The runner copies the inputs to plain file names, converts the audio to
16 kHz mono, keeps the first 30 seconds and calls Wav2Lip without a shell.

Add `--auto-crop` to crop the copy of the photo to a square around the face and resize it to
512x512 first; your file is not changed. With several faces the largest one is used. It stops
with a message if no face is found. The built-in detector needs OpenCV's Haar cascade, which
OpenCV 4.x has and the plain OpenCV 5 packages do not (`pip install "opencv-python<5"`). Without
it the flag stops and says it is not available. `pip install -r requirements.txt` may also pull
in an OpenCV 5 contrib build that does load the cascade; whether it finds faces as well as 4.x
was not checked.

Add `--filter one-euro` to smooth the lower face of the finished video with an adaptive filter.
It adds to `--smooth` (use `--smooth 1.0` for the filter alone) and encodes the video a second
time. The default box assumes a face that fills the frame; `--filter-region Y1 Y2 X1 X2` picks
other pixels. If filtering fails, the unfiltered result is kept. Numbers are in
`notes/06_one_euro_postprocess.md`.

Add `--feather N` (try 8) to soften the seam around the pasted mouth: the border of a box is
mixed back towards your photo over N pixels. It suits a still photo, encodes the video a second
time and uses the same default box as `--filter`; `--feather-region Y1 Y2 X1 X2` picks other
pixels. If it fails, the video stays as Wav2Lip wrote it. Measured on a synthetic clip only, see
`notes/07_feathered_postprocess.md`.

Add `--normalize` to trim the silence at the start and end of the copy of the audio and bring
its level to about -20 dBFS RMS; your file is not changed. The 30 second limit then applies
after trimming. Silence means anything 40 dB below the loudest 20 ms, so louder background
noise is kept. Clips with tall peaks can stay below the target so that they do not clip.
A completely silent file stops the run with a message.

To change the defaults once instead of on every command, copy `echoface.example.toml` to
`echoface.toml` (it is git-ignored) and edit it. The keys are `smooth`, `checkpoint` and
`wav2lip_dir`, all optional. Command-line flags override the file, and the file overrides the
built-in defaults. Use `--config path/to/file.toml` to pick another file. The runner and
`python -m src.doctor` read it; a bad file stops them with exit code 2 and a message.

Check that your machine is set up (ffmpeg, packages, Wav2Lip folder, checkpoint):

```bash
python -m src.doctor
```

Each line is PASS, WARN or FAIL with a fix hint. It exits with 1 if a required check fails.
It only checks that the checkpoint file exists and is not empty; it does not load it.

Check your inputs first if the result looks bad:

```bash
python -m src.preprocess.photo_check face.jpg
python -m src.preprocess.audio_check talk.wav
```

The audio check reads WAV files only; convert other formats first, for example
`ffmpeg -i talk.m4a talk.wav`.

Run the tests:

```bash
pip install pytest
python -m pytest -q
```

## Local demo app

A small page where you upload a photo and an audio file, pick the smoothing and get the video.
It calls the one-command runner underneath, so the checkpoint and Wav2Lip folder rules are the same.

```bash
pip install -r requirements-demo.txt
python -m src.app.demo            # then open http://127.0.0.1:7860
```

Use `--port` to change the port. It only listens on your own machine unless you pass `--host 0.0.0.0`.
On CPU a clip takes several minutes. Errors from the runner show up in the log box.

## Evaluation harness

Put pairs in one folder with matching names (`anna.jpg` + `anna.wav`), then:

```bash
python -m src.eval.harness my_pairs/ --out-dir eval_out
python -m src.eval.harness eval_out/ --measure-only    # re-measure videos you already have
```

It writes `results.csv` (jitter, acceleration, motion and a lip-sync proxy per video) and prints a mean, median, min and max summary.
A pair that fails is reported and skipped; the rest still get measured. Making videos needs the Wav2Lip checkpoint like the
runner does; `--measure-only` does not.

The default mouth box assumes a face that fills the frame. For other framing pass `--region Y1 Y2 X1 X2` in pixels, and
check that the box really covers the mouth.

The proxy columns (`sync_corr`, `sync_lag`) correlate audio loudness with how dark the mouth region gets. It is a rough proxy,
not SyncNet: see `notes/08_sync_proxy.md`. Run it alone with `python -m src.eval.sync_proxy result.mp4 speech.wav`.
The runner part has been tested with a fake runner only. The metrics have been run on synthetic videos and on the sample
video (see Results).

## Gallery

Make a contact sheet PNG with a few evenly spaced frames from each result video, one row per video:

```bash
python scripts/make_gallery.py eval_out/anna.mp4 eval_out/ben.mp4 --out gallery.png
```

`--frames` sets the frames per video (default 5) and `--width` the width of each frame (default 240).
Check that you have the right to share every face and clip in a sheet before you publish it.

## Before going public

Check the tree and the git history for likely secrets, large files, scratch files and private paths:

```bash
python scripts/check_public_ready.py
```

It exits with 1 if it finds something. It matches known patterns only, so also go through
`notes/release_checklist.md`.

## How it fits together

```
 photo ──► photo_check ─┐
                        ├─► run.py ─► patch_wav2lip ─► Wav2Lip inference.py ─► mp4
 audio ──► audio_check ─┘     │         (4 notebook        │
                              │          patches +         ├─ face detection (S3FD)
                              │          --smooth_alpha)   ├─ mel-spectrogram
                              └─ clean inputs              ├─ generator (Wav2Lip's)
                                 (plain names, 16 kHz      └─ fixed blend of mouth patch
                                  mono, first 30 s)

 Optional, on the finished mp4:  --feather N         (feather_video.py)
                                 --filter one-euro   (smooth_video.py)
 Not wired in yet:  feathered paste inside Wav2Lip (blend.feather_paste)
```

The checks print warnings only. They never stop a run.

## Results

All numbers come from the notes in `notes/`. The metric is the mean absolute pixel change
between neighbouring frames over the mouth region (jitter) and how much the mouth really
moves (motion). Lower jitter relative to motion is steadier.

**Fixed blend** (`notes/03_smoothing_experiment.md`): real Wav2Lip GAN weights on CPU, one
synthetic cartoon face and 6 seconds of synthetic speech-like audio, 147 frames.

| alpha | Jitter | Motion | Jitter / motion |
|---|---|---|---|
| 1.0 (off) | 3.025 | 4.927 | 0.614 |
| 0.7 | 2.238 | 4.177 | 0.536 |
| 0.5 | 1.617 | 3.557 | 0.455 |

Smoothing steadies the mouth but also flattens its movement.

**Sample video** (`notes/09_sample_evaluation.md`): the evaluation harness on the baseline
sample video (508 frames), with a mouth box chosen by eye.

| Video | Jitter | Motion | Jitter / motion | Sync proxy |
|---|---|---|---|---|
| baseline | 6.035 | 30.857 | 0.196 | 0.073 |
| re-encode only | 5.835 | 30.775 | 0.190 | 0.073 |
| `--filter one-euro` post-process | 4.360 | 29.932 | 0.146 | 0.063 |

The head and hands move in this video, so the numbers include more than the mouth. The sync
proxy is no better than for shifted, unrelated audio (-0.222 to 0.239), so it tells us nothing
about lip sync here.

**One-euro vs fixed blend** (same note): applied after the fact to the mouth box of the same
video.

| Filter | Jitter | Motion | Jitter / motion |
|---|---|---|---|
| none | 6.035 | 30.857 | 0.196 |
| blend alpha 0.7 | 4.779 | 30.168 | 0.158 |
| one-euro mc 1.0 b 0.05 | 4.257 | 29.921 | 0.142 |

At about the same movement the one-euro filter has less jitter than the fixed blend.

**Feathered blend** (`notes/05_feathered_blend.md`): on a synthetic frame the seam step at the
box border drops from 80.02 (hard paste) to 1.60 with any feather above 0 pixels.

**Limits:** these runs use one video or one synthetic face each, one run per setting, and no
real photos. The metrics measure pixel change, not how natural the mouth looks, and lip sync
has not been measured with anything better than the proxy above. Judging real-photo quality by
eye has not been done.

## Roadmap
- [x] Phase 1: Wav2Lip baseline (pretrained inference)
- [ ] Phase 2: Understand and modify the architecture, single-image input. In progress:
      architecture notes, one-command runner, input checks, smoothing experiments.
- [ ] Phase 3: Improved generator (identity preservation, mouth sharpness)
- [ ] Phase 4: Train a SyncNet-style sync discriminator (needs dataset access)
- [ ] Phase 5: Real-time inference (needs measurements on a real GPU)

Next small steps: a full run of the post-processes with the checkpoint, placing the mouth box
from face detection instead of fixed fractions, and measuring lip sync with SyncNet at each
smoothing setting.

## Repository layout
```
echoface/
├── notebooks/    # Colab notebooks
├── src/
│   ├── config.py    # optional echoface.toml settings
│   ├── app/         # local Gradio demo
│   ├── eval/        # evaluation harness and lip-sync proxy
│   ├── inference/   # runner, Wav2Lip patch, smoothing, blend
│   ├── preprocess/  # audio and photo checks and preparation
│   └── models/      # adapted from Wav2Lip (non-commercial, study only)
├── scripts/      # trace_shapes, jitter measurement, comparisons, gallery, release check
├── notes/        # architecture notes and experiments
├── tests/        # pytest, CPU only, no weights needed
├── docs/         # early access landing page
├── samples/      # example outputs
└── Wav2Lip/      # cloned by the runner, with its checkpoints (not part of this repo)
```

## Changes
See [CHANGELOG.md](CHANGELOG.md).

## Licensing
`src/models/` is adapted from [Wav2Lip](https://github.com/Rudrabha/Wav2Lip), which allows
personal, research and non-commercial use only. It is included here for study. Any commercial
version of EchoFace must not use it.

## Author
[0205prakriti](https://github.com/0205prakriti)
