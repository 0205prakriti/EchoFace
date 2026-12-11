# One-euro filter as a post-process (`--filter one-euro`)

## What it does
After Wav2Lip has written the video, the runner reads it back, runs the one-euro filter
(min_cutoff 1.0 Hz, beta 0.05) over a lower-face box, fades the box into the frame over
8 pixels, and encodes again with libx264 (CRF 18), copying the audio.

The default box is rows 50-80% and columns 30-70% of the frame, which assumes a
front-facing face that fills it. `--filter-region Y1 Y2 X1 X2` picks other pixels.

## Measured
Input: `samples/wav2lip_baseline_result.mp4` (508 frames, 23.98 fps, 768x432). The filter
was run on that file with `smooth_video.smooth_file`; "re-encode only" is
`smooth_video.rewrite_video` with a transform that changes nothing. Metrics come from
`src.eval.harness.video_metrics`.

Default region of `scripts/measure_mouth_jitter.py` (on this video it sits mostly below the
mouth, see `09_sample_evaluation.md`):

| Video | Jitter | Accel | Motion | Jitter / motion |
|---|---|---|---|---|
| input | 4.310 | 5.650 | 27.911 | 0.154 |
| re-encode only | 4.188 | 5.451 | 27.830 | 0.150 |
| one-euro filter | 3.097 | 3.356 | 26.861 | 0.115 |

Whole filtered box (rows 216-345, columns 230-537):

| Video | Jitter | Accel | Motion | Jitter / motion |
|---|---|---|---|---|
| input | 4.608 | 6.139 | 27.373 | 0.168 |
| re-encode only | 4.481 | 5.903 | 27.298 | 0.164 |
| one-euro filter | 3.370 | 3.789 | 26.334 | 0.128 |

## What this shows
- Most of the drop in jitter comes from the filter; re-encoding alone lowers it only
  slightly (4.310 to 4.188 in the mouth region).
- Mouth movement falls too (27.830 to 26.861 against the re-encode).

## Limits
- One video and one setting. No full runner pass with a checkpoint was done.
- In the runner the filter adds to `--smooth`; the two stacked were not measured.
  `--smooth 1.0` applies the filter alone.
- The video is encoded a second time, which is lossy.
- The box is fixed over the whole clip and no face detection is used.
- Lip sync and visual quality (including ghosting or a visible box edge) were not judged.
