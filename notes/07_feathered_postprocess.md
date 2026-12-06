# Feathered post-process (`--feather N`)

## What it does
The patched Wav2Lip pastes each mouth patch over the photo with a hard rectangle. For a
still photo every frame outside that rectangle is the photo, so after inference the runner
reads the video back and, inside a box, mixes each frame towards the working copy of the
photo with `blend.feather_mask` (0 on the box border, 1 `N` pixels in). Pixels outside the
box are not changed. The video is encoded a second time (libx264, CRF 18) and the audio is
copied. If feathering fails the video stays as Wav2Lip wrote it.

The default box is the same lower-face box as `--filter` (rows 50-80%, columns 30-70%).
`--feather-region Y1 Y2 X1 X2` picks other pixels. The box should be the rectangle Wav2Lip
pasted; the runner does not know it.

## Measured
Synthetic clip: 12 frames, 160x120, a noisy grey photo with a flat patch pasted into
(rows 40-90, columns 50-110) with a hard edge, encoded with libx264 CRF 10. Metric:
mean `blend.seam_metric` ratio of that box over all frames (1 = no seam beyond the
picture's own texture), through `feather_video.video_seam`.

| feather (px) | seam ratio |
|---|---|
| off (hard paste) | 36.33 |
| 2 | 1.86 |
| 4 | 1.54 |
| 8 | 1.88 |
| 12 | 1.54 |

Any feather above 0 removes the step at the border, as in `05_feathered_blend.md`. The
differences between 2 and 12 px are noise from the second encode, not a trend.

## Not verified
- No real video, photo or model weights were used; the sample video has no matching photo.
- The seam metric says nothing about how a real face looks. Visual quality, ghosting and
  lip sync were not judged.
- Feathering mixes the box border back to the photo, so a mouth that moves across the
  border will be cut off softly rather than shown in full.
- A full runner pass with a checkpoint was not run.
