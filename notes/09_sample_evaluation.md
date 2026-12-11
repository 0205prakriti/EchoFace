# Evaluation of the sample video

The evaluation harness run on `samples/wav2lip_baseline_result.mp4` (508 frames, 23.98 fps,
768x432) and on two copies of it made with `src/inference/smooth_video.py`.

## The default mouth box misses the mouth here
The default box (rows 246-319, columns 284-483 on this video) assumes a face that fills the
frame. In this video it sits mostly on the chin and neck. The numbers below use rows 200-270,
columns 355-455, chosen by eye; in 24 frames sampled across the clip the mouth was inside that
box, or in a few cases partly at its edge.

This also applies to the "mouth region" numbers in notes 04 and 06, which used the default box.

## Inputs
- `baseline.mp4`: the sample video as it is
- `reencode.mp4`: `rewrite_video` with a transform that changes nothing
- `one_euro.mp4`: `smooth_file` with its default settings and box
- one `.wav` per video with the same name, taken from the sample's own audio track
  (`ffmpeg -i baseline.mp4 -vn -ac 1 -ar 16000 baseline.wav`)

```bash
python -m src.eval.harness eval_in/ --measure-only --region 200 270 355 455
```

## Results

| Video | Jitter | Accel | Motion | Jitter / motion | Sync proxy | Lag |
|---|---|---|---|---|---|---|
| baseline | 6.035 | 7.756 | 30.857 | 0.196 | 0.073 | 5 |
| re-encode only | 5.835 | 7.433 | 30.775 | 0.190 | 0.073 | 5 |
| one-euro filter | 4.360 | 4.690 | 29.932 | 0.146 | 0.063 | 5 |

Fixed blend against one-euro, same box
(`python scripts/compare_smoothing.py samples/wav2lip_baseline_result.mp4 --region 200 270 355 455`):

| Filter | Jitter | Accel | Motion | Jitter / motion |
|---|---|---|---|---|
| none | 6.035 | 7.756 | 30.857 | 0.196 |
| blend alpha 0.7 | 4.779 | 5.055 | 30.168 | 0.158 |
| blend alpha 0.5 | 3.893 | 3.475 | 29.436 | 0.132 |
| one-euro mc 1.0 b 0.05 | 4.257 | 4.115 | 29.921 | 0.142 |

## The sync proxy shows nothing on this video
To see what unrelated audio scores, the audio energy curve was rotated by 2, 4, ... 18 seconds
(`numpy.roll`) and passed to `sync_proxy.correlate` against the same mouth curve. The nine
scores ranged from -0.222 to 0.239. The matching audio scored 0.073, inside that range and at
the edge of the lag search, so the proxy cannot tell the right audio from the wrong one here.
It says nothing either way about how good the lip sync is.

## Limits
- One video and one run per setting.
- The head and hands move, so jitter and motion include that movement, not only the mouth. It
  is probably also why the proxy fails, but that was not tested.
- The box is fixed over the whole clip.
- Nothing was judged by eye, and no new Wav2Lip output was generated.
