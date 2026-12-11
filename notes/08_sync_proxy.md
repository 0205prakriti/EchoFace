# Lip-sync proxy (`src/eval/sync_proxy.py`)

## What it is
A cheap check that the mouth opens when the audio is loud. It is a **proxy, not SyncNet**:
it does not look at lip shape and was never compared with SyncNet or with human judgement.

- audio energy: RMS of the audio inside each video frame's time slice
- mouth opening: mean amount by which the mouth region is darker than the clip's median frame
- score: Pearson correlation of the two curves, at the best shift of up to 5 frames either way
  (`sync_corr`, with the shift in `sync_lag`; a positive lag means the mouth trails the audio)

```bash
python -m src.eval.sync_proxy result.mp4 speech.wav
```

The evaluation harness adds `sync_corr` and `sync_lag` to `results.csv` when it knows the audio
(the pair's audio, or a same-name audio file next to the video with `--measure-only`).

## Measured (synthetic only)
60-frame clip at 25 fps, 100x120. The mouth region darkens in step with an on/off pattern; the
audio is noise whose loudness follows a pattern. No real Wav2Lip output and no real speech was used.

| case | sync_corr | sync_lag | corr at lag 0 |
|---|---|---|---|
| matching audio | 0.999 | 0 | 0.999 |
| matching audio, noise added to the video | 0.999 | 0 | 0.999 |
| audio 3 frames early | 0.999 | 3 | 0.398 |
| unrelated audio, 5 different patterns | 0.092 to 0.529 | -5 to 5 | -0.508 to 0.192 |
| silent audio | NaN | 0 | NaN |

## Limits
- Searching over shifts raises the score of unrelated audio: five unrelated patterns scored up to
  0.53 on a 60-frame clip, with the lag at the edge of the search. Read a high score together with
  the lag; a lag at plus or minus 5 on a short clip is suspicious. Short clips are noisier still.
- Lighting changes, or a mouth that is already dark in the photo, change the mouth curve without any
  lip movement.
- Flat audio or a flat mouth gives NaN, not zero.
- On the sample Wav2Lip video it could not tell the matching audio from shifted audio, see
  `09_sample_evaluation.md`.
