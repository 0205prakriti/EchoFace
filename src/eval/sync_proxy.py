"""Lip-sync PROXY: does the mouth open when the audio is loud?

This is NOT SyncNet and not a measure of real lip-sync quality. It only checks that two
curves move together over the clip:
  audio energy   RMS of the audio in each video frame's time slice
  mouth opening  how much darker the mouth region is than in the clip's median frame
                 (an open mouth shows a dark inside)
The score is the Pearson correlation of the two curves, taking the best shift of up to a
few frames either way. It is cheap and rough: it can be fooled by lighting changes or
by a photo whose mouth is already dark, and it says nothing about the shape of the lips.
"""
import argparse
import pathlib
import subprocess
import sys
import tempfile
import wave

import cv2
import numpy as np


def audio_energy(x, rate, fps, n_frames):
    """RMS of the samples that fall in each video frame, as an array of length n_frames."""
    x = np.asarray(x, dtype=np.float64)
    if rate <= 0 or fps <= 0 or n_frames <= 0:
        raise ValueError("rate, fps and n_frames must be positive")
    edges = np.round(np.arange(n_frames + 1) * rate / fps).astype(int)
    out = np.zeros(n_frames)
    for i in range(n_frames):
        seg = x[edges[i]:edges[i + 1]]
        if len(seg):
            out[i] = np.sqrt(np.mean(seg ** 2))
    return out


def mouth_opening(frames):
    """Per-frame mouth opening from BGR/gray frames (n, h, w[, 3]) of the mouth region.

    Value = mean amount by which a pixel is darker than the same pixel in the median frame,
    clipped at 0, so frames with a dark open mouth score high and the resting mouth scores 0.
    """
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim == 4:
        f = f.mean(axis=3)
    if f.ndim != 3 or len(f) == 0:
        raise ValueError("frames must be an array of shape (n, h, w) or (n, h, w, 3)")
    rest = np.median(f, axis=0)
    return np.clip(rest - f, 0, None).mean(axis=(1, 2))


MAX_LAG_FRAMES = 5


def correlate(audio, mouth, max_lag=MAX_LAG_FRAMES):
    """Pearson correlation of two curves, at the best shift within +/- max_lag frames.

    Returns (best_corr, best_lag, corr_at_zero). A positive lag means the mouth curve
    trails the audio curve. A constant curve has no correlation: the result is NaN.
    """
    a = np.asarray(audio, dtype=np.float64)
    m = np.asarray(mouth, dtype=np.float64)
    if a.shape != m.shape or a.ndim != 1:
        raise ValueError("audio and mouth curves must be 1-D and the same length")
    nan = float("nan")
    if len(a) < 3:
        return nan, 0, nan

    def corr_at(lag):
        # compare audio[i] with mouth[i + lag]
        x, y = (a[:len(a) - lag], m[lag:]) if lag >= 0 else (a[-lag:], m[:len(m) + lag])
        if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
            return nan
        return float(np.corrcoef(x, y)[0, 1])

    zero = corr_at(0)
    best, best_lag = nan, 0
    for lag in range(-max_lag, max_lag + 1):
        c = corr_at(lag)
        if c == c and (best != best or c > best):
            best, best_lag = c, lag
    return best, best_lag, zero


def load_audio(path):
    """Return (mono float samples, rate). wav is read directly; other formats go through ffmpeg."""
    from src.preprocess.audio_check import load_wav
    path = pathlib.Path(path)
    try:
        return load_wav(path)
    except FileNotFoundError as e:
        raise ValueError(f"{path}: file not found") from e
    except (wave.Error, EOFError):
        pass
    with tempfile.TemporaryDirectory() as tmp:
        wav = pathlib.Path(tmp) / "a.wav"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "16000", str(wav)]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as e:
            raise ValueError(f"{path}: cannot read audio ({e.__class__.__name__})") from e
        return load_wav(wav)


def video_fps(path):
    cap = cv2.VideoCapture(str(path))
    try:
        return float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()


def score_video(video, audio, region=None, max_lag=MAX_LAG_FRAMES):
    """Proxy sync score for one result video and the audio it was made from.

    Returns {"sync_corr", "sync_lag", "sync_corr0"}; the values are NaN when either curve is flat.
    """
    from src.eval import harness  # imported here: harness imports this module too
    frames = harness.load_region(video, region)
    fps = video_fps(video)
    if not fps or fps != fps or fps <= 0:
        raise ValueError(f"{video}: cannot read the frame rate")
    x, rate = load_audio(audio)
    best, lag, zero = correlate(audio_energy(x, rate, fps, len(frames)), mouth_opening(frames), max_lag)
    return {"sync_corr": best, "sync_lag": lag, "sync_corr0": zero}


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m src.eval.sync_proxy",
        description="Lip-sync PROXY: correlate audio energy with mouth opening. Not SyncNet.",
    )
    p.add_argument("video")
    p.add_argument("audio")
    p.add_argument("--region", nargs=4, type=int, metavar=("Y1", "Y2", "X1", "X2"))
    p.add_argument("--max-lag", type=int, default=MAX_LAG_FRAMES)
    args = p.parse_args(argv)
    try:
        r = score_video(args.video, args.audio, tuple(args.region) if args.region else None, args.max_lag)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"sync proxy: corr {r['sync_corr']:.3f} at lag {r['sync_lag']} frame(s); "
          f"corr at lag 0: {r['sync_corr0']:.3f}  (proxy only, not SyncNet)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
