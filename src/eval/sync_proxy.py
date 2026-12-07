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
