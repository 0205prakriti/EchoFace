"""Trim silence from the ends of a clip and even out its loudness.

Silence is judged by frame level relative to the loudest frame, so it is a
simple level gate, not a speech detector: steady background noise louder than
the gate is kept. Loudness means plain RMS level, not LUFS.
"""
import numpy as np

SILENCE_DB = -40.0     # frames this far below the loudest frame count as silence
FRAME_MS = 20
PAD_MS = 100           # kept on each side so soft word edges are not cut off
TARGET_DBFS = -20.0    # RMS level to aim for
PEAK_LIMIT = 0.97      # gain is held back so no sample goes above this


class AudioPrepareError(ValueError):
    """The audio cannot be prepared."""


def trim_silence(x, rate, silence_db=SILENCE_DB, pad_ms=PAD_MS):
    """Cut leading and trailing silence. Pauses inside the clip are kept.

    Raises AudioPrepareError if the signal is empty or all zeros.
    """
    x = np.asarray(x, dtype=np.float64)
    if rate <= 0:
        raise ValueError("rate must be positive")
    if len(x) == 0 or not np.any(x):
        raise AudioPrepareError("The audio is silent.")
    n = max(1, int(rate * FRAME_MS / 1000))
    starts = np.arange(0, len(x), n)
    rms = np.array([np.sqrt(np.mean(x[s:s + n] ** 2)) for s in starts])
    loud = np.flatnonzero(rms >= rms.max() * 10 ** (silence_db / 20))
    pad = int(rate * pad_ms / 1000)
    first = max(int(starts[loud[0]]) - pad, 0)
    last = min(int(starts[loud[-1]]) + n + pad, len(x))
    return x[first:last]


def normalize_loudness(x, target_dbfs=TARGET_DBFS, peak=PEAK_LIMIT):
    """Scale the signal towards ``target_dbfs`` RMS without letting it clip.

    A clip with tall peaks can end up below the target, because the gain stops
    where the largest sample reaches ``peak``.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0 or not np.any(x):
        raise AudioPrepareError("The audio is silent.")
    gain = 10 ** (target_dbfs / 20) / np.sqrt(np.mean(x ** 2))
    gain = min(gain, peak / np.abs(x).max())
    return x * gain
