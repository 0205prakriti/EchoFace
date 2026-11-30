"""Evaluation harness: measure mouth jitter and acceleration for a set of result videos.

The numbers use the same definitions as scripts/measure_mouth_jitter.py:
  jitter  average change in the mouth region between neighbouring frames
  accel   change in that change (spikes read as flicker)
  motion  how far the mouth moves over the clip
Lower jitter at similar motion means a steadier mouth.
"""
import csv
import statistics

import cv2
import numpy as np

FIELDS = ["name", "frames", "jitter", "accel", "motion", "jitter_per_motion"]


def default_region(h, w):
    """Lower-centre of a front-facing face that fills the frame: y1, y2, x1, x2."""
    return int(h * 0.57), int(h * 0.74), int(w * 0.37), int(w * 0.63)


def load_region(path, region=None):
    """Read a video and return its mouth region as a float array (frames, h, w, 3)."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            y1, y2, x1, x2 = region or default_region(*frame.shape[:2])
            frames.append(frame[y1:y2, x1:x2].astype(np.float32))
    finally:
        cap.release()
    if len(frames) < 3:
        raise ValueError(f"{path}: need at least 3 frames, found {len(frames)}")
    return np.array(frames)


def region_metrics(frames):
    """Jitter, acceleration and motion for an array of mouth-region frames."""
    jitter = float(np.abs(np.diff(frames, axis=0)).mean())
    accel = float(np.abs(np.diff(frames, n=2, axis=0)).mean())
    motion = float(frames.std(axis=0).mean())
    return {
        "frames": len(frames),
        "jitter": jitter,
        "accel": accel,
        "motion": motion,
        "jitter_per_motion": jitter / motion if motion > 0 else float("nan"),
    }


def video_metrics(path, region=None):
    return region_metrics(load_region(path, region))


def write_csv(rows, path):
    """Write one row per result. Numbers are rounded to 4 decimals."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


def summarise(rows):
    """Mean, median, min and max of each metric over the rows that have a number."""
    out = {}
    for key in ("jitter", "accel", "motion", "jitter_per_motion"):
        vals = [r[key] for r in rows if key in r and r[key] == r[key]]  # drops NaN
        if vals:
            out[key] = {"mean": statistics.fmean(vals), "median": statistics.median(vals),
                        "min": min(vals), "max": max(vals)}
    return out


def format_summary(rows):
    s = summarise(rows)
    lines = [f"{len(rows)} result(s)"]
    for key, d in s.items():
        lines.append(f"{key:<18} mean {d['mean']:.3f}  median {d['median']:.3f}  "
                     f"min {d['min']:.3f}  max {d['max']:.3f}")
    return "\n".join(lines)
