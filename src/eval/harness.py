"""Evaluation harness: measure mouth jitter and acceleration for a set of result videos.

The numbers use the same definitions as scripts/measure_mouth_jitter.py:
  jitter  average change in the mouth region between neighbouring frames
  accel   change in that change (spikes read as flicker)
  motion  how far the mouth moves over the clip
Lower jitter at similar motion means a steadier mouth.
When the audio is known, sync_corr / sync_lag add the lip-sync PROXY from sync_proxy.py
(audio energy vs mouth opening; not SyncNet).
"""
import argparse
import csv
import pathlib
import sys
import statistics

import cv2
import numpy as np

from src.eval import sync_proxy
from src.inference import run as runner

AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
FIELDS = ["name", "frames", "jitter", "accel", "motion", "jitter_per_motion", "sync_corr", "sync_lag"]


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
    for key in ("jitter", "accel", "motion", "jitter_per_motion", "sync_corr"):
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


def find_pairs(folder):
    """Match photos and audio files that share a file name stem (face1.jpg + face1.wav).

    Returns (pairs, unmatched): pairs is a sorted list of (stem, photo, audio);
    unmatched lists files that found no partner. Sub-folders are not searched.
    """
    photos, audios = {}, {}
    for p in sorted(pathlib.Path(folder).iterdir()):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in runner.PHOTO_SUFFIXES:
            photos.setdefault(p.stem, p)
        elif suffix in AUDIO_SUFFIXES:
            audios.setdefault(p.stem, p)
    pairs = [(s, photos[s], audios[s]) for s in sorted(photos.keys() & audios.keys())]
    unmatched = sorted(str(p) for s, p in {**photos, **audios}.items() if s not in photos.keys() & audios.keys())
    return pairs, unmatched


def generate(pairs, out_dir, smooth=0.7, extra_args=(), run_main=runner.main):
    """Run the one-command runner for every pair. Returns {stem: video path or None}."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for stem, photo, audio in pairs:
        out = out_dir / f"{stem}.mp4"
        argv = ["--photo", str(photo), "--audio", str(audio), "--out", str(out),
                "--smooth", str(smooth), *extra_args]
        code = run_main(argv)
        results[stem] = out if code == 0 and out.exists() else None
    return results


def evaluate_videos(videos, region=None, audios=None, sync_notes=None):
    """Measure each video. A video that cannot be read gets an error entry, not a crash.

    videos: {name: path}. audios: optional {name: audio path}; when a name has one, the
    lip-sync proxy (sync_proxy, not SyncNet) is added. If only the proxy fails, the jitter row
    is kept with NaN there and the reason goes into sync_notes (a dict) if one is given.
    Returns (rows, errors) where errors is {name: message}.
    """
    rows, errors = [], {}
    for name, path in videos.items():
        try:
            row = {"name": name, **video_metrics(path, region)}
        except (ValueError, OSError) as e:
            errors[name] = str(e)
            continue
        if audios and name in audios:
            try:
                s = sync_proxy.score_video(path, audios[name], region)
                row.update(sync_corr=s["sync_corr"], sync_lag=s["sync_lag"])
            except (ValueError, OSError) as e:
                row.update(sync_corr=float("nan"), sync_lag="")
                if sync_notes is not None:
                    sync_notes[name] = str(e)
        rows.append(row)
    return rows, errors


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m src.eval.harness",
        description="Run a folder of photo + audio pairs (same file name stem) and report mouth jitter.",
    )
    p.add_argument("folder", help="Folder with face1.jpg + face1.wav style pairs")
    p.add_argument("--out-dir", default="eval_out", help="Where videos and results.csv go (default: eval_out)")
    p.add_argument("--smooth", type=float, default=0.7, help="Smoothing passed to the runner (default 0.7)")
    p.add_argument("--wav2lip-dir", default="Wav2Lip")
    p.add_argument("--checkpoint", default=runner.DEFAULT_CHECKPOINT)
    p.add_argument("--measure-only", action="store_true",
                   help="Do not run Wav2Lip: measure the .mp4 files already in FOLDER")
    p.add_argument("--region", nargs=4, type=int, metavar=("Y1", "Y2", "X1", "X2"),
                   help="Mouth region in pixels (default: lower centre of the frame)")
    return p


def main(argv=None, run_main=runner.main):
    args = build_parser().parse_args(argv)
    folder = pathlib.Path(args.folder)
    if not folder.is_dir():
        print(f"error: {folder} is not a folder", file=sys.stderr)
        return 1
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = {}
    if args.measure_only:
        videos = {p.stem: p for p in sorted(folder.glob("*.mp4"))}
        audios = {p.stem: p for p in sorted(folder.iterdir())
                  if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES and p.stem in videos}
    else:
        pairs, unmatched = find_pairs(folder)
        for name in unmatched:
            print(f"skipped (no partner): {name}", file=sys.stderr)
        if not pairs:
            print("error: no photo + audio pairs found", file=sys.stderr)
            return 1
        made = generate(pairs, out_dir, args.smooth,
                        ["--wav2lip-dir", args.wav2lip_dir, "--checkpoint", args.checkpoint], run_main)
        failed = {k: "runner failed" for k, v in made.items() if v is None}
        videos = {k: v for k, v in made.items() if v is not None}
        audios = {stem: audio for stem, _, audio in pairs}
    if not videos:
        print("error: nothing to measure", file=sys.stderr)
        return 1

    sync_notes = {}
    rows, errors = evaluate_videos(videos, tuple(args.region) if args.region else None, audios, sync_notes)
    failed.update(errors)
    for name, msg in sync_notes.items():
        print(f"sync proxy skipped: {name}: {msg}", file=sys.stderr)
    write_csv(rows, out_dir / "results.csv")
    print(format_summary(rows))
    for name, msg in failed.items():
        print(f"failed: {name}: {msg}", file=sys.stderr)
    print(f"CSV: {out_dir / 'results.csv'}")
    return 0 if rows and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
