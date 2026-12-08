"""Build a contact sheet PNG from result videos: one row of evenly spaced frames per video.

Usage:
  python scripts/make_gallery.py result_a.mp4 result_b.mp4 --out gallery.png
  python scripts/make_gallery.py eval_out/*.mp4 --frames 4 --width 200
"""
import argparse
import pathlib
import sys

import cv2
import numpy as np

GAP = 8               # white space around thumbnails, in pixels
LABEL = 22            # height of the file name band above each row
INK = (40, 40, 40)


class GalleryError(RuntimeError):
    """The contact sheet could not be built."""


def frame_indices(total, count):
    """Indices of up to ``count`` frames, each from the middle of an equal slice of the clip."""
    if total < 1 or count < 1:
        raise ValueError("total and count must be at least 1")
    count = min(count, total)
    return [int((i + 0.5) * total / count) for i in range(count)]


def count_frames(path):
    """Number of frames that can really be read; the container's own count can be wrong."""
    cap = cv2.VideoCapture(str(path))
    try:
        total = 0
        while cap.grab():
            total += 1
    finally:
        cap.release()
    return total


def sample_frames(path, count, width):
    """Return up to ``count`` BGR frames of ``path``, each resized to ``width`` pixels wide."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise GalleryError(f"{path}: file not found")
    total = count_frames(path)
    if total == 0:
        raise GalleryError(f"{path}: could not read any frame")
    wanted = set(frame_indices(total, count))
    frames = []
    cap = cv2.VideoCapture(str(path))
    try:
        for index in range(max(wanted) + 1):
            if not cap.grab():
                break
            if index not in wanted:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise GalleryError(f"{path}: could not decode frame {index}")
            h, w = frame.shape[:2]
            size = (width, max(1, round(h * width / w)))
            frames.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return frames


def fit_label(text, width):
    """``text`` in plain ASCII, shortened from the left until it fits in ``width`` pixels."""
    text = text.encode("ascii", "replace").decode()

    def too_wide(t):
        return cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] > width

    if not too_wide(text):
        return text
    while text and too_wide("..." + text):
        text = text[1:]
    return "..." + text


def build_sheet(rows, columns):
    """Lay out ``rows`` of (label, frames) on a white sheet with ``columns`` cells per row.

    All frames must have the same width; heights may differ between videos. A video with
    fewer frames than ``columns`` leaves the rest of its row white.
    """
    if not rows or any(not frames for _, frames in rows):
        raise ValueError("every row needs at least one frame")
    width = rows[0][1][0].shape[1]
    sheet_width = GAP + columns * (width + GAP)
    height = GAP + sum(LABEL + max(f.shape[0] for f in frames) + GAP for _, frames in rows)
    sheet = np.full((height, sheet_width, 3), 255, np.uint8)
    top = GAP
    for label, frames in rows:
        cv2.putText(sheet, fit_label(label, sheet_width - 2 * GAP), (GAP, top + LABEL - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
        top += LABEL
        for i, frame in enumerate(frames[:columns]):
            left = GAP + i * (width + GAP)
            sheet[top:top + frame.shape[0], left:left + width] = frame
        top += max(f.shape[0] for f in frames) + GAP
    return sheet


def make_gallery(videos, out, count=5, width=240):
    """Write a contact sheet of ``videos`` to the PNG file ``out`` and return its (height, width).

    Nothing is written if any video cannot be read.
    """
    out = pathlib.Path(out)
    if out.suffix.lower() != ".png":
        raise GalleryError(f"{out}: the output must be a .png file")
    if not videos:
        raise GalleryError("no videos given")
    if count < 1 or width < 16:
        raise GalleryError("need at least 1 frame per video and a width of at least 16 pixels")
    rows = [(pathlib.Path(v).name, sample_frames(v, count, width)) for v in videos]
    sheet = build_sheet(rows, count)
    ok, data = cv2.imencode(".png", sheet)
    if not ok:
        raise GalleryError(f"{out}: could not encode the PNG")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data.tobytes())
    except OSError as e:
        raise GalleryError(f"{out}: cannot write ({e.strerror})") from e
    return sheet.shape[:2]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--out", default="gallery.png", help="PNG to write (default: %(default)s)")
    parser.add_argument("--frames", type=int, default=5, help="frames per video (default: %(default)s)")
    parser.add_argument("--width", type=int, default=240, help="width of each frame in pixels (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        height, width = make_gallery(args.videos, args.out, args.frames, args.width)
    except GalleryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {args.out} ({width}x{height}, {len(args.videos)} video(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
