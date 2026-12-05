"""Smooth the lower-face region of a finished video with the one-euro filter.

Wav2Lip writes the video first; this reads it back, filters the region frame by
frame and encodes it again with ffmpeg, copying the audio. The filter itself is
``OneEuroFilter`` from smoothing.py.
"""
import os
import pathlib
import subprocess
import tempfile

import cv2
import numpy as np

from src.inference import blend, smoothing

EDGE = 8              # pixels over which the filtered box fades into the frame
# Lower face of a front-facing face that fills the frame, as fractions: y1, y2, x1, x2.
LOWER_FACE = (0.50, 0.80, 0.30, 0.70)


class SmoothVideoError(RuntimeError):
    """The video could not be filtered."""


def lower_face_region(height, width):
    """Default region in pixels, (y1, y2, x1, x2)."""
    y1, y2, x1, x2 = LOWER_FACE
    return int(height * y1), int(height * y2), int(width * x1), int(width * x2)


def check_region(region, height=None, width=None):
    """Raise ValueError unless ``region`` is a non-empty box (inside the frame, if sized)."""
    y1, y2, x1, x2 = region
    if y1 < 0 or x1 < 0 or y2 <= y1 or x2 <= x1:
        raise ValueError(f"region must be Y1 Y2 X1 X2 with 0 <= Y1 < Y2 and 0 <= X1 < X2: {tuple(region)}")
    if height is not None and (y2 > height or x2 > width):
        raise ValueError(f"region {tuple(region)} does not fit in a {width}x{height} frame")


def encode_command(source, out, width, height, rate):
    """ffmpeg command: raw BGR frames on stdin, audio (if any) copied from ``source``."""
    return [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{rate:.6f}",
        "-i", "-",
        "-i", str(pathlib.Path(source).resolve()),
        "-map", "0:v:0", "-map", "1:a?",
        # yuv420p needs even sides.
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        str(pathlib.Path(out).resolve()),
    ]


def rewrite_video(source, out, make_transform):
    """Pass every frame of ``source`` through a transform and encode the result to ``out``.

    ``make_transform(height, width, rate)`` returns ``transform(frame) -> frame``.
    ``out`` may be the same file as ``source``: the new video is written next to it
    and only moved into place once it is complete. Returns the number of frames.
    """
    source, out = pathlib.Path(source), pathlib.Path(out)
    cap = cv2.VideoCapture(str(source))
    try:
        ok, frame = cap.read()
        if not ok:
            raise SmoothVideoError(f"Could not read any frame from {source}")
        height, width = frame.shape[:2]
        rate = cap.get(cv2.CAP_PROP_FPS) or 25.0
        transform = make_transform(height, width, rate)
        with tempfile.TemporaryDirectory(prefix=".echoface_", dir=out.resolve().parent) as tmp:
            partial = pathlib.Path(tmp) / f"video{out.suffix or '.mp4'}"
            count = 0
            with open(pathlib.Path(tmp) / "ffmpeg.log", "w+b") as log:
                proc = subprocess.Popen(encode_command(source, partial, width, height, rate),
                                        stdin=subprocess.PIPE, stderr=log)
                try:
                    while ok:
                        proc.stdin.write(transform(frame).tobytes())
                        count += 1
                        ok, frame = cap.read()
                    proc.stdin.close()
                except BrokenPipeError:
                    pass  # ffmpeg stopped early; its message is reported below
                except BaseException:
                    proc.kill()
                    raise
                finally:
                    try:
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass
                    code = proc.wait()
                if code != 0:
                    log.seek(0)
                    raise SmoothVideoError("ffmpeg could not write the video:\n"
                                           + log.read().decode(errors="replace")[-2000:])
            os.replace(partial, out)
    finally:
        cap.release()
    return count


def one_euro_transform(region=None, min_cutoff=1.0, beta=0.05, edge=EDGE):
    """A ``make_transform`` for rewrite_video that filters ``region`` over time.

    The filtered box fades into the untouched frame over ``edge`` pixels, so that
    movement crossing the border does not leave a hard line. ``edge=0`` turns this off.
    """
    def make(height, width, rate):
        box = region or lower_face_region(height, width)
        check_region(box, height, width)
        y1, y2, x1, x2 = box
        f = smoothing.OneEuroFilter(rate, min_cutoff, beta)
        mask = blend.feather_mask(y2 - y1, x2 - x1, edge)[:, :, None]

        def transform(frame):
            out = frame.copy()
            current = frame[y1:y2, x1:x2].astype(np.float32)
            mixed = mask * f(current) + (1.0 - mask) * current
            out[y1:y2, x1:x2] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
            return out

        return transform

    return make


def smooth_file(source, out=None, region=None, min_cutoff=1.0, beta=0.05, edge=EDGE):
    """One-euro filter the lower face of ``source``. Writes in place if ``out`` is None."""
    return rewrite_video(source, out or source, one_euro_transform(region, min_cutoff, beta, edge))
