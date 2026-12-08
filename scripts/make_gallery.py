"""Build a contact sheet PNG from result videos: one row of evenly spaced frames per video."""
import pathlib

import cv2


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
