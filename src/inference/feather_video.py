"""Soften the mouth seam of a finished video with a feathered mask.

The patched Wav2Lip pastes each generated patch over the photo with a hard rectangle.
For a still photo the background of every frame is that photo, so the seam can be
softened after the fact: inside the box the frame is mixed back towards the photo with
the mask from blend.py (0 on the box border, 1 ``feather`` pixels in).
"""
import cv2
import numpy as np

from src.inference import blend, smooth_video


def feather_transform(photo, region=None, feather=8):
    """A ``make_transform`` for rewrite_video that feathers the border of ``region``.

    ``photo`` is the still image (BGR array) the video was made from; it is resized to the
    video size if it differs. Pixels outside ``region`` are left exactly as they are.
    """
    if feather < 0:
        raise ValueError("feather must not be negative")

    def make(height, width, rate):
        box = region or smooth_video.lower_face_region(height, width)
        smooth_video.check_region(box, height, width)
        y1, y2, x1, x2 = box
        ref = np.asarray(photo)
        if ref.ndim != 3 or ref.shape[2] != 3:
            raise ValueError("photo must be a colour image")
        if ref.shape[:2] != (height, width):
            ref = cv2.resize(ref, (width, height), interpolation=cv2.INTER_AREA)

        def transform(frame):
            out = frame.copy()
            mixed = blend.feather_paste(ref, frame[y1:y2, x1:x2], box, feather)
            out[y1:y2, x1:x2] = mixed[y1:y2, x1:x2]
            return out

        return transform

    return make


def feather_file(source, photo_path, out=None, region=None, feather=8):
    """Feather the mouth box of ``source`` against the photo. In place if ``out`` is None."""
    photo = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
    if photo is None:
        raise smooth_video.SmoothVideoError(f"Could not read the photo {photo_path}")
    return smooth_video.rewrite_video(source, out or source,
                                      feather_transform(photo, region, feather))


def video_seam(path, region=None):
    """Mean seam ratio (see blend.seam_metric) of ``region`` over all frames of a video."""
    cap = cv2.VideoCapture(str(path))
    ratios = []
    try:
        ok, frame = cap.read()
        while ok:
            box = region or smooth_video.lower_face_region(*frame.shape[:2])
            ratios.append(blend.seam_metric(frame, box)["ratio"])
            ok, frame = cap.read()
    finally:
        cap.release()
    if not ratios:
        raise smooth_video.SmoothVideoError(f"Could not read any frame from {path}")
    return float(np.mean(ratios))
