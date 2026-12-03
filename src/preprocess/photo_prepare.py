"""Crop a photo to a square around the face and resize it.

The face detector is passed in: ``detector(img)`` returns a list of
``(x, y, width, height)`` boxes, or None if it could not run.
"""
import pathlib

import cv2

from src.preprocess.photo_check import haar_detector

CROP_SCALE = 2.0      # crop side as a multiple of the longer side of the face box
OUTPUT_SIDE = 512     # side of the finished square, in pixels


def square_crop_box(image_shape, face_box, scale=CROP_SCALE):
    """Return ``(left, top, side)`` of a square around ``face_box``.

    The square is centred on the face where possible. Near an edge it slides
    inwards, and it is never larger than the shorter side of the image, so the
    crop needs no padding.
    """
    if scale < 1.0:
        raise ValueError("scale must be at least 1.0")
    height, width = image_shape[:2]
    x, y, w, h = face_box
    if w <= 0 or h <= 0:
        raise ValueError(f"face box has no area: {tuple(face_box)}")
    side = min(int(round(max(w, h) * scale)), width, height)
    left = int(round(x + w / 2 - side / 2))
    top = int(round(y + h / 2 - side / 2))
    left = min(max(left, 0), width - side)
    top = min(max(top, 0), height - side)
    return left, top, side


def crop_and_resize(img, face_box, size=OUTPUT_SIDE, scale=CROP_SCALE):
    """Cut the square around ``face_box`` out of ``img`` and resize it to ``size``."""
    if size <= 0:
        raise ValueError("size must be positive")
    left, top, side = square_crop_box(img.shape, face_box, scale)
    crop = img[top:top + side, left:left + side]
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interpolation)


class PhotoPrepareError(ValueError):
    """The photo could not be cropped around a face."""


def pick_face(boxes):
    """The largest box by area. With several faces it is taken as the subject."""
    return max(boxes, key=lambda b: b[2] * b[3])


def prepare_photo(img, detector=haar_detector, size=OUTPUT_SIDE, scale=CROP_SCALE):
    """Find the face in ``img`` and return ``(square_image, number_of_faces)``.

    Raises PhotoPrepareError when there is no face or the detector cannot run,
    so an uncropped photo is never passed on as if it had been cropped.
    """
    boxes = detector(img)
    if boxes is None:
        raise PhotoPrepareError(
            "Face detection is not available with this OpenCV install (the built-in "
            "detector needs OpenCV 4.x). Run again without --auto-crop."
        )
    if len(boxes) == 0:
        raise PhotoPrepareError(
            "No face found, so the photo cannot be cropped. Use a clear, front-facing "
            "photo, or run again without --auto-crop."
        )
    return crop_and_resize(img, pick_face(boxes), size, scale), len(boxes)


def prepare_file(path, detector=haar_detector, size=OUTPUT_SIDE, scale=CROP_SCALE):
    """Crop the image file at ``path`` in place and return the number of faces found.

    Meant for a working copy of the photo, not the original.
    """
    path = pathlib.Path(path)
    img = cv2.imread(str(path))
    if img is None:
        raise PhotoPrepareError(f"Could not read the image: {path}")
    out, faces = prepare_photo(img, detector, size, scale)
    if not cv2.imwrite(str(path), out):
        raise PhotoPrepareError(f"Could not write the cropped image: {path}")
    return faces
