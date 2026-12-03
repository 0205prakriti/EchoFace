"""Crop a photo to a square around the face and resize it.

The face detector is passed in: ``detector(img)`` returns a list of
``(x, y, width, height)`` boxes, or None if it could not run.
"""
import cv2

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
