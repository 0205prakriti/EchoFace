import numpy as np

from src.preprocess import photo_check


def _codes(img):
    return {w.code for w in photo_check.check_image(img)}


def _textured(h=480, w=640, mean=128, seed=0):
    """Random texture: sharp, with a chosen average brightness."""
    rng = np.random.default_rng(seed)
    x = rng.normal(mean, 40, (h, w, 3))
    return np.clip(x, 0, 255).astype(np.uint8)


def test_normal_photo_has_no_warnings():
    assert _codes(_textured()) == set()


def test_small_photo_is_flagged():
    assert "too_small" in _codes(_textured(h=120, w=160))


def test_flat_photo_is_blurry():
    assert "blurry" in _codes(np.full((480, 640, 3), 128, np.uint8))


def test_smoothed_photo_is_blurry():
    import cv2
    soft = cv2.GaussianBlur(_textured(), (0, 0), 6)
    assert "blurry" in _codes(soft)


def test_dark_photo_is_flagged():
    assert "too_dark" in _codes(_textured(mean=20))


def test_bright_photo_is_overexposed():
    assert "overexposed" in _codes(_textured(mean=235))


def test_blown_out_patch_is_overexposed():
    img = _textured()
    img[:, :320] = 255
    assert "overexposed" in _codes(img)


def test_grayscale_input_works():
    assert _codes(_textured()[..., 0]) == set()


def test_size_does_not_change_blur_verdict():
    big = _textured(h=1500, w=2000)
    assert "blurry" not in _codes(big)


def _face_codes(boxes):
    return {w.code for w in photo_check.check_faces(_textured(), lambda img: boxes)}


def test_one_face_has_no_warning():
    assert _face_codes([(10, 10, 100, 100)]) == set()


def test_no_face_is_flagged():
    assert _face_codes([]) == {"no_face"}


def test_several_faces_are_flagged():
    assert _face_codes([(0, 0, 50, 50), (100, 0, 50, 50)]) == {"many_faces"}


def test_detector_that_cannot_run_reports_nothing():
    assert _face_codes(None) == set()


def test_check_photo_combines_both_kinds():
    codes = {w.code for w in photo_check.check_photo(_textured(mean=20), lambda img: [])}
    assert codes == {"too_dark", "no_face"}


def test_default_detector_finds_no_face_in_noise():
    assert photo_check.haar_detector(_textured()) in ([], None)


def test_cli_prints_warnings(tmp_path, capsys):
    import cv2
    path = tmp_path / "flat.png"
    cv2.imwrite(str(path), np.full((480, 640, 3), 128, np.uint8))
    assert photo_check.main([str(path)]) == 0
    assert "warning [blurry]" in capsys.readouterr().out


def test_cli_reports_unreadable_file(tmp_path, capsys):
    assert photo_check.main([str(tmp_path / "missing.jpg")]) == 2
    assert "could not read" in capsys.readouterr().err


def test_default_detector_skips_when_opencv_has_no_cascade(monkeypatch):
    monkeypatch.delattr(photo_check.cv2, "CascadeClassifier", raising=False)
    assert photo_check.haar_detector(_textured()) is None
    assert photo_check.check_faces(_textured()) == []
