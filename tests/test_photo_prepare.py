import subprocess

import cv2
import numpy as np
import pytest

from src.inference import run
from src.preprocess import photo_prepare as pp


def _image(h=600, w=800):
    return np.zeros((h, w, 3), np.uint8)


def _detector(*boxes):
    return lambda img: list(boxes)


def test_square_is_centred_on_the_face():
    assert pp.square_crop_box((600, 800, 3), (350, 250, 100, 100)) == (300, 200, 200)


def test_longer_side_of_a_tall_box_sets_the_size():
    assert pp.square_crop_box((600, 800), (350, 200, 80, 150))[2] == 300


@pytest.mark.parametrize("box, corner", [
    ((0, 0, 100, 100), (0, 0)),
    ((700, 500, 100, 100), (600, 400)),
])
def test_square_slides_inside_the_image_at_edges(box, corner):
    left, top, side = pp.square_crop_box((600, 800), box)
    assert (left, top) == corner and side == 200


def test_square_never_exceeds_the_shorter_side():
    left, top, side = pp.square_crop_box((600, 800), (200, 100, 400, 400))
    assert side == 600 and top == 0 and 0 <= left <= 200


@pytest.mark.parametrize("box, scale", [((10, 10, 0, 50), 2.0), ((10, 10, 50, 50), 0.5)])
def test_bad_box_or_scale_is_rejected(box, scale):
    with pytest.raises(ValueError):
        pp.square_crop_box((600, 800), box, scale)


@pytest.mark.parametrize("size", [64, 512])
def test_output_is_a_square_of_the_asked_size(size):
    assert pp.crop_and_resize(_image(), (350, 250, 100, 100), size=size).shape == (size, size, 3)


def test_crop_contains_the_face_pixels():
    img = _image()
    img[250:350, 350:450] = 255
    out = pp.crop_and_resize(img, (350, 250, 100, 100), size=200)
    assert out[100, 100].tolist() == [255, 255, 255]
    assert out[10, 10].tolist() == [0, 0, 0]


def test_largest_face_is_used():
    img = _image()
    img[300:500, 500:700] = 255
    out, faces = pp.prepare_photo(img, _detector((20, 20, 60, 60), (500, 300, 200, 200)), size=100)
    assert faces == 2
    assert out[50, 50].tolist() == [255, 255, 255]


@pytest.mark.parametrize("result, message", [([], "No face"), (None, "not available")])
def test_no_face_or_no_detector_is_an_error(result, message):
    with pytest.raises(pp.PhotoPrepareError, match=message):
        pp.prepare_photo(_image(), lambda img: result)


@pytest.mark.parametrize("suffix", [".jpg", ".png"])
def test_prepare_file_rewrites_the_copy(tmp_path, suffix):
    path = tmp_path / f"face{suffix}"
    cv2.imwrite(str(path), _image())
    assert pp.prepare_file(path, _detector((350, 250, 100, 100)), size=128) == 1
    assert cv2.imread(str(path)).shape == (128, 128, 3)


def test_prepare_file_rejects_an_unreadable_image(tmp_path):
    path = tmp_path / "face.png"
    path.write_bytes(b"not an image")
    with pytest.raises(pp.PhotoPrepareError, match="Could not read"):
        pp.prepare_file(path, _detector())


def _fake_ffmpeg(cmd, **kw):
    return subprocess.CompletedProcess(cmd, 0, "", "")


def test_runner_crops_the_copy_and_keeps_the_original(tmp_path, monkeypatch, capsys):
    photo = tmp_path / "Group (1).png"
    cv2.imwrite(str(photo), _image())
    original = photo.read_bytes()
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    real = pp.prepare_file
    monkeypatch.setattr(
        pp, "prepare_file",
        lambda path: real(path, _detector((20, 20, 60, 60), (350, 250, 100, 100))))

    face, _ = run.prepare_inputs(photo, audio, tmp_path / "w", run=_fake_ffmpeg,
                                 cropper=run.crop_photo)
    assert cv2.imread(str(face)).shape == (pp.OUTPUT_SIDE, pp.OUTPUT_SIDE, 3)
    assert photo.read_bytes() == original
    assert "2 faces" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--auto-crop"]])
def test_runner_only_crops_when_asked(tmp_path, monkeypatch, flags):
    w2l = tmp_path / "Wav2Lip"
    w2l.mkdir()
    ckpt = tmp_path / "model.pth"
    ckpt.write_bytes(b"x")
    seen = {}

    def fake_prepare(photo, audio, workdir, cropper=None):
        seen["cropper"] = cropper
        raise RuntimeError("stop here")

    monkeypatch.setattr(run.patch_wav2lip, "apply_all", lambda root: [])
    monkeypatch.setattr(run, "prepare_inputs", fake_prepare)
    code = run.main(["--photo", "a.jpg", "--audio", "a.wav", "--out", str(tmp_path / "o.mp4"),
                     "--wav2lip-dir", str(w2l), "--checkpoint", str(ckpt)] + flags)
    assert code == 1
    assert seen["cropper"] is (run.crop_photo if flags else None)


def test_runner_reports_a_photo_without_a_face(tmp_path, monkeypatch, capsys):
    w2l = tmp_path / "Wav2Lip"
    w2l.mkdir()
    ckpt = tmp_path / "model.pth"
    ckpt.write_bytes(b"x")
    photo = tmp_path / "p.png"
    cv2.imwrite(str(photo), _image())
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    real = pp.prepare_file
    monkeypatch.setattr(run.patch_wav2lip, "apply_all", lambda root: [])
    monkeypatch.setattr(pp, "prepare_file", lambda path: real(path, _detector()))
    code = run.main(["--photo", str(photo), "--audio", str(audio), "--out", str(tmp_path / "o.mp4"),
                     "--wav2lip-dir", str(w2l), "--checkpoint", str(ckpt), "--auto-crop"])
    assert code == 1
    assert "No face found" in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--auto-crop"]])
def test_dry_run_lists_the_crop_step(capsys, flags):
    assert run.main(["--photo", "a.jpg", "--audio", "a.wav", "--out", "o.mp4", "--dry-run"] + flags) == 0
    assert ("square around the face" in capsys.readouterr().out) == bool(flags)
