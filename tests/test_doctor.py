from src import doctor


def test_ffmpeg_found():
    c = doctor.check_ffmpeg(which=lambda name: "/usr/bin/ffmpeg")
    assert c.status == doctor.PASS and "/usr/bin/ffmpeg" in c.detail


def test_ffmpeg_missing_fails_with_hint():
    c = doctor.check_ffmpeg(which=lambda name: None)
    assert c.status == doctor.FAIL and not c.ok
    assert "install" in c.hint
    assert "fix:" in c.line()


def test_required_package_missing_fails():
    c = doctor.check_package("cv2", "opencv-python", "video", True, find_spec=lambda n: None)
    assert c.status == doctor.FAIL
    assert c.hint == "pip install opencv-python"


def test_optional_package_missing_only_warns():
    c = doctor.check_package("gradio", "gradio", "demo", False, find_spec=lambda n: None)
    assert c.status == doctor.WARN and c.ok


def test_find_spec_error_counts_as_missing():
    def boom(name):
        raise ValueError("bad spec")
    assert doctor.check_package("x", "x", "y", True, find_spec=boom).status == doctor.FAIL


def test_check_packages_covers_all_listed():
    seen = []
    checks = doctor.check_packages(find_spec=lambda n: seen.append(n) or object())
    assert len(checks) == len(doctor.REQUIRED_PACKAGES) + len(doctor.OPTIONAL_PACKAGES)
    assert all(c.status == doctor.PASS for c in checks)
    assert "cv2" in seen


def test_pass_line_has_no_hint():
    assert "fix:" not in doctor.Check("a", doctor.PASS, "ok", "unused").line()


def test_wav2lip_folder_missing(tmp_path):
    c = doctor.check_wav2lip_dir(tmp_path / "nope")
    assert c.status == doctor.FAIL and "--wav2lip-dir" in c.hint


def test_wav2lip_folder_without_inference_script(tmp_path):
    assert doctor.check_wav2lip_dir(tmp_path).status == doctor.FAIL


def test_wav2lip_folder_ok(tmp_path):
    (tmp_path / "inference.py").write_text("")
    assert doctor.check_wav2lip_dir(tmp_path).status == doctor.PASS


def test_checkpoint_missing(tmp_path):
    c = doctor.check_checkpoint(tmp_path)
    assert c.status == doctor.FAIL and "notebooks/02_wav2lip_own_photo.ipynb" in c.hint


def test_checkpoint_empty_file_fails(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "wav2lip_gan.pth").write_bytes(b"")
    assert "empty" in doctor.check_checkpoint(tmp_path).detail


def test_checkpoint_relative_and_absolute(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    f = tmp_path / "checkpoints" / "wav2lip_gan.pth"
    f.write_bytes(b"x" * 10)
    assert doctor.check_checkpoint(tmp_path).status == doctor.PASS
    assert doctor.check_checkpoint("elsewhere", checkpoint=f).status == doctor.PASS


def _ready(tmp_path):
    (tmp_path / "inference.py").write_text("")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "wav2lip_gan.pth").write_bytes(b"x")


def test_main_all_pass_returns_zero(tmp_path, capsys):
    _ready(tmp_path)
    code = doctor.main(["--wav2lip-dir", str(tmp_path)],
                       which=lambda n: "/bin/ffmpeg", find_spec=lambda n: object())
    out = capsys.readouterr().out
    assert code == 0 and "FAIL" not in out and "All" in out


def test_main_failure_returns_one_and_prints_hints(tmp_path, capsys):
    code = doctor.main(["--wav2lip-dir", str(tmp_path / "missing")],
                       which=lambda n: None, find_spec=lambda n: None)
    out = capsys.readouterr().out
    assert code == 1
    assert out.count("FAIL") >= 3 and "fix:" in out and "checks failed" in out


def test_main_one_line_per_check(tmp_path, capsys):
    _ready(tmp_path)
    doctor.main(["--wav2lip-dir", str(tmp_path)], which=lambda n: "/x", find_spec=lambda n: object())
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(("PASS", "WARN", "FAIL"))]
    assert len(lines) == len(doctor.REQUIRED_PACKAGES) + len(doctor.OPTIONAL_PACKAGES) + 3
