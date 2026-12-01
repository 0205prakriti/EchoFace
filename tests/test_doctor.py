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
