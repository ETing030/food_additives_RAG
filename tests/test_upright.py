import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

import upright


@pytest.fixture
def photo(tmp_path):
    """左上角是紅色的橫式照片。"""

    def make(orientation=None):
        image = Image.new("RGB", (80, 40), "white")
        image.paste("red", (0, 0, 20, 20))
        exif = Image.Exif()
        if orientation:
            exif[upright.EXIF_ORIENTATION] = orientation
        path = tmp_path / "照片.png"
        image.save(path, exif=exif)
        return path

    return make


def must_not_detect(path):
    raise AssertionError("有 EXIF 時不應該偵測方向")


def test_exif_is_used_before_detection(photo, tmp_path):
    result = upright.make_upright(photo(orientation=6), tmp_path, must_not_detect)
    with Image.open(result) as image:
        assert image.size == (40, 80)
        assert image.getpixel((35, 5))[1] < 60


def test_upright_exif_keeps_original(photo, tmp_path):
    path = photo(orientation=1)
    assert upright.make_upright(path, tmp_path, must_not_detect) == path


def test_detected_angle_turns_counterclockwise(photo, tmp_path):
    result = upright.make_upright(photo(), tmp_path, lambda path: 90)
    with Image.open(result) as image:
        assert image.size == (40, 80)
        assert image.getpixel((5, 75))[1] < 60


def test_zero_angle_keeps_original(photo, tmp_path):
    path = photo()
    assert upright.make_upright(path, tmp_path, lambda path: 0) == path


def test_unavailable_detector_keeps_original_and_says_so(photo, tmp_path, capsys):
    path = photo()
    assert upright.make_upright(path, tmp_path, lambda path: None) == path
    assert "無法偵測照片方向" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("output", "expected"), [(b"log\nangle=270\r\n", 270), (b"Traceback", None)]
)
def test_detector_output(photo, monkeypatch, output, expected):
    monkeypatch.setattr(upright.shutil, "which", lambda name: "conda")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=output))
    assert upright.detect_angle(photo()) == expected


def test_detector_without_conda_or_too_slow(photo, monkeypatch):
    monkeypatch.setattr(upright.shutil, "which", lambda name: None)
    assert upright.detect_angle(photo()) is None

    def too_slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("conda", 120)

    monkeypatch.setattr(upright.shutil, "which", lambda name: "conda")
    monkeypatch.setattr(subprocess, "run", too_slow)
    assert upright.detect_angle(photo()) is None
