import subprocess
import sys
from types import SimpleNamespace

import pytest

import ocr_paddle


@pytest.fixture
def paddle(monkeypatch):
    """假的 PaddleOCR，pages 是每次辨識的回傳值。"""

    def use(page):
        def predict(pixels):
            print("模型訊息")
            return [page]

        model = SimpleNamespace(predict=predict)
        monkeypatch.setattr(ocr_paddle, "read_pixels", lambda path: None)
        monkeypatch.setattr(ocr_paddle, "load_model", lambda: model)
        monkeypatch.setattr(ocr_paddle, "load_angle_model", lambda: model)

    return use


def test_read_photo_returns_lines_and_ingredients(paddle, tmp_path, capsys):
    paddle({
        "rec_texts": ["成分：水、糖"], "rec_boxes": [[0, 0, 120, 20]], "rec_scores": [0.9],
        "doc_preprocessor_res": {"angle": 90},
    })  # fmt: skip
    result = ocr_paddle.read_photo(tmp_path / "照片.jpg")
    assert [item["name"] for item in result["ingredients"]] == ["水", "糖"]
    assert result["lines"][0]["confidence"] == 0.9
    assert result["angle"] == 90
    assert capsys.readouterr() == ("", "")


def test_detect_angle(paddle, tmp_path):
    paddle({"label_names": ["270"]})
    assert ocr_paddle.detect_angle(tmp_path / "照片.jpg") == 270


@pytest.mark.parametrize("error", [ImportError("paddleocr"), RuntimeError("壞掉")])
def test_unavailable_paddle_returns_none(monkeypatch, tmp_path, capsys, error):
    def fail():
        raise error

    monkeypatch.setattr(ocr_paddle, "read_pixels", lambda path: None)
    monkeypatch.setattr(ocr_paddle, "load_model", fail)
    monkeypatch.setattr(ocr_paddle, "load_angle_model", fail)
    assert ocr_paddle.read_photo(tmp_path / "a.jpg") is None
    assert ocr_paddle.detect_angle(tmp_path / "a.jpg") is None
    assert "無法執行" in capsys.readouterr().err


def test_importing_main_program_does_not_load_paddle():
    code = "import sys, recognize; sys.exit('paddle' in sys.modules or 'paddleocr' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
