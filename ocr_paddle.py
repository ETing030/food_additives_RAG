"""用 PaddleOCR 在本機讀照片。用法：python ocr_paddle.py 照片..."""
import argparse
import io
import json
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from functools import cache
from pathlib import Path

from ocr_layout import Line, extract_ingredients_text
from parse_ingredients import parse_ingredients

OUTPUT_FOLDER = Path("samples/results/paddleocr")


@cache
def load_model():
    """載入 PaddleOCR，並開啟整張照片的方向偵測。"""
    from paddleocr import PaddleOCR

    return PaddleOCR(
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        # Paddle 3.3 的 oneDNN 加速在 Windows CPU 會報錯
        enable_mkldnn=False,
    )


@cache
def load_angle_model():
    """載入只判斷照片方向的小模型。"""
    from paddleocr import DocImgOrientationClassification

    return DocImgOrientationClassification(enable_mkldnn=False)


def read_pixels(image_path: Path):
    """讀成 BGR 陣列；OpenCV 在 Windows 讀不到中文檔名，所以改用 Pillow。"""
    import numpy
    from PIL import Image

    with Image.open(image_path) as image:
        return numpy.array(image.convert("RGB"))[:, :, ::-1].copy()


def read_lines(image_path: Path) -> tuple[int, list[Line]]:
    """回傳照片轉正的角度，以及轉正後每行文字的位置與信心值。"""
    page = next(iter(load_model().predict(read_pixels(image_path))))
    lines = [
        Line(text, tuple(float(value) for value in box), float(score))
        for text, box, score in zip(page["rec_texts"], page["rec_boxes"], page["rec_scores"])
    ]
    return int(page["doc_preprocessor_res"]["angle"]), lines


def build_result(angle: int, lines: list[Line]) -> dict:
    """把文字行整理成可存檔、可計分的結果。"""
    text = extract_ingredients_text(lines)
    return {
        "angle": angle,
        "lines": [vars(line) for line in lines],
        "ingredients_text": text,
        "ingredients": [item.model_dump() for item in parse_ingredients(text)],
    }


def _run_quietly(action):
    """執行 PaddleOCR；沒安裝或執行失敗時回傳 None，並隱藏它的英文訊息。"""
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return action()
    except Exception as error:  # Paddle 的錯誤類型不固定
        print(f"PaddleOCR 無法執行：{type(error).__name__}: {error}", file=sys.stderr)
        return None


def detect_angle(image_path: Path) -> int | None:
    """偵測照片要逆時針旋轉幾度才會轉正，無法使用時回傳 None。"""

    def detect() -> int:
        page = next(iter(load_angle_model().predict(read_pixels(image_path))))
        return int(page["label_names"][0])

    return _run_quietly(detect)


def read_photo(image_path: Path) -> dict | None:
    """讀出文字行與成分，無法使用時回傳 None。"""
    return _run_quietly(lambda: build_result(*read_lines(image_path)))


def main(argv: list[str] | None = None) -> None:
    """命令列入口：逐張辨識並存成 JSON。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT_FOLDER)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    args.output.mkdir(parents=True, exist_ok=True)
    for image in args.images:
        start = time.perf_counter()
        result = build_result(*read_lines(image))
        result["seconds"] = round(time.perf_counter() - start, 1)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        (args.output / f"{image.stem}.json").write_text(text, encoding="utf-8")
        print(f"{image.name}：{result['seconds']} 秒，方向 {result['angle']}，{len(result['lines'])} 行")


if __name__ == "__main__":
    main()
