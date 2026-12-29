"""用 PaddleOCR 在本機讀照片。用法：python ocr_paddle.py 照片... （需在 food_additives_ocr 環境執行）"""
import argparse
import json
import sys
import time
from pathlib import Path

from ocr_layout import Line, extract_ingredients_text
from parse_ingredients import parse_ingredients

OUTPUT_FOLDER = Path("samples/results/paddleocr")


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


def read_pixels(image_path: Path):
    """讀成 BGR 陣列；OpenCV 在 Windows 讀不到中文檔名，所以改用 Pillow。"""
    import numpy
    from PIL import Image

    return numpy.array(Image.open(image_path).convert("RGB"))[:, :, ::-1].copy()


def read_angle(image_path: Path) -> int:
    """只偵測照片要逆時針旋轉幾度才會轉正。"""
    from paddleocr import DocImgOrientationClassification

    model = DocImgOrientationClassification(enable_mkldnn=False)
    return int(next(iter(model.predict(read_pixels(image_path))))["label_names"][0])


def read_lines(model, image_path: Path) -> tuple[int, list[Line]]:
    """回傳照片轉正的角度，以及轉正後每行文字的位置與信心值。"""
    page = next(iter(model.predict(read_pixels(image_path))))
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


def main(argv: list[str] | None = None) -> None:
    """命令列入口：逐張辨識並存成 JSON。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT_FOLDER)
    parser.add_argument("--angle-only", action="store_true")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    if args.angle_only:
        for image in args.images:
            print(f"angle={read_angle(image)}")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    model = load_model()
    for image in args.images:
        start = time.perf_counter()
        result = build_result(*read_lines(model, image))
        result["seconds"] = round(time.perf_counter() - start, 1)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        (args.output / f"{image.stem}.json").write_text(text, encoding="utf-8")
        print(f"{image.name}：{result['seconds']} 秒，方向 {result['angle']}，{len(result['lines'])} 行")


if __name__ == "__main__":
    main()
