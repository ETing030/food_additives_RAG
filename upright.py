"""辨識前把照片轉正：有 EXIF 方向就依 EXIF，沒有才用 PaddleOCR 偵測。"""
import sys
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageOps

from ocr_paddle import detect_angle

EXIF_ORIENTATION = 274


def make_upright(
    image_path: Path, folder: Path, detect: Callable[[Path], int | None] = detect_angle
) -> Path:
    """需要旋轉時在 folder 存一份轉正的照片並回傳，否則回傳原照片。"""
    with Image.open(image_path) as image:
        orientation = image.getexif().get(EXIF_ORIENTATION)
        if orientation == 1:
            return image_path
        if orientation:
            turned = ImageOps.exif_transpose(image)
        else:
            angle = detect(image_path)
            if angle is None:
                print("提醒：無法偵測照片方向，直接使用原照片。", file=sys.stderr)
            if not angle:
                return image_path
            turned = image.rotate(angle, expand=True)
        target = folder / f"{image_path.stem}.jpg"
        turned.convert("RGB").save(target, quality=95)
    return target
