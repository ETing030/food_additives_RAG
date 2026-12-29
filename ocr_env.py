"""在另一個 conda 環境 food_additives_ocr 執行 ocr_paddle.py。"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

READ_TIMEOUT_SECONDS = 300


def run_ocr(arguments: list[str], timeout: int) -> bytes | None:
    """執行 ocr_paddle.py 並回傳輸出，沒有 conda、執行失敗或逾時就回傳 None。"""
    conda = shutil.which("conda")
    if conda is None:
        return None
    script = Path(__file__).with_name("ocr_paddle.py")
    command = [conda, "run", "-n", "food_additives_ocr", "--no-capture-output", "python"]
    try:
        done = subprocess.run(
            [*command, str(script), *arguments], capture_output=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def read_ingredients(image_path: Path) -> list[dict] | None:
    """用 PaddleOCR 讀出成分，無法使用時回傳 None。"""
    with tempfile.TemporaryDirectory() as folder:
        arguments = ["--output", folder, str(image_path.resolve())]
        if run_ocr(arguments, READ_TIMEOUT_SECONDS) is None:
            return None
        text = (Path(folder) / f"{image_path.stem}.json").read_text(encoding="utf-8")
    return json.loads(text)["ingredients"]
