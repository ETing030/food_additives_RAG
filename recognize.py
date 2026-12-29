"""讀取成分表照片，輸出結構化 JSON。用法：python recognize.py {gemini|ollama} 照片路徑 [--check]"""
import argparse
import mimetypes
import os
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from crosscheck import cross_check, describe
from ocr_env import read_ingredients
from parse_ingredients import Ingredient, parse_ingredients
from upright import make_upright

GEMINI_TIMEOUT_SECONDS = 120

PROMPT = """你是食品標籤的抄寫工具。請逐字照抄照片上的文字，不要解釋、整理或補充。
1. ingredients_text：完整抄寫「成分」「成份」「主要原料」「內容物」等欄位的內容，從第一項抄到最後一項；有多個成分欄位時，連同欄位名稱依序抄寫，各佔一行。
2. 保留所有括號、頓號、句點和數字，不要增刪括號，也不要改變順序。
3. 標籤上的字照原樣抄寫，看起來像錯字也不要改正，不要換成意思相近的詞。
4. 看不清楚的字用 ? 代替，不要猜。
5. product_name：品名逐字照抄，照片上沒有就填 null。
6. brand_or_company、food_category：只在標籤有印該欄位時才填，否則填 null，不要從品名推測。
7. 一律使用繁體中文，標籤上的英文與數字照抄。"""


class RecognizeError(Exception):
    """可以直接顯示給使用者的辨識錯誤。"""


class LabelText(BaseModel):
    product_name: str | None = None
    brand_or_company: str | None = None
    food_category: str | None = None
    ingredients_text: str


class LabelResult(LabelText):
    ingredients: list[Ingredient]


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


def image_mime_type(image_path: Path) -> str:
    """依副檔名判斷圖片格式，不是圖片就報錯。"""
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"不支援的圖片格式：{image_path.name}")
    return mime_type


def parse_reply(text: str | None) -> LabelResult:
    """驗證模型抄寫的文字，並解析成 LabelResult。"""
    if not text or not text.strip():
        raise RecognizeError("模型回傳空白，沒有辨識結果。")
    try:
        label = LabelText.model_validate_json(text)
    except ValidationError:
        raise RecognizeError("模型回傳的格式不正確，無法解析。") from None
    return LabelResult(
        **label.model_dump(), ingredients=parse_ingredients(label.ingredients_text)
    )


def recognize_gemini(image_path: Path) -> tuple[LabelResult, Usage]:
    """用 Gemini 讀取成分表。"""
    import httpx2
    from google import genai
    from google.genai import errors, types

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(
            timeout=GEMINI_TIMEOUT_SECONDS * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    try:
        response = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=[
                types.Part.from_bytes(
                    data=image_path.read_bytes(), mime_type=image_mime_type(image_path)
                ),
                PROMPT,
            ],
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
                response_schema=LabelText,
            ),
        )
    except httpx2.TimeoutException:
        raise RecognizeError(
            f"Gemini 超過 {GEMINI_TIMEOUT_SECONDS} 秒沒有回應，請稍後再試。"
        ) from None
    except errors.APIError as error:
        if error.code == 503:
            raise RecognizeError("Gemini 目前忙線（503），請稍後再試。") from None
        if error.code == 504:
            raise RecognizeError("Gemini 處理逾時（504），請稍後再試。") from None
        raise
    usage = Usage(
        input_tokens=response.usage_metadata.prompt_token_count,
        output_tokens=response.usage_metadata.candidates_token_count,
    )
    return parse_reply(response.text), usage


def recognize_ollama(image_path: Path) -> tuple[LabelResult, Usage]:
    """用本機 Ollama 模型讀取成分表。"""
    import ollama

    response = ollama.chat(
        model=os.environ.get("OLLAMA_MODEL", "qwen3-vl:2b-instruct"),
        messages=[{"role": "user", "content": PROMPT, "images": [str(image_path)]}],
        format=LabelText.model_json_schema(),
        options={"temperature": 0, "seed": 42, "num_predict": 2048},
    )
    usage = Usage(
        input_tokens=response.prompt_eval_count, output_tokens=response.eval_count
    )
    return parse_reply(response.message.content), usage


BACKENDS = {"gemini": recognize_gemini, "ollama": recognize_ollama}


def check_with_ocr(result: LabelResult, image_path: Path) -> str:
    """用 PaddleOCR 再讀一次，回傳核對結果的說明。"""
    ocr_ingredients = read_ingredients(image_path)
    if ocr_ingredients is None:
        return "提醒：無法執行 PaddleOCR，略過核對。"
    return describe(cross_check(result.model_dump()["ingredients"], ocr_ingredients))


def main(argv: list[str] | None = None) -> None:
    """命令列入口：印出辨識結果，並把秒數與 token 用量印到 stderr。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("image", type=Path)
    parser.add_argument("--check", action="store_true", help="用 PaddleOCR 核對名稱")
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f"找不到照片：{args.image}")

    load_dotenv()
    # Windows 主控台預設編碼印不出部分中文字
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    with tempfile.TemporaryDirectory() as folder:
        image = make_upright(args.image, Path(folder))
        start = time.perf_counter()
        try:
            result, usage = BACKENDS[args.backend](image)
        except RecognizeError as error:
            sys.exit(f"錯誤：{error}")
        seconds = time.perf_counter() - start
        print(result.model_dump_json(indent=2), flush=True)
        print(f"[{args.backend}] {seconds:.1f} 秒，{usage}", file=sys.stderr)
        if args.check:
            print("PaddleOCR 核對中，約需 1 分鐘……", file=sys.stderr, flush=True)
            print(check_with_ocr(result, image), file=sys.stderr)


if __name__ == "__main__":
    main()
