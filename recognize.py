"""讀取成分表照片，輸出結構化 JSON。用法：python recognize.py {gemini|ollama} 照片路徑"""
import argparse
import mimetypes
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

GEMINI_TIMEOUT_SECONDS = 120

PROMPT = """你是食品成分表的讀取工具。請依照照片內容，逐字讀出「成分」或「主要原料」欄位。
規則：
1. 名稱照原文抄寫，不要翻譯、不要改字、不要補上照片上沒有的成分。
2. 複合原料的括號內是它的原料時，放進 sub_ingredients，例如「柳橙濃糖果露(醋磺內酯鉀，食用黃色四號)」。
3. 看不清楚的字用 ? 代替，不要猜。
4. 品名逐字照抄。品牌、食品類別只在標籤有印該欄位時才填，否則填 null，不要從品名推測。
5. 標籤上印的添加物功能照原文填進 label_function，沒有印就填 null，不要自行推測：
   - 功能寫在括號內，例如「磷酸化磷酸二澱粉(粘稠劑)」：name 填「磷酸化磷酸二澱粉」，label_function 填「粘稠劑」。
   - 功能寫在括號外，例如「調味劑(L-麩酸鈉，琥珀酸二鈉)」：不要輸出「調味劑」這一項，括號內每一項各自成為一個成分，label_function 都填「調味劑」。
6. 括號內是同一成分的俗名時填進 alias，例如「碳酸氫鈉(小蘇打)」：name 填「碳酸氫鈉」，alias 填「小蘇打」，label_function 填 null。
7. 一律使用繁體中文。"""


class RecognizeError(Exception):
    """可以直接顯示給使用者的辨識錯誤。"""


class Ingredient(BaseModel):
    name: str
    alias: str | None = None
    label_function: str | None = None
    sub_ingredients: list[str] = []


class LabelResult(BaseModel):
    product_name: str | None = None
    brand_or_company: str | None = None
    food_category: str | None = None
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
    """驗證模型回應並轉成 LabelResult。"""
    if not text or not text.strip():
        raise RecognizeError("模型回傳空白，沒有辨識結果。")
    try:
        return LabelResult.model_validate_json(text)
    except ValidationError:
        raise RecognizeError("模型回傳的格式不正確，無法解析。") from None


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
                response_schema=LabelResult,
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
        model=os.environ.get("OLLAMA_MODEL", "qwen3-vl:2b"),
        messages=[{"role": "user", "content": PROMPT, "images": [str(image_path)]}],
        format=LabelResult.model_json_schema(),
        options={"temperature": 0, "seed": 42, "num_predict": 2048},
    )
    usage = Usage(
        input_tokens=response.prompt_eval_count, output_tokens=response.eval_count
    )
    return parse_reply(response.message.content), usage


BACKENDS = {"gemini": recognize_gemini, "ollama": recognize_ollama}


def main(argv: list[str] | None = None) -> None:
    """命令列入口：印出辨識結果，並把秒數與 token 用量印到 stderr。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("image", type=Path)
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f"找不到照片：{args.image}")

    load_dotenv()
    # Windows 主控台預設編碼印不出部分中文字
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    start = time.perf_counter()
    try:
        result, usage = BACKENDS[args.backend](args.image)
    except RecognizeError as error:
        sys.exit(f"錯誤：{error}")
    seconds = time.perf_counter() - start
    print(result.model_dump_json(indent=2))
    print(f"[{args.backend}] {seconds:.1f} 秒，{usage}", file=sys.stderr)


if __name__ == "__main__":
    main()
