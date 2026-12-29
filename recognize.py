"""讀取成分表照片，輸出結構化 JSON。用法：python recognize.py {gemini|ollama} 照片路徑"""
import argparse
import mimetypes
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

PROMPT = """你是食品成分表的讀取工具。請依照照片內容，逐字讀出「成分」或「主要原料」欄位。
規則：
1. 名稱照原文抄寫，不要翻譯、不要改字、不要補上照片上沒有的成分。
2. 括號內的複合原料放進 sub_ingredients。
3. 看不清楚的字用 ? 代替，不要猜。
4. 照片上沒有的品名、品牌、食品類別填 null。
5. 一律使用繁體中文。"""


class Ingredient(BaseModel):
    name: str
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


def recognize_gemini(image_path: Path) -> tuple[LabelResult, Usage]:
    """用 Gemini 讀取成分表。"""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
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
    usage = Usage(
        input_tokens=response.usage_metadata.prompt_token_count,
        output_tokens=response.usage_metadata.candidates_token_count,
    )
    return LabelResult.model_validate_json(response.text), usage


def recognize_ollama(image_path: Path) -> tuple[LabelResult, Usage]:
    """用本機 Ollama 模型讀取成分表。"""
    import ollama

    response = ollama.chat(
        model=os.environ.get("OLLAMA_MODEL", "qwen3-vl:2b"),
        messages=[{"role": "user", "content": PROMPT, "images": [str(image_path)]}],
        format=LabelResult.model_json_schema(),
        options={"temperature": 0, "seed": 42},
    )
    usage = Usage(
        input_tokens=response.prompt_eval_count, output_tokens=response.eval_count
    )
    return LabelResult.model_validate_json(response.message.content), usage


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
    result, usage = BACKENDS[args.backend](args.image)
    seconds = time.perf_counter() - start
    print(result.model_dump_json(indent=2))
    print(f"[{args.backend}] {seconds:.1f} 秒，{usage}", file=sys.stderr)


if __name__ == "__main__":
    main()
