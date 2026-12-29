import io
import json
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import recognize

LABEL_JSON = json.dumps(
    {
        "product_name": "烏醋",
        "ingredients": [
            {"name": "水"},
            {"name": "柳橙濃糖果露", "sub_ingredients": ["醋磺內酯鉀", "食用黃色四號"]},
        ],
    },
    ensure_ascii=False,
)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "vinegar.jpg"
    path.write_bytes(b"fake image")
    return path


@pytest.fixture
def fake_gemini(monkeypatch):
    calls = {}

    def generate_content(**kwargs):
        calls.update(kwargs)
        return SimpleNamespace(
            text=calls.get("reply", LABEL_JSON),
            usage_metadata=SimpleNamespace(
                prompt_token_count=100, candidates_token_count=20
            ),
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("google.genai.Client", lambda api_key: client)
    return calls


@pytest.fixture
def fake_ollama(monkeypatch):
    calls = {}

    def chat(**kwargs):
        calls.update(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(content=calls.get("reply", LABEL_JSON)),
            prompt_eval_count=100,
            eval_count=20,
        )

    monkeypatch.setattr("ollama.chat", chat)
    return calls


def test_gemini_parses_label_and_usage(image, fake_gemini):
    result, usage = recognize.recognize_gemini(image)
    assert result.ingredients[1].sub_ingredients == ["醋磺內酯鉀", "食用黃色四號"]
    assert (usage.input_tokens, usage.output_tokens) == (100, 20)


def test_gemini_sends_image_with_matching_mime_type(image, fake_gemini):
    recognize.recognize_gemini(image)
    part = fake_gemini["contents"][0].inline_data
    assert (part.mime_type, part.data) == ("image/jpeg", b"fake image")
    assert fake_gemini["config"].temperature == 0


def test_ollama_parses_label_and_usage(image, fake_ollama):
    result, usage = recognize.recognize_ollama(image)
    assert result.product_name == "烏醋"
    assert usage.output_tokens == 20
    assert fake_ollama["messages"][0]["images"] == [str(image)]
    assert fake_ollama["options"]["temperature"] == 0


@pytest.mark.parametrize("reply", ["不是 JSON", '{"product_name": "烏醋"}'])
def test_invalid_model_output_is_rejected(image, fake_ollama, reply):
    fake_ollama["reply"] = reply
    with pytest.raises(ValidationError):
        recognize.recognize_ollama(image)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("a.png", "image/png"), ("a.jpg", "image/jpeg"), ("A.JPEG", "image/jpeg")],
)
def test_image_mime_type(tmp_path, name, expected):
    assert recognize.image_mime_type(tmp_path / name) == expected


def test_label_function_is_kept_when_printed_and_null_when_not(image, fake_gemini):
    fake_gemini["reply"] = json.dumps(
        {
            "ingredients": [
                {"name": "磷酸化磷酸二澱粉", "label_function": "粘稠劑"},
                {"name": "豬脂"},
            ]
        }
    )
    result, _ = recognize.recognize_gemini(image)
    assert [i.label_function for i in result.ingredients] == ["粘稠劑", None]


def test_gemini_request_asks_for_label_function(image, fake_gemini):
    recognize.recognize_gemini(image)
    assert "label_function" in fake_gemini["contents"][1]
    schema = fake_gemini["config"].response_schema.model_json_schema()
    assert "label_function" in schema["$defs"]["Ingredient"]["properties"]


def test_ollama_request_asks_for_label_function(image, fake_ollama):
    recognize.recognize_ollama(image)
    assert "label_function" in fake_ollama["messages"][0]["content"]
    schema = fake_ollama["format"]
    assert "label_function" in schema["$defs"]["Ingredient"]["properties"]


def test_non_image_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="不支援"):
        recognize.image_mime_type(tmp_path / "notes.txt")


def test_cli_prints_only_json_to_stdout(image, fake_ollama, monkeypatch):
    out, err = (io.TextIOWrapper(io.BytesIO(), encoding="cp950") for _ in range(2))
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    recognize.main(["ollama", str(image)])
    out.flush()
    assert json.loads(out.buffer.getvalue().decode("utf-8"))["product_name"] == "烏醋"


def test_cli_reports_missing_image(tmp_path):
    with pytest.raises(SystemExit):
        recognize.main(["ollama", str(tmp_path / "missing.png")])
