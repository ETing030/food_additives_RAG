import io
import json
import socket
import sys
from types import SimpleNamespace

import pytest
from google.genai import errors

import recognize

LABEL_JSON = json.dumps(
    {
        "product_name": "烏醋",
        "ingredients_text": "水、柳橙濃糖果露(醋磺內酯鉀、食用黃色四號)、阿拉伯膠(乳化劑)",
    },
    ensure_ascii=False,
)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "vinegar.jpg"
    path.write_bytes(b"fake image")
    return path


@pytest.fixture(autouse=True)
def already_upright(monkeypatch):
    monkeypatch.setattr(recognize, "make_upright", lambda image, folder: image)


@pytest.fixture
def fake_gemini(monkeypatch):
    calls = {}

    def generate_content(**kwargs):
        calls.update(kwargs)
        if "error" in calls:
            raise calls["error"]
        return SimpleNamespace(
            text=calls.get("reply", LABEL_JSON),
            usage_metadata=SimpleNamespace(
                prompt_token_count=100, candidates_token_count=20
            ),
        )

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: calls.update(kwargs) or client)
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
    syrup, gum = result.ingredients[1:]
    assert [i.name for i in syrup.sub_ingredients] == ["醋磺內酯鉀", "食用黃色四號"]
    assert (gum.name, gum.label_function) == ("阿拉伯膠", "乳化劑")
    assert result.ingredients_text.startswith("水、")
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


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("", "空白"),
        (None, "空白"),
        ("不是 JSON", "格式不正確"),
        ('{"product_name": "烏醋"}', "格式不正確"),
    ],
)
def test_bad_model_reply_is_rejected(image, fake_gemini, fake_ollama, reply, message):
    fake_gemini["reply"] = fake_ollama["reply"] = reply
    for backend in recognize.BACKENDS.values():
        with pytest.raises(recognize.RecognizeError, match=message):
            backend(image)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (errors.ServerError(503, {"error": {"message": "busy"}}), "忙線"),
        (errors.ServerError(504, {"error": {"message": "deadline"}}), "逾時"),
    ],
)
def test_gemini_failure_is_explained(image, fake_gemini, error, message):
    fake_gemini["error"] = error
    with pytest.raises(recognize.RecognizeError, match=message):
        recognize.recognize_gemini(image)


def test_gemini_timeout_is_explained(image, monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as silent_server:
        url = f"http://127.0.0.1:{silent_server.getsockname()[1]}"
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setattr(recognize, "GEMINI_TIMEOUT_SECONDS", 1)
        with pytest.raises(recognize.RecognizeError, match="沒有回應"):
            recognize.recognize_gemini(image)


def test_gemini_waits_120_seconds_without_retry(image, fake_gemini):
    recognize.recognize_gemini(image)
    assert fake_gemini["http_options"].timeout == 120_000
    assert fake_gemini["http_options"].retry_options.attempts == 1


def test_ollama_output_length_is_capped(image, fake_ollama):
    recognize.recognize_ollama(image)
    assert fake_ollama["options"]["num_predict"] == 2048


@pytest.mark.parametrize(
    ("name", "expected"),
    [("a.png", "image/png"), ("a.jpg", "image/jpeg"), ("A.JPEG", "image/jpeg")],
)
def test_image_mime_type(tmp_path, name, expected):
    assert recognize.image_mime_type(tmp_path / name) == expected


def test_both_backends_ask_only_for_transcribed_text(image, fake_gemini, fake_ollama):
    recognize.recognize_gemini(image)
    recognize.recognize_ollama(image)
    gemini_schema = fake_gemini["config"].response_schema.model_json_schema()
    for schema in (gemini_schema, fake_ollama["format"]):
        assert "ingredients_text" in schema["required"]
        assert "ingredients" not in schema["properties"]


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


def test_cli_recognizes_the_upright_photo(image, fake_ollama, monkeypatch, tmp_path):
    for name in ("stdout", "stderr"):
        monkeypatch.setattr(sys, name, io.TextIOWrapper(io.BytesIO()))
    rotated = tmp_path / "rotated.jpg"
    monkeypatch.setattr(recognize, "make_upright", lambda image, folder: rotated)
    recognize.main(["ollama", str(image)])
    assert fake_ollama["messages"][0]["images"] == [str(rotated)]


@pytest.mark.parametrize(
    ("ocr", "expected"),
    [
        (None, "略過核對"),
        ([], "無法核對"),
        ([{"name": "水"}, {"name": "柳橙濃糖果露", "sub_ingredients": [
            {"name": "醋磺內酯鉀"}, {"name": "食用黃色五號"}]}, {"name": "阿拉伯膠"}],
         "不一致：食用黃色四號（PaddleOCR：食用黃色五號"),
    ],
)  # fmt: skip
def test_cli_check_prints_marks_after_result(image, fake_ollama, monkeypatch, ocr, expected):
    out, err = (io.TextIOWrapper(io.BytesIO(), encoding="utf-8") for _ in range(2))
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    def read_after_result_is_shown(path):
        assert "柳橙濃糖果露" in out.buffer.getvalue().decode("utf-8")
        return ocr if ocr is None else {"lines": [], "ingredients": ocr}

    monkeypatch.setattr(recognize, "read_photo", read_after_result_is_shown)
    recognize.main(["ollama", str(image), "--check"])
    err.flush()
    assert expected in err.buffer.getvalue().decode("utf-8")
    json.loads(out.buffer.getvalue())


def test_cli_exits_with_readable_error(image, fake_ollama, monkeypatch):
    for name in ("stdout", "stderr"):
        monkeypatch.setattr(sys, name, io.TextIOWrapper(io.BytesIO()))
    fake_ollama["reply"] = ""
    with pytest.raises(SystemExit) as exit_info:
        recognize.main(["ollama", str(image)])
    assert exit_info.value.code == "錯誤：模型回傳空白，沒有辨識結果。"


def test_cli_reports_missing_image(tmp_path):
    with pytest.raises(SystemExit):
        recognize.main(["ollama", str(tmp_path / "missing.png")])
