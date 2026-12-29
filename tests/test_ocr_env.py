import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import ocr_env


@pytest.fixture
def conda(monkeypatch):
    """假的 conda，handler 決定執行結果。"""

    def use(handler):
        monkeypatch.setattr(ocr_env.shutil, "which", lambda name: "conda")
        monkeypatch.setattr(subprocess, "run", handler)

    return use


def test_reads_ingredients_from_output_file(conda, tmp_path):
    def run(command, **kwargs):
        folder = Path(command[command.index("--output") + 1])
        text = json.dumps({"ingredients": [{"name": "水"}]}, ensure_ascii=False)
        (folder / "照片.json").write_text(text, encoding="utf-8")
        return SimpleNamespace(stdout=b"", returncode=0)

    conda(run)
    assert ocr_env.read_ingredients(tmp_path / "照片.jpg") == [{"name": "水"}]


def test_failed_or_slow_run_returns_none(conda, tmp_path):
    conda(lambda *args, **kwargs: SimpleNamespace(stdout=b"", returncode=1))
    assert ocr_env.read_ingredients(tmp_path / "a.jpg") is None

    def too_slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("conda", 1)

    conda(too_slow)
    assert ocr_env.read_ingredients(tmp_path / "a.jpg") is None


def test_without_conda_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr_env.shutil, "which", lambda name: None)
    assert ocr_env.read_ingredients(tmp_path / "a.jpg") is None
