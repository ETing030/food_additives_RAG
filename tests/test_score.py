import csv
import io
import json
import sys

import score

ANSWER = {
    "ingredients": [
        {"name": "水"},
        {"name": "醬包", "sub_ingredients": [
            {"name": "黃豆"},
            {"name": "甜粉", "sub_ingredients": [{"name": "蔗糖素", "label_function": "甜味劑"}]},
        ]},
        {"name": "檸檬酸鈉"},
        {"name": "鹽"},
    ]
}  # fmt: skip


def rows(result, kinds=None):
    return score.compare("甲", ANSWER, {"ingredients": result}, kinds or {})


def test_perfect_result_has_no_errors():
    assert rows(ANSWER["ingredients"]) == (7, [])


def test_errors_report_type_and_place():
    result = [
        {"name": "水"},
        {"name": "醬包", "sub_ingredients": ["甜粉(蔗糖素)"]},
        {"name": "檸檬酸鉀", "label_function": "調味劑"},
        {"name": "鹽"},
        {"name": "味精"},
    ]
    _, errors = rows(result, {"檸檬酸鈉→檸檬酸鉀": "另一種真實原料"})
    assert errors == [
        ["甲", "漏掉", "黃豆", "", "醬包"],
        ["甲", "功能漏填", "蔗糖素（甜味劑）", "蔗糖素（無）", "醬包 > 甜粉"],
        ["甲", "讀錯：另一種真實原料", "檸檬酸鈉", "檸檬酸鉀", "最外層"],
        ["甲", "功能誤填", "檸檬酸鈉（無）", "檸檬酸鉀（調味劑）", "最外層"],
        ["甲", "多出", "", "味精", "最外層"],
    ]


def test_only_whole_function_names_are_headings():
    names = [e.name for e in score.flatten(["豆類消泡劑(矽樹脂)", "甜味劑(木糖)"])]
    assert names == ["豆類消泡劑", "矽樹脂", "木糖"]


def test_cli_writes_csv_that_excel_can_read(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp950"))
    for folder, items in (("answers", ANSWER["ingredients"]), ("results/m", [{"name": "水"}])):
        (tmp_path / folder).mkdir(parents=True)
        text = json.dumps({"ingredients": items}, ensure_ascii=False)
        (tmp_path / folder / "甲.json").write_text(text, encoding="utf-8")
    score.main(["m", "--samples", str(tmp_path)])
    raw = (tmp_path / "results" / "errors_m.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    table = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
    assert table[0] == score.HEADER
    assert [row[1] for row in table[1:]] == ["漏掉"] * 6
