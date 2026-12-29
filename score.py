"""比對辨識結果與正確答案，列出每個錯誤。用法：python score.py 結果資料夾名稱"""
import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from parse_ingredients import FUNCTIONS

NOTES = {"含蛋", "魚", "產地", "美國", "食品添加物"}
FUNCTION_HEADING = re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, FUNCTIONS))})(?=\()")
SPLITTER = re.compile(r"[()【】{}\[\]、，,;；:：]|(?<!\d)\.(?!\d)")
HEADER = ["照片", "錯誤類型", "正確名稱", "模型寫的", "位置"]


@dataclass
class Entry:
    name: str
    place: str
    function: str | None = None
    alias: str | None = None


def normalize(text: str) -> str:
    """統一不影響意思的字形與標點差異。"""
    text = text.translate(str.maketrans("′’‘｀´＇－（）麯麹", "''''''-()麴麴"))
    return re.sub(r"\s+", "", text)


def flatten(items: list, path: tuple[str, ...] = ()) -> list[Entry]:
    """把巢狀成分攤平成依標籤順序排列的名稱。"""
    entries = []
    for item in items:
        item = {"name": item} if isinstance(item, str) else item
        text = FUNCTION_HEADING.sub("", normalize(item["name"]))
        names = [n for n in SPLITTER.split(text) if n and n not in NOTES]
        place = " > ".join(path) or "最外層"
        entries += [
            Entry(n, place, item.get("label_function"), item.get("alias")) for n in names
        ]
        inner = (*path, names[0]) if names else path
        entries += flatten(item.get("sub_ingredients") or [], inner)
    return entries


def align(expected: list[Entry], got: list[Entry]) -> list[tuple[int | None, int | None]]:
    """配對正確名稱與模型名稱：先比順序，再比相同、相似，最後比位置。"""
    left, right = [e.name for e in expected], [g.name for g in got]
    pairs = [
        (block.a + k, block.b + k)
        for block in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()
        for k in range(block.size)
    ]
    rest_left = [i for i in range(len(left)) if i not in {a for a, _ in pairs}]
    rest_right = [j for j in range(len(right)) if j not in {b for _, b in pairs}]

    def distance(i: int, j: int) -> float:
        return abs(i / len(left) - j / len(right))

    def similarity(i: int, j: int) -> float:
        return SequenceMatcher(None, left[i], right[j]).ratio()

    def take(score, minimum: float) -> None:
        ranked = sorted(((score(i, j), i, j) for i in rest_left for j in rest_right), reverse=True)
        for value, i, j in ranked:
            if value >= minimum and i in rest_left and j in rest_right:
                pairs.append((i, j))
                rest_left.remove(i)
                rest_right.remove(j)

    take(lambda i, j: (left[i] == right[j]) - distance(i, j) / 2, 0.5)
    take(lambda i, j: (similarity(i, j) >= 0.5) * (similarity(i, j) - distance(i, j) / 2), 0.45)
    take(lambda i, j: 1 - distance(i, j), 0.96)
    return pairs + [(i, None) for i in rest_left] + [(None, j) for j in rest_right]


def compare(photo: str, answer: dict, result: dict, kinds: dict[str, str]) -> tuple[int, list]:
    """回傳名稱總數與錯誤清單。"""
    expected, got = flatten(answer["ingredients"]), flatten(result["ingredients"])
    rows = []
    for i, j in sorted(align(expected, got), key=lambda p: (p[0] is None, p[0] or 0, p[1] or 0)):
        if j is None:
            rows.append([photo, "漏掉", expected[i].name, "", expected[i].place])
        elif i is None:
            rows.append([photo, "多出", "", got[j].name, got[j].place])
        else:
            right, wrong = expected[i], got[j]
            if right.name != wrong.name:
                kind = kinds.get(f"{right.name}→{wrong.name}", "未分類")
                rows.append([photo, f"讀錯：{kind}", right.name, wrong.name, right.place])
            for title, a, b in (
                ("功能", right.function, wrong.function),
                ("別名", right.alias, wrong.alias),
            ):
                if (a or b) and not (a and b and b.startswith(a)):
                    note = "漏填" if not b else "誤填" if not a else "不同"
                    shown = [f"{right.name}（{a or '無'}）", f"{wrong.name}（{b or '無'}）"]
                    rows.append([photo, f"{title}{note}", *shown, right.place])
    return len(expected), rows


def main(argv: list[str] | None = None) -> None:
    """命令列入口：寫出錯誤清單 CSV，並印出總計。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    kinds_file = args.samples / "answers" / "kinds" / "kinds.json"
    kinds = json.loads(kinds_file.read_text("utf-8")) if kinds_file.is_file() else {}
    total, rows = 0, []
    for answer_file in sorted((args.samples / "answers").glob("*.json")):
        result_file = args.samples / "results" / args.model / answer_file.name
        if not result_file.is_file():
            continue
        text = result_file.read_text("utf-8")
        if not text.strip():
            rows.append([answer_file.stem, "辨識失敗", "", "", ""])
            continue
        count, found = compare(
            answer_file.stem, json.loads(answer_file.read_text("utf-8")), json.loads(text), kinds
        )
        total += count
        rows += found

    output = args.samples / "results" / f"errors_{args.model}.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        csv.writer(file).writerows([HEADER, *rows])
    missed, misread, extra = (
        sum(row[1].startswith(kind) for row in rows) for kind in ("漏掉", "讀錯", "多出")
    )
    print(f"名稱 {total}，讀對 {total - missed - misread}，漏掉 {missed}，讀錯 {misread}，多出 {extra}")


if __name__ == "__main__":
    main()
