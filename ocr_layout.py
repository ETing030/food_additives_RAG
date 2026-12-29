"""從 OCR 讀到的文字行中找出成分欄位，並依閱讀順序接成原文。"""
import re
from dataclasses import dataclass, replace

TITLE = re.compile(r"^\W*[^\W、，。]{0,4}?(?:成[分份]|主要原料|內容物)\W?")
NEXT_FIELD = re.compile(
    r"^\W*(?:淨重|重量|容量|內容量|規格|有效|保存|製造|過敏|本產品含|營養|廠商|公司"
    r"|原產地|產地[:：]|注意|使用|食用方|葷素|電話|地址|酸度|品名)"
)
TOUCHING = 0.1
# PaddleOCR 偶爾把繁體字讀成簡體字
TO_TRADITIONAL = str.maketrans(
    "内黄类剂钠钾钙镁铁锌鱼鱿鲜鸡缩装规红绿萝卜张压过产标营养质盐酱",
    "內黃類劑鈉鉀鈣鎂鐵鋅魚魷鮮雞縮裝規紅綠蘿蔔張壓過產標營養質鹽醬",
)


@dataclass
class Line:
    text: str
    box: tuple[float, float, float, float]
    confidence: float = 1.0

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def middle(self) -> float:
        return (self.box[1] + self.box[3]) / 2


def _same_row(a: Line, b: Line) -> bool:
    return abs(a.middle - b.middle) < min(a.height, b.height) / 2


def _right_neighbour(line: Line, lines: list[Line], max_gap: float) -> Line | None:
    """找同一列右邊最近的文字，max_gap 是可接受的間隔（以行高為單位）。"""
    near = [
        other
        for other in lines
        if other is not line and _same_row(line, other)
        and -line.height / 2 <= other.box[0] - line.box[2] <= max_gap * line.height
    ]  # fmt: skip
    return min(near, key=lambda other: other.box[0], default=None)


def _join_touching(line: Line, lines: list[Line]) -> tuple[str, float]:
    """接上被切開但緊貼的文字；有間隔的視為旁邊的欄位。回傳文字與右邊界。"""
    text = line.text
    is_title_only = (match := TITLE.match(text)) and match.end() == len(text)
    if is_title_only and (content := _right_neighbour(line, lines, 4)):
        text, line = text + content.text, content
    while following := _right_neighbour(line, lines, TOUCHING):
        text, line = text + following.text, following
    return text, line.box[2]


def _find_start(lines: list[Line]) -> tuple[Line, str, float, float] | None:
    """找出成分欄位的第一行、去掉欄位名稱後的文字，以及左右邊界。"""
    for line in sorted(lines, key=lambda item: item.middle):
        text, last = line.text, line
        # 欄位名稱常拉開字距，「成」和「分」會被讀成兩塊
        while not TITLE.match(text) and len(text) <= 2:
            following = _right_neighbour(last, lines, 6)
            if following is None:
                break
            text, last = text + following.text, following
        if match := TITLE.match(text):
            rest = text[match.end() :].strip()
            if not rest and (content := _right_neighbour(last, lines, 4)):
                last, rest = content, content.text.lstrip(":： ")
            joined, right = _join_touching(last, lines)
            return last, rest + joined[len(last.text) :], line.box[0], right
    return None


def extract_ingredients_text(lines: list[Line]) -> str:
    """回傳成分欄位的原文，每列一行；找不到欄位就回傳空字串。"""
    lines = [replace(line, text=line.text.translate(TO_TRADITIONAL)) for line in lines]
    found = _find_start(lines)
    if found is None:
        return ""
    previous, text, left, right = found
    rows = [text]
    below = [line for line in lines if line.middle > previous.middle]
    below = [line for line in below if not _same_row(line, previous)]
    for line in sorted(below, key=lambda item: item.middle):
        middle = (previous.box[0] + right) / 2
        is_in_column = line.box[2] > left and line.box[0] < middle
        if not is_in_column or _same_row(line, previous):
            continue
        # 欄位名稱可能獨立一塊，所以連同左邊的文字一起判斷
        beside = [other for other in lines if _same_row(line, other)]
        beside = sorted(beside, key=lambda item: item.box[0])
        line = next(other for other in beside if other.box[2] > left)
        whole_row = "".join(other.text for other in beside)
        if NEXT_FIELD.match(whole_row) or NEXT_FIELD.match(line.text):
            break
        if line.box[1] - previous.box[3] > 1.5 * previous.height:
            break
        text, row_right = _join_touching(line, lines)
        rows.append(text)
        left, right, previous = min(left, line.box[0]), max(right, row_right), line
    return "\n".join(row for row in rows if row).replace("丶", "、")
