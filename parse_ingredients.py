"""把成分表原文解析成巢狀的成分結構，功能與別名依已知清單判斷。"""
import re

from pydantic import BaseModel

# 「香料」本身常是一項成分，所以不列入功能名稱
FUNCTIONS = {
    "防腐劑", "殺菌劑", "抗氧化劑", "漂白劑", "保色劑", "膨脹劑", "膨鬆劑",
    "品質改良用、釀造用及食品製造用劑", "品質改良劑", "營養添加劑", "著色劑",
    "調味劑", "甜味劑", "黏稠劑", "粘稠劑", "增稠劑", "糊料",
    "結著劑", "食品工業用化學藥品", "載體", "溶劑", "乳化劑", "酸度調整劑",
    "抗結塊劑", "安定劑", "凝固劑", "消泡劑",
}  # fmt: skip
ALIASES = {"小蘇打": "碳酸氫鈉", "味精": "L-麩酸鈉", "維生素C": "抗壞血酸"}
GROUP_HEADINGS = {"食品添加物", "添加物"}
ORIGIN_HEADINGS = {"產地", "原產地"}

OPENERS = {"(": ")", "【": "】", "[": "]", "{": "}", "〔": "〕"}
CLOSERS = set(OPENERS.values())
FULL_WIDTH = str.maketrans("（）［］｛｝：，；．′’‘｀´＇－", "()[]{}:,;.''''''-")
SECTION_TITLE = re.compile(r"(?:^|\n)\s*[\w\s]{0,6}?(?:成\s*[分份]|原\s*料|內\s*容\s*物)\s*:")
TOKEN = re.compile(
    "|".join(re.escape(term) for term in FUNCTIONS if "、" in term)
    + r"|(?<!\d),|,(?!\d)|(?<![A-Za-z0-9])\.|\.(?![A-Za-z0-9])|[、;。·‧()【】\[\]{}〔〕]"
)
AMOUNT = re.compile(r"[\d%‰]|分之|以下")


class Ingredient(BaseModel):
    name: str
    alias: str | None = None
    label_function: str | None = None
    sub_ingredients: list["Ingredient"] = []


class _Node:
    def __init__(self, name: str = ""):
        self.name = name
        self.children: list[_Node] = []


def _clean(text: str) -> str:
    """統一標點，並移除名稱中的換行與空白（英文單字間保留一格）。"""
    text = SECTION_TITLE.sub("、", text.translate(FULL_WIDTH))
    text = re.sub(r"(?<=[A-Za-z])\s+(?=[A-Za-z])", "\0", text)
    return re.sub(r"\s+", "", text).replace("\0", " ")


def _build_tree(text: str) -> list[_Node]:
    """依括號與分隔符號建立樹，括號不成對時盡量保留內容。"""
    root = _Node()
    stack = [(root, "")]
    current: _Node | None = None

    def add_text(piece: str) -> None:
        nonlocal current
        if not piece:
            return
        if current is None or current.children:
            current = _Node()
            stack[-1][0].children.append(current)
        current.name += piece

    position = 0
    for match in TOKEN.finditer(text):
        add_text(text[position : match.start()])
        position = match.end()
        token = match.group()
        if token in OPENERS:
            if current is None:
                current = _Node()
                stack[-1][0].children.append(current)
            stack.append((current, OPENERS[token]))
            current = None
        elif token in CLOSERS:
            expected = [closer for _, closer in stack[1:]]
            if not expected:
                current = None
                continue
            while token in expected and stack[-1][1] != token:
                stack.pop()
            current = stack.pop()[0]
        elif token in FUNCTIONS:
            add_text(token)
        else:
            current = None
    add_text(text[position:])
    return root.children


def _printed_function(node: _Node) -> str | None:
    """節點是功能名稱時回傳該名稱，允許後面附註用量。"""
    if node.children:
        nested = all(_printed_function(child) for child in node.children)
        return node.name if nested and node.name in FUNCTIONS else None
    for term in sorted(FUNCTIONS, key=len, reverse=True):
        rest = node.name.removeprefix(term)
        if rest == "" or (rest != node.name and AMOUNT.search(rest)):
            return term
    return None


def _interpret(nodes: list[_Node]) -> list[Ingredient]:
    """依已知清單判斷每個節點是成分、功能還是別名。"""
    result = []
    for node in nodes:
        heading, colon, rest = node.name.partition(":")
        if colon and heading in ORIGIN_HEADINGS:
            continue
        inherited = heading if colon and heading in FUNCTIONS else None
        name = rest if inherited or (colon and heading in GROUP_HEADINGS) else node.name

        if node.children and (not name or name in FUNCTIONS):
            items = _interpret(node.children)
            for item in items:
                item.label_function = item.label_function or name or inherited
            result.extend(items)
            continue
        if not name:
            continue

        functions = [f for child in node.children if (f := _printed_function(child))]
        children = _interpret([c for c in node.children if not _printed_function(c)])
        alias = None
        if len(children) == 1 and not children[0].sub_ingredients:
            other = children[0].name
            if ALIASES.get(other) == name:
                alias, children = other, []
            elif ALIASES.get(name) == other:
                name, alias, children = other, name, []
        result.append(
            Ingredient(
                name=name,
                alias=alias,
                label_function="、".join(functions) or inherited,
                sub_ingredients=children,
            )
        )
    return result


def parse_ingredients(text: str) -> list[Ingredient]:
    """把成分表原文轉成成分樹。"""
    return _interpret(_build_tree(_clean(text)))
