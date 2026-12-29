"""逐一核對主要模型與 PaddleOCR 讀到的成分名稱，標出不一致與可能漏掉的項目。"""
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace

from ocr_layout import TO_TRADITIONAL
from score import align, flatten

MIN_MATCH_RATIO = 0.7
VARIANTS = str.maketrans("术臺麯麹", "朮台麴麴")


@dataclass
class NameCheck:
    name: str
    place: str
    agrees: bool
    ocr_name: str | None = None


@dataclass
class CrossCheck:
    checked: bool
    names: list[NameCheck] = field(default_factory=list)
    maybe_missing: list[str] = field(default_factory=list)


def _key(name: str) -> str:
    """去掉全半形、標點與簡繁差異；字形相近的不同字仍視為不同。"""
    name = unicodedata.normalize("NFKC", name).translate(TO_TRADITIONAL).translate(VARIANTS)
    return re.sub(r"[\W_]", "", name)


def cross_check(ingredients: list, ocr_ingredients: list) -> CrossCheck:
    """核對兩份成分；相同的名稱太少時，視為整張無法核對。"""
    main, ocr = flatten(ingredients), flatten(ocr_ingredients)
    if not main or not ocr:
        return CrossCheck(checked=False)
    main_keys = [replace(entry, name=_key(entry.name)) for entry in main]
    ocr_keys = [replace(entry, name=_key(entry.name)) for entry in ocr]

    names, missing = {}, []
    for i, j in align(main_keys, ocr_keys):
        if i is None:
            missing.append(j)
        else:
            agrees = j is not None and main_keys[i].name == ocr_keys[j].name
            other = None if j is None else ocr[j].name
            names[i] = NameCheck(main[i].name, main[i].place, agrees, other)
    if sum(item.agrees for item in names.values()) < MIN_MATCH_RATIO * len(main):
        return CrossCheck(checked=False)

    # 同名成分少一個時，多出的那個可能被配對到別的名稱，所以另外比較次數
    main_counts = Counter(entry.name for entry in main_keys)
    maybe_missing = [ocr[j].name for j in sorted(missing)]
    listed = {ocr_keys[j].name for j in missing}
    for key, count in Counter(entry.name for entry in ocr_keys).items():
        if 0 < main_counts[key] < count and key not in listed:
            maybe_missing.append(next(e.name for e, k in zip(ocr, ocr_keys) if k.name == key))
    return CrossCheck(True, [names[i] for i in sorted(names)], maybe_missing)


def describe(check: CrossCheck) -> str:
    """把核對結果寫成給使用者看的文字。"""
    if not check.checked:
        return "無法核對：PaddleOCR 沒有讀清楚這張照片的成分，請自行對照包裝。"
    different = [item for item in check.names if not item.agrees]
    if not different and not check.maybe_missing:
        return f"核對完成：{len(check.names)} 個名稱全部一致。"
    lines = [f"核對完成：{len(check.names)} 個名稱中有 {len(different)} 個不一致，請對照包裝。"]
    for item in different:
        lines.append(f"  不一致：{item.name}（PaddleOCR：{item.ocr_name or '沒有讀到'}，位置：{item.place}）")
    lines += [f"  可能漏掉：{name}" for name in check.maybe_missing]
    return "\n".join(lines)
