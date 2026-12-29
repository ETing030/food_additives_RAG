import pytest

from crosscheck import cross_check, describe


def items(*names):
    return [{"name": name} for name in names]


def marked(check):
    return [(item.name, item.ocr_name) for item in check.names if not item.agrees]


COMMON = ["水", "糖", "醬油", "香菇"]


def test_misread_name_is_marked_with_ocr_reading():
    check = cross_check(items(*COMMON, "紅雲"), items(*COMMON, "紅棗"))
    assert marked(check) == [("紅雲", "紅棗")]
    assert check.maybe_missing == []


def test_name_only_ocr_found_may_be_missing():
    check = cross_check(items(*COMMON), items(*COMMON, "大豆水解蛋白"))
    assert marked(check) == []
    assert check.maybe_missing == ["大豆水解蛋白"]


def test_repeated_name_with_fewer_copies_may_be_missing():
    main = items("調味粉", *COMMON, "花生")
    ocr = items("調味粉", *COMMON, "調味粉")
    assert "調味粉" in cross_check(main, ocr).maybe_missing


@pytest.mark.parametrize(
    ("name", "ocr_name"),
    [("5'-次黃嘌呤", "5－次黄嘌呤"), ("L-麩酸鈉", "Ｌ麩酸钠"), ("白朮", "白术")],
)
def test_width_punctuation_and_simplified_forms_are_ignored(name, ocr_name):
    assert marked(cross_check(items(*COMMON, name), items(*COMMON, ocr_name))) == []


@pytest.mark.parametrize(
    ("name", "ocr_name"),
    [("多菜粉", "冬菜粉"), ("烏嘌呤", "鳥嘌呤"), ("糯米", "糙米"), ("次黃嘌呤", "5'-次黃嘌呤")],
)
def test_lookalike_characters_are_never_merged(name, ocr_name):
    check = cross_check(items(*COMMON, name), items(*COMMON, ocr_name))
    assert marked(check) == [(name, ocr_name)]


def test_nested_names_are_checked():
    main = [*items(*COMMON), {"name": "雞粉", "sub_ingredients": items("鹽", "雞油")}]
    ocr = [*items(*COMMON), {"name": "雞粉", "sub_ingredients": items("鹽", "難油")}]
    check = cross_check(main, ocr)
    assert [(i.name, i.place) for i in check.names if not i.agrees] == [("雞油", "雞粉")]


@pytest.mark.parametrize("ocr_names", [[], ["水", "糖", "廣告", "淨重"]])
def test_poor_ocr_reading_cannot_be_checked(ocr_names):
    check = cross_check(items(*COMMON), items(*ocr_names))
    assert not check.checked and check.names == []
    assert describe(check).startswith("無法核對")


def test_description_lists_marks():
    assert "全部一致" in describe(cross_check(items(*COMMON), items(*COMMON)))
    main = items("紅雲", *COMMON, "花生")
    ocr = items("紅棗", *COMMON, "花生", "雞油")
    text = describe(cross_check(main, ocr))
    assert "不一致：紅雲（PaddleOCR：紅棗" in text
    assert "可能漏掉：雞油" in text
