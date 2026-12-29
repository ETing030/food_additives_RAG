import pytest

from parse_ingredients import parse_ingredients


def tree(text):
    """用精簡的巢狀結構表示解析結果，方便比對。"""

    def simplify(item):
        label = item.name
        if item.alias:
            label += f"={item.alias}"
        if item.label_function:
            label += f"@{item.label_function}"
        children = [simplify(child) for child in item.sub_ingredients]
        return (label, children) if children else label

    return [simplify(item) for item in parse_ingredients(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("麵粉、水、蔗糖", ["麵粉", "水", "蔗糖"]),
        ("關華豆膠(黏稠劑)、水", ["關華豆膠@黏稠劑", "水"]),
        ("關華豆膠(黏稠劑(糊料))", ["關華豆膠@黏稠劑"]),
        ("乳化劑(脂肪酸蔗糖酯，大豆卵磷脂)、水", ["脂肪酸蔗糖酯@乳化劑", "大豆卵磷脂@乳化劑", "水"]),
        ("番茄醬(番茄糊、醋)、水", [("番茄醬", ["番茄糊", "醋"]), "水"]),
        ("果醬(草莓、果膠(黏稠劑)、甜味劑(蔗糖素))", [("果醬", ["草莓", "果膠@黏稠劑", "蔗糖素@甜味劑"])]),
        ("防腐劑：苯甲酸鈉、鹽", ["苯甲酸鈉@防腐劑", "鹽"]),
        ("苯甲酸(防腐劑0.6g/kg以下)", ["苯甲酸@防腐劑"]),
        ("二氧化矽(品質改良用、釀造用及食品製造用劑)、鹽", ["二氧化矽@品質改良用、釀造用及食品製造用劑", "鹽"]),
        ("香料(香草萃取物)、香料", [("香料", ["香草萃取物"]), "香料"]),
    ],
)  # fmt: skip
def test_bracket_meaning_follows_known_terms(text, expected):
    assert tree(text) == expected


@pytest.mark.parametrize("text", ["碳酸氫鈉(小蘇打)", "小蘇打（碳酸氫鈉）"])
def test_known_alias(text):
    assert tree(text) == ["碳酸氫鈉=小蘇打"]


def test_four_levels_of_brackets():
    text = "湯包【鹽、肉粉{雞汁[水、醬粉(黃豆、小麥)、糖]、澱粉}、蔥】、海苔"
    assert tree(text) == [
        ("湯包", ["鹽", ("肉粉", [("雞汁", ["水", ("醬粉", ["黃豆", "小麥"]), "糖"]), "澱粉"]), "蔥"]),
        "海苔",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("醬油(水、黃豆", [("醬油", ["水", "黃豆"])]),
        ("水)、鹽", ["水", "鹽"]),
        ("醬包【油(大豆油、辣椒】、鹽", [("醬包", [("油", ["大豆油", "辣椒"])]), "鹽"]),
        ("醬油(水、黃豆】、鹽", [("醬油", ["水", "黃豆"]), "鹽"]),
        ("()、((鹽))、", ["鹽"]),
        ("", []),
    ],
)
def test_unbalanced_brackets_keep_every_name(text, expected):
    assert tree(text) == expected


def test_missing_separator_after_bracket():
    assert tree("醬油(水、黃豆)辣油(油)") == [("醬油", ["水", "黃豆"]), ("辣油", ["油"])]


@pytest.mark.parametrize("separator", ["、", "，", ",", ".", "．", "；", "。", " 、\n"])
def test_separators(separator):
    names = ["水", "D-山梨醇液70%", "5'-次黃嘌呤核苷磷酸二鈉", "葡萄糖酸-δ內酯", "DL-胺基丙酸"]
    assert tree(separator.join(names)) == names


def test_punctuation_inside_names_is_not_a_separator():
    assert tree("1,2-丙二醇、糖漿12.5%、Palm Oil") == ["1,2-丙二醇", "糖漿12.5%", "Palm Oil"]


def test_line_breaks_and_full_width_signs_inside_names():
    assert tree("DL-\n胺基丙酸、5′ －次黃嘌呤\n核苷磷酸二鈉") == ["DL-胺基丙酸", "5'-次黃嘌呤核苷磷酸二鈉"]


def test_section_titles_and_origin_are_not_ingredients():
    text = "成　分：牛肉(產地：澳洲)、鹽\n外皮成分：麵粉、水"
    assert tree(text) == ["牛肉", "鹽", "麵粉", "水"]


def test_group_heading_is_not_an_ingredient():
    assert tree("香腸粉【食品添加物:磷酸鹽(多磷酸鈉)、鹽】") == [("香腸粉", [("磷酸鹽", ["多磷酸鈉"]), "鹽"])]
