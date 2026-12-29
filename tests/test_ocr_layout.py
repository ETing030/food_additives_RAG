from ocr_layout import Line, extract_ingredients_text
from ocr_paddle import build_result


def line(text, x, row, width=None):
    """在第 row 列、橫向位置 x 放一行 20 像素高的文字。"""
    return Line(text, (x, row * 25, x + (width or len(text) * 20), row * 25 + 20))


def test_wrapped_lines_are_joined_until_next_field():
    lines = [
        line("品名：餅乾", 0, 0),
        line("成分：麵粉、棕", 0, 1),
        line("櫚油、鹽", 60, 2),
        line("淨重：100公克", 0, 3),
        line("糖不是成分", 0, 4),
    ]
    assert extract_ingredients_text(lines) == "麵粉、棕\n櫚油、鹽"


def test_order_of_input_does_not_matter():
    lines = [line("糖、鹽", 60, 2), line("成分：水、麵粉、砂", 0, 1)]
    assert extract_ingredients_text(lines) == "水、麵粉、砂\n糖、鹽"


def test_column_on_the_right_is_ignored():
    lines = [
        line("成份：麵粉、水、", 0, 0),
        line("注意事項：冷藏", 175, 0),
        line("砂糖、蛋、奶油", 0, 1),
        line("開封後儘快食用", 175, 1),
    ]
    assert extract_ingredients_text(lines) == "麵粉、水、\n砂糖、蛋、奶油"


def test_title_in_its_own_box():
    beside = [line("內容物：", 0, 0), line("水、糖、蜂", 100, 0), line("蜜、鹽", 100, 1)]
    above = [line("產品成份：", 0, 0), line("水、糖、蜂蜜", 0, 1), line("、鹽", 0, 2)]
    assert extract_ingredients_text(beside) == "水、糖、蜂\n蜜、鹽"
    assert extract_ingredients_text(above) == "水、糖、蜂蜜\n、鹽"


def test_title_with_spread_out_characters():
    lines = [line("成", 0, 0), line("分：", 60, 0), line("水、糖", 110, 0), line("容", 0, 1), line("量：3L", 60, 1)]  # fmt: skip
    assert extract_ingredients_text(lines) == "水、糖"


def test_second_section_title_is_kept_for_the_parser():
    lines = [
        line("內容物：", 0, 0), line("澱粉、茶粉", 100, 0),
        line("膠囊成分：", 0, 1), line("明膠、水", 105, 1),
    ]  # fmt: skip
    names = [item["name"] for item in build_result(0, lines)["ingredients"]]
    assert names == ["澱粉", "茶粉", "明膠", "水"]


def test_no_ingredient_section():
    assert build_result(0, [line("營養標示", 0, 0)])["ingredients"] == []


def test_result_keeps_boxes_and_confidence():
    result = build_result(90, [Line("成分：水", (0, 0, 80, 20), 0.9)])
    assert result["angle"] == 90
    assert result["lines"] == [{"text": "成分：水", "box": (0, 0, 80, 20), "confidence": 0.9}]


def test_split_row_is_joined_but_neighbour_column_is_not():
    lines = [
        line("成", 0, 0), line("分", 30, 0), line("：水、", 60, 0), line("糖、蜂", 120, 0),
        line("蜜、", 62, 1), line("鹽、醋", 102, 1), line("每份50克", 200, 1),
        line("油", 62, 2),
    ]  # fmt: skip
    assert extract_ingredients_text(lines) == "水、糖、蜂\n蜜、鹽、醋\n油"


def test_column_on_the_left_is_ignored():
    lines = [line("成分：水、砂", 300, 0), line("廣告文字", 0, 1), line("糖、鹽", 300, 1)]
    assert extract_ingredients_text(lines) == "水、砂\n糖、鹽"


def test_simplified_characters_are_converted():
    assert extract_ingredients_text([line("内容物：焦磷酸钠、黄豆", 0, 0)]) == "焦磷酸鈉、黃豆"
