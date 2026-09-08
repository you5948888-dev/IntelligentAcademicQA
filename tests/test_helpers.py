"""工具函数库 helpers 的纯逻辑单测（无外部依赖、完全确定性）。"""

from datetime import datetime

from app.utils.helpers import (
    batch_process,
    calculate_similarity,
    clean_text,
    extract_keywords,
    extract_numbers,
    flatten_dict,
    format_datetime,
    generate_id,
    hash_text,
    is_valid_email,
    is_valid_phone,
    merge_dicts,
    normalize_query,
    parse_datetime,
    safe_json_loads,
    truncate_text,
)


def test_generate_id_with_and_without_prefix():
    assert len(generate_id()) == 8
    assert generate_id("p_").startswith("p_")
    assert len(generate_id("p_")) == 10  # 前缀 "p_" 2 字符 + 8 位 hex。


def test_truncate_text():
    assert truncate_text("短文本", max_length=10) == "短文本"
    assert truncate_text("一二三四五六七八九十", max_length=5, suffix="...") == "一二..."
    assert truncate_text("abc", max_length=3) == "abc"


def test_extract_keywords_chinese_runs():
    # 提取中文 2~4 字连串。
    kw = extract_keywords("人工智能专业", min_length=2, max_length=4)
    assert kw and all(2 <= len(k) <= 4 for k in kw)
    # 无中文则返回空。
    assert extract_keywords("hello world") == []


def test_extract_numbers():
    assert extract_numbers("模块占40%，需修3.5学分") == [40.0, 3.5]
    assert extract_numbers("无数字") == []


def test_clean_text():
    assert clean_text("  a   b  c  ") == "a b c"


def test_normalize_query_whitespace_and_punct():
    assert normalize_query("  你  好？") == "你 好?"
    assert normalize_query("请问，学分。") == "请问,学分."


def test_hash_text_deterministic():
    assert hash_text("abc") == hash_text("abc")
    assert len(hash_text("abc")) == 32
    assert hash_text("abc") != hash_text("abd")


def test_safe_json_loads():
    assert safe_json_loads('{"a": 1}') == {"a": 1}
    assert safe_json_loads("not json", default=[]) == []
    assert safe_json_loads(None, default={}) == {}


def test_format_and_parse_datetime():
    dt = datetime(2026, 9, 8, 9, 5, 3)
    assert format_datetime(dt) == "2026-09-08 09:05:03"
    assert parse_datetime("2026-09-08 09:05:03") == dt
    assert parse_datetime("x") is None


def test_flatten_dict_nested():
    data = {"a": 1, "b": {"c": 2, "d": {"e": 3}}}
    flat = flatten_dict(data)
    assert flat == {"a": 1, "b.c": 2, "b.d.e": 3}


def test_merge_dicts():
    merged = merge_dicts({"a": 1}, {"b": 2}, {"a": 3})
    assert merged == {"a": 3, "b": 2}
    assert merge_dicts() == {}


def test_is_valid_email():
    assert is_valid_email("u@example.com")
    assert not is_valid_email("u@example")
    assert not is_valid_email("bad")


def test_is_valid_phone():
    assert is_valid_phone("13812345678")
    assert not is_valid_phone("23812345678")
    assert not is_valid_phone("13812")


def test_calculate_similarity():
    assert calculate_similarity("人工智能专业", "人工智能专业") == 1.0
    assert calculate_similarity("人工智能专业", "完全无关的土木工程") == 0.0
    assert calculate_similarity("", "") == 0.0


def test_batch_process():
    items = list(range(10))
    assert batch_process(items, batch_size=3) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    assert batch_process([], batch_size=3) == []
