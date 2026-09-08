"""意图识别的纯规则逻辑单测（无模型、无语料依赖，完全确定性）。"""

import pytest

from retrieval.intent import (
    apply_program_scope_filter,
    classify_intent,
    extract_json_block,
    find_mentioned_majors,
    format_history,
    merge_where_filters,
    normalize_query,
)


def test_normalize_query_collapses_whitespace():
    """连续空白/首尾空格归一化，保证同义问题的缓存键一致。"""
    from retrieval.cache_manager import build_cache_key

    assert normalize_query("  人工智能  专业  ") == "人工智能 专业"
    assert normalize_query(None) == ""
    assert normalize_query("") == ""
    # 归一化前后应生成同一缓存键。
    assert build_cache_key("intent", normalize_query(" 计算机 专业")) == build_cache_key(
        "intent", normalize_query("计算机 专业 ")
    )


def test_format_history_truncates_to_recent_turns():
    """历史只保留最近若干轮，避免 prompt 无界增长。"""
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg{i}"} for i in range(12)
    ]
    rendered = format_history(history, max_turns=2)
    # max_turns=2 → 最多保留 2 轮即 4 条。
    lines = [line for line in rendered.splitlines() if line.strip()]
    assert len(lines) <= 4
    # 保留的是最近的，而不是最早的消息。
    assert "msg8" in rendered
    assert "msg0" not in rendered


def test_merge_where_filters_none_and_single():
    """空/单过滤不做无谓包装。"""
    assert merge_where_filters() is None
    assert merge_where_filters(None, None) is None
    assert merge_where_filters({"college": {"$eq": "专升本"}}) == {"college": {"$eq": "专升本"}}
    assert merge_where_filters(None, {"major": {"$eq": "x"}}) == {"major": {"$eq": "x"}}


def test_merge_where_filters_combines_with_and():
    """多个过滤条件用 $and 组合，并丢弃空值。"""
    merged = merge_where_filters(
        {"college": {"$eq": "专升本"}},
        None,
        {"major": {"$eq": "计算机科学与技术专业培养方案"}},
    )
    assert merged == {
        "$and": [
            {"college": {"$eq": "专升本"}},
            {"major": {"$eq": "计算机科学与技术专业培养方案"}},
        ]
    }


def test_apply_program_scope_default_excludes_zhuanshengben():
    """普通本科默认排除专升本学制材料，避免同名专业串库。"""
    assert apply_program_scope_filter("你好", None) == {"college": {"$ne": "专升本"}}
    # 与已有的专业过滤叠加。
    merged = apply_program_scope_filter("人工智能学分", {"major": {"$eq": "人工智能专业培养方案"}})
    assert merged["$and"] == [
        {"major": {"$eq": "人工智能专业培养方案"}},
        {"college": {"$ne": "专升本"}},
    ]


def test_apply_program_scope_zhuanshengben_mention():
    """提到专升本时限定到专升本学制，而非普通本科排除。"""
    assert apply_program_scope_filter("专升本的计算机", None) == {"college": {"$eq": "专升本"}}
    # 专升本是过滤主导，不应被默认排除逻辑覆盖。
    assert "专升本" in str(
        apply_program_scope_filter("专升本的计算机", {"major": {"$eq": "计算机"}})
    )


def test_find_mentioned_majors_longest_match_dedupe():
    """对比题能召回多个专业，且按最长匹配去重。"""
    majors = find_mentioned_majors("计算机科学与技术和人工智能哪个好")
    assert "计算机科学与技术" in majors
    assert "人工智能" in majors
    # “计算机“被子串“计算机科学与技术“覆盖，不应重复出现。
    assert majors.count("计算机") == 0


def test_find_mentioned_majors_empty():
    assert find_mentioned_majors("你好") == []


@pytest.mark.parametrize(
    "query, intent, focus",
    [
        ("缓考怎么申请", "policy_lookup", "handbook"),
        ("奖学金的评定标准", "policy_lookup", "handbook"),
        ("计算机专业的毕业学分要求", "curriculum_lookup", "major"),
        ("人工智能和软件工程哪个好", "comparison", "diverse"),
        ("我上传的文件里有相关信息", "uploaded_doc_qa", "uploaded"),
        ("完全无关的闲聊", "general_qa", "balanced"),
    ],
)
def test_classify_intent_rule_paths(query, intent, focus):
    """规则版意图分类覆盖全部分支，作为 LLM 失败时的兜底。"""
    info = classify_intent(query)
    assert info["intent"] == intent
    assert info["retrieval_focus"] == focus
    assert info["intent_label"]
    assert info["classifier"] == "heuristic"
    assert "reason" in info


def test_classify_intent_precise_match_flag():
    """含数量/条件词的问题标记为需要精确匹配。"""
    assert classify_intent("毕业要求是多少")["requires_precise_match"] is True
    assert classify_intent("学分占比是多少")["requires_precise_match"] is True
    assert classify_intent("介绍一下人工智能专业")["requires_precise_match"] is False


def test_classify_intent_mentioned_major():
    """规则分类应回填命中的专业名。"""
    info = classify_intent("人工智能专业的培养方案")
    assert info["mentioned_majors"] == ["人工智能"]


def test_extract_json_block():
    """从 LLM 输出中提取 JSON，即使带解释文字也能解析；非法输入返回 None。"""
    # 纯 JSON 直接解析。
    assert extract_json_block('{"intent": "policy_lookup"}') == {"intent": "policy_lookup"}
    # 带前后解释文字：取第一个花括号区块。
    assert extract_json_block('以下是我的判断：\n{"intent": "comparison"}，请查收') == {
        "intent": "comparison"
    }
    # 多行/换行 JSON。
    assert extract_json_block('{"a": 1,\n"b": 2}') == {"a": 1, "b": 2}
    # 非法 JSON / 无花括号 → None。
    assert extract_json_block("不是 JSON") is None
    assert extract_json_block("{未闭合") is None
