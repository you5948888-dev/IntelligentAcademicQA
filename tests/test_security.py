"""安全模块（输入清理/SQL注入防护/内容过滤）的纯规则单测。"""

from app.core.security import (
    ContentFilter,
    InputSanitizer,
    SecurityMiddleware,
    SQLInjectionProtector,
    check_sql_injection,
    sanitize_input,
)


class TestInputSanitizer:
    def test_empty_returns_empty(self):
        assert InputSanitizer().sanitize("") == ""
        assert InputSanitizer().sanitize(None) == ""

    def test_escapes_html(self):
        out = InputSanitizer().sanitize("<script>alert(1)</script>")
        # 尖括号被转义，原样危险脚本无法落地。
        assert "<" not in out
        assert "&lt;script&gt;" in out

    def test_removes_dangerous_attr_after_unescaping(self):
        # javascript: 协议与 on* 事件处理器被移除。
        out = InputSanitizer().sanitize("点击 <a href=javascript:alert(1)>链接</a>")
        assert "javascript:" not in out

    def test_validate_length(self):
        s = InputSanitizer()
        assert s.validate_length("abc", 5) is True
        assert s.validate_length("abcdef", 5) is False

    def test_validate_query_length_rules(self):
        s = InputSanitizer()
        assert s.validate_query("")["valid"] is False
        assert s.validate_query("x" * 1001)["valid"] is False
        assert s.validate_query("x")["valid"] is False  # 少于2字符
        assert s.validate_query("人工智能")["valid"] is True


class TestSQLInjectionProtector:
    def test_detects_keywords(self):
        assert SQLInjectionProtector().detect("SELECT * FROM users") is True

    def test_detects_union_and_comments(self):
        assert SQLInjectionProtector().detect("1 UNION SELECT 1") is True
        assert SQLInjectionProtector().detect("1 -- drop") is True

    def test_benign_not_detected(self):
        assert SQLInjectionProtector().detect("人工智能专业培养方案") is False

    def test_protect_escapes_and_strips(self):
        out = SQLInjectionProtector().protect("a'; DROP TABLE x; --")
        # 单引号按 SQL 转义规则翻倍（仍存在但安全化），分号与注释符被移除。
        assert "''" in out
        assert ";" not in out
        assert "--" not in out

    def test_sql_injection_middleware_blocks(self):
        result = SecurityMiddleware().check_input("select * from users")
        assert result["safe"] is False


class TestContentFilter:
    def test_no_sensitive_words_unchanged(self):
        assert ContentFilter().filter("正常内容") == "正常内容"
        assert ContentFilter().contains_sensitive("正常内容") is False


def test_check_input_sanitizes_normal_text():
    result = SecurityMiddleware().check_input('<b onclick="x">内容</b>')
    assert result["safe"] is True
    assert "onclick" not in result["sanitized"]


def test_convenience_functions():
    assert "&lt;" in sanitize_input("<内容>")
    assert check_sql_injection("SELECT 1") is True
    assert check_sql_injection("你好") is False
