"""高级工具（计算器/摘要/关键词/翻译/问题生成）的确定性单测。"""

from app.tools.advanced import (
    CalculatorTool,
    KeywordExtractorTool,
    QuestionGeneratorTool,
    TextSummarizerTool,
    TextTranslatorTool,
)


class TestCalculatorTool:
    def setup_method(self):
        self.tool = CalculatorTool()

    def _calc(self, expr):
        return self.tool.execute(expression=expr)

    def test_basic_arithmetic(self):
        assert self._calc("2+3*4") == "计算结果: 2+3*4 = 14"

    def test_chinese_operators(self):
        # 输出回显的是替换后的表达式。
        assert self._calc("5×3") == "计算结果: 5*3 = 15"
        assert self._calc("10÷2") == "计算结果: 10/2 = 5.0"
        assert self._calc("（2+3）") == "计算结果: (2+3) = 5"

    def test_functions(self):
        assert self._calc("sqrt(16)") == "计算结果: sqrt(16) = 4.0"
        assert self._calc("pow(2,3)") == "计算结果: pow(2,3) = 8"
        assert self._calc("abs(-5)") == "计算结果: abs(-5) = 5"
        assert self._calc("max(1,5,3)") == "计算结果: max(1,5,3) = 5"

    def test_sandbox_blocks_builtins(self):
        # __import__ 不在白名单内 → 计算失败（安全沙箱生效）。
        assert self._calc("__import__('os')").startswith("计算失败")
        # 属性逃逸也被阻断。
        assert self._calc("().__class__").startswith("计算失败")

    def test_invalid_expression_returns_failure(self):
        result = self._calc("a+b")
        assert result.startswith("计算失败")


class TestTextSummarizerTool:
    def setup_method(self):
        self.tool = TextSummarizerTool()

    def test_short_text_returns_as_is(self):
        assert self.tool.execute(text="很短", max_length=200) == "很短"

    def test_long_text_truncated_by_sentences(self):
        text = "第一句话。第二句话。第三句话很长很长。"
        summary = self.tool.execute(text=text, max_length=9)
        # 容纳"第一句话。"后仍有余量放"第二句话。"，第三句放不下。
        assert summary == "第一句话。第二句话。"

    def test_empty_returns_empty(self):
        assert self.tool.execute(text="") == ""


class TestKeywordExtractorTool:
    def setup_method(self):
        self.tool = KeywordExtractorTool()

    def test_frequency_sorting(self):
        result = self.tool.execute(text="人工智能 人工智能 大模型")
        assert result == "关键词: 人工智能, 大模型"

    def test_num_keywords_limit(self):
        result = self.tool.execute(text="人工智能 人工智能 大模型 大模型 数据", num_keywords=2)
        # 只保留前 2 个。
        assert result.count(",") == 1

    def test_empty_text(self):
        assert self.tool.execute(text="") == "关键词: "


class TestTextTranslatorTool:
    def setup_method(self):
        self.tool = TextTranslatorTool()

    def test_placeholder_output(self):
        result = self.tool.execute(text="你好世界", target_lang="en")
        assert "目标语言: en" in result
        assert "你好世界" in result

    def test_text_truncated_to_100(self):
        long = "长" * 200
        result = self.tool.execute(text=long)
        assert "长" * 100 + "..." in result


class TestQuestionGeneratorTool:
    def setup_method(self):
        self.tool = QuestionGeneratorTool()

    def test_generates_bounded_questions(self):
        result = self.tool.execute(text="人工智能 机器学习", num_questions=3)
        lines = [ln for ln in result.split("\n") if ln.strip().startswith(("1.", "2.", "3."))]
        assert 1 <= len(lines) <= 3

    def test_no_keywords_empty(self):
        result = self.tool.execute(text="abc 123", num_questions=2)
        assert result == "生成的问题:\n"
