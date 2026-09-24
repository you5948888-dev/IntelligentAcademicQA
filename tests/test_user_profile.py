"""app/models/user_profile.py 用户画像/文档分类/场景识别/检索过滤确定性单测。"""

from app.models.user_profile import (
    DocCategory,
    DocType,
    QueryContext,
    QueryScenario,
    RetrievalFilter,
    ScenarioDetector,
    StudentLevel,
    StudentYear,
    UserProfile,
    UserRole,
    analyze_query_with_profile,
    get_user_profile,
)


class TestUserProfile:
    def test_defaults(self):
        p = UserProfile(user_id="u1")
        assert p.role == UserRole.STUDENT
        assert p.preferred_language == "zh"
        assert p.interaction_style == "detailed"
        assert p.query_history == []
        assert p.feedback_history == []

    def test_remaining_credits(self):
        p = UserProfile(user_id="u1", required_credits=160, completed_credits=90)
        assert p.remaining_credits == 70

    def test_remaining_credits_none(self):
        p = UserProfile(user_id="u1", required_credits=160)
        assert p.remaining_credits is None

    def test_study_progress(self):
        p = UserProfile(user_id="u1", required_credits=160, completed_credits=80)
        assert p.study_progress == 0.5

    def test_study_progress_none(self):
        p = UserProfile(user_id="u1")
        assert p.study_progress is None

    def test_enum_values(self):
        assert StudentYear.YEAR_1.value == "1"
        assert DocType.THESIS_REQUIREMENT.value == "thesis_req"
        assert DocCategory.SERVICE.value == "service"


class TestQueryContext:
    def test_to_filter_full(self):
        ctx = QueryContext(
            query="q",
            student_level=StudentLevel.GRADUATE,
            doc_type=DocType.SCHOLARSHIP,
            college="计算机学院",
            major="人工智能",
        )
        assert ctx.to_filter() == {
            "student_level": "graduate",
            "doc_type": "scholarship",
            "college": "计算机学院",
            "major": "人工智能",
        }

    def test_to_filter_empty(self):
        ctx = QueryContext(query="q")
        assert ctx.to_filter() == {}


class TestScenarioDetector:
    def test_comparison(self):
        assert ScenarioDetector.detect_scenario("考研和保研的区别") == QueryScenario.COMPARISON

    def test_process_inquiry(self):
        assert ScenarioDetector.detect_scenario("奖学金如何申请") == QueryScenario.PROCESS_INQUIRY

    def test_personalized_keyword(self):
        assert ScenarioDetector.detect_scenario("我适合什么专业") == QueryScenario.PERSONALIZED

    def test_decision_support(self):
        # "建议"在关键词表中先于个性化关键词，命中决策支持
        assert (
            ScenarioDetector.detect_scenario("你建议选哪个方向") == QueryScenario.DECISION_SUPPORT
        )

    def test_context_fallback_personalized(self):
        profile = UserProfile(user_id="u1", student_level=StudentLevel.GRADUATE)
        assert ScenarioDetector.detect_scenario("毕业要求", profile) == QueryScenario.PERSONALIZED

    def test_default_simple_fact(self):
        assert ScenarioDetector.detect_scenario("今天食堂吃什么") == QueryScenario.SIMPLE_FACT


class TestDetectStudentLevel:
    def test_doctoral(self):
        assert ScenarioDetector.detect_student_level("博士培养方案") == StudentLevel.DOCTORAL

    def test_graduate(self):
        assert ScenarioDetector.detect_student_level("研究生导师") == StudentLevel.GRADUATE

    def test_college_upgrade(self):
        assert ScenarioDetector.detect_student_level("专升本政策") == StudentLevel.COLLEGE_UPGRADE

    def test_undergraduate(self):
        assert ScenarioDetector.detect_student_level("大二课程表") == StudentLevel.UNDERGRADUATE

    def test_none(self):
        assert ScenarioDetector.detect_student_level("食堂开放时间") is None


class TestDetectDocType:
    def test_training_plan(self):
        assert ScenarioDetector.detect_doc_type("培养方案") == DocType.TRAINING_PLAN

    def test_student_handbook(self):
        assert ScenarioDetector.detect_doc_type("学生手册") == DocType.STUDENT_HANDBOOK

    def test_scholarship(self):
        assert ScenarioDetector.detect_doc_type("奖学金申请") == DocType.SCHOLARSHIP

    def test_process_guide(self):
        assert ScenarioDetector.detect_doc_type("如何办理休学") == DocType.PROCESS_GUIDE

    def test_none(self):
        assert ScenarioDetector.detect_doc_type("随便问问") is None


class TestAnalyzeQuery:
    def test_full_analysis(self):
        ctx = ScenarioDetector.analyze_query("研究生如何申请奖学金")
        assert ctx.student_level == StudentLevel.GRADUATE
        assert ctx.doc_type == DocType.SCHOLARSHIP
        assert ctx.scenario == QueryScenario.PROCESS_INQUIRY
        assert ctx.user_profile is None

    def test_analysis_with_profile(self):
        profile = UserProfile(user_id="u1")
        ctx = ScenarioDetector.analyze_query("如何选课", profile)
        assert ctx.user_profile is profile

    def test_analyze_query_with_profile_helper(self):
        ctx = analyze_query_with_profile("我想转专业", user_id="u1")
        assert ctx.user_profile is not None
        assert ctx.user_profile.user_id == "u1"

    def test_analyze_query_without_profile_helper(self):
        ctx = analyze_query_with_profile("食堂几点关门")
        assert ctx.user_profile is None
        assert ctx.scenario == QueryScenario.SIMPLE_FACT


class TestRetrievalFilter:
    def test_build_filter(self):
        ctx = QueryContext(
            query="q",
            student_level=StudentLevel.UNDERGRADUATE,
            doc_type=DocType.NOTICE,
            college="水利学院",
        )
        assert RetrievalFilter.build_filter(ctx) == {
            "student_level": "undergraduate",
            "doc_type": "notice",
            "college": "水利学院",
        }

    def test_build_filter_empty(self):
        assert RetrievalFilter.build_filter(QueryContext(query="q")) == {}

    def test_build_metadata_full(self):
        meta = RetrievalFilter.build_metadata(
            "documents/水利学院/研究生/培养方案.md",
            content="本专业培养人工智能方向人才",
        )
        assert meta["student_level"] == "graduate"
        assert meta["doc_type"] == "training_plan"
        assert meta["college"] == "水利学院"
        assert meta["major"] == "人工智能"

    def test_build_metadata_doc_types(self):
        assert RetrievalFilter.build_metadata("奖学金办法.pdf")["doc_type"] == "scholarship"
        assert RetrievalFilter.build_metadata("2024招生通知.pdf")["doc_type"] == "notice"
        assert RetrievalFilter.build_metadata("学生手册.pdf")["doc_type"] == "student_handbook"

    def test_build_metadata_default_level_all(self):
        meta = RetrievalFilter.build_metadata("files/普通文件.pdf")
        assert meta["student_level"] == "all"
        assert "doc_type" not in meta

    def test_build_metadata_no_content_no_major(self):
        meta = RetrievalFilter.build_metadata("files/普通文件.pdf")
        assert "major" not in meta


class TestGetUserProfile:
    def test_default_profile(self):
        p = get_user_profile("u-abc")
        assert p.user_id == "u-abc"
        assert p.role == UserRole.STUDENT
