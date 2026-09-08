"""学生类型/文档分类模块的确定性单测（纯关键词规则）。"""

from app.classification import (
    DocType,
    DocumentClassifier,
    QueryContext,
    StudentType,
    StudentTypeDetector,
    analyze_query,
    detect_doc_type,
    detect_student_type,
    get_doc_metadata,
)


class TestEnums:
    def test_student_type_values(self):
        assert StudentType.UNDERGRADUATE.value == "undergraduate"
        assert StudentType.COLLEGE_UPGRADE.value == "college_upgrade"

    def test_doc_type_values(self):
        assert DocType.TRAINING_PLAN.value == "training_plan"
        assert DocType.OTHER.value == "other"


class TestStudentTypeDetector:
    @staticmethod
    def test_detect_undergraduate():
        assert StudentTypeDetector.detect("大二的课程要求") is StudentType.UNDERGRADUATE

    @staticmethod
    def test_detect_graduate():
        assert StudentTypeDetector.detect("我是一名硕士生") is StudentType.GRADUATE

    @staticmethod
    def test_detect_doctoral():
        assert StudentTypeDetector.detect("博士答辩流程") is StudentType.DOCTORAL

    @staticmethod
    def test_detect_college_upgrade():
        assert StudentTypeDetector.detect("专升本的培养方案") is StudentType.COLLEGE_UPGRADE

    @staticmethod
    def test_detect_none():
        assert StudentTypeDetector.detect("你好") is None

    @staticmethod
    def test_detect_doc_type_training_plan():
        assert StudentTypeDetector.detect_doc_type("培养方案内容") is DocType.TRAINING_PLAN

    @staticmethod
    def test_detect_doc_type_student_handbook():
        assert StudentTypeDetector.detect_doc_type("学生手册规定") is DocType.STUDENT_HANDBOOK

    @staticmethod
    def test_detect_doc_type_notice():
        assert StudentTypeDetector.detect_doc_type("考试安排通知") is DocType.NOTICE

    @staticmethod
    def test_detect_doc_type_none():
        assert StudentTypeDetector.detect_doc_type("随便") is None

    @staticmethod
    def test_detect_college():
        assert StudentTypeDetector.detect_college("水利学院的") == "水利学院"
        assert StudentTypeDetector.detect_college("无关") is None

    @staticmethod
    def test_analyze_query():
        ctx = StudentTypeDetector.analyze_query("我是水利学院的研究生，培养方案")
        assert isinstance(ctx, QueryContext)
        assert ctx.student_type is StudentType.GRADUATE
        assert ctx.doc_type is DocType.TRAINING_PLAN
        assert ctx.college == "水利学院"


class TestDocumentClassifier:
    @staticmethod
    def test_classify_student_type_graduate():
        c = DocumentClassifier.classify_by_path("/graduate/培养方案.pdf")
        assert c["student_type"] == "graduate"

    @staticmethod
    def test_classify_student_type_common():
        c = DocumentClassifier.classify_by_path("/common/培养方案.pdf")
        assert c["student_type"] == "all"

    @staticmethod
    def test_classify_default_undergraduate():
        c = DocumentClassifier.classify_by_path("/随机/文件.pdf")
        assert c["student_type"] == "undergraduate"

    @staticmethod
    def test_classify_doc_type_handbook():
        c = DocumentClassifier.classify_by_path("/学生手册.pdf")
        assert c["doc_type"] == "student_handbook"

    @staticmethod
    def test_classify_doc_type_other():
        c = DocumentClassifier.classify_by_path("/readme.txt")
        assert c["doc_type"] == "other"

    @staticmethod
    def test_classify_college():
        c = DocumentClassifier.classify_by_path("/计算机学院/课程大纲.docx")
        assert c["college"] == "计算机学院"
        assert c["doc_type"] == "course_outline"

    @staticmethod
    def test_get_metadata_with_content():
        m = DocumentClassifier.get_metadata("x.txt", "2026 人工智能课程")
        assert m["major"] == "人工智能"
        assert m["year"] == "2026"

    @staticmethod
    def test_get_metadata_without_content():
        m = DocumentClassifier.get_metadata("x.txt")
        assert "major" not in m and "year" not in m


class TestConvenience:
    @staticmethod
    def test_detect_student_type():
        assert detect_student_type("博士学习") is StudentType.DOCTORAL

    @staticmethod
    def test_detect_doc_type():
        assert detect_doc_type("教学大纲") is DocType.COURSE_OUTLINE

    @staticmethod
    def test_analyze_query_helper():
        ctx = analyze_query("本科 培养方案")
        assert ctx.student_type is StudentType.UNDERGRADUATE
        assert ctx.doc_type is DocType.TRAINING_PLAN

    @staticmethod
    def test_get_doc_metadata_helper():
        assert get_doc_metadata("/研究生/学生手册.pdf", "内容")["student_type"] == "graduate"
