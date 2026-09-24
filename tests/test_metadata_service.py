"""app/services/metadata_service.py 元数据推断确定性单测。"""

import pytest

from app.services.metadata_service import (
    extract_college,
    extract_major,
    extract_metadata,
)


class TestExtractMajor:
    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            ("人工智能专业培养方案.pdf", "人工智能"),
            ("环境工程专业培养方案-最终定稿09-01.pdf", "环境工程"),
            ("能源与动力工程（水动、热动）专业培养方案.pdf", "能源与动力工程（水动、热动）"),
            ("电气工程及其自动化培养方案.pdf", "电气工程及其自动化"),
            ("数据科学与大数据技术专业培养计划.docx", "数据科学与大数据技术"),
            # 真实语料：括号里的「专升本/卓越班」是办学形式，不是专业名的一部分
            ("人工智能专业（专升本)培养方案.pdf", "人工智能"),
            ("通信工程专业（专升本）培养方案.pdf", "通信工程"),
            ("地质工程专业（卓越班）培养方案 .pdf", "地质工程"),
        ],
    )
    def test_major_from_training_plan(self, filename, expected):
        assert extract_major(filename) == expected

    @pytest.mark.parametrize(
        "filename",
        [
            "学生手册.pdf",
            "关于选课的通知.pdf",
            "培养方案.pdf",  # 没有专业名，不猜
            "（定稿）专业培养方案.pdf",  # 前缀是修饰语而非专业名
            "计算机学院研究生培养方案.md",  # 学院层面文档，不猜专业
            "a.txt",
        ],
    )
    def test_returns_none_when_not_inferable(self, filename):
        assert extract_major(filename) is None


class TestExtractCollege:
    def test_prefers_top_level_directory(self):
        assert extract_college(directory="水利学院") == "水利学院"

    def test_uses_first_level_of_nested_directory(self):
        assert extract_college(directory="水利学院/水利水电工程") == "水利学院"

    def test_finds_college_segment_when_not_top_level(self):
        # 真实语料：graduate/计算机学院/培养方案/计算机学院研究生培养方案.md
        assert extract_college(directory="graduate/计算机学院/培养方案") == "计算机学院"

    def test_ignores_non_college_directories(self):
        # uploads 只是存放位置，不代表学院；此时退回关键词匹配
        assert extract_college(directory="uploads", filename="水利学院通知.pdf") == "水利学院"
        assert extract_college(directory="uploads", filename="任意.pdf") is None

    def test_ignores_track_directories(self):
        # 专升本/卓越班 是办学形式，不能当成学院名
        assert (
            extract_college(filename="人工智能专业（专升本)培养方案.pdf", directory="专升本")
            is None
        )
        assert (
            extract_college(filename="地质工程专业（卓越班）培养方案.pdf", directory="卓越班")
            is None
        )

    def test_falls_back_to_filename_keywords(self):
        assert extract_college(filename="计算机学院学生手册.pdf") == "计算机学院"

    def test_returns_none_without_clue(self):
        assert extract_college(filename="通用文件.txt") is None


class TestExtractMetadata:
    def test_full_detection_from_knowledge_base_path(self):
        assert extract_metadata(
            filename="人工智能专业培养方案.pdf",
            path_str="knowledge_base/计算机学院/人工智能专业培养方案.pdf",
            directory="计算机学院",
        ) == {
            "doc_type": "training_plan",
            "student_level": "all",
            "college": "计算机学院",
            "major": "人工智能",
        }

    def test_student_level_from_filename(self):
        meta = extract_metadata(filename="研究生手册.docx", directory="common")
        assert meta["doc_type"] == "student_handbook"
        assert meta["student_level"] == "graduate"
        assert meta["college"] is None

    def test_text_can_supply_doc_type(self):
        meta = extract_metadata(filename="任意.txt", text="本文为研究生培养方案")
        assert meta["doc_type"] == "training_plan"
        assert meta["student_level"] == "graduate"

    def test_defaults(self):
        assert extract_metadata(filename="通用文件.txt") == {
            "doc_type": "other",
            "student_level": "all",
            "college": None,
            "major": None,
        }
