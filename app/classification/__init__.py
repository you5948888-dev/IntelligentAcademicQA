"""学生类型和文档分类模块。

支持：
- 学生类型识别
- 文档分类
- 智能检索过滤
"""

from enum import Enum
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


class StudentType(str, Enum):
    """学生类型"""
    UNDERGRADUATE = "undergraduate"      # 本科生
    GRADUATE = "graduate"                # 研究生
    DOCTORAL = "doctoral"                # 博士生
    COLLEGE_UPGRADE = "college_upgrade"  # 专升本
    ALL = "all"                          # 全部


class DocType(str, Enum):
    """文档类型"""
    TRAINING_PLAN = "training_plan"      # 培养方案
    STUDENT_HANDBOOK = "student_handbook"  # 学生手册
    COURSE_OUTLINE = "course_outline"    # 课程大纲
    NOTICE = "notice"                    # 通知公告
    POLICY = "policy"                    # 规章制度
    OTHER = "other"                      # 其他


# 学生类型配置
STUDENT_TYPE_CONFIG = {
    StudentType.UNDERGRADUATE: {
        "name": "本科生",
        "description": "普通本科生",
        "keywords": ["本科", "本科生", "学士", "大一", "大二", "大三", "大四"],
        "path": "undergraduate",
    },
    StudentType.GRADUATE: {
        "name": "研究生",
        "description": "硕士研究生",
        "keywords": ["研究生", "硕士", "研一", "研二", "研三", "导师", "论文"],
        "path": "graduate",
    },
    StudentType.DOCTORAL: {
        "name": "博士生",
        "description": "博士研究生",
        "keywords": ["博士", "博士生", "博一", "博二", "博三"],
        "path": "doctoral",
    },
    StudentType.COLLEGE_UPGRADE: {
        "name": "专升本",
        "description": "专科升本科",
        "keywords": ["专升本", "专科", "升本"],
        "path": "college_upgrade",
    },
}

# 文档类型配置
DOC_TYPE_CONFIG = {
    DocType.TRAINING_PLAN: {
        "name": "培养方案",
        "keywords": ["培养方案", "培养计划", "教学计划", "课程设置"],
    },
    DocType.STUDENT_HANDBOOK: {
        "name": "学生手册",
        "keywords": ["学生手册", "规章制度", "管理办法"],
    },
    DocType.COURSE_OUTLINE: {
        "name": "课程大纲",
        "keywords": ["课程大纲", "教学大纲", "课程介绍"],
    },
    DocType.NOTICE: {
        "name": "通知公告",
        "keywords": ["通知", "公告", "安排"],
    },
}


@dataclass
class QueryContext:
    """查询上下文"""
    student_type: Optional[StudentType] = None
    doc_type: Optional[DocType] = None
    college: Optional[str] = None
    major: Optional[str] = None
    year: Optional[str] = None


class StudentTypeDetector:
    """学生类型检测器"""
    
    @staticmethod
    def detect(query: str) -> Optional[StudentType]:
        """从问题中检测学生类型"""
        query_lower = query.lower()
        
        for student_type in [StudentType.DOCTORAL, StudentType.GRADUATE, 
                           StudentType.COLLEGE_UPGRADE, StudentType.UNDERGRADUATE]:
            config = STUDENT_TYPE_CONFIG[student_type]
            for keyword in config["keywords"]:
                if keyword in query_lower:
                    return student_type
        
        return None
    
    @staticmethod
    def detect_doc_type(query: str) -> Optional[DocType]:
        """从问题中检测文档类型"""
        query_lower = query.lower()
        
        for doc_type, config in DOC_TYPE_CONFIG.items():
            for keyword in config["keywords"]:
                if keyword in query_lower:
                    return doc_type
        
        return None
    
    @staticmethod
    def detect_college(query: str) -> Optional[str]:
        """从问题中检测学院"""
        colleges = [
            "水利学院", "计算机学院", "信息工程学院", "电气工程学院",
            "土木与交通学院", "机械学院", "环境与市政工程学院",
            "管理与经济学院", "数学与统计学院", "外国语学院",
            "法学院", "艺术学院", "建筑学院", "材料学院",
        ]
        
        for college in colleges:
            if college in query:
                return college
        
        return None
    
    @classmethod
    def analyze_query(cls, query: str) -> QueryContext:
        """分析问题，提取上下文信息"""
        return QueryContext(
            student_type=cls.detect(query),
            doc_type=cls.detect_doc_type(query),
            college=cls.detect_college(query),
        )


class DocumentClassifier:
    """文档分类器"""
    
    @staticmethod
    def classify_by_path(file_path: str) -> Dict[str, Any]:
        """根据文件路径分类文档"""
        path_lower = file_path.lower()
        
        # 学生类型
        student_type = StudentType.UNDERGRADUATE
        if "graduate" in path_lower or "研究生" in path_lower:
            student_type = StudentType.GRADUATE
        elif "doctoral" in path_lower or "博士" in path_lower:
            student_type = StudentType.DOCTORAL
        elif "college_upgrade" in path_lower or "专升本" in path_lower:
            student_type = StudentType.COLLEGE_UPGRADE
        elif "common" in path_lower:
            student_type = StudentType.ALL
        
        # 文档类型
        doc_type = DocType.OTHER
        if "培养方案" in path_lower or "培养计划" in path_lower:
            doc_type = DocType.TRAINING_PLAN
        elif "学生手册" in path_lower:
            doc_type = DocType.STUDENT_HANDBOOK
        elif "课程大纲" in path_lower or "教学大纲" in path_lower:
            doc_type = DocType.COURSE_OUTLINE
        elif "通知" in path_lower or "公告" in path_lower:
            doc_type = DocType.NOTICE
        
        # 学院
        college = None
        colleges = ["水利学院", "计算机学院", "信息工程学院", "电气工程学院"]
        for c in colleges:
            if c in path_lower:
                college = c
                break
        
        return {
            "student_type": student_type.value,
            "doc_type": doc_type.value,
            "college": college,
        }
    
    @staticmethod
    def get_metadata(file_path: str, content: str = "") -> Dict[str, Any]:
        """获取文档元数据"""
        classification = DocumentClassifier.classify_by_path(file_path)
        
        if content:
            # 检测专业
            major_keywords = ["人工智能", "计算机科学", "软件工程", "数据科学"]
            for major in major_keywords:
                if major in content:
                    classification["major"] = major
                    break
            
            # 检测年份
            import re
            year_match = re.search(r"20\d{2}", content)
            if year_match:
                classification["year"] = year_match.group()
        
        return classification


# 便捷函数
def detect_student_type(query: str) -> Optional[StudentType]:
    """检测学生类型"""
    return StudentTypeDetector.detect(query)


def detect_doc_type(query: str) -> Optional[DocType]:
    """检测文档类型"""
    return StudentTypeDetector.detect_doc_type(query)


def analyze_query(query: str) -> QueryContext:
    """分析查询"""
    return StudentTypeDetector.analyze_query(query)


def get_doc_metadata(file_path: str, content: str = "") -> Dict[str, Any]:
    """获取文档元数据"""
    return DocumentClassifier.get_metadata(file_path, content)
