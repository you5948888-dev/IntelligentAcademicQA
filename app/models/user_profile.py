"""
用户画像和文档分类数据模型

设计原则：
1. 用户分层：支持多角色、多属性
2. 文档分类：支持多维度标签
3. 场景识别：自动识别查询场景
4. 个性化：基于用户画像定制回答
"""

from enum import Enum
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime


# ============================================================
# 用户角色定义
# ============================================================

class UserRole(str, Enum):
    """用户角色"""
    STUDENT = "student"              # 学生
    TEACHER = "teacher"              # 教师
    COUNSELOR = "counselor"          # 辅导员
    ADMIN = "admin"                  # 管理员
    PARENT = "parent"                # 家长
    PROSPECTIVE = "prospective"      # 潜在考生
    ALUMNI = "alumni"                # 校友


class StudentLevel(str, Enum):
    """学生层次"""
    UNDERGRADUATE = "undergraduate"  # 本科
    GRADUATE = "graduate"            # 硕士研究生
    DOCTORAL = "doctoral"            # 博士研究生
    COLLEGE_UPGRADE = "college_upgrade"  # 专升本
    INTERNATIONAL = "international"  # 留学生
    CONTINUING = "continuing"        # 继续教育


class StudentYear(str, Enum):
    """学生年级"""
    YEAR_1 = "1"
    YEAR_2 = "2"
    YEAR_3 = "3"
    YEAR_4 = "4"
    YEAR_5 = "5"  # 五年制


# ============================================================
# 用户画像
# ============================================================

@dataclass
class UserProfile:
    """用户画像"""
    user_id: str
    role: UserRole = UserRole.STUDENT
    
    # 学生属性
    student_level: Optional[StudentLevel] = None
    student_year: Optional[StudentYear] = None
    college: Optional[str] = None        # 学院
    major: Optional[str] = None          # 专业
    enrollment_year: Optional[int] = None  # 入学年份
    
    # 学业信息
    gpa: Optional[float] = None
    completed_credits: Optional[int] = None
    required_credits: Optional[int] = None
    
    # 偏好
    preferred_language: str = "zh"
    interaction_style: str = "detailed"  # detailed/brief
    
    # 历史
    query_history: List[str] = field(default_factory=list)
    feedback_history: List[Dict] = field(default_factory=list)
    
    @property
    def remaining_credits(self) -> Optional[int]:
        """剩余学分"""
        if self.required_credits and self.completed_credits:
            return self.required_credits - self.completed_credits
        return None
    
    @property
    def study_progress(self) -> Optional[float]:
        """学习进度"""
        if self.required_credits and self.completed_credits:
            return self.completed_credits / self.required_credits
        return None


# ============================================================
# 文档分类体系
# ============================================================

class DocCategory(str, Enum):
    """文档大类"""
    TEACHING = "teaching"        # 教学类
    MANAGEMENT = "management"    # 管理类
    SERVICE = "service"          # 服务类
    NEWS = "news"                # 动态类


class DocType(str, Enum):
    """文档类型"""
    # 教学类
    TRAINING_PLAN = "training_plan"      # 培养方案
    COURSE_OUTLINE = "course_outline"    # 教学大纲
    COURSE_INTRO = "course_intro"        # 课程介绍
    LAB_GUIDE = "lab_guide"             # 实验指导
    THESIS_REQUIREMENT = "thesis_req"    # 毕业设计要求
    
    # 管理类
    STUDENT_HANDBOOK = "student_handbook"  # 学生手册
    REGULATION = "regulation"            # 规章制度
    PROCESS_GUIDE = "process_guide"      # 办事指南
    ACADEMIC_MANAGEMENT = "academic_mgmt"  # 学籍管理
    
    # 服务类
    SCHOLARSHIP = "scholarship"          # 奖助学金
    EMPLOYMENT = "employment"            # 就业指南
    COUNSELING = "counseling"            # 心理咨询
    INTERNATIONAL = "international"      # 国际交流
    INNOVATION = "innovation"            # 创新创业
    
    # 动态类
    NOTICE = "notice"                    # 通知公告
    LECTURE = "lecture"                  # 学术讲座
    COMPETITION = "competition"          # 竞赛信息
    RECRUITMENT = "recruitment"          # 招聘信息


# 文档类型配置
DOC_TYPE_CONFIG = {
    DocType.TRAINING_PLAN: {
        "name": "培养方案",
        "category": DocCategory.TEACHING,
        "keywords": ["培养方案", "培养计划", "教学计划", "课程设置", "学分要求"],
        "applicable_levels": [StudentLevel.UNDERGRADUATE, StudentLevel.GRADUATE, StudentLevel.DOCTORAL],
    },
    DocType.STUDENT_HANDBOOK: {
        "name": "学生手册",
        "category": DocCategory.MANAGEMENT,
        "keywords": ["学生手册", "规章制度", "管理办法"],
        "applicable_levels": None,  # 适用于所有
    },
    DocType.SCHOLARSHIP: {
        "name": "奖助学金",
        "category": DocCategory.SERVICE,
        "keywords": ["奖学金", "助学金", "奖励", "资助"],
        "applicable_levels": None,
    },
    DocType.PROCESS_GUIDE: {
        "name": "办事指南",
        "category": DocCategory.MANAGEMENT,
        "keywords": ["流程", "办理", "申请", "如何", "怎么"],
        "applicable_levels": None,
    },
}


# ============================================================
# 查询场景定义
# ============================================================

class QueryScenario(str, Enum):
    """查询场景"""
    SIMPLE_FACT = "simple_fact"              # 简单事实查询
    COMPARISON = "comparison"                # 对比查询
    PROCESS_INQUIRY = "process_inquiry"      # 流程咨询
    PERSONALIZED = "personalized"            # 个性化查询
    DECISION_SUPPORT = "decision_support"    # 决策支持
    MULTI_TURN = "multi_turn"               # 多轮对话
    CROSS_DOMAIN = "cross_domain"           # 跨领域查询


@dataclass
class QueryContext:
    """查询上下文"""
    query: str
    user_profile: Optional[UserProfile] = None
    
    # 识别结果
    student_level: Optional[StudentLevel] = None
    doc_type: Optional[DocType] = None
    scenario: Optional[QueryScenario] = None
    college: Optional[str] = None
    major: Optional[str] = None
    
    # 对话历史
    conversation_history: List[Dict] = field(default_factory=list)
    
    def to_filter(self) -> Dict[str, Any]:
        """转换为检索过滤条件"""
        filters = {}
        
        if self.student_level:
            filters["student_level"] = self.student_level.value
        
        if self.doc_type:
            filters["doc_type"] = self.doc_type.value
        
        if self.college:
            filters["college"] = self.college
        
        if self.major:
            filters["major"] = self.major
        
        return filters


# ============================================================
# 智能场景识别
# ============================================================

class ScenarioDetector:
    """场景检测器"""
    
    # 场景关键词
    SCENARIO_KEYWORDS = {
        QueryScenario.COMPARISON: ["对比", "区别", "不同", "差异", "比较", "哪个好"],
        QueryScenario.PROCESS_INQUIRY: ["如何", "怎么", "流程", "步骤", "申请", "办理"],
        QueryScenario.PERSONALIZED: ["我", "我的", "自己", "个人"],
        QueryScenario.DECISION_SUPPORT: ["建议", "推荐", "应该", "选择", "哪个适合"],
    }
    
    @classmethod
    def detect_scenario(cls, query: str, user_profile: Optional[UserProfile] = None) -> QueryScenario:
        """检测查询场景"""
        # 1. 基于关键词
        for scenario, keywords in cls.SCENARIO_KEYWORDS.items():
            for keyword in keywords:
                if keyword in query:
                    return scenario
        
        # 2. 基于用户上下文
        if user_profile and any([user_profile.student_level, user_profile.major]):
            return QueryScenario.PERSONALIZED
        
        # 3. 默认简单查询
        return QueryScenario.SIMPLE_FACT
    
    @classmethod
    def detect_student_level(cls, query: str) -> Optional[StudentLevel]:
        """检测学生层次"""
        level_keywords = {
            StudentLevel.DOCTORAL: ["博士", "博士生", "博一", "博二", "博三"],
            StudentLevel.GRADUATE: ["研究生", "硕士", "研一", "研二", "研三", "导师"],
            StudentLevel.COLLEGE_UPGRADE: ["专升本", "专科", "升本"],
            StudentLevel.UNDERGRADUATE: ["本科", "本科生", "大一", "大二", "大三", "大四"],
        }
        
        for level, keywords in level_keywords.items():
            for keyword in keywords:
                if keyword in query:
                    return level
        
        return None
    
    @classmethod
    def detect_doc_type(cls, query: str) -> Optional[DocType]:
        """检测文档类型"""
        for doc_type, config in DOC_TYPE_CONFIG.items():
            for keyword in config["keywords"]:
                if keyword in query:
                    return doc_type
        return None
    
    @classmethod
    def analyze_query(cls, query: str, user_profile: Optional[UserProfile] = None) -> QueryContext:
        """全面分析查询"""
        return QueryContext(
            query=query,
            user_profile=user_profile,
            student_level=cls.detect_student_level(query),
            doc_type=cls.detect_doc_type(query),
            scenario=cls.detect_scenario(query, user_profile),
        )


# ============================================================
# 检索过滤器
# ============================================================

class RetrievalFilter:
    """检索过滤器"""
    
    @staticmethod
    def build_filter(context: QueryContext) -> Dict[str, Any]:
        """构建检索过滤条件"""
        filters = {}
        
        # 学生层次过滤
        if context.student_level:
            filters["student_level"] = context.student_level.value
        
        # 文档类型过滤
        if context.doc_type:
            filters["doc_type"] = context.doc_type.value
        
        # 学院过滤
        if context.college:
            filters["college"] = context.college
        
        # 专业过滤
        if context.major:
            filters["major"] = context.major
        
        return filters
    
    @staticmethod
    def build_metadata(file_path: str, content: str = "") -> Dict[str, Any]:
        """构建文档元数据"""
        metadata = {}
        
        # 学生层次
        if "undergraduate" in file_path or "本科" in file_path:
            metadata["student_level"] = "undergraduate"
        elif "graduate" in file_path or "研究生" in file_path:
            metadata["student_level"] = "graduate"
        elif "doctoral" in file_path or "博士" in file_path:
            metadata["student_level"] = "doctoral"
        elif "college_upgrade" in file_path or "专升本" in file_path:
            metadata["student_level"] = "college_upgrade"
        else:
            metadata["student_level"] = "all"
        
        # 文档类型
        if "培养方案" in file_path:
            metadata["doc_type"] = "training_plan"
        elif "学生手册" in file_path:
            metadata["doc_type"] = "student_handbook"
        elif "奖学金" in file_path or "奖助" in file_path:
            metadata["doc_type"] = "scholarship"
        elif "通知" in file_path:
            metadata["doc_type"] = "notice"
        
        # 学院
        colleges = ["水利学院", "计算机学院", "信息工程学院", "电气工程学院"]
        for college in colleges:
            if college in file_path:
                metadata["college"] = college
                break
        
        # 专业（从内容提取）
        if content:
            majors = ["人工智能", "计算机科学", "软件工程", "数据科学"]
            for major in majors:
                if major in content:
                    metadata["major"] = major
                    break
        
        return metadata


# 便捷函数
def get_user_profile(user_id: str) -> UserProfile:
    """获取用户画像（示例）"""
    # 实际应从数据库获取
    return UserProfile(user_id=user_id)


def analyze_query_with_profile(query: str, user_id: Optional[str] = None) -> QueryContext:
    """带用户画像的查询分析"""
    user_profile = get_user_profile(user_id) if user_id else None
    return ScenarioDetector.analyze_query(query, user_profile)
