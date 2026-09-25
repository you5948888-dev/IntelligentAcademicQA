"""
用户画像API

提供用户画像管理接口
"""

from typing import Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..core import ExceptionFactory, get_logger
from ..models.user_profile import (
    ScenarioDetector,
    StudentLevel,
    StudentYear,
    UserProfile,
    UserRole,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/api/profile", tags=["用户画像"])


class CreateProfileRequest(BaseModel):
    """创建用户画像请求"""

    user_id: str = Field(..., description="用户ID")
    role: str = Field("student", description="用户角色")
    student_level: str | None = Field(None, description="学生层次")
    student_year: str | None = Field(None, description="学生年级")
    college: str | None = Field(None, description="学院")
    major: str | None = Field(None, description="专业")
    enrollment_year: int | None = Field(None, description="入学年份")


class UpdateProfileRequest(BaseModel):
    """更新用户画像请求"""

    student_level: str | None = None
    student_year: str | None = None
    college: str | None = None
    major: str | None = None
    gpa: float | None = None
    completed_credits: int | None = None


# 模拟数据库
profiles_db: Dict[str, UserProfile] = {}


@router.post("", summary="创建用户画像")
async def create_profile(request: CreateProfileRequest):
    """创建用户画像"""
    try:
        profile = UserProfile(
            user_id=request.user_id,
            role=UserRole(request.role),
            student_level=StudentLevel(request.student_level) if request.student_level else None,
            student_year=StudentYear(request.student_year) if request.student_year else None,
            college=request.college,
            major=request.major,
            enrollment_year=request.enrollment_year,
        )

        profiles_db[request.user_id] = profile

        return {
            "status": "success",
            "data": {
                "user_id": profile.user_id,
                "role": profile.role.value,
                "student_level": profile.student_level.value if profile.student_level else None,
                "college": profile.college,
                "major": profile.major,
            },
        }
    except Exception as e:
        logger.exception(f"创建用户画像失败: {e}")
        raise ExceptionFactory.wrap_exception(e) from e


@router.get("/{user_id}", summary="获取用户画像")
async def get_profile(user_id: str):
    """获取用户画像"""
    profile = profiles_db.get(user_id)
    if not profile:
        # 返回默认画像
        profile = UserProfile(user_id=user_id)

    return {
        "status": "success",
        "data": {
            "user_id": profile.user_id,
            "role": profile.role.value,
            "student_level": profile.student_level.value if profile.student_level else None,
            "student_year": profile.student_year.value if profile.student_year else None,
            "college": profile.college,
            "major": profile.major,
            "gpa": profile.gpa,
            "completed_credits": profile.completed_credits,
            "required_credits": profile.required_credits,
            "remaining_credits": profile.remaining_credits,
            "study_progress": profile.study_progress,
        },
    }


@router.put("/{user_id}", summary="更新用户画像")
async def update_profile(user_id: str, request: UpdateProfileRequest):
    """更新用户画像"""
    profile = profiles_db.get(user_id)
    if not profile:
        raise HTTPException(status_code=404, detail="用户不存在")

    if request.student_level:
        profile.student_level = StudentLevel(request.student_level)
    if request.student_year:
        profile.student_year = StudentYear(request.student_year)
    if request.college:
        profile.college = request.college
    if request.major:
        profile.major = request.major
    if request.gpa is not None:
        profile.gpa = request.gpa
    if request.completed_credits is not None:
        profile.completed_credits = request.completed_credits

    return {
        "status": "success",
        "message": "用户画像更新成功",
    }


@router.get("/{user_id}/context", summary="获取用户查询上下文")
async def get_user_context(user_id: str, query: str):
    """获取用户查询上下文"""
    profile = profiles_db.get(user_id)

    context = ScenarioDetector.analyze_query(query, profile)

    return {
        "status": "success",
        "data": {
            "query": query,
            "scenario": context.scenario.value if context.scenario else None,
            "student_level": context.student_level.value if context.student_level else None,
            "doc_type": context.doc_type.value if context.doc_type else None,
            "user_profile": {
                "student_level": profile.student_level.value
                if profile and profile.student_level
                else None,
                "college": profile.college if profile else None,
                "major": profile.major if profile else None,
            }
            if profile
            else None,
        },
    }


@router.get("/options/all", summary="获取所有选项")
async def get_all_options():
    """获取所有配置选项"""
    return {
        "status": "success",
        "data": {
            "roles": [r.value for r in UserRole],
            "student_levels": [lv.value for lv in StudentLevel],
            "student_years": [y.value for y in StudentYear],
            "colleges": [
                "水利学院",
                "计算机学院",
                "信息工程学院",
                "电气工程学院",
                "土木与交通学院",
                "机械学院",
                "环境与市政工程学院",
                "管理与经济学院",
                "数学与统计学院",
                "外国语学院",
                "法学院",
                "艺术学院",
                "建筑学院",
                "材料学院",
            ],
            "majors": [
                "人工智能",
                "计算机科学与技术",
                "软件工程",
                "数据科学",
                "信息安全",
                "网络工程",
                "物联网工程",
                "水利水电工程",
                "水文与水资源工程",
            ],
        },
    }
