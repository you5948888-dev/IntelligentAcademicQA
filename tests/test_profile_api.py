"""app/api/profile_api.py 用户画像API确定性单测。

profiles_db 为模块级内存字典，测试用 fixture 替换为全新字典保证隔离。
"""

import asyncio

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.api import profile_api
from app.api.profile_api import (
    CreateProfileRequest,
    UpdateProfileRequest,
)
from app.middleware.exception_handler import register_exception_handlers
from app.models.user_profile import StudentLevel, StudentYear, UserProfile


@pytest.fixture
def fresh_db(monkeypatch):
    """每次测试使用全新的 profiles_db。"""
    db: dict = {}
    monkeypatch.setattr(profile_api, "profiles_db", db)
    return db


def run(coro):
    return asyncio.run(coro)


class TestCreateProfile:
    def test_create_student(self, fresh_db):
        result = run(profile_api.create_profile(CreateProfileRequest(user_id="u1")))
        assert result["status"] == "success"
        data = result["data"]
        assert data["user_id"] == "u1"
        assert data["role"] == "student"
        assert data["student_level"] is None
        assert data["college"] is None
        assert "u1" in fresh_db

    def test_create_with_student_level(self, fresh_db):
        request = CreateProfileRequest(
            user_id="u2",
            role="student",
            student_level="undergraduate",
            student_year="3",
            college="计算机学院",
            major="人工智能",
            enrollment_year=2024,
        )
        result = run(profile_api.create_profile(request))
        data = result["data"]
        assert data["student_level"] == "undergraduate"
        assert data["college"] == "计算机学院"
        assert data["major"] == "人工智能"
        stored: UserProfile = fresh_db["u2"]
        assert stored.enrollment_year == 2024
        assert stored.student_year == StudentYear.YEAR_3

    def test_invalid_role_is_generic_500_without_leak(self, fresh_db):
        # 非法枚举值由 create_profile 内部捕获后统一包装，响应不得外泄内部细节。
        app = FastAPI()
        register_exception_handlers(app)
        app.include_router(profile_api.router)
        client = TestClient(app, raise_server_exceptions=False)

        resp = client.post("/api/profile", json={"user_id": "u3", "role": "invalid"})

        assert resp.status_code == 500
        assert "UserRole" not in resp.text
        assert resp.json()["message"] == "系统内部错误"

    def test_internal_error_is_generic(self, fresh_db, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError("内部细节 /opt/secret/model")

        monkeypatch.setattr(profile_api, "UserProfile", boom)

        app = FastAPI()
        register_exception_handlers(app)
        app.include_router(profile_api.router)
        client = TestClient(app, raise_server_exceptions=False)

        resp = client.post("/api/profile", json={"user_id": "u4"})

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"


class TestGetProfile:
    def test_existing(self, fresh_db):
        fresh_db["u1"] = UserProfile(
            user_id="u1",
            student_level=StudentLevel.UNDERGRADUATE,
            college="计算机学院",
            major="人工智能",
        )
        result = run(profile_api.get_profile("u1"))
        data = result["data"]
        assert data["student_level"] == "undergraduate"
        assert data["college"] == "计算机学院"
        assert data["major"] == "人工智能"

    def test_missing_returns_default(self, fresh_db):
        result = run(profile_api.get_profile("nobody"))
        data = result["data"]
        assert data["user_id"] == "nobody"
        assert data["role"] == "student"
        assert data["student_level"] is None


class TestUpdateProfile:
    def test_update_fields(self, fresh_db):
        fresh_db["u1"] = UserProfile(user_id="u1")
        request = UpdateProfileRequest(
            student_level="graduate",
            major="软件工程",
            gpa=3.5,
            completed_credits=120,
        )
        result = run(profile_api.update_profile("u1", request))
        assert result["status"] == "success"
        profile = fresh_db["u1"]
        assert profile.student_level == StudentLevel.GRADUATE
        assert profile.major == "软件工程"
        assert profile.gpa == 3.5
        assert profile.completed_credits == 120

    def test_update_student_year(self, fresh_db):
        fresh_db["u1"] = UserProfile(user_id="u1")
        result = run(profile_api.update_profile("u1", UpdateProfileRequest(student_year="4")))
        assert result["status"] == "success"
        assert fresh_db["u1"].student_year == StudentYear.YEAR_4

    def test_partial_update(self, fresh_db):
        fresh_db["u1"] = UserProfile(user_id="u1")
        run(profile_api.update_profile("u1", UpdateProfileRequest(college="水利学院")))
        assert fresh_db["u1"].college == "水利学院"
        assert fresh_db["u1"].student_level is None

    def test_missing_user_404(self, fresh_db):
        with pytest.raises(HTTPException) as exc_info:
            run(profile_api.update_profile("nobody", UpdateProfileRequest()))
        assert exc_info.value.status_code == 404


class TestGetUserContext:
    def test_with_profile_and_comparison(self, fresh_db):
        fresh_db["u1"] = UserProfile(
            user_id="u1",
            student_level=StudentLevel.UNDERGRADUATE,
            college="计算机学院",
            major="人工智能",
        )
        result = run(profile_api.get_user_context("u1", "对比人工智能与软件工程的区别"))
        data = result["data"]
        assert data["scenario"] == "comparison"
        assert data["user_profile"]["college"] == "计算机学院"

    def test_process_inquiry(self, fresh_db):
        result = run(profile_api.get_user_context("nobody", "奖学金如何申请"))
        data = result["data"]
        assert data["scenario"] == "process_inquiry"
        assert data["user_profile"] is None


class TestGetAllOptions:
    def test_structure(self):
        result = run(profile_api.get_all_options())
        data = result["data"]
        assert "student" in data["roles"]
        assert "undergraduate" in data["student_levels"]
        assert "1" in data["student_years"]
        assert "计算机学院" in data["colleges"]
        assert "人工智能" in data["majors"]
