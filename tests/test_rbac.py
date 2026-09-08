"""RBAC 权限模块确定性单测（用 object.__new__ 构造隔离实例，避免污染全局单例）。"""

import asyncio

import pytest
from fastapi import HTTPException

from app.enterprise.rbac import Permission, RBACManager, Role


@pytest.fixture
def rbac():
    """构造一个全新 RBAC 实例（默认角色就绪，非全局单例）。"""
    manager = object.__new__(RBACManager)
    manager.__init__()
    return manager


class TestRoles:
    def test_default_roles_exist(self, rbac):
        assert {"user", "premium_user", "admin", "super_admin"} <= set(rbac.roles)

    def test_role_has_permission(self):
        role = Role(name="r", description="d", permissions={Permission.USER_READ})
        assert role.has_permission(Permission.USER_READ) is True
        assert role.has_permission(Permission.USER_WRITE) is False

    def test_get_role_missing(self, rbac):
        assert rbac.get_role("nope") is None

    def test_add_and_get_role(self, rbac):
        rbac.add_role(
            Role(name="auditor", description="审阅", permissions={Permission.EVALUATION_READ})
        )
        assert rbac.get_role("auditor").name == "auditor"


class TestRoleAssignment:
    def test_assign_role(self, rbac):
        assert rbac.assign_role("u1", "admin") is True
        assert rbac.get_user_roles("u1") == ["admin"]

    def test_assign_unknown_role_fails(self, rbac):
        assert rbac.assign_role("u1", "ghost") is False
        assert rbac.get_user_roles("u1") == ["user"]  # 缺省普通用户

    def test_assign_idempotent(self, rbac):
        rbac.assign_role("u1", "admin")
        rbac.assign_role("u1", "admin")
        assert rbac.get_user_roles("u1") == ["admin"]

    def test_remove_role(self, rbac):
        rbac.assign_role("u1", "admin")
        assert rbac.remove_role("u1", "admin") is True
        assert rbac.remove_role("u1", "admin") is False


class TestPermissions:
    def test_default_user_has_read_only(self, rbac):
        assert rbac.check_permission("nobody", Permission.CONVERSATION_READ) is True
        assert rbac.check_permission("nobody", Permission.CONVERSATION_DELETE) is False

    def test_admin_has_write(self, rbac):
        rbac.assign_role("admin_u", "admin")
        assert rbac.check_permission("admin_u", Permission.USER_WRITE) is True
        assert rbac.check_permission("admin_u", Permission.SYSTEM_ADMIN) is True

    def test_super_admin_has_all(self, rbac):
        rbac.assign_role("sa", "super_admin")
        for perm in Permission:
            assert rbac.check_permission("sa", perm) is True

    def test_permission_union_across_roles(self, rbac):
        rbac.assign_role("u", "user")
        rbac.assign_role("u", "premium_user")
        assert rbac.check_permission("u", Permission.CONVERSATION_DELETE) is True

    def test_get_all_roles_serialization(self, rbac):
        roles = rbac.get_all_roles()
        names = {role["name"] for role in roles}
        assert "admin" in names
        assert all(isinstance(role["permissions"], list) for role in roles)


class TestRequirePermissionDecorator:
    def test_requires_auth_401(self, rbac):
        @rbac.require_permission(Permission.USER_READ)
        async def handler(current_user=None):
            return "ok"

        with pytest.raises(HTTPException) as exc:
            asyncio.run(handler(current_user={}))
        assert exc.value.status_code == 401

    def test_forbidden_403(self, rbac):
        @rbac.require_permission(Permission.USER_WRITE)
        async def handler(current_user=None):
            return "ok"

        with pytest.raises(HTTPException) as exc:
            asyncio.run(handler(current_user={"id": "plain"}))
        assert exc.value.status_code == 403

    def test_allowed_returns(self, rbac):
        rbac.assign_role("admin_u", "admin")

        @rbac.require_permission(Permission.USER_WRITE)
        async def handler(current_user=None):
            return "ok"

        assert asyncio.run(handler(current_user={"id": "admin_u"})) == "ok"
