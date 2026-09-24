"""app/api/scanner_api.py 知识库扫描API确定性单测。

scan_knowledge_base 与 get_scanner 用桩注入。
"""

import asyncio

import pytest
from fastapi import HTTPException

from app.api import scanner_api


def run(coro):
    return asyncio.run(coro)


class FakeScanner:
    """扫描器桩。"""

    def __init__(self, status):
        self.status = status

    def get_scan_status(self):
        return self.status


class TestScan:
    def test_success(self, monkeypatch):
        result_dict = {"total_files": 3, "new_files": 2, "success": 2, "failed": 0, "skipped": 1}
        monkeypatch.setattr(scanner_api, "scan_knowledge_base", lambda: result_dict)
        result = run(scanner_api.scan())
        assert result["status"] == "success"
        assert result["data"] == result_dict

    def test_failure_500(self, monkeypatch):
        def boom():
            raise RuntimeError("索引失败")

        monkeypatch.setattr(scanner_api, "scan_knowledge_base", boom)
        with pytest.raises(HTTPException) as exc_info:
            run(scanner_api.scan())
        assert exc_info.value.status_code == 500
        assert "索引失败" in str(exc_info.value.detail)


class TestGetScanStatus:
    def test_success(self, monkeypatch):
        status = {"scan_dir": "knowledge_base", "last_scan": "2026-01-01", "total_files": 5}
        monkeypatch.setattr(scanner_api, "get_scanner", lambda: FakeScanner(status))
        result = run(scanner_api.get_scan_status())
        assert result["status"] == "success"
        assert result["data"] == status

    def test_failure_500(self, monkeypatch):
        def boom():
            raise RuntimeError("状态获取失败")

        monkeypatch.setattr(scanner_api, "get_scanner", boom)
        with pytest.raises(HTTPException) as exc_info:
            run(scanner_api.get_scan_status())
        assert exc_info.value.status_code == 500
