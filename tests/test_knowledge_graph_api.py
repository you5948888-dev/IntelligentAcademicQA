"""app/api/knowledge_graph_api.py 知识图谱API确定性单测。

图谱服务用桩注入：不读数据库、不构建真实图谱。
"""

import asyncio

import pytest

from app.api import knowledge_graph_api
from app.services import knowledge_graph_service

OVERVIEW = {
    "node_counts": {"major": 1},
    "relation_counts": {"belongs_to": 1},
    "total_nodes": 1,
    "total_relations": 1,
}


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def service(monkeypatch):
    """替换 KnowledgeGraphService 的全部查询入口，记录调用参数。"""
    calls = {}

    def stub(name, result):
        def fake(cls, *args, **kwargs):
            calls[name] = {"args": args, "kwargs": kwargs}
            return result

        monkeypatch.setattr(knowledge_graph_service.KnowledgeGraphService, name, classmethod(fake))

    stub("overview", OVERVIEW)
    stub(
        "search_nodes",
        [{"id": "major::人工智能", "name": "人工智能", "type": "major", "properties": {}}],
    )
    stub("get_neighbors", {"root": "major::人工智能", "nodes": [], "edges": []})
    stub("rebuild_from_corpus", OVERVIEW)

    return calls


class TestOverview:
    def test_returns_success_envelope(self, service):
        response = run(knowledge_graph_api.get_overview())

        assert response == {"status": "success", "data": OVERVIEW}


class TestSearchNodes:
    def test_passes_query_params_through(self, service):
        response = run(
            knowledge_graph_api.search_nodes(keyword="人工智能", node_type="major", limit=5)
        )

        assert service["search_nodes"]["args"] == ("人工智能", "major", 5)
        assert response["status"] == "success"
        assert response["data"]["total"] == 1
        assert response["data"]["nodes"][0]["name"] == "人工智能"

    def test_empty_keyword_returns_all(self, service):
        response = run(knowledge_graph_api.search_nodes(keyword="", node_type=None, limit=20))

        assert service["search_nodes"]["args"] == ("", None, 20)
        assert response["data"]["total"] == 1


class TestNeighbors:
    def test_passes_node_id_and_depth(self, service):
        response = run(knowledge_graph_api.get_neighbors(node_id="major::人工智能", depth=2))

        assert service["get_neighbors"]["args"] == ("major::人工智能", 2)
        assert response["data"]["root"] == "major::人工智能"


class TestRebuild:
    def test_rebuild_runs_off_event_loop(self, service):
        response = run(knowledge_graph_api.rebuild())

        assert "rebuild_from_corpus" in service
        assert response == {"status": "success", "data": OVERVIEW}
