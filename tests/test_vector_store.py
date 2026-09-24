"""app/retrieval/vector_store.py 向量检索确定性单测（纯 numpy 逻辑）。"""

import numpy as np
import pytest

from app.retrieval.vector_store import (
    MultiIndexVectorStore,
    VectorCompressor,
    VectorDocument,
    VectorIndex,
    create_multi_index,
    create_vector_index,
)


def make_doc(doc_id, vec):
    return VectorDocument(id=doc_id, content=f"内容{doc_id}", embedding=vec, metadata={"k": doc_id})


class TestVectorDocument:
    def test_default_metadata(self):
        doc = VectorDocument(id="1", content="x", embedding=[1.0])
        assert doc.metadata == {}

    def test_keeps_provided_metadata(self):
        doc = VectorDocument(id="1", content="x", embedding=[1.0], metadata={"a": 1})
        assert doc.metadata == {"a": 1}


class TestVectorIndex:
    def test_search_empty(self):
        idx = VectorIndex(dimension=3)
        assert idx.search([1.0, 0.0, 0.0]) == []

    def test_add_and_search_top_k(self):
        idx = VectorIndex(dimension=2)
        idx.add(make_doc("a", [1.0, 0.0]))
        idx.add(make_doc("b", [0.0, 1.0]))
        idx.add(make_doc("c", [0.9, 0.1]))

        results = idx.search([1.0, 0.0], top_k=2)
        assert len(results) == 2
        assert results[0][0].id == "a"  # 与查询完全同向
        assert results[0][1] == pytest.approx(1.0)

    def test_threshold_filters_low_scores(self):
        idx = VectorIndex(dimension=2)
        idx.add(make_doc("a", [1.0, 0.0]))
        idx.add(make_doc("b", [0.0, 1.0]))
        results = idx.search([1.0, 0.0], top_k=10, threshold=0.5)
        assert results[0][0].id == "a"
        assert all(score >= 0.5 for _, score in results)

    def test_add_batch(self):
        idx = VectorIndex(dimension=2)
        idx.add_batch([make_doc("a", [1.0, 0.0]), make_doc("b", [0.0, 1.0])])
        assert idx.size == 2
        assert len(idx.search([1.0, 0.0], top_k=5)) == 2

    def test_delete(self):
        idx = VectorIndex(dimension=2)
        idx.add(make_doc("a", [1.0, 0.0]))
        assert idx.delete("a") is True
        assert idx.size == 0
        assert idx.delete("a") is False

    def test_clear(self):
        idx = VectorIndex(dimension=2)
        idx.add(make_doc("a", [1.0, 0.0]))
        idx.clear()
        assert idx.size == 0
        assert idx.vectors is None

    def test_cosine_similarity_ordering(self):
        """相似度应随方向接近程度单调变化，负分被默认阈值过滤。"""
        idx = VectorIndex(dimension=2)
        idx.add(make_doc("same", [1.0, 0.0]))
        idx.add(make_doc("near", [0.99, 0.01]))
        idx.add(make_doc("opposite", [-1.0, 0.0]))
        results = idx.search([1.0, 0.0], top_k=3)
        ids = [r[0].id for r in results]
        assert ids == ["same", "near"]  # opposite 得分为负，被 threshold=0 过滤

    def test_zero_query_norm_safe(self):
        idx = VectorIndex(dimension=2)
        idx.add(make_doc("a", [1.0, 0.0]))
        # 零向量查询：归一化可能产生 NaN，不应抛异常
        results = idx.search([0.0, 0.0], top_k=1)
        assert len(results) <= 1


class TestMultiIndexVectorStore:
    def test_balanced_distribution(self):
        store = MultiIndexVectorStore(num_indices=3)
        store.add(make_doc("1", [1.0, 0.0]))
        store.add(make_doc("2", [1.0, 0.0]))
        store.add(make_doc("3", [1.0, 0.0]))
        store.add(make_doc("4", [1.0, 0.0]))
        sizes = [idx.size for idx in store.indices]
        assert sizes == [2, 1, 1]  # 始终加到最小的索引

    def test_search_merges_and_dedups(self):
        store = MultiIndexVectorStore(num_indices=2)
        # 两个索引中都有 id="a"，合并时应去重
        store.indices[0].add(make_doc("a", [1.0, 0.0]))
        store.indices[1].add(make_doc("a", [1.0, 0.0]))
        store.indices[1].add(make_doc("b", [0.9, 0.1]))
        results = store.search([1.0, 0.0], top_k=5)
        ids = [d.id for d, _ in results]
        assert len(ids) == len(set(ids))
        assert "a" in ids

    def test_clear(self):
        store = MultiIndexVectorStore(num_indices=2)
        store.add(make_doc("1", [1.0, 0.0]))
        store.clear()
        assert store.size == 0

    def test_size(self):
        store = MultiIndexVectorStore(num_indices=2)
        store.add(make_doc("1", [1.0, 0.0]))
        store.add(make_doc("2", [1.0, 0.0]))
        assert store.size == 2


class TestVectorCompressor:
    def test_compress_before_fit_truncates(self):
        comp = VectorCompressor(target_dim=2)
        assert comp.compress([1.0, 2.0, 3.0, 4.0]) == [1.0, 2.0]

    def test_fit_reduces_dimension(self):
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(50, 8))
        comp = VectorCompressor(target_dim=3)
        comp.fit(vectors)
        compressed = comp.compress(vectors[0].tolist())
        assert len(compressed) == 3

    def test_compress_batch(self):
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(20, 4))
        comp = VectorCompressor(target_dim=2)
        comp.fit(vectors)
        batch = comp.compress_batch([v.tolist() for v in vectors])
        assert len(batch) == 20
        assert all(len(item) == 2 for item in batch)

    def test_components_not_none_after_fit(self):
        rng = np.random.default_rng(1)
        comp = VectorCompressor(target_dim=1)
        comp.fit(rng.normal(size=(10, 4)))
        assert comp.components is not None
        assert comp.mean is not None


class TestConvenienceFunctions:
    def test_create_vector_index(self):
        assert isinstance(create_vector_index(dimension=4), VectorIndex)

    def test_create_multi_index(self):
        store = create_multi_index(num_indices=2)
        assert isinstance(store, MultiIndexVectorStore)
        assert store.num_indices == 2
