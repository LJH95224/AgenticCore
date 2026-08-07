"""P2 Hybrid RAG 参数透传契约测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def _settings_stub(**overrides):
    values = {
        "rrf_k": 60,
        "rerank_top_n": 30,
        "bm25_enable": True,
        "reranker_type": "none",
        "query_rewrite_default": "none",
        "graph_rag_enable": True,
        "faithfulness_check_default": False,
        "reranker_similarity_threshold": 0.3,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_query_options_expose_rrf_and_rerank_candidate_overrides():
    """评估和查询 API 应能显式覆盖两项 P2 调优变量。"""
    from app.schemas.v2.query import QueryOptions

    options = QueryOptions(rrf_k=17, rerank_top_n=12)

    assert options.rrf_k == 17
    assert options.rerank_top_n == 12


def test_retrieve_request_exposes_tuning_overrides():
    """纯检索子接口应与统一查询使用同一组调优参数。"""
    from app.schemas.v2.retrieve import RetrieveRequest

    request = RetrieveRequest(query="台风", rrf_k=17, rerank_top_n=12)

    assert request.rrf_k == 17
    assert request.rerank_top_n == 12


def test_eval_retrieval_options_expose_tuning_overrides():
    """评估接口的参数子集不能丢失 P2 调优变量。"""
    from app.schemas.v2.eval import EvalRetrievalOptions

    options = EvalRetrievalOptions(rrf_k=17, rerank_top_n=12)

    assert options.rrf_k == 17
    assert options.rerank_top_n == 12


def test_resolve_options_uses_api_then_kb_then_settings_for_tuning():
    """检索参数覆盖顺序必须是 API > KB > Settings。"""
    from app.rag.retrieval_config import resolve_options
    from app.schemas.v2.query import QueryOptions

    kb = SimpleNamespace(retrieval_config={"rrf_k": 31, "rerank_top_n": 21})
    settings = _settings_stub()

    from_kb = resolve_options(options=QueryOptions(), kb=kb, settings=settings)
    from_api = resolve_options(
        options=QueryOptions(rrf_k=7, rerank_top_n=9),
        kb=kb,
        settings=settings,
    )
    from_settings = resolve_options(options=QueryOptions(), kb=None, settings=settings)

    assert (from_kb.rrf_k, from_kb.rerank_top_n) == (31, 21)
    assert (from_api.rrf_k, from_api.rerank_top_n) == (7, 9)
    assert (from_settings.rrf_k, from_settings.rerank_top_n) == (60, 30)


@pytest.mark.asyncio
async def test_hybrid_search_passes_rrf_and_candidate_limit(monkeypatch):
    """Hybrid 检索应把 RRF k 和候选数量传给 Milvus/Reranker。"""
    from app.rag import hybrid_retriever
    from app.rag.hybrid_retriever import HybridSearchResult
    from app.rag.reranker import RerankResult

    captured: dict[str, object] = {}

    async def fake_embed(texts):
        return [[0.1] * 4 for _ in texts]

    async def fake_to_thread(_func, **kwargs):
        captured.update(kwargs)
        return [
            HybridSearchResult(chunk_id=index, content=f"chunk-{index}", score=1.0 - index / 10)
            for index in range(8)
        ]

    class FakeReranker:
        async def rerank(self, _query, chunks, top_k):
            captured["candidate_count"] = len(chunks)
            captured["rerank_top_k"] = top_k
            return [
                RerankResult(index=index, relevance_score=0.9 - index / 10)
                for index in range(min(top_k, len(chunks)))
            ]

    fake_client = type("FakeClient", (), {"has_collection": lambda self, _name: True})()
    settings = _settings_stub(
        milvus_collection="kb_default",
        milvus_search_timeout_s=5.0,
    )
    monkeypatch.setattr(hybrid_retriever, "get_settings", lambda: settings)
    monkeypatch.setattr(hybrid_retriever, "aembed_texts", fake_embed)
    monkeypatch.setattr(hybrid_retriever, "get_milvus_client", lambda: fake_client)
    monkeypatch.setattr(hybrid_retriever.asyncio, "to_thread", fake_to_thread)
    monkeypatch.setattr(hybrid_retriever, "get_reranker", lambda **_kwargs: FakeReranker())

    results = await hybrid_retriever.hybrid_search(
        query="台风",
        top_k=3,
        reranker_enable=True,
        rrf_k=17,
        rerank_top_n=6,
    )

    assert captured["rrf_k"] == 17
    assert captured["candidate_count"] == 6
    assert captured["rerank_top_k"] == 3
    assert len(results) == 3


@pytest.mark.asyncio
async def test_multi_query_forwards_rrf_and_candidate_limit(monkeypatch):
    """multi_query 的每一路检索也必须使用同一组 P2 参数。"""
    from app.api.v2.endpoints import query as query_endpoint
    from app.rag.hybrid_retriever import HybridSearchResult

    captured: list[dict[str, object]] = []

    async def fake_hybrid_search(**kwargs):
        captured.append(kwargs)
        return [
            HybridSearchResult(
                chunk_id=len(captured),
                content=f"chunk-{len(captured)}",
                score=0.9,
            )
        ]

    async def fake_gather(awaitables, **_kwargs):
        return [await awaitable for awaitable in awaitables]

    monkeypatch.setattr(query_endpoint, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(query_endpoint, "gather_with_timeout", fake_gather)
    monkeypatch.setattr(
        query_endpoint,
        "get_settings",
        lambda: SimpleNamespace(query_total_timeout_s=30.0),
    )

    results = await query_endpoint._multi_query_search(
        queries=["问题一", "问题二"],
        top_k=2,
        entity_tags=None,
        rrf_k=17,
        rerank_top_n=6,
    )

    assert len(results) == 2
    assert len(captured) == 2
    assert all(call["rrf_k"] == 17 for call in captured)
    assert all(call["rerank_top_n"] == 6 for call in captured)


@pytest.mark.asyncio
async def test_eval_runner_forwards_tuning_overrides_to_hybrid_search(monkeypatch):
    """离线评估入口应将两项变量传到实际检索调用。"""
    from app.rag import eval_runner
    from app.rag.hybrid_retriever import HybridSearchResult
    from app.rag.query_rewriter import RewriteResult

    captured: dict[str, object] = {}

    async def fake_hybrid_search(**kwargs):
        captured.update(kwargs)
        return [HybridSearchResult(chunk_id=1, content="证据", score=0.9)]

    settings = _settings_stub(
        light_graph_enable=False,
        light_graph_trigger_score=0.45,
        query_total_timeout_s=30.0,
    )

    async def fake_rewrite(*_args):
        return RewriteResult(rewritten_text="问题")

    async def fake_generate(**_kwargs):
        return "答案"

    monkeypatch.setattr(eval_runner, "get_settings", lambda: settings)
    monkeypatch.setattr(eval_runner, "hybrid_search", fake_hybrid_search)
    monkeypatch.setattr(eval_runner, "rewrite_query", fake_rewrite)
    monkeypatch.setattr(eval_runner, "generate_answer", fake_generate)

    async def fake_db_get(*_args):
        return None

    db = SimpleNamespace(get=fake_db_get)
    result = await eval_runner.run_single_query_for_eval(
        query="问题",
        kb_ids=[],
        options={"rrf_k": 17, "rerank_top_n": 6},
        db=db,
    )

    assert result["error"] is None
    assert captured["rrf_k"] == 17
    assert captured["rerank_top_n"] == 6
