"""V2 /api/v2/query 会话持久化测试。

mock hybrid_search + litellm，验：
- session_id 存在 → 写 user + assistant 消息
- session_id 不存在 → 404
- session_id 为 null → 不写消息（不报错）

用 pg_client fixture（真 PG，跳过 Milvus/Neo4j）；检索与 LLM 全 mock。
"""

import uuid
from unittest.mock import AsyncMock, patch

import pytest


def _mock_hybrid_results():
    """返回 1 条 mock 检索结果。"""
    from app.rag.hybrid_retriever import HybridSearchResult

    return [
        HybridSearchResult(
            chunk_id=1,
            content="北京降水 312mm",
            document_id="doc1",
            score=0.9,
            entity_tags=[],
            heading_path=[],
            block_type="text",
            page_number=1,
            metadata={"filename": "a.pdf"},
            source_collection="kb_x",
        ),
    ]


def _fake_acompletion(answer: str = "北京 7 月降水 312mm [1]"):
    """构造一个假的 litellm.acompletion，返回固定答案。"""

    async def _fake(**kwargs):
        class _Msg:
            content = answer

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = [_Choice()]

        return _Resp()

    return _fake


def _mock_rewrite():
    """mock rewrite_query 返回空改写。"""
    return AsyncMock(
        return_value=type(
            "R", (), {"rewritten_text": None, "sub_queries": []}
        )()
    )


@pytest.mark.asyncio
async def test_query_with_session_id_writes_messages(pg_client):
    # 建会话
    sid = (await pg_client.post("/api/v2/sessions", json={})).json()["id"]

    with patch(
        "app.api.v2.endpoints.query.hybrid_search",
        new=AsyncMock(return_value=_mock_hybrid_results()),
    ), patch(
        "litellm.acompletion", new=AsyncMock(side_effect=_fake_acompletion())
    ), patch(
        "app.rag.query_ner.extract_query_entities",
        new=AsyncMock(return_value=[]),
    ), patch(
        "app.api.v2.endpoints.query.rewrite_query", new=_mock_rewrite()
    ):
        resp = await pg_client.post(
            "/api/v2/query", json={"query": "北京7月降水", "session_id": sid}
        )

    assert resp.status_code == 200, resp.text
    # 验证消息已写入
    msgs = (await pg_client.get(f"/api/v2/sessions/{sid}/messages")).json()
    roles = [m["role"] for m in msgs["items"]]
    assert "user" in roles
    assert "assistant" in roles


@pytest.mark.asyncio
async def test_query_with_unknown_session_returns_404(pg_client):
    resp = await pg_client.post(
        "/api/v2/query", json={"query": "x", "session_id": str(uuid.uuid4())}
    )
    assert resp.status_code == 404
    assert resp.json()["code"] == 40400


@pytest.mark.asyncio
async def test_query_without_session_id_no_persistence(pg_client):
    """session_id 为 null → 不写消息、不报错。"""
    with patch(
        "app.api.v2.endpoints.query.hybrid_search",
        new=AsyncMock(return_value=_mock_hybrid_results()),
    ), patch(
        "litellm.acompletion", new=AsyncMock(side_effect=_fake_acompletion("ans"))
    ), patch(
        "app.rag.query_ner.extract_query_entities",
        new=AsyncMock(return_value=[]),
    ), patch(
        "app.api.v2.endpoints.query.rewrite_query", new=_mock_rewrite()
    ):
        resp = await pg_client.post("/api/v2/query", json={"query": "x"})
    assert resp.status_code == 200, resp.text
