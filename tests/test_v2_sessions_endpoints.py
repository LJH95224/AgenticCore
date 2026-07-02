"""V2 会话端点测试：成功响应直返业务对象（不包 ApiResponse）。

复用 conftest 的 pg_client fixture（跳过 Milvus/Neo4j，只接 PG，且每用例
dispose 连接池，避免 Windows 上跨 event loop 复用 asyncpg 连接）。
"""

import uuid

import pytest


@pytest.mark.asyncio
async def test_create_session_returns_201_with_session_detail(pg_client):
    """POST /api/v2/sessions 成功 → 201 + 直接返回 SessionDetail（无 code/message 包装）。"""
    resp = await pg_client.post("/api/v2/sessions", json={"title": "V2测试"})
    assert resp.status_code == 201
    data = resp.json()
    # 直返业务对象：顶层就是 SessionDetail 字段，没有 code/message/data
    assert "id" in data
    assert data["title"] == "V2测试"
    assert "code" not in data
    assert "data" not in data


@pytest.mark.asyncio
async def test_get_session_detail(pg_client):
    r = await pg_client.post("/api/v2/sessions", json={"title": "详情"})
    sid = r.json()["id"]
    resp = await pg_client.get(f"/api/v2/sessions/{sid}")
    assert resp.status_code == 200
    assert resp.json()["id"] == sid


@pytest.mark.asyncio
async def test_get_session_not_found(pg_client):
    resp = await pg_client.get(f"/api/v2/sessions/{uuid.uuid4()}")
    assert resp.status_code == 404
    body = resp.json()
    # 错误信封统一 {code, message, data}
    assert body["code"] == 40400
    assert body["data"] is None


@pytest.mark.asyncio
async def test_list_sessions(pg_client):
    await pg_client.post("/api/v2/sessions", json={"title": "a"})
    resp = await pg_client.get("/api/v2/sessions?page=1&page_size=10")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "total" in data
    assert "code" not in data


@pytest.mark.asyncio
async def test_delete_session(pg_client):
    r = await pg_client.post("/api/v2/sessions", json={"title": "删"})
    sid = r.json()["id"]
    resp = await pg_client.delete(f"/api/v2/sessions/{sid}")
    assert resp.status_code == 200
    assert resp.json() is None or resp.json() == {}
