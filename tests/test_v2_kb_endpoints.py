"""V2 知识库端点测试：成功直返业务对象。

用 kb_client fixture（真 PG + 真 Milvus，跳过 Neo4j）—— KB-01 创建会建
Milvus Collection，pg_client 会 monkeypatch 掉 Milvus 导致失败。
"""

import uuid

import pytest


@pytest.mark.asyncio
async def test_create_kb_returns_201_direct(kb_client):
    resp = await kb_client.post("/api/v2/knowledge-bases", json={"name": "V2KB"})
    assert resp.status_code == 201
    data = resp.json()
    assert data["name"] == "V2KB"
    assert "code" not in data


@pytest.mark.asyncio
async def test_list_kb_direct(kb_client):
    await kb_client.post("/api/v2/knowledge-bases", json={"name": "L1"})
    resp = await kb_client.get("/api/v2/knowledge-bases")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data and "total" in data
    assert "code" not in data


@pytest.mark.asyncio
async def test_kb_not_found(kb_client):
    resp = await kb_client.get(f"/api/v2/knowledge-bases/{uuid.uuid4()}")
    assert resp.status_code == 404
    assert resp.json()["code"] == 40400
