"""V2 知识库文件端点测试：成功直返业务对象。

用 kb_client fixture（真 PG + 真 Milvus，跳过 Neo4j）。
"""

import io
import uuid

import pytest


@pytest.mark.asyncio
async def test_upload_file_returns_201_direct(kb_client):
    # 先建 KB
    kb = await kb_client.post("/api/v2/knowledge-bases", json={"name": "文件KB"})
    kb_id = kb.json()["id"]
    resp = await kb_client.post(
        f"/api/v2/knowledge-bases/{kb_id}/files",
        files={"file": ("t.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["filename"] == "t.txt"
    assert "code" not in data


@pytest.mark.asyncio
async def test_list_files_direct(kb_client):
    kb = await kb_client.post("/api/v2/knowledge-bases", json={"name": "列表KB"})
    kb_id = kb.json()["id"]
    resp = await kb_client.get(f"/api/v2/knowledge-bases/{kb_id}/files")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data and "total" in data
    assert "code" not in data


@pytest.mark.asyncio
async def test_file_not_found(kb_client):
    kb = await kb_client.post("/api/v2/knowledge-bases", json={"name": "NF"})
    kb_id = kb.json()["id"]
    resp = await kb_client.get(
        f"/api/v2/knowledge-bases/{kb_id}/files/{uuid.uuid4()}"
    )
    assert resp.status_code == 404
    assert resp.json()["code"] == 40400
