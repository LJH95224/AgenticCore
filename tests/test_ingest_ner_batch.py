"""大文档 NER 分批调度单测。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.kg.ner import NERResult
from app.tasks import ingest_task


@pytest.mark.asyncio
async def test_step_ner_processes_chunks_in_configured_batches(monkeypatch):
    batch_sizes: list[int] = []
    received: list[str] = []

    async def fake_ner(text: str):
        received.append(text)
        return [{"name": text}]

    async def fake_gather(awaitables, **_kwargs):
        items = list(awaitables)
        batch_sizes.append(len(items))
        return await asyncio.gather(*items)

    monkeypatch.setattr(
        ingest_task,
        "get_settings",
        lambda: SimpleNamespace(skip_ner=False, ingest_ner_batch_size=2),
    )
    monkeypatch.setattr("app.kg.ner.run_ner", fake_ner)
    monkeypatch.setattr(ingest_task, "gather_with_timeout", fake_gather)

    chunks = [SimpleNamespace(content=f"chunk-{i}") for i in range(5)]
    result = await ingest_task._step_ner(chunks)

    assert batch_sizes == [2, 2, 1]
    assert received == [f"chunk-{i}" for i in range(5)]
    assert result == [[{"name": f"chunk-{i}"}] for i in range(5)]
    assert result.status == "success"


@pytest.mark.asyncio
async def test_step_ner_marks_soft_failure_when_one_result_is_not_successful(monkeypatch):
    """单个 chunk 软失败时，批次状态不能与“无实体”混淆。"""

    async def fake_ner(text: str):
        if text == "failed":
            return NERResult([], status="soft_failed")
        return NERResult([{"name": text}], status="success")

    monkeypatch.setattr(
        ingest_task,
        "get_settings",
        lambda: SimpleNamespace(skip_ner=False, ingest_ner_batch_size=2),
    )
    monkeypatch.setattr("app.kg.ner.run_ner", fake_ner)

    chunks = [
        SimpleNamespace(content="ok"),
        SimpleNamespace(content="failed"),
    ]
    result = await ingest_task._step_ner(chunks)

    assert result == [[{"name": "ok"}], []]
    assert result.status == "soft_failed"


@pytest.mark.asyncio
async def test_step_ner_marks_skipped_when_ner_is_disabled(monkeypatch):
    """显式关闭 NER 时记录 skipped，而不是伪装成成功空结果。"""
    monkeypatch.setattr(
        ingest_task,
        "get_settings",
        lambda: SimpleNamespace(skip_ner=True, ingest_ner_batch_size=2),
    )

    result = await ingest_task._step_ner([SimpleNamespace(content="文本")])

    assert result == [[]]
    assert result.status == "skipped"
