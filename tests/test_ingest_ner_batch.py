"""大文档 NER 分批调度单测。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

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
