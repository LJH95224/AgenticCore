"""chat_service 公开包装接口测试。

验证三个公开接口存在且委托到内部实现（行为与原私有函数一致）。
不依赖真 DB；用 MagicMock。未使用 pytest（保留以兼容 marker 约定）。
"""

import uuid
from unittest.mock import MagicMock

import pytest

from app.services import chat_service


async def test_load_history_for_session_is_public(monkeypatch):
    """load_history_for_session 应委托到 _load_history。"""
    called = {}

    async def fake_load(db, sid):
        called["db"] = db
        called["sid"] = sid
        return [{"role": "user", "content": "hi"}]

    monkeypatch.setattr(chat_service, "_load_history", fake_load)

    db = MagicMock()
    sid = uuid.uuid4()
    result = await chat_service.load_history_for_session(db, sid)

    assert result == [{"role": "user", "content": "hi"}]
    assert called["db"] is db
    assert called["sid"] == sid


async def test_append_session_message_is_public(monkeypatch):
    """append_session_message 应委托到 _append_message 并透传参数。"""
    sentinel = object()
    captured = {}

    async def fake_append(db, sid, *, role, content, tool_calls=None):
        captured.update(role=role, content=content, tool_calls=tool_calls)
        return sentinel

    monkeypatch.setattr(chat_service, "_append_message", fake_append)

    db = MagicMock()
    sid = uuid.uuid4()
    tc = [{"id": "1", "name": "x", "args": {}}]
    ret = await chat_service.append_session_message(
        db, sid, role="assistant", content="hello", tool_calls=tc
    )

    assert ret is sentinel
    assert captured["role"] == "assistant"
    assert captured["content"] == "hello"
    assert captured["tool_calls"] == tc


async def test_maybe_trigger_session_title_task_is_public(monkeypatch):
    """maybe_trigger_session_title_task 应委托到 _maybe_trigger_title_task。"""
    called = {}

    async def fake_trigger(db, sid):
        called["db"] = db
        called["sid"] = sid

    monkeypatch.setattr(chat_service, "_maybe_trigger_title_task", fake_trigger)

    db = MagicMock()
    sid = uuid.uuid4()
    await chat_service.maybe_trigger_session_title_task(db, sid)

    assert called["db"] is db
    assert called["sid"] == sid
