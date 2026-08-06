"""SSE Agent 异常终止协议测试。"""

import uuid
from unittest.mock import AsyncMock, patch

import pytest

from app.api.v2.endpoints import sessions
from app.schemas.v2.chat import ChatRequest, TextEvent


@pytest.mark.asyncio
async def test_chat_stream_emits_sanitized_error_after_agent_failure() -> None:
    session_id = uuid.uuid4()

    async def failing_stream(*_args, **_kwargs):
        yield TextEvent(content="已发送的内容")
        raise RuntimeError("secret upstream key")

    body = ChatRequest(session_id=session_id, content="测试")
    with (
        patch.object(sessions.session_service, "get_session", new=AsyncMock(return_value=object())),
        patch.object(sessions.chat_service, "stream_chat", side_effect=failing_stream),
    ):
        response = await sessions.chat_stream(session_id, body, object())
        chunks = [chunk async for chunk in response.body_iterator]

    assert chunks[0]["data"].find("已发送的内容") >= 0
    assert chunks[-1]["event"] == "message"
    assert '"type":"error"' in chunks[-1]["data"]
    assert '"code":50000' in chunks[-1]["data"]
    assert "secret upstream key" not in chunks[-1]["data"]
