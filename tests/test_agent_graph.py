"""Agent 图节点单元测试（AGT-01 / AGT-03 / AGT-04 验收）。

验证：
- AgentState 与图编译 OK
- call_model 在 remaining_iterations 耗尽时返回兜底回复（AGT-03）
- tool_node 捕获工具异常并以 ToolMessage 形式回传（AGT-04）
- should_continue 路由正确
"""

from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END

from app.agent.context import reset_current_evaluation_fault, set_current_evaluation_fault
from app.agent.nodes import make_call_model_node, should_continue, tool_node
from app.agent.state import AgentState

# ────────────── AGT-01：状态机定义 ──────────────


def test_agent_state_typeddict():
    """AgentState 应为 TypedDict，且必填字段齐全。"""
    s: AgentState = {
        "messages": [HumanMessage(content="hi")],
        "remaining_iterations": 5,
    }
    assert s["remaining_iterations"] == 5
    assert len(s["messages"]) == 1


# ────────────── AGT-03：熔断 ──────────────


@pytest.mark.asyncio
async def test_call_model_fuse_blocks_when_iterations_exhausted():
    """remaining_iterations <= 0 时应不调 LLM，直接返回兜底 AIMessage。"""
    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(side_effect=AssertionError("不应该被调用"))

    node = make_call_model_node(mock_llm)
    result = await node(
        {"messages": [HumanMessage(content="x")], "remaining_iterations": 0},
        config={},
    )

    mock_llm.ainvoke.assert_not_called()
    msgs = result["messages"]
    assert len(msgs) == 1
    assert isinstance(msgs[0], AIMessage)
    assert "终止" in msgs[0].content or "陷入" in msgs[0].content


@pytest.mark.asyncio
async def test_call_model_decrements_iterations():
    """每次 call_model 正常返回时 remaining_iterations 减 1。"""
    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))

    node = make_call_model_node(mock_llm)
    result = await node(
        {"messages": [HumanMessage(content="x")], "remaining_iterations": 3},
        config={},
    )

    assert result["remaining_iterations"] == 2
    assert result["messages"][0].content == "ok"


@pytest.mark.asyncio
async def test_call_model_stops_when_tool_budget_is_exhausted():
    """工具预算耗尽时不应再次调用模型，直接返回稳定降级文本。"""
    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(side_effect=AssertionError("不应该被调用"))

    node = make_call_model_node(mock_llm)
    result = await node(
        {
            "messages": [HumanMessage(content="x")],
            "remaining_iterations": 3,
            "remaining_tool_calls": 0,
        },
        config={},
    )

    mock_llm.ainvoke.assert_not_called()
    assert "工具调用预算" in result["messages"][0].content


# ────────────── AGT-04：错误反思 ──────────────


@tool
def _failing_tool(x: int) -> int:
    """一定会抛错的工具，用于测试错误反思。"""
    raise ValueError("故意失败")


@tool
def _ok_tool(value: str) -> str:
    """正常返回的工具。"""
    return f"echo:{value}"


@pytest.mark.asyncio
async def test_tool_node_catches_exception_into_toolmessage(monkeypatch):
    """工具抛异常时，tool_node 应返回包含堆栈的 ToolMessage 而非崩溃。"""
    # patch 工具注册中心
    monkeypatch.setattr(
        "app.agent.nodes.get_tool_map",
        lambda: {"_failing_tool": _failing_tool},
    )

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "_failing_tool", "args": {"x": 1}, "id": "call_a"}],
    )

    with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
        result = await tool_node({"messages": [ai_msg]}, config={})

    msgs = result["messages"]
    assert len(msgs) == 1
    tm = msgs[0]
    assert isinstance(tm, ToolMessage)
    assert tm.status == "error"
    assert "_failing_tool" in tm.content
    assert "ValueError" in tm.content
    assert "故意失败" in tm.content


@pytest.mark.asyncio
async def test_tool_node_executes_success_path(monkeypatch):
    """工具正常返回时，tool_node 应返回 success 状态的 ToolMessage。"""
    monkeypatch.setattr(
        "app.agent.nodes.get_tool_map",
        lambda: {"_ok_tool": _ok_tool},
    )

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "_ok_tool", "args": {"value": "hi"}, "id": "call_b"}],
    )

    with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
        result = await tool_node({"messages": [ai_msg]}, config={})

    tm = result["messages"][0]
    assert isinstance(tm, ToolMessage)
    # 成功路径不设 status="error"
    assert tm.status != "error"
    assert tm.content == "echo:hi"


@pytest.mark.asyncio
async def test_tool_node_unknown_tool(monkeypatch):
    """模型调用了未注册的工具，应返回错误反思而非崩溃。"""
    monkeypatch.setattr("app.agent.nodes.get_tool_map", lambda: {})

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "no_such_tool", "args": {}, "id": "call_c"}],
    )

    with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
        result = await tool_node({"messages": [ai_msg]}, config={})

    tm = result["messages"][0]
    assert tm.status == "error"
    assert "未注册" in tm.content


@pytest.mark.asyncio
async def test_tool_node_returns_validation_feedback_without_running_tool(monkeypatch):
    """工具参数不符合 schema 时应反馈字段问题，不应进入底层检索。"""
    from app.rag.retriever import search_knowledge_base

    monkeypatch.setattr(
        "app.agent.nodes.get_tool_map",
        lambda: {"search_knowledge_base": search_knowledge_base},
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_knowledge_base",
                "args": {"query": "台风", "top_k": 0},
                "id": "call-invalid",
            }
        ],
    )

    with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
        result = await tool_node({"messages": [ai_msg]}, config={})

    message = result["messages"][0]
    assert message.status == "error"
    assert "参数校验失败" in message.content
    assert "top_k" in message.content


@pytest.mark.asyncio
async def test_tool_node_executes_same_round_tool_calls_in_parallel(monkeypatch):
    """同一轮的多个工具调用应并行启动，避免延迟按调用数线性叠加。"""
    import asyncio

    both_started = asyncio.Event()
    started = 0

    async def _parallel_tool(args, config=None):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=0.3)
        return f"ok:{args['value']}"

    from types import SimpleNamespace

    fake_tool = SimpleNamespace(ainvoke=_parallel_tool, name="parallel_tool")
    monkeypatch.setattr(
        "app.agent.nodes.get_tool_map", lambda: {"parallel_tool": fake_tool}
    )
    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: type("S", (), {"tool_timeout_s": {"parallel_tool": 1.0, "__default__": 1.0}})(),
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "parallel_tool", "args": {"value": "a"}, "id": "parallel-a"},
            {"name": "parallel_tool", "args": {"value": "b"}, "id": "parallel-b"},
        ],
    )

    with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
        result = await tool_node({"messages": [ai_msg], "remaining_tool_calls": 2}, config={})

    assert [message.content for message in result["messages"]] == ["ok:a", "ok:b"]


@pytest.mark.asyncio
async def test_tool_node_enforces_remaining_tool_call_budget(monkeypatch):
    """超过剩余工具预算的调用不得执行，并返回稳定反馈。"""
    monkeypatch.setattr("app.agent.nodes.get_tool_map", lambda: {"_ok_tool": _ok_tool})
    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: type("S", (), {"tool_timeout_s": {"_ok_tool": 1.0, "__default__": 1.0}})(),
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "_ok_tool", "args": {"value": "a"}, "id": "budget-a"},
            {"name": "_ok_tool", "args": {"value": "b"}, "id": "budget-b"},
        ],
    )

    with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
        result = await tool_node(
            {"messages": [ai_msg], "remaining_tool_calls": 1}, config={}
        )

    assert result["remaining_tool_calls"] == 0
    assert result["messages"][0].content == "echo:a"
    assert result["messages"][1].status == "error"
    assert "工具调用预算" in result["messages"][1].content


# ────────────── 路由 ──────────────


def test_should_continue_routes_to_tools_when_tool_calls_present():
    last = AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1"}])
    assert should_continue({"messages": [last]}) == "tools"


def test_should_continue_routes_to_end_when_pure_text():
    last = AIMessage(content="最终回答")
    assert should_continue({"messages": [last]}) == END


# ────────────── 图编译 ──────────────


def test_graph_compiles_without_error(monkeypatch):
    """图应能成功编译（验证 AGT-01：LangGraph 图编译无报错）。"""
    # 避免真的创建 ChatOpenAI 实例（需要 API key 校验）
    fake_llm = AsyncMock()
    fake_llm.bind_tools = lambda _tools: fake_llm

    monkeypatch.setattr("app.agent.graph._build_llm", lambda: fake_llm)

    from app.agent.graph import get_compiled_graph, reset_graph_cache

    reset_graph_cache()
    try:
        graph = get_compiled_graph()
        assert graph is not None
        # 图应该包含我们注册的节点
        nodes = set(graph.get_graph().nodes.keys())
        assert "call_model" in nodes
        assert "tools" in nodes
    finally:
        reset_graph_cache()

# ────────────── R-32：工具超时反思 ──────────────


@pytest.mark.asyncio
async def test_tool_node_returns_error_on_timeout(monkeypatch):
    """R-32: 工具超时时 tool_node 返回 ToolMessage(status=error)，不卡死。"""
    import asyncio

    async def _slow_tool(args, config=None):
        await asyncio.sleep(100)
        return "不应到达"

    fake_tool = type("FakeTool", (), {"ainvoke": _slow_tool, "name": "slow_tool"})()

    monkeypatch.setattr(
        "app.agent.nodes.get_tool_map", lambda: {"slow_tool": fake_tool}
    )
    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: type(
            "S", (), {"tool_timeout_s": {"slow_tool": 0.05, "__default__": 0.05}}
        )(),
    )

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "slow_tool", "args": {}, "id": "tc1"}],
    )

    with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
        result = await tool_node({"messages": [ai_msg]}, config={})

    msg = result["messages"][0]
    assert isinstance(msg, ToolMessage)
    assert msg.status == "error"
    assert "超时" in msg.content or "timeout" in msg.content.lower()


@pytest.mark.asyncio
async def test_tool_node_failure_injection_is_one_shot_and_sanitized(monkeypatch):
    """评估故障注入只影响一次工具调用，且错误消息不含堆栈或调用参数。"""
    monkeypatch.setattr("app.agent.nodes.get_tool_map", lambda: {"_ok_tool": _ok_tool})
    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: type("S", (), {"tool_timeout_s": {"_ok_tool": 0.1, "__default__": 0.1}})(),
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "_ok_tool", "args": {"value": "secret-value"}, "id": "tc-fault"}],
    )
    token = set_current_evaluation_fault("tool_failure")
    try:
        with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
            result = await tool_node({"messages": [ai_msg]}, config={})
    finally:
        reset_current_evaluation_fault(token)

    msg = result["messages"][0]
    assert msg.status == "error"
    assert "Traceback" not in msg.content
    assert "secret-value" not in msg.content


@pytest.mark.asyncio
async def test_tool_node_timeout_injection_returns_soft_failure(monkeypatch):
    """评估超时注入应走现有软失败 ToolMessage，而不是抛出请求异常。"""
    monkeypatch.setattr("app.agent.nodes.get_tool_map", lambda: {"_ok_tool": _ok_tool})
    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: type("S", (), {"tool_timeout_s": {"_ok_tool": 0.01, "__default__": 0.01}})(),
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "_ok_tool", "args": {"value": "x"}, "id": "tc-timeout"}],
    )
    token = set_current_evaluation_fault("tool_timeout")
    try:
        with patch("app.agent.nodes.get_stream_writer", return_value=lambda _x: None):
            result = await tool_node({"messages": [ai_msg]}, config={})
    finally:
        reset_current_evaluation_fault(token)

    msg = result["messages"][0]
    assert msg.status == "error"
    assert "超时" in msg.content
