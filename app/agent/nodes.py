"""LangGraph 图节点实现（AGT-02 / AGT-03 / AGT-04）。

两个核心节点：
  - call_model_node: LLM 推理（含熔断检查）
  - tool_node:       工具执行（含错误反思）

一个路由函数：
  - should_continue: 根据最新消息决定下一步走向（tool_node 或 END）
"""

import asyncio
import json
import logging
import traceback
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END
from pydantic import ValidationError

from app.agent.context import consume_current_evaluation_fault
from app.agent.state import AgentState
from app.core.async_utils import wait_for_named
from app.core.config import get_settings
from app.observability.langfuse import observe_span
from app.tools import get_tool_map

logger = logging.getLogger(__name__)

# 熔断时返回给用户的兜底回复
_FALLBACK_REPLY = (
    "抱歉，我在尝试回答这个问题时陷入了过多的中间步骤，已强制终止。"
    "请尝试将问题拆分得更具体，或重新表述。"
)

_TOOL_BUDGET_REPLY = (
    "工具调用预算已用尽。请基于已经获得的信息直接回答；"
    "如果证据不足，请明确说明无法确认，不要继续调用工具。"
)


@dataclass
class _ToolExecution:
    """单个工具调用的内部结果，避免并发任务直接操作 LangGraph writer。"""

    name: str
    tool_call_id: str
    content: str
    error: bool = False


def _validation_feedback(exc: ValidationError) -> str:
    """把 Pydantic 错误压缩为不含原始参数的模型反馈。"""
    fields: list[str] = []
    for item in exc.errors():
        location = ".".join(str(part) for part in item.get("loc", ())) or "<root>"
        if location not in fields:
            fields.append(location)
    field_text = ", ".join(fields[:5]) or "参数"
    return (
        f"工具参数校验失败：字段 [{field_text}] 不符合要求。"
        "请按工具 schema 重新调用；未使用的可选参数请省略。"
    )


def _budget_feedback(name: str) -> _ToolExecution:
    """构造不执行外部调用的预算耗尽结果。"""
    return _ToolExecution(
        name=name,
        tool_call_id="",
        content=f"工具 `{name}` 的{_TOOL_BUDGET_REPLY}",
        error=True,
    )


def make_call_model_node(llm_with_tools):
    """工厂函数：闭包绑定 LLM 实例并返回 call_model 节点。

    封装为工厂主要是为了让测试方便替换 LLM。
    """

    async def call_model(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """LLM 推理节点。

        流程：
          1. 检查 remaining_iterations，若已耗尽则注入兜底回复并直接返回
             （AGT-03 死循环熔断）
          2. 调用 llm_with_tools.ainvoke(messages)，流式由 LangGraph
             stream_mode="messages" 自动捕获 token 级 chunk
          3. 把响应消息追加进 state，并将 remaining_iterations 减 1
        """
        remaining = state.get("remaining_iterations", 0)

        if remaining <= 0:
            logger.warning("ReAct 熔断触发：remaining_iterations 已耗尽")
            return {
                "messages": [AIMessage(content=_FALLBACK_REPLY)],
                "remaining_iterations": 0,
            }

        remaining_tool_calls = state.get("remaining_tool_calls")
        if remaining_tool_calls is not None and remaining_tool_calls <= 0:
            logger.warning("ReAct 工具调用预算已耗尽，跳过后续模型调用")
            return {
                "messages": [AIMessage(content=_TOOL_BUDGET_REPLY)],
                "remaining_iterations": max(remaining - 1, 0),
                "remaining_tool_calls": 0,
            }

        messages = state["messages"]
        settings = get_settings()
        with observe_span(
            "model",
            input={"message_count": len(messages), "tools_enabled": True},
            kind="generation",
            model=getattr(settings, "litellm_model", None),
        ) as model_span:
            response = await llm_with_tools.ainvoke(messages, config=config)
            model_span.end(
                output={
                    "content_len": len(response.content or "")
                    if isinstance(response.content, str)
                    else 0,
                    "tool_call_count": len(getattr(response, "tool_calls", []) or []),
                },
                usage=_extract_message_usage(response),
            )

        logger.info(
            "call_model 完成：tool_calls=%s remaining=%d",
            len(getattr(response, "tool_calls", []) or []),
            remaining - 1,
        )
        return {
            "messages": [response],
            "remaining_iterations": remaining - 1,
            **(
                {"remaining_tool_calls": remaining_tool_calls}
                if remaining_tool_calls is not None
                else {}
            ),
        }

    return call_model


async def _execute_tool_call(
    *,
    tool_call: dict[str, Any],
    tool_map: dict[str, Any],
    settings: Any,
    config: RunnableConfig,
) -> _ToolExecution:
    """校验并执行单个工具调用；不直接写 stream，便于同轮并行。"""
    name = str(tool_call.get("name") or "")
    tool_call_id = str(tool_call.get("id") or "")
    args = tool_call.get("args", {})

    tool = tool_map.get(name)
    if tool is None:
        return _ToolExecution(
            name=name,
            tool_call_id=tool_call_id,
            content=f"工具 `{name}` 未注册。请改用已注册工具。",
            error=True,
        )

    if not isinstance(args, dict):
        return _ToolExecution(
            name=name,
            tool_call_id=tool_call_id,
            content=(
                f"工具 `{name}` 参数校验失败：参数必须是 JSON 对象。"
                "请按工具 schema 重新调用。"
            ),
            error=True,
        )

    validated_args = args
    args_schema = getattr(tool, "args_schema", None)
    if args_schema is not None and hasattr(args_schema, "model_validate"):
        try:
            validated = args_schema.model_validate(args)
            validated_args = validated.model_dump(exclude_none=True)
        except ValidationError as exc:
            return _ToolExecution(
                name=name,
                tool_call_id=tool_call_id,
                content=_validation_feedback(exc),
                error=True,
            )

    timeout_config = getattr(settings, "tool_timeout_s", {}) or {}
    tool_timeout = float(timeout_config.get(name, timeout_config.get("__default__", 15)))
    evaluation_fault = consume_current_evaluation_fault()

    async def _invoke_tool() -> Any:
        with observe_span(
            "tool",
            input={"name": name, "arg_keys": sorted(str(key) for key in validated_args)[:20]},
            kind="tool",
        ) as tool_span:
            if evaluation_fault == "tool_failure":
                raise RuntimeError("评估故障注入：工具执行失败")
            if evaluation_fault == "tool_timeout":
                await asyncio.sleep(tool_timeout + 1)
            result = await tool.ainvoke(validated_args, config=config)
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            tool_span.end(output={"output_len": len(content), "error": False})
            return result

    try:
        result = await wait_for_named(
            _invoke_tool(),
            timeout_s=tool_timeout,
            label=f"tool:{name}",
        )
        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        logger.info("工具执行成功: %s output_len=%d", name, len(content))
        return _ToolExecution(
            name=name,
            tool_call_id=tool_call_id,
            content=content,
        )
    except TimeoutError:
        return _ToolExecution(
            name=name,
            tool_call_id=tool_call_id,
            content=(
                f"工具 `{name}` 执行超时（{tool_timeout}s）。"
                "可能原因：外部服务慢响应或限流。请简化请求或换一种方式后重试。"
            ),
            error=True,
        )
    except Exception as exc:  # noqa: BLE001
        # 完整堆栈只写服务端日志，不回传给模型或 SSE。
        tb = traceback.format_exc()
        err_content = (
            f"工具 `{name}` 执行失败：{type(exc).__name__}: {str(exc)[:200]}。"
            "系统已隐藏详细错误信息，请检查请求或稍后重试。"
        )
        logger.error("工具执行异常: %s args_keys=%s\n%s", name, sorted(args), tb)
        return _ToolExecution(
            name=name,
            tool_call_id=tool_call_id,
            content=err_content,
            error=True,
        )


async def tool_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """工具执行节点（AGT-04 错误反思）。

    流程：
      1. 取最后一条 AIMessage 中的 tool_calls
      2. 先校验工具参数，再并行执行同一轮的合法 tool_call
         - 成功：ToolMessage(content=result, status="success")
         - 失败：ToolMessage(content=脱敏错误摘要, status="error")
           —— 把可修正的错误反馈给模型，让它有限重试
      3. 通过 get_stream_writer() 发射控制流事件，供 runner 翻译为 SSE tool_end

    注意：工具调用的 tool_start 事件由 runner 在 stream_mode="messages"
    检测到 tool_call_chunks 时同步发出；这里只负责 tool_end。
    """
    last_msg: BaseMessage = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", None) or []
    if not tool_calls:
        # 路由保证不会进到这里，留个兜底
        return {"messages": []}

    tool_map = get_tool_map()
    writer = get_stream_writer()
    from app.core.config import get_settings

    settings = get_settings()
    remaining_budget = state.get("remaining_tool_calls")
    if remaining_budget is None:
        # 兼容旧测试和直接调用节点的状态；正式 runner 总会显式传预算。
        remaining_budget = len(tool_calls)
    remaining_budget = max(int(remaining_budget), 0)

    jobs: list[tuple[dict[str, Any], Any | None]] = []
    for tc in tool_calls:
        if remaining_budget <= 0:
            jobs.append((tc, None))
            continue
        remaining_budget -= 1
        jobs.append(
            (
                tc,
                _execute_tool_call(
                    tool_call=tc,
                    tool_map=tool_map,
                    settings=settings,
                    config=config,
                ),
            )
        )

    runnable_jobs = [job for _, job in jobs if job is not None]
    executed = iter(await asyncio.gather(*runnable_jobs)) if runnable_jobs else iter(())
    new_messages: list[BaseMessage] = []

    for tc, job in jobs:
        name = str(tc.get("name") or "")
        tc_id = str(tc.get("id") or "")
        result = next(executed) if job is not None else _budget_feedback(name)
        if not result.tool_call_id:
            result.tool_call_id = tc_id
        new_messages.append(
            ToolMessage(
                content=result.content,
                tool_call_id=result.tool_call_id,
                name=result.name,
                **({"status": "error"} if result.error else {}),
            )
        )
        if result.error:
            logger.warning("工具调用未成功: %s", result.name)
        writer(
            {
                "kind": "tool_end",
                "tool": result.name,
                "output": _truncate(result.content),
                "error": result.error,
            }
        )

    return {"messages": new_messages, "remaining_tool_calls": remaining_budget}


def should_continue(state: AgentState) -> str:
    """条件边路由：根据最新消息决定下一步。

    - 若 AIMessage 含 tool_calls → 进入 tool_node
    - 否则（纯文本最终回复或熔断兜底）→ END
    """
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", None) or []
    if tool_calls:
        return "tools"
    return END


def _truncate(s: str, limit: int = 200) -> str:
    """截断长字符串用于日志/SSE 控制流摘要。"""
    return s if len(s) <= limit else s[:limit] + "..."


def _extract_message_usage(message: Any) -> dict[str, int] | None:
    """从 LangChain 响应中提取 token 用量，缺失时保持未知。"""
    usage = getattr(message, "usage_metadata", None)
    if not isinstance(usage, dict):
        metadata = getattr(message, "response_metadata", None)
        usage = metadata.get("token_usage") if isinstance(metadata, dict) else None
    if not isinstance(usage, dict):
        return None

    result: dict[str, int] = {}
    for source, target in (
        ("input_tokens", "input_tokens"),
        ("prompt_tokens", "input_tokens"),
        ("output_tokens", "output_tokens"),
        ("completion_tokens", "output_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        value = usage.get(source)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[target] = int(value)
    if "total_tokens" not in result:
        total = result.get("input_tokens", 0) + result.get("output_tokens", 0)
        if total:
            result["total_tokens"] = total
    return result or None
