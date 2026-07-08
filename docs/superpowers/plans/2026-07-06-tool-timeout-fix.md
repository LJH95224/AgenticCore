# 工具执行超时双层修复 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给 Agent `tool_node` 的工具调用加独立超时，并给 Milvus PyMilvus 调用传 gRPC deadline，修复 R-32（P0）：工具调用挂死卡死整条 SSE 连接，且 `asyncio.wait_for` 无法真正中断同步 gRPC 调用导致连接池泄漏。

**Architecture:** 两层修复缺一不可——应用层在 `tool_node` 用 `wait_for_named` 包 `tool.ainvoke`，超时按 AGT-04 返回 `ToolMessage(status="error")` 让 LLM 自纠正；PyMilvus 调用层（`_search_single_collection` / `_fallback_dense_search`）显式传 `timeout=` 设置 gRPC deadline，真正中断底层同步调用，避免超时后线程/连接泄漏。超时值按工具名配置（`tool_timeout_s` dict），Milvus 检索统一用 `milvus_search_timeout_s`。

**Tech Stack:** asyncio、PyMilvus 3.x（`timeout` 参数单位秒）、pytest（mock + AsyncMock）

---

## File Structure

- Modify: `app/core/config.py` — 新增 `tool_timeout_s` 与 `milvus_search_timeout_s` 配置
- Modify: `app/rag/hybrid_retriever.py:293-373` — `_search_single_collection` / `_fallback_dense_search` 加 `timeout` 参数并传给 PyMilvus
- Modify: `app/rag/hybrid_retriever.py:85-290` — `hybrid_search` 主函数传 timeout 到 to_thread
- Modify: `app/agent/nodes.py:115-139` — `tool_node` 用 `wait_for_named` 包 `tool.ainvoke`
- Test: `tests/test_agent_graph.py` — 工具超时返 error ToolMessage
- Test: `tests/test_rag_retriever.py` — PyMilvus 调用传 timeout 参数

---

### Task 1: config.py 新增超时配置

**Files:**
- Modify: `app/core/config.py`（Settings 类）
- Test: `tests/test_v1_5_settings.py`（或同级设置测试）

- [ ] **Step 1: 写失败测试**

在 `tests/test_v1_5_settings.py` 末尾追加：

```python
def test_tool_timeout_settings_have_defaults():
    """R-32: tool_timeout_s 与 milvus_search_timeout_s 必须有默认值。"""
    from app.core.config import get_settings

    s = get_settings()
    assert s.milvus_search_timeout_s == 5.0
    assert isinstance(s.tool_timeout_s, dict)
    # 内置工具必须有默认超时
    assert s.tool_timeout_s.get("search_knowledge_base") == 10
    assert s.tool_timeout_s.get("query_knowledge_graph") == 8
    # 未知工具的兜底默认
    assert s.tool_timeout_s.get("__default__") == 15
```

- [ ] **Step 2: 跑测试验证失败**

Run: `pytest tests/test_v1_5_settings.py::test_tool_timeout_settings_have_defaults -v`
Expected: FAIL，`AttributeError: 'Settings' object has no attribute 'milvus_search_timeout_s'`

- [ ] **Step 3: 在 Settings 类新增配置**

在 `app/core/config.py` 的 Settings 类中（`query_total_timeout_s` 字段附近）追加：

```python
    # --- 工具执行超时（R-32 双层修复） ---
    # Milvus 检索的 gRPC deadline（秒），传给 PyMilvus search/hybrid_search 的 timeout 参数。
    # asyncio.wait_for 无法中断同步 gRPC 调用，必须靠 PyMilvus 层 timeout 真正释放连接。
    milvus_search_timeout_s: float = Field(default=5.0, alias="MILVUS_SEARCH_TIMEOUT_S")
    # 各工具的应用层超时（秒），按工具名配置；未知工具用 __default__ 兜底
    tool_timeout_s: dict = Field(
        default_factory=lambda: {
            "search_knowledge_base": 10,
            "query_knowledge_graph": 8,
            "get_travel_advice": 15,
            "__default__": 15,
        },
        alias="TOOL_TIMEOUT_S",
    )
```

- [ ] **Step 4: 跑测试验证通过**

Run: `pytest tests/test_v1_5_settings.py::test_tool_timeout_settings_have_defaults -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/core/config.py tests/test_v1_5_settings.py
git commit -m "feat(config): 新增 tool_timeout_s 与 milvus_search_timeout_s（R-32）"
```

---

### Task 2: hybrid_retriever.py 的 PyMilvus 调用传 gRPC deadline

**Files:**
- Modify: `app/rag/hybrid_retriever.py:293-373`（`_search_single_collection` / `_fallback_dense_search`）
- Modify: `app/rag/hybrid_retriever.py:85-290`（`hybrid_search` 传 timeout）
- Test: `tests/test_rag_retriever.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_rag_retriever.py` 末尾追加（用 mock client 验证 timeout 参数被传递）：

```python
@pytest.mark.asyncio
async def test_search_single_collection_passes_timeout_to_pymilvus(monkeypatch):
    """R-32: _search_single_collection 必须把 timeout 传给 PyMilvus hybrid_search/search。"""
    from app.rag.hybrid_retriever import _search_single_collection

    captured = {}

    class _FakeClient:
        def hybrid_search(self, **kwargs):
            captured["hybrid_search_kwargs"] = kwargs
            return []

        def search(self, **kwargs):
            captured["search_kwargs"] = kwargs
            return []

    # mock pymilvus 的 AnnSearchRequest / RRFRanker
    monkeypatch.setattr("pymilvus.AnnSearchRequest", lambda **kw: kw)
    monkeypatch.setattr("pymilvus.RRFRanker", lambda **kw: kw)

    client = _FakeClient()
    await _search_single_collection(
        client=client,
        collection="kb_test",
        query_text="台风",
        query_vec=[0.1] * 4,
        top_k=5,
        filter_expr="",
        output_fields=["content"],
        bm25_enable=True,
        rrf_k=60,
        timeout_s=5.0,
    )

    assert captured["hybrid_search_kwargs"].get("timeout") == 5.0

    # 纯向量路径
    await _search_single_collection(
        client=client,
        collection="kb_test",
        query_text="台风",
        query_vec=[0.1] * 4,
        top_k=5,
        filter_expr="",
        output_fields=["content"],
        bm25_enable=False,
        rrf_k=60,
        timeout_s=5.0,
    )
    assert captured["search_kwargs"].get("timeout") == 5.0
```

- [ ] **Step 2: 跑测试验证失败**

Run: `pytest tests/test_rag_retriever.py::test_search_single_collection_passes_timeout_to_pymilvus -v`
Expected: FAIL，`_search_single_collection` 当前不接受 `timeout_s` 参数（`TypeError`）

- [ ] **Step 3: 给 _search_single_collection 加 timeout_s 参数并传给 PyMilvus**

将 `app/rag/hybrid_retriever.py:293-351` 的 `_search_single_collection` 函数签名与 PyMilvus 调用改为：

```python
def _search_single_collection(
    *,
    client,
    collection: str,
    query_text: str,
    query_vec: list[float],
    top_k: int,
    filter_expr: str,
    output_fields: list[str],
    bm25_enable: bool,
    rrf_k: int,
    timeout_s: float,
) -> list[HybridSearchResult]:
    """在单个 Collection 上执行混合检索。"""
    from pymilvus import AnnSearchRequest, RRFRanker

    if bm25_enable:
        dense_req = AnnSearchRequest(
            data=[query_vec],
            anns_field="vector",
            param={"metric_type": "COSINE", "params": {"ef": 64}},
            limit=top_k,
            expr=filter_expr,
        )
        sparse_req = AnnSearchRequest(
            data=[query_text],
            anns_field="sparse_vector",
            param={"metric_type": "BM25"},
            limit=top_k,
            expr=filter_expr,
        )
        # R-32: 传 timeout 设 gRPC deadline，让 asyncio.wait_for 超时后底层连接能真正释放
        raw_results = client.hybrid_search(
            collection_name=collection,
            reqs=[dense_req, sparse_req],
            ranker=RRFRanker(k=rrf_k),
            limit=top_k,
            output_fields=output_fields,
            timeout=timeout_s,
        )
    else:
        raw_results = client.search(
            collection_name=collection,
            data=[query_vec],
            anns_field="vector",
            search_params={"metric_type": "COSINE", "params": {"ef": 64}},
            limit=top_k,
            expr=filter_expr,
            output_fields=output_fields,
            timeout=timeout_s,
        )

    score_kind = "rrf" if bm25_enable else "vector"
    return _parse_search_results(raw_results, collection, score_kind=score_kind)
```

- [ ] **Step 4: 给 _fallback_dense_search 加 timeout_s 参数**

将 `app/rag/hybrid_retriever.py:354-373` 的 `_fallback_dense_search` 函数签名与调用改为：

```python
def _fallback_dense_search(
    *,
    client,
    collection: str,
    query_vec: list[float],
    top_k: int,
    filter_expr: str,
    output_fields: list[str],
    timeout_s: float,
) -> list[HybridSearchResult]:
    """降级为纯稠密向量检索（hybrid_search 失败时调用）。"""
    raw_results = client.search(
        collection_name=collection,
        data=[query_vec],
        anns_field="vector",
        search_params={"metric_type": "COSINE", "params": {"ef": 64}},
        limit=top_k,
        expr=filter_expr,
        output_fields=output_fields,
        timeout=timeout_s,
    )
    return _parse_search_results(raw_results, collection, score_kind="vector")
```

- [ ] **Step 5: hybrid_search 主函数传 timeout_s 到 to_thread**

在 `app/rag/hybrid_retriever.py` 的 `hybrid_search` 函数中，将两处 `asyncio.to_thread(...)` 调用补上 `timeout_s=settings.milvus_search_timeout_s` 参数。第一处（约 185 行）：

```python
            results = await asyncio.to_thread(
                _search_single_collection,
                client=client,
                collection=collection,
                query_text=query,
                query_vec=query_vec,
                top_k=top_k,
                filter_expr=filter_expr,
                output_fields=output_fields,
                bm25_enable=settings.bm25_enable,
                rrf_k=settings.rrf_k,
                timeout_s=settings.milvus_search_timeout_s,
            )
```

第二处（约 206 行，降级路径）：

```python
                results = await asyncio.to_thread(
                    _fallback_dense_search,
                    client=client,
                    collection=collection,
                    query_vec=query_vec,
                    top_k=top_k,
                    filter_expr=filter_expr,
                    output_fields=output_fields,
                    timeout_s=settings.milvus_search_timeout_s,
                )
```

- [ ] **Step 6: 跑测试验证通过**

Run: `pytest tests/test_rag_retriever.py::test_search_single_collection_passes_timeout_to_pymilvus -v`
Expected: PASS

- [ ] **Step 7: 跑 hybrid_retriever 全量回归**

Run: `pytest tests/test_rag_retriever.py -v`
Expected: 全部 PASS（若有现有用例直接调用 `_search_single_collection` 未传 timeout_s，补上 `timeout_s=5.0`）

- [ ] **Step 8: Commit**

```bash
git add app/rag/hybrid_retriever.py tests/test_rag_retriever.py
git commit -m "fix(rag): PyMilvus 调用传 gRPC deadline（R-32 底层修复）"
```

---

### Task 3: tool_node 用 wait_for_named 包 tool.ainvoke

**Files:**
- Modify: `app/agent/nodes.py:115-139`（`tool_node` 工具执行段）
- Test: `tests/test_agent_graph.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_agent_graph.py` 末尾追加（用 mock tool 验证超时返 error ToolMessage）：

```python
@pytest.mark.asyncio
async def test_tool_node_returns_error_on_timeout(monkeypatch):
    """R-32: 工具超时时 tool_node 返回 ToolMessage(status=error)，不卡死。"""
    import asyncio
    from langchain_core.messages import AIMessage, ToolMessage
    from app.agent.nodes import tool_node
    from app.agent.state import AgentState

    # 一个永远挂起的假工具
    async def _slow_tool(args, config=None):
        await asyncio.sleep(100)
        return "不应到达"

    fake_tool = type("FakeTool", (), {"ainvoke": _slow_tool, "name": "slow_tool"})()

    monkeypatch.setattr(
        "app.agent.nodes.get_tool_map", lambda: {"slow_tool": fake_tool}
    )
    # 把超时设成 0.05s 加速测试
    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: type("S", (), {"tool_timeout_s": {"slow_tool": 0.05, "__default__": 0.05}})(),
    )

    state: AgentState = {
        "messages": [
            AIMessage(content="", tool_calls=[{"name": "slow_tool", "args": {}, "id": "tc1"}]),
        ],
        "remaining_iterations": 5,
    }

    result = await tool_node(state, config={})
    msg = result["messages"][0]
    assert isinstance(msg, ToolMessage)
    assert msg.status == "error"
    assert "超时" in msg.content or "timeout" in msg.content.lower()
```

- [ ] **Step 2: 跑测试验证失败**

Run: `pytest tests/test_agent_graph.py::test_tool_node_returns_error_on_timeout -v`
Expected: FAIL，当前 `tool_node` 不包超时，测试会挂起至 pytest 超时

- [ ] **Step 3: 改 tool_node 包 wait_for_named**

将 `app/agent/nodes.py:115-139` 的工具执行 `try` 块替换为：

```python
        try:
            # R-32: 应用层超时——让 ReAct 循环不卡死，按 AGT-04 返回超时 ToolMessage
            from app.core.config import get_settings
            from app.core.async_utils import wait_for_named

            settings = get_settings()
            tool_timeout = settings.tool_timeout_s.get(name, settings.tool_timeout_s.get("__default__", 15))

            # langchain 工具的标准异步入口
            result = await wait_for_named(
                tool.ainvoke(args, config=config),
                timeout_s=tool_timeout,
                label=f"tool:{name}",
            )
            # 工具返回值可能是 dict/list/str；统一序列化便于模型阅读
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            new_messages.append(
                ToolMessage(content=content, tool_call_id=tc_id, name=name)
            )
            logger.info("工具执行成功: %s output_len=%d", name, len(content))
            writer({"kind": "tool_end", "tool": name, "output": _truncate(content)})

        except asyncio.TimeoutError:
            # 工具超时：按 AGT-04 错误反思，返回 error ToolMessage 让 LLM 自纠正
            err_content = (
                f"工具 `{name}` 执行超时（{tool_timeout}s）。"
                f"可能原因：外部服务慢响应或限流。请简化请求或换一种方式后重试。"
            )
            logger.warning("工具执行超时: %s timeout=%ss", name, tool_timeout)
            new_messages.append(
                ToolMessage(content=err_content, tool_call_id=tc_id, name=name, status="error")
            )
            writer({"kind": "tool_end", "tool": name, "output": err_content, "error": True})

        except Exception as e:  # noqa: BLE001
            # AGT-04: 不静默吞异常，把堆栈反馈给模型
            tb = traceback.format_exc()
            err_content = (
                f"工具 `{name}` 执行失败：{type(e).__name__}: {e}\n"
                f"调用参数：{json.dumps(args, ensure_ascii=False)}\n"
                f"堆栈：\n{tb}\n"
                f"请检查参数是否正确，必要时调整后重试。"
            )
            logger.error("工具执行异常: %s args=%s\n%s", name, args, tb)
            new_messages.append(
                ToolMessage(content=err_content, tool_call_id=tc_id, name=name, status="error")
            )
            writer({"kind": "tool_end", "tool": name, "output": str(e), "error": True})
```

并在 `app/agent/nodes.py` 顶部补 `import asyncio`（若未有）。

- [ ] **Step 4: 跑测试验证通过**

Run: `pytest tests/test_agent_graph.py::test_tool_node_returns_error_on_timeout -v`
Expected: PASS，工具超时后快速返回 error ToolMessage

- [ ] **Step 5: 跑 agent 全量回归**

Run: `pytest tests/test_agent_graph.py tests/test_agent_runner.py -v`
Expected: 全部 PASS

- [ ] **Step 6: Commit**

```bash
git add app/agent/nodes.py tests/test_agent_graph.py
git commit -m "fix(agent): tool_node 包 wait_for_named 超时反思（R-32 应用层修复）"
```

---

### Task 4: 连接不泄漏验证测试

**Files:**
- Test: `tests/test_rag_retriever.py`

- [ ] **Step 1: 写验证测试**

在 `tests/test_rag_retriever.py` 末尾追加（验证 PyMilvus 超时后 client 收到 timeout 参数，gRPC deadline 生效）：

```python
@pytest.mark.asyncio
async def test_hybrid_search_passes_milvus_timeout_through_to_thread(monkeypatch):
    """R-32: hybrid_search 主函数把 milvus_search_timeout_s 传到 _search_single_collection。"""
    from app.rag import hybrid_retriever

    captured = {}

    async def _fake_to_thread(func, **kwargs):
        captured["timeout_s"] = kwargs.get("timeout_s")
        return []

    monkeypatch.setattr(hybrid_retriever.asyncio, "to_thread", _fake_to_thread)
    monkeypatch.setattr(
        "app.rag.hybrid_retriever.get_milvus_client",
        lambda: type("C", (), {"has_collection": lambda self, c: False})(),
    )

    await hybrid_retriever.hybrid_search(
        query="台风",
        top_k=5,
    )

    # 即使无 collection 命中，to_thread 不被调用；改为有 collection 场景
    monkeypatch.setattr(
        "app.rag.hybrid_retriever.get_milvus_client",
        lambda: type("C", (), {"has_collection": lambda self, c: True})(),
    )
    await hybrid_retriever.hybrid_search(query="台风", top_k=5)
    assert captured.get("timeout_s") == 5.0
```

- [ ] **Step 2: 跑测试验证通过**

Run: `pytest tests/test_rag_retriever.py::test_hybrid_search_passes_milvus_timeout_through_to_thread -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_rag_retriever.py
git commit -m "test(rag): 验证 milvus_search_timeout_s 透传到 PyMilvus（R-32 验收）"
```

---

## Self-Review

**1. Spec coverage（对照 R-32 双层修复要求）：**
- 应用层 `wait_for_named` 包 `tool.ainvoke`，超时返 error ToolMessage → Task 3 ✓
- PyMilvus 调用传 `timeout=` 设 gRPC deadline → Task 2 ✓
- 按工具名配置超时（`tool_timeout_s` dict）→ Task 1 ✓
- 两层缺一不可（应用层让循环不卡死 + gRPC deadline 让连接释放）→ Task 3 + Task 2 ✓

**2. Placeholder scan：** 无 TBD/TODO，每步含实际 Python 代码/命令 ✓

**3. Type consistency：**
- `_search_single_collection` 与 `_fallback_dense_search` 新增参数统一命名 `timeout_s: float` ✓
- `hybrid_search` 传 `timeout_s=settings.milvus_search_timeout_s`，类型 float ✓
- PyMilvus `timeout=timeout_s`（PyMilvus 文档 timeout 单位秒，与 float 一致）✓
- `tool_timeout_s` 在 Settings 用 `default_factory=lambda: {...}`（dict 字段标准写法）✓

**4. 与第 17 章出行建议的复用关系：** Task 1 的 `tool_timeout_s` 已预留 `get_travel_advice: 15`，出行建议工具接入时直接复用，无需再改 config ✓
