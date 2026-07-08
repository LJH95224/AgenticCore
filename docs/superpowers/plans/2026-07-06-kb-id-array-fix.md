# Entity kb_id 单值改数组 修复实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 Neo4j Entity 节点的 `kb_id` 单值属性改为 `kb_ids: string[]` 数组，修复跨 KB 共享实体在清理（误删/漏删）与查询锚定（静默失效）两条路径上的数据正确性问题（R-15，P0）。

**Architecture:** 三处同 PR 改造——入库写入 Cypher（ingest_task.py + writer.py）改 `kb_ids` 数组（ON CREATE 初始化、ON MATCH 追加不存在的值）；查询锚定 Cypher（query.py）改 `ANY(x IN coalesce(start.kb_ids, []) WHERE x IN $kb_ids)`；KB 级清理 Cypher（cleanup_reaper_task.py）改"摘除数组元素 + 删孤立 Entity"模式（复用文件级清理逻辑）。Document 节点 `kb_id` 保持单值（一个文档只属于一个 KB，无跨 KB 共享问题）。附存量数据迁移脚本。

**Tech Stack:** Neo4j 5.26 Community + APOC、asyncpg、pytest（Cypher 文本断言 + 真 Neo4j 集成测试）

---

## File Structure

- Modify: `app/kg/writer.py` — 单条 Entity upsert Cypher 模板（`UPSERT_ENTITY_CYPHER`）改 kb_ids 数组
- Modify: `app/tasks/ingest_task.py:795-808` — 批量 Entity upsert Cypher 改 kb_ids 数组
- Modify: `app/kg/query.py:57-59` — 锚定 Cypher 的 kb_ids 过滤改 `ANY(x IN coalesce(start.kb_ids,[]) WHERE x IN $kb_ids)`
- Modify: `app/kg/cleanup.py` — 新增 KB 级清理 Cypher 常量与函数 `remove_kb_from_graph`
- Modify: `app/tasks/cleanup_reaper_task.py:130-155` — KB 级清理改调 `remove_kb_from_graph`
- Create: `scripts/migrate_kb_id_to_kb_ids.py` — 存量数据一次性迁移脚本
- Test: `tests/test_kg_writer.py` — 补充 kb_ids 数组断言
- Test: `tests/test_kg_query.py` — 补充 kb_ids 过滤断言
- Test: `tests/test_kg_cleanup.py` — 补充 KB 级清理断言
- Test: `tests/test_kb_compensation.py` — 补充跨 KB 共享实体清理集成测试

---

### Task 1: writer.py 单条 Entity upsert Cypher 改 kb_ids 数组

**Files:**
- Modify: `app/kg/writer.py:40-50`（`UPSERT_ENTITY_CYPHER` 常量）
- Test: `tests/test_kg_writer.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_kg_writer.py` 末尾追加：

```python
def test_upsert_entity_cypher_uses_kb_ids_array():
    """R-15: Entity 节点 kb_id 必须改为 kb_ids 数组，ON CREATE 初始化、ON MATCH 追加。"""
    from app.kg.writer import UPSERT_ENTITY_CYPHER

    # ON CREATE 初始化为数组
    assert "ON CREATE SET e.document_ids = [$document_id]" in UPSERT_ENTITY_CYPHER
    assert "e.kb_ids = [$kb_id]" in UPSERT_ENTITY_CYPHER
    # ON MATCH 追加不存在的值（与 document_ids 同款 CASE 模式）
    assert "e.kb_ids =" in UPSERT_ENTITY_CYPHER
    assert "WHEN $kb_id IN coalesce(e.kb_ids, [])" in UPSERT_ENTITY_CYPHER
    assert "ELSE coalesce(e.kb_ids, []) + $kb_id" in UPSERT_ENTITY_CYPHER
    # 不应再出现单值 kb_id 赋值
    assert "e.kb_id = " not in UPSERT_ENTITY_CYPHER
```

- [ ] **Step 2: 跑测试验证失败**

Run: `pytest tests/test_kg_writer.py::test_upsert_entity_cypher_uses_kb_ids_array -v`
Expected: FAIL，断言 `e.kb_ids = [$kb_id]` 不在当前 Cypher 中（当前是 `e.kb_id = ...` 单值）

- [ ] **Step 3: 改 UPSERT_ENTITY_CYPHER**

将 `app/kg/writer.py:40-50` 的 `UPSERT_ENTITY_CYPHER` 替换为：

```python
UPSERT_ENTITY_CYPHER = """
MERGE (e:Entity {name: $name, type: $type})
ON CREATE SET e.document_ids = [$document_id],
              e.kb_ids = [$kb_id]
ON MATCH SET e.document_ids =
    CASE
        WHEN $document_id IN coalesce(e.document_ids, [])
        THEN e.document_ids
        ELSE coalesce(e.document_ids, []) + $document_id
    END,
    e.kb_ids =
    CASE
        WHEN $kb_id IN coalesce(e.kb_ids, [])
        THEN e.kb_ids
        ELSE coalesce(e.kb_ids, []) + $kb_id
    END
RETURN e.name AS name, e.type AS type
""".strip()
```

- [ ] **Step 4: 跑测试验证通过**

Run: `pytest tests/test_kg_writer.py::test_upsert_entity_cypher_uses_kb_ids_array -v`
Expected: PASS

- [ ] **Step 5: 跑 writer 全量测试回归**

Run: `pytest tests/test_kg_writer.py tests/test_kg_writer_behavior.py -v`
Expected: 全部 PASS（现有测试若断言了旧 `e.kb_id`，需同步更新为 `e.kb_ids`）

- [ ] **Step 6: Commit**

```bash
git add app/kg/writer.py tests/test_kg_writer.py tests/test_kg_writer_behavior.py
git commit -m "fix(kg): Entity 单条 upsert Cypher 改 kb_ids 数组（R-15 三处之一）"
```

---

### Task 2: ingest_task.py 批量 Entity upsert Cypher 改 kb_ids 数组

**Files:**
- Modify: `app/tasks/ingest_task.py:795-808`（`bulk_upsert_cypher` 内联 Cypher）
- Test: `tests/test_ingest_task.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_ingest_task.py` 末尾追加（若文件不存在则新建，参考现有 test_kg_cleanup.py 的 mock 风格）：

```python
def test_bulk_upsert_entity_cypher_uses_kb_ids_array():
    """R-15: 批量 Entity upsert 的内联 Cypher 必须用 kb_ids 数组。"""
    # 从 ingest_task 模块读取内联 Cypher 文本
    import inspect
    from app.tasks import ingest_task

    src = inspect.getsource(ingest_task)
    # 定位 bulk_upsert_cypher 附近的关键行
    assert "e.kb_ids = [row.kb_id]" in src
    assert "WHEN row.kb_id IN coalesce(e.kb_ids, [])" in src
    assert "ELSE coalesce(e.kb_ids, []) + row.kb_id" in src
    # 不应再出现单值 kb_id 赋值（ON CREATE/ON MATCH）
    assert "e.kb_id = row.kb_id" not in src
    assert "e.kb_id = coalesce(e.kb_id, row.kb_id)" not in src
```

- [ ] **Step 2: 跑测试验证失败**

Run: `pytest tests/test_ingest_task.py::test_bulk_upsert_entity_cypher_uses_kb_ids_array -v`
Expected: FAIL，当前源码含 `e.kb_id = row.kb_id` 与 `e.kb_id = coalesce(e.kb_id, row.kb_id)`

- [ ] **Step 3: 改批量 upsert Cypher**

将 `app/tasks/ingest_task.py:795-808` 的 `bulk_upsert_cypher` 替换为：

```python
    bulk_upsert_cypher = """
    UNWIND $rows AS row
    MERGE (e:Entity {name: row.name, type: row.type})
    ON CREATE SET e.document_ids = [row.document_id],
                  e.kb_ids = [row.kb_id]
    ON MATCH SET e.document_ids =
        CASE
            WHEN row.document_id IN coalesce(e.document_ids, [])
            THEN e.document_ids
            ELSE coalesce(e.document_ids, []) + row.document_id
        END,
        e.kb_ids =
        CASE
            WHEN row.kb_id IN coalesce(e.kb_ids, [])
            THEN e.kb_ids
            ELSE coalesce(e.kb_ids, []) + row.kb_id
        END
    RETURN count(e) AS n
    """.strip()
```

- [ ] **Step 4: 跑测试验证通过**

Run: `pytest tests/test_ingest_task.py::test_bulk_upsert_entity_cypher_uses_kb_ids_array -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/tasks/ingest_task.py tests/test_ingest_task.py
git commit -m "fix(kg): Entity 批量 upsert Cypher 改 kb_ids 数组（R-15 三处之二）"
```

---

### Task 3: query.py 锚定 Cypher 改 kb_ids 过滤

**Files:**
- Modify: `app/kg/query.py:57-59`（`build_cypher` 的 kb_ids 过滤分支）
- Test: `tests/test_kg_query.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_kg_query.py` 的 `TestBuildCypher` 类中追加：

```python
    def test_kb_ids_filter_uses_any_on_array(self):
        """R-15: kb_ids 过滤必须用 ANY(x IN start.kb_ids ...) 而非 start.kb_id IN。"""
        cypher = build_cypher(
            entity_type=None, relation_types=None, max_hops=1, kb_ids=["kb-a"]
        )
        assert "ANY(x IN coalesce(start.kb_ids, []) WHERE x IN $kb_ids)" in cypher
        # 不应再出现单值 kb_id 过滤
        assert "start.kb_id IN $kb_ids" not in cypher
```

- [ ] **Step 2: 跑测试验证失败**

Run: `pytest tests/test_kg_query.py::TestBuildCypher::test_kb_ids_filter_uses_any_on_array -v`
Expected: FAIL，当前是 `start.kb_id IN $kb_ids`

- [ ] **Step 3: 改 build_cypher 的 kb_ids 分支**

将 `app/kg/query.py:57-59` 的：

```python
    if kb_ids:
        # 起点实体必须属于指定的 KB
        where_clauses.append("start.kb_id IN $kb_ids")
```

替换为：

```python
    if kb_ids:
        # R-15: 起点实体必须属于指定的 KB（kb_ids 是数组，用 ANY 判断）
        where_clauses.append(
            "ANY(x IN coalesce(start.kb_ids, []) WHERE x IN $kb_ids)"
        )
```

- [ ] **Step 4: 跑测试验证通过**

Run: `pytest tests/test_kg_query.py::TestBuildCypher::test_kb_ids_filter_uses_any_on_array -v`
Expected: PASS

- [ ] **Step 5: 跑 query 全量测试回归**

Run: `pytest tests/test_kg_query.py -v`
Expected: 全部 PASS

- [ ] **Step 6: Commit**

```bash
git add app/kg/query.py tests/test_kg_query.py
git commit -m "fix(kg): 锚定 Cypher 的 kb_ids 过滤改 ANY 数组判断（R-15 三处之三）"
```

---

### Task 4: cleanup.py 新增 KB 级清理函数

**Files:**
- Modify: `app/kg/cleanup.py`（新增 KB 级清理 Cypher 常量与 `remove_kb_from_graph` 函数）
- Test: `tests/test_kg_cleanup.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_kg_cleanup.py` 末尾追加：

```python
from app.kg.cleanup import (
    DELETE_DOCUMENTS_BY_KB_CYPHER,
    REMOVE_KB_ID_FROM_ENTITIES_CYPHER,
    DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER,
    remove_kb_from_graph,
)


def test_kb_cleanup_cypher_uses_kb_ids_array_removal():
    """R-15: KB 级清理从 Entity.kb_ids 摘除，而非按 kb_id 删节点。"""
    # 1. 删该 KB 的所有 Document（Document.kb_id 单值，正确）
    assert "MATCH (d:Document {kb_id: $kb_id})" in DELETE_DOCUMENTS_BY_KB_CYPHER
    assert "DETACH DELETE d" in DELETE_DOCUMENTS_BY_KB_CYPHER
    # 2. 从 Entity.kb_ids 摘除该 kb_id
    assert "$kb_id IN coalesce(e.kb_ids, [])" in REMOVE_KB_ID_FROM_ENTITIES_CYPHER
    assert "SET e.kb_ids = [x IN coalesce(e.kb_ids, []) WHERE x <> $kb_id]" in REMOVE_KB_ID_FROM_ENTITIES_CYPHER
    # 3. 删孤立 Entity（kb_ids 空且无 MENTIONED_IN 关系）
    assert "coalesce(e.kb_ids, []) = []" in DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER
    assert "NOT (e)-[:MENTIONED_IN]->(:Document)" in DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER


@pytest.mark.asyncio
async def test_remove_kb_from_graph_runs_three_cleanup_queries():
    """KB 级清理按顺序执行三条 Cypher。"""
    session = MagicMock()
    session.run = AsyncMock()

    @asynccontextmanager
    async def _session(**kwargs):
        assert kwargs == {"database": "neo4j"}
        yield session

    driver = MagicMock()
    driver.session = _session

    await remove_kb_from_graph(driver=driver, kb_id="kb-1", database="neo4j")

    assert session.run.await_count == 3
    calls = session.run.await_args_list
    assert calls[0].args[0] == DELETE_DOCUMENTS_BY_KB_CYPHER
    assert calls[0].kwargs == {"kb_id": "kb-1"}
    assert calls[1].args[0] == REMOVE_KB_ID_FROM_ENTITIES_CYPHER
    assert calls[1].kwargs == {"kb_id": "kb-1"}
    assert calls[2].args[0] == DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER
    assert calls[2].kwargs == {}
```

- [ ] **Step 2: 跑测试验证失败**

Run: `pytest tests/test_kg_cleanup.py::test_kb_cleanup_cypher_uses_kb_ids_array_removal tests/test_kg_cleanup.py::test_remove_kb_from_graph_runs_three_cleanup_queries -v`
Expected: FAIL，`ImportError`（常量与函数尚未定义）

- [ ] **Step 3: 在 cleanup.py 新增 KB 级清理 Cypher 与函数**

在 `app/kg/cleanup.py` 的 `DELETE_ORPHAN_ENTITIES_CYPHER` 常量之后、`remove_document_from_graph` 函数之前追加：

```python
# ──────────────────── KB 级清理（R-15 修复） ────────────────────
# 与文件级清理同款"摘除 + 删孤立"模式，但维度从 document_id 扩展到 kb_id。
# Document.kb_id 保持单值（一个文档只属于一个 KB），直接按 kb_id 删；
# Entity.kb_ids 是数组（跨 KB 共享），摘除该 kb_id 后，仅删彻底孤立的 Entity。

DELETE_DOCUMENTS_BY_KB_CYPHER = """
MATCH (d:Document {kb_id: $kb_id})
DETACH DELETE d
""".strip()

REMOVE_KB_ID_FROM_ENTITIES_CYPHER = """
MATCH (e:Entity)
WHERE $kb_id IN coalesce(e.kb_ids, [])
SET e.kb_ids = [x IN coalesce(e.kb_ids, []) WHERE x <> $kb_id]
""".strip()

DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER = """
MATCH (e:Entity)
WHERE coalesce(e.kb_ids, []) = [] AND NOT (e)-[:MENTIONED_IN]->(:Document)
DETACH DELETE e
""".strip()


async def remove_kb_from_graph(
    *,
    driver: "AsyncDriver",
    kb_id: str,
    database: str,
) -> None:
    """删除整个 KB 在图谱中的残留，保留仍被其他 KB 引用的共享 Entity。

    顺序：
    1. 删除该 KB 的所有 Document 节点（及其 MENTIONED_IN 关系）。
    2. 从所有 Entity.kb_ids 中摘除当前 kb_id（保留共享 Entity）。
    3. 删除已经没有任何 KB 引用、也没有任何 Document 指向的孤立 Entity。

    函数幂等：Document/Entity 不存在时 Cypher MATCH 无结果直接跳过。
    """
    async with driver.session(database=database) as sess:
        await sess.run(DELETE_DOCUMENTS_BY_KB_CYPHER, kb_id=kb_id)
        await sess.run(REMOVE_KB_ID_FROM_ENTITIES_CYPHER, kb_id=kb_id)
        await sess.run(DELETE_ORPHAN_ENTITIES_AFTER_KB_CYPHER)

    logger.info("Neo4j KB 图谱已清理 kb_id=%s", kb_id)
```

并在文件末尾 `__all__`（若有）或确保导出新增符号；若 cleanup.py 无 `__all__`，则无需额外操作（已通过 `from app.kg.cleanup import ...` 可直接导入）。

- [ ] **Step 4: 跑测试验证通过**

Run: `pytest tests/test_kg_cleanup.py -v`
Expected: 全部 PASS（含原有文件级清理测试 + 新增 KB 级清理测试）

- [ ] **Step 5: Commit**

```bash
git add app/kg/cleanup.py tests/test_kg_cleanup.py
git commit -m "feat(kg): 新增 KB 级清理 remove_kb_from_graph（摘除 kb_ids + 删孤立）"
```

---

### Task 5: cleanup_reaper_task.py KB 级清理改调 remove_kb_from_graph

**Files:**
- Modify: `app/tasks/cleanup_reaper_task.py:130-155`（`_try_cleanup_kb_neo4j` 函数）
- Test: `tests/test_kb_compensation.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_kb_compensation.py` 末尾追加（用 mock 验证调用 `remove_kb_from_graph` 而非内联 `MATCH (n {kb_id}) DETACH DELETE`）：

```python
@pytest.mark.asyncio
async def test_try_cleanup_kb_neo4j_uses_remove_kb_from_graph(monkeypatch):
    """R-15: KB 级清理必须调用 remove_kb_from_graph，而非旧的内联 DETACH DELETE。"""
    from app.tasks import cleanup_reaper_task

    called = {}

    async def _fake_remove_kb(*, driver, kb_id, database):
        called["kb_id"] = kb_id
        called["database"] = database

    monkeypatch.setattr(
        "app.tasks.cleanup_reaper_task.remove_kb_from_graph", _fake_remove_kb
    )
    # mock get_neo4j_driver 返回一个假 driver
    monkeypatch.setattr(
        "app.tasks.cleanup_reaper_task.get_neo4j_driver", lambda: object()
    )

    await cleanup_reaper_task._try_cleanup_kb_neo4j(uuid.UUID("00000000-0000-0000-0000-000000000001"))

    assert called["kb_id"] == "00000000-0000-0000-0000-000000000001"
```

- [ ] **Step 2: 跑测试验证失败**

Run: `pytest tests/test_kb_compensation.py::test_try_cleanup_kb_neo4j_uses_remove_kb_from_graph -v`
Expected: FAIL，当前 `_try_cleanup_kb_neo4j` 内联 `MATCH (n {kb_id: $kb_id}) DETACH DELETE n`，未调用 `remove_kb_from_graph`

- [ ] **Step 3: 改 _try_cleanup_kb_neo4j**

将 `app/tasks/cleanup_reaper_task.py:130-155` 的 `_try_cleanup_kb_neo4j` 函数体（含内联 Cypher 部分）替换为调用 `remove_kb_from_graph`：

```python
async def _try_cleanup_kb_neo4j(kb_id: uuid.UUID) -> bool:
    """清理 KB 在 Neo4j 的子图，幂等。R-15: 改调 remove_kb_from_graph（摘除 kb_ids + 删孤立）。"""
    try:
        from app.core.config import get_settings
        from app.kg.cleanup import remove_kb_from_graph
        from app.kg.neo4j_client import get_neo4j_driver

        driver = get_neo4j_driver()
        settings = get_settings()
        await remove_kb_from_graph(
            driver=driver,
            kb_id=str(kb_id),
            database=settings.neo4j_database,
        )
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "cleanup_reaper: KB Neo4j 清理重试失败 kb_id=%s err=%s",
            kb_id,
            e,
        )
        return False
```

- [ ] **Step 4: 跑测试验证通过**

Run: `pytest tests/test_kb_compensation.py::test_try_cleanup_kb_neo4j_uses_remove_kb_from_graph -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/tasks/cleanup_reaper_task.py tests/test_kb_compensation.py
git commit -m "fix(kg): KB 级清理改调 remove_kb_from_graph（R-15 三处配套）"
```

---

### Task 6: 存量数据迁移脚本

**Files:**
- Create: `scripts/migrate_kb_id_to_kb_ids.py`

- [ ] **Step 1: 写迁移脚本**

创建 `scripts/migrate_kb_id_to_kb_ids.py`：

```python
"""一次性迁移：将存量 Entity 节点的 kb_id 单值转为 kb_ids 数组（R-15）。

使用方法：
    uv run python -m scripts.migrate_kb_id_to_kb_ids

幂等：已迁移的 Entity（kb_ids 已存在、kb_id 已移除）会被跳过。
"""
import asyncio
import logging

from app.core.config import get_settings
from app.kg.neo4j_client import close_neo4j, get_neo4j_driver, init_neo4j

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MIGRATE_CYPHER = """
MATCH (e:Entity)
WHERE e.kb_id IS NOT NULL AND e.kb_ids IS NULL
SET e.kb_ids = [e.kb_id]
REMOVE e.kb_id
RETURN count(e) AS migrated
""".strip()


async def main() -> None:
    await init_neo4j()
    driver = get_neo4j_driver()
    settings = get_settings()
    async with driver.session(database=settings.neo4j_database) as sess:
        result = await sess.run(MIGRATE_CYPHER)
        record = await result.single()
        migrated = record["migrated"] if record else 0
        logger.info("迁移完成：共 %d 个 Entity 从 kb_id 转为 kb_ids", migrated)
    await close_neo4j()


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 2: 手动验证脚本语法**

Run: `uv run python -c "import ast; ast.parse(open('scripts/migrate_kb_id_to_kb_ids.py').read())"`
Expected: 无输出（语法正确）

- [ ] **Step 3: 在测试库跑一次迁移（手动）**

前提：测试库有存量 `kb_id` 单值的 Entity。在 Neo4j 测试库执行迁移：

Run: `uv run python -m scripts.migrate_kb_id_to_kb_ids`
Expected: 日志输出 "迁移完成：共 N 个 Entity 从 kb_id 转为 kb_ids"

迁移后在 Neo4j Browser 验证：

```cypher
MATCH (e:Entity) WHERE e.kb_id IS NOT NULL RETURN count(e)
```
Expected: 返回 0（所有 Entity 的 kb_id 已移除）

```cypher
MATCH (e:Entity) WHERE e.kb_ids IS NOT NULL RETURN count(e)
```
Expected: 返回存量 Entity 总数

- [ ] **Step 4: Commit**

```bash
git add scripts/migrate_kb_id_to_kb_ids.py
git commit -m "chore(kg): 新增 Entity kb_id→kb_ids 存量迁移脚本（R-15）"
```

---

### Task 7: 跨 KB 共享实体端到端集成测试

**Files:**
- Test: `tests/test_kb_compensation.py`

- [ ] **Step 1: 写集成测试**

在 `tests/test_kb_compensation.py` 末尾追加（用 `client` fixture，真 PG + 真 Neo4j）：

```python
@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_DB, reason="需要测试库")
async def test_cross_kb_shared_entity_survives_kb_deletion(client):
    """R-15 端到端：KB_A 和 KB_B 共享同一实体，删 KB_A 后共享实体仍存在且 KB_B 可锚定。"""
    # 1. 在 Neo4j 直接写入两个 KB 共享的 Entity（模拟入库结果）
    from app.kg.neo4j_client import get_neo4j_driver
    from app.core.config import get_settings

    driver = get_neo4j_driver()
    settings = get_settings()
    kb_a = "00000000-0000-0000-0000-00000000000a"
    kb_b = "00000000-0000-0000-0000-00000000000b"
    doc_a = "doc-a"
    doc_b = "doc-b"

    async with driver.session(database=settings.neo4j_database) as sess:
        # 建两个 Document（分属 KB_A / KB_B）
        await sess.run(
            "MERGE (d:Document {document_id: $did}) SET d.kb_id = $kid, d.title = $t",
            did=doc_a, kid=kb_a, t="doc-a",
        )
        await sess.run(
            "MERGE (d:Document {document_id: $did}) SET d.kb_id = $kid, d.title = $t",
            did=doc_b, kid=kb_b, t="doc-b",
        )
        # 建一个共享 Entity（先由 KB_A 写入，再由 KB_B 追加 kb_ids）
        await sess.run(
            """
            MERGE (e:Entity {name: $name, type: $type})
            ON CREATE SET e.document_ids = [$did], e.kb_ids = [$kid]
            ON MATCH SET e.document_ids = coalesce(e.document_ids, []) + $did,
                        e.kb_ids = CASE WHEN $kid IN coalesce(e.kb_ids,[]) THEN e.kb_ids ELSE coalesce(e.kb_ids,[])+$kid END
            """,
            name="共享实体", type="OTHER", did=doc_a, kid=kb_a,
        )
        await sess.run(
            """
            MERGE (e:Entity {name: $name, type: $type})
            ON CREATE SET e.document_ids = [$did], e.kb_ids = [$kid]
            ON MATCH SET e.document_ids = CASE WHEN $did IN coalesce(e.document_ids,[]) THEN e.document_ids ELSE coalesce(e.document_ids,[])+$did END,
                        e.kb_ids = CASE WHEN $kid IN coalesce(e.kb_ids,[]) THEN e.kb_ids ELSE coalesce(e.kb_ids,[])+$kid END
            MERGE (e)-[:MENTIONED_IN {chunk_id: 0}]->(d:Document {document_id: $did})
            """,
            name="共享实体", type="OTHER", did=doc_b, kid=kb_b,
        )

    # 2. 调用 KB 级清理删除 KB_A
    from app.kg.cleanup import remove_kb_from_graph
    await remove_kb_from_graph(driver=driver, kb_id=kb_a, database=settings.neo4j_database)

    # 3. 断言：共享 Entity 仍存在，kb_ids 仅剩 KB_B
    async with driver.session(database=settings.neo4j_database) as sess:
        result = await sess.run(
            "MATCH (e:Entity {name: '共享实体'}) RETURN e.kb_ids AS kb_ids"
        )
        record = await result.single()
        assert record is not None, "共享实体不应被删除"
        assert kb_a not in record["kb_ids"], "KB_A 应已从 kb_ids 摘除"
        assert kb_b in record["kb_ids"], "KB_B 应仍在 kb_ids 中"

    # 4. 断言：KB_B 的锚定查询能命中该共享实体
    from app.kg.query import execute_graph_query
    records = await execute_graph_query(
        driver=driver,
        entity_name="共享实体",
        entity_type="OTHER",
        relation_types=None,
        max_hops=1,
        kb_ids=[kb_b],
    )
    assert len(records) > 0, "KB_B 查询应能锚定到共享实体（R-15 查询路径）"

    # 5. 清理测试数据
    async with driver.session(database=settings.neo4j_database) as sess:
        await sess.run("MATCH (e:Entity {name: '共享实体'}) DETACH DELETE e")
        await sess.run("MATCH (d:Document) WHERE d.document_id IN [$a,$b] DETACH DELETE d", a=doc_a, b=doc_b)
```

- [ ] **Step 2: 跑集成测试验证通过**

Run: `pytest tests/test_kb_compensation.py::test_cross_kb_shared_entity_survives_kb_deletion -v`
Expected: PASS

若 FAIL，检查：
- 共享 Entity 是否正确写入 kb_ids 数组（Task 1/2 的 Cypher）
- KB 级清理是否摘除而非删除（Task 4/5）
- 锚定查询是否用 `ANY(x IN coalesce(start.kb_ids,[]))`（Task 3）

- [ ] **Step 3: Commit**

```bash
git add tests/test_kb_compensation.py
git commit -m "test(kg): 新增跨 KB 共享实体清理与锚定端到端测试（R-15 验收）"
```

---

## Self-Review

**1. Spec coverage（对照 R-15 修复要求）：**
- 写入改 `kb_ids` 数组（ON CREATE 初始化、ON MATCH 追加）→ Task 1（单条）+ Task 2（批量）✓
- 查询锚定改 `ANY(x IN e.kb_ids WHERE x IN $kb_ids)` → Task 3 ✓
- KB 级清理改"摘除数组元素 + 删孤立实体"复用文件级清理模式 → Task 4（新增函数）+ Task 5（改调用）✓
- 三处同 PR → Task 1-5 在同一 plan，执行时同一分支 ✓
- 存量数据迁移 → Task 6 ✓
- 跨 KB 共享实体场景验收 → Task 7 ✓

**2. Placeholder scan：** 无 TBD/TODO/"add error handling"等占位符，每步含实际 Cypher/Python/命令 ✓

**3. Type consistency：**
- `kb_ids` 全程为数组类型，Cypher 中用 `coalesce(e.kb_ids, [])` 防空 ✓
- `remove_kb_from_graph` 签名 `(*, driver, kb_id, database)` 与现有 `remove_document_from_graph` 一致 ✓
- 测试中 `kb_a`/`kb_b` 用字符串 UUID，与 Cypher 参数类型一致 ✓

**4. Document.kb_id 不变的一致性：** Document 节点 `kb_id` 保持单值（一个文档只属于一个 KB），`DELETE_DOCUMENTS_BY_KB_CYPHER` 仍按 `{kb_id: $kb_id}` 匹配 Document，与 `remove_document_from_graph` 的 `DELETE_DOCUMENT_CYPHER` 一致 ✓
