"""向量优先的 Light-Graph 触发与结果融合逻辑。

该模块不执行外部 IO，仅决定何时调用图谱，以及如何把图谱补召回结果
合并回初始混合检索结果。图谱结果不能替换初始召回，避免实体抽取误差
导致正确文档被硬过滤掉。
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.rag.hybrid_retriever import HybridSearchResult

# 关系型问题优先触发图谱；普通事实问题保持向量主链路。
_RELATION_PATTERNS = (
    r"关系|关联|影响|原因|导致|依赖|上下游|前置|后置|来源|归因|区别|对比|联系|相关",
    r"如何影响|为什么|因果|拓扑|链路|流程",
)
_RELATION_RE = re.compile("|".join(_RELATION_PATTERNS))


def is_relation_query(query: str) -> bool:
    """判断问题是否明显需要实体关系扩展。"""
    return bool(query and _RELATION_RE.search(query))


def should_trigger_light_graph(
    query: str,
    results: Sequence[HybridSearchResult],
    *,
    enabled: bool,
    trigger_score: float,
) -> bool:
    """向量初召回后决定是否进入 Light-Graph。

    关系型问题即使初始召回为空也允许触发，以便图谱标签补召回；
    其他问题仅在初始结果为空或最高分低于阈值时触发，避免每个请求
    都付出 NER + Neo4j 成本。
    """
    if not enabled:
        return False
    if is_relation_query(query):
        return True
    # 极短且没有疑问词的实体查询通常就是“核心节点”查找（如人名/机构名）。
    # 长文本事实问答仍遵循分数门控，避免把所有请求都送入 NER。
    compact_query = (query or "").strip()
    if len(compact_query) <= 8 and not re.search(r"什么|多少|如何|怎么|是否|吗|？|\?", compact_query):
        return True
    if not results:
        return False
    try:
        best_score = max(float(item.score or 0.0) for item in results)
    except (TypeError, ValueError):
        best_score = 0.0
    return best_score < trigger_score


def merge_light_graph_results(
    initial: Sequence[HybridSearchResult],
    expanded: Sequence[HybridSearchResult],
    *,
    top_k: int,
) -> list[HybridSearchResult]:
    """合并向量初召回与图谱标签补召回，按分数去重并限制数量。"""
    if top_k < 1:
        top_k = 1

    merged: dict[tuple[str, str], HybridSearchResult] = {}
    for item in [*initial, *expanded]:
        # 正常情况下 chunk_id 唯一；缺失时用文档 + 内容避免重复上下文。
        key = (
            str(item.chunk_id) if item.chunk_id is not None else item.document_id,
            item.content,
        )
        current = merged.get(key)
        if current is None or float(item.score or 0.0) > float(current.score or 0.0):
            merged[key] = item

    return sorted(
        merged.values(),
        key=lambda item: float(item.score or 0.0),
        reverse=True,
    )[:top_k]


__all__ = [
    "is_relation_query",
    "should_trigger_light_graph",
    "merge_light_graph_results",
]
