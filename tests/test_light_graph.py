"""Light-Graph 门控与结果融合单测。"""

from app.rag.hybrid_retriever import HybridSearchResult
from app.rag.light_graph import (
    merge_light_graph_results,
    should_trigger_light_graph,
)


def _result(chunk_id: int, score: float) -> HybridSearchResult:
    return HybridSearchResult(
        chunk_id=chunk_id,
        content=f"chunk-{chunk_id}",
        document_id="doc",
        score=score,
    )


def test普通事实高置信度不触发图谱():
    assert not should_trigger_light_graph(
        "北京的年降水量是多少",
        [_result(1, 0.9)],
        enabled=True,
        trigger_score=0.45,
    )


def test关系型问题触发图谱():
    assert should_trigger_light_graph(
        "台风会如何影响副热带高压",
        [_result(1, 0.9)],
        enabled=True,
        trigger_score=0.45,
    )


def test低置信度触发图谱且空结果不触发普通问题():
    assert should_trigger_light_graph(
        "一个冷门术语是什么",
        [_result(1, 0.2)],
        enabled=True,
        trigger_score=0.45,
    )
    assert not should_trigger_light_graph(
        "一个冷门术语是什么",
        [],
        enabled=True,
        trigger_score=0.45,
    )


def test融合结果保留初始命中并按分数去重():
    merged = merge_light_graph_results(
        [_result(1, 0.8), _result(2, 0.7)],
        [_result(1, 0.6), _result(3, 0.75)],
        top_k=3,
    )
    assert [item.chunk_id for item in merged] == [1, 3, 2]
