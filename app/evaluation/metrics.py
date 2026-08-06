"""固定评估集的纯指标计算。"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from app.evaluation.dataset import EvaluationCategory, ExpectedCitation, ExpectedTool

EvaluationStatus = Literal["completed", "failed", "skipped"]

_QUALITY_METRICS = (
    "retrieval_recall_at_5",
    "retrieval_recall_at_10",
    "precision_at_5",
    "mrr",
    "ndcg_at_10",
    "citation_correctness",
    "graph_requirement_met",
    "tool_selection_accuracy",
    "tool_argument_accuracy",
    "authorization_correctness",
    "task_success",
)


class CaseEvaluationResult(BaseModel):
    """单个评估项的可持久化结果。"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    item_id: str = Field(min_length=1)
    semantic_group: str | None = None
    category: EvaluationCategory
    status: EvaluationStatus
    error: str | None = None
    retrieval_recall_at_5: float | None = Field(default=None, ge=0, le=1)
    retrieval_recall_at_10: float | None = Field(default=None, ge=0, le=1)
    precision_at_5: float | None = Field(default=None, ge=0, le=1)
    mrr: float | None = Field(default=None, ge=0, le=1)
    ndcg_at_10: float | None = Field(default=None, ge=0, le=1)
    citation_correctness: float | None = Field(default=None, ge=0, le=1)
    graph_requirement_met: float | None = Field(default=None, ge=0, le=1)
    tool_selection_accuracy: float | None = Field(default=None, ge=0, le=1)
    tool_argument_accuracy: float | None = Field(default=None, ge=0, le=1)
    authorization_correctness: float | None = Field(default=None, ge=0, le=1)
    task_success: float | None = Field(default=None, ge=0, le=1)
    latency_ms: float | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost: float | None = Field(default=None, ge=0)
    raw: dict[str, JsonValue] | None = None


def _field(value: object, name: str, *aliases: str) -> Any:
    if isinstance(value, Mapping):
        for candidate in (name, *aliases):
            if candidate in value:
                return value[candidate]
        return None
    for candidate in (name, *aliases):
        if hasattr(value, candidate):
            return getattr(value, candidate)
    return None


def _json_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


def _basename(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].casefold()


def _citation_matches(expected: object, actual: object) -> bool:
    if _basename(_field(expected, "document_name")) != _basename(_field(actual, "document_name")):
        return False

    expected_chunk_id = _field(expected, "chunk_id")
    if expected_chunk_id not in (None, "") and expected_chunk_id != _field(actual, "chunk_id"):
        return False

    content_contains = _field(expected, "content_contains")
    if content_contains not in (None, ""):
        contents = (_field(actual, "content"), _field(actual, "snippet"))
        if not any(
            isinstance(content, str) and content_contains in content for content in contents
        ):
            return False
    return True


def _ranked_unique_matches(expected: Sequence[object], actual: Sequence[object]) -> list[int]:
    """按实际结果顺序增量求二分图最大匹配，返回每个排名是否新增命中。"""
    expected_to_actual: dict[int, int] = {}

    def assign(actual_index: int, seen_expected: set[int]) -> bool:
        for expected_index, expected_item in enumerate(expected):
            if expected_index in seen_expected:
                continue
            if not _citation_matches(expected_item, actual[actual_index]):
                continue
            seen_expected.add(expected_index)
            previous_actual = expected_to_actual.get(expected_index)
            if previous_actual is None or assign(previous_actual, seen_expected):
                expected_to_actual[expected_index] = actual_index
                return True
        return False

    return [int(assign(index, set())) for index in range(len(actual))]


def compute_retrieval_metrics(
    expected: Sequence[ExpectedCitation | Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any] | BaseModel],
) -> dict[str, float | None]:
    """计算引用约束下的 Recall、Precision、MRR 和二元 nDCG。"""
    if not expected:
        return {
            "retrieval_recall_at_5": None,
            "retrieval_recall_at_10": None,
            "precision_at_5": None,
            "mrr": None,
            "ndcg_at_10": None,
        }

    relevances = _ranked_unique_matches(expected, actual[:10])
    hits_at_5 = sum(relevances[:5])
    hits_at_10 = sum(relevances)
    first_relevant_rank = next(
        (rank for rank, relevant in enumerate(relevances, start=1) if relevant), None
    )
    dcg = sum(relevant / math.log2(rank + 1) for rank, relevant in enumerate(relevances, start=1))
    ideal_count = min(len(expected), 10)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {
        "retrieval_recall_at_5": hits_at_5 / len(expected),
        "retrieval_recall_at_10": hits_at_10 / len(expected),
        "precision_at_5": hits_at_5 / 5,
        "mrr": 0.0 if first_relevant_rank is None else 1 / first_relevant_rank,
        "ndcg_at_10": dcg / idcg,
    }


def compute_citation_correctness(
    expected: Sequence[ExpectedCitation | Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any] | BaseModel],
) -> float | None:
    """计算满足全部引用约束且不重复使用实际引用的预期占比。"""
    if not expected:
        return None
    return sum(_ranked_unique_matches(expected, actual)) / len(expected)


def compare_tool_calls(
    expected: Sequence[ExpectedTool | Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any] | BaseModel],
) -> dict[str, float | None]:
    """按调用位置比较工具名称和完整 JSON 参数。"""
    denominator = max(len(expected), len(actual))
    if denominator == 0:
        return {
            "tool_selection_accuracy": None,
            "tool_argument_accuracy": None,
        }

    selection_hits = 0
    argument_hits = 0
    for index in range(min(len(expected), len(actual))):
        expected_name = _field(expected[index], "name")
        actual_name = _field(actual[index], "name")
        if expected_name != actual_name:
            continue
        selection_hits += 1
        expected_arguments = _field(expected[index], "arguments", "args")
        actual_arguments = _field(actual[index], "args", "arguments")
        if isinstance(actual_arguments, Mapping):
            # KB-06 为前端展示注入的内部范围字段不是模型参数。
            actual_arguments = {
                key: value for key, value in actual_arguments.items() if key != "_kb_ids"
            }
        if _json_equal(expected_arguments, actual_arguments):
            argument_hits += 1
    return {
        "tool_selection_accuracy": selection_hits / denominator,
        "tool_argument_accuracy": argument_hits / denominator,
    }


def percentile(values: Sequence[float], percentage: float) -> float | None:
    """使用相邻秩之间的线性插值计算百分位数。"""
    if not 0 <= percentage <= 100:
        raise ValueError("percentage 必须位于 [0, 100]")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def aggregate_results(results: Sequence[CaseEvaluationResult]) -> dict[str, Any]:
    """按语义组宏平均质量指标，并汇总状态、耗时和用量。"""
    status_counts = Counter(result.status for result in results)
    completed = [result for result in results if result.status == "completed"]
    group_keys = {
        ("group", result.semantic_group)
        if result.semantic_group is not None
        else ("item", result.item_id)
        for result in results
    }
    aggregate: dict[str, Any] = {
        "raw_case_count": len(results),
        "effective_semantic_group_count": len(group_keys),
        "status_counts": {
            status: status_counts[status] for status in ("completed", "failed", "skipped")
        },
        "error_rate": status_counts["failed"] / len(results) if results else 0.0,
    }

    for metric in _QUALITY_METRICS:
        grouped_values: dict[tuple[str, str], list[float]] = defaultdict(list)
        for result in completed:
            value = getattr(result, metric)
            if value is None:
                continue
            key = (
                ("group", result.semantic_group)
                if result.semantic_group is not None
                else ("item", result.item_id)
            )
            grouped_values[key].append(value)
        group_means = [sum(values) / len(values) for values in grouped_values.values()]
        aggregate[metric] = sum(group_means) / len(group_means) if group_means else None

    latencies = [result.latency_ms for result in completed if result.latency_ms is not None]
    aggregate["latency_p50_ms"] = percentile(latencies, 50)
    aggregate["latency_p95_ms"] = percentile(latencies, 95)
    aggregate["input_tokens"] = sum(result.input_tokens or 0 for result in completed)
    aggregate["output_tokens"] = sum(result.output_tokens or 0 for result in completed)
    known_costs = [
        result.estimated_cost for result in completed if result.estimated_cost is not None
    ]
    aggregate["estimated_cost"] = sum(known_costs) if known_costs else None

    completed_count = len(completed)
    input_token_covered = sum(result.input_tokens is not None for result in completed)
    output_token_covered = sum(result.output_tokens is not None for result in completed)
    token_covered = sum(
        result.input_tokens is not None and result.output_tokens is not None for result in completed
    )
    cost_covered = sum(result.estimated_cost is not None for result in completed)
    aggregate["input_token_coverage"] = (
        input_token_covered / completed_count if completed_count else 0.0
    )
    aggregate["output_token_coverage"] = (
        output_token_covered / completed_count if completed_count else 0.0
    )
    aggregate["token_coverage"] = token_covered / completed_count if completed_count else 0.0
    aggregate["cost_coverage"] = cost_covered / completed_count if completed_count else 0.0
    return aggregate


__all__ = [
    "CaseEvaluationResult",
    "aggregate_results",
    "compare_tool_calls",
    "compute_citation_correctness",
    "compute_retrieval_metrics",
    "percentile",
]
