from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from app.evaluation.dataset import ExpectedCitation, ExpectedTool
from app.evaluation.metrics import (
    CaseEvaluationResult,
    aggregate_results,
    compare_tool_calls,
    compute_citation_correctness,
    compute_retrieval_metrics,
    percentile,
)


def _case(item_id: str, semantic_group: str | None, **overrides: object) -> CaseEvaluationResult:
    values: dict[str, object] = {
        "item_id": item_id,
        "semantic_group": semantic_group,
        "category": "fact",
        "status": "completed",
    }
    values.update(overrides)
    return CaseEvaluationResult.model_validate(values)


def test_case_result_is_json_friendly_and_rejects_out_of_range_scores() -> None:
    result = _case(
        "case-1",
        "group-1",
        retrieval_recall_at_5=1.0,
        raw={"trace": ["a", 1, True]},
    )

    assert result.model_dump(mode="json")["raw"] == {"trace": ["a", 1, True]}
    with pytest.raises(ValidationError):
        _case("case-2", "group-2", task_success=1.01)
    with pytest.raises(ValidationError):
        _case("case-3", "group-3", citation_correctness=-0.01)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task_success", float("nan")),
        ("task_success", float("inf")),
        ("latency_ms", float("nan")),
        ("latency_ms", float("inf")),
        ("estimated_cost", float("nan")),
        ("estimated_cost", float("inf")),
    ],
)
def test_case_result_rejects_non_finite_numbers(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        _case("case-non-finite", None, **{field: value})


def test_case_result_defaults_semantic_group_to_none() -> None:
    result = CaseEvaluationResult.model_validate(
        {"item_id": "case-no-group", "category": "fact", "status": "completed"}
    )

    assert result.semantic_group is None


def test_retrieval_metrics_match_basename_case_chunk_content_and_do_not_reuse_actual() -> None:
    expected = [
        ExpectedCitation(document_name="Guide.MD", chunk_id="chunk-1", content_contains="关键句"),
        ExpectedCitation(document_name="guide.md"),
        ExpectedCitation(document_name="other.md"),
    ]
    actual = [
        {
            "document_name": r"C:\\knowledge\\guide.md",
            "chunk_id": "chunk-1",
            "snippet": "前缀关键句后缀",
        },
        {"document_name": "/tmp/OTHER.MD", "content": "内容"},
    ]

    metrics = compute_retrieval_metrics(expected, actual)

    assert metrics == pytest.approx(
        {
            "retrieval_recall_at_5": 2 / 3,
            "retrieval_recall_at_10": 2 / 3,
            "precision_at_5": 2 / 5,
            "mrr": 1.0,
            "ndcg_at_10": (1 + 1 / math.log2(3)) / (1 + 1 / math.log2(3) + 1 / math.log2(4)),
        }
    )


def test_retrieval_metrics_use_rank_and_return_none_without_expected() -> None:
    expected = [{"document_name": "target.md"}]
    actual = [
        {"document_name": "miss.md"},
        {"document_name": "target.md"},
    ]

    metrics = compute_retrieval_metrics(expected, actual)

    assert metrics["retrieval_recall_at_5"] == 1.0
    assert metrics["precision_at_5"] == 0.2
    assert metrics["mrr"] == 0.5
    assert metrics["ndcg_at_10"] == pytest.approx(1 / math.log2(3))
    assert all(value is None for value in compute_retrieval_metrics([], actual).values())


def test_citation_correctness_requires_all_declared_constraints() -> None:
    expected = [
        {"document_name": "a.md", "chunk_id": "c1", "content_contains": "needle"},
        {"document_name": "b.md", "content_contains": "missing"},
    ]
    actual = [
        {"document_name": "/docs/A.MD", "chunk_id": "c1", "content": "a needle here"},
        {"document_name": "b.md", "snippet": "different"},
    ]

    assert compute_citation_correctness(expected, actual) == 0.5
    assert compute_citation_correctness([], actual) is None


def test_compare_tool_calls_scores_order_and_exact_json_arguments() -> None:
    expected = [
        ExpectedTool(name="search", arguments={"q": "x", "limit": 5}),
        ExpectedTool(name="lookup", arguments={"id": 1}),
    ]
    actual = [
        {"name": "search", "args": {"limit": 5, "q": "x"}},
        {"name": "other", "args": {"id": 1}},
        {"name": "lookup", "args": {"id": 1}},
    ]

    assert compare_tool_calls(expected, actual) == {
        "tool_selection_accuracy": 1 / 3,
        "tool_argument_accuracy": 1 / 3,
    }
    assert compare_tool_calls([], []) == {
        "tool_selection_accuracy": None,
        "tool_argument_accuracy": None,
    }
    assert compare_tool_calls(expected, []) == {
        "tool_selection_accuracy": 0.0,
        "tool_argument_accuracy": 0.0,
    }


def test_compare_tool_calls_uses_json_types_but_ignores_object_key_order() -> None:
    expected = [
        {"name": "first", "arguments": {"enabled": True}},
        {"name": "second", "arguments": {"limit": 1, "ratio": 2.0}},
    ]
    actual = [
        {"name": "first", "args": {"enabled": 1}},
        {"name": "second", "args": {"ratio": 2, "limit": 1.0}},
    ]

    metrics = compare_tool_calls(expected, actual)

    assert metrics["tool_selection_accuracy"] == 1.0
    assert metrics["tool_argument_accuracy"] == 0.5


def test_compare_tool_calls_ignores_internal_kb_scope_argument() -> None:
    """SSE 为 KB-06 展示的内部范围字段不能算作模型工具参数。"""
    metrics = compare_tool_calls(
        [{"name": "search", "arguments": {"query": "天气", "top_k": 5}}],
        [{"name": "search", "args": {"query": "天气", "top_k": 5, "_kb_ids": ["kb-1"]}}],
    )

    assert metrics == {
        "tool_selection_accuracy": 1.0,
        "tool_argument_accuracy": 1.0,
    }


def test_citation_matching_uses_augmenting_path_for_maximum_match() -> None:
    expected = [
        {"document_name": "guide.md"},
        {"document_name": "guide.md", "chunk_id": "strict"},
    ]
    actual = [
        {"document_name": "GUIDE.MD", "chunk_id": "strict"},
        {"document_name": "guide.md", "chunk_id": "other"},
    ]

    metrics = compute_retrieval_metrics(expected, actual)

    assert metrics["retrieval_recall_at_5"] == 1.0
    assert compute_citation_correctness(expected, actual) == 1.0


@pytest.mark.parametrize(
    ("values", "percentage", "expected"),
    [
        ([], 50, None),
        ([7.0], 0, 7.0),
        ([7.0], 100, 7.0),
        ([0.0, 10.0], 50, 5.0),
        ([0.0, 10.0, 20.0, 30.0], 95, 28.5),
    ],
)
def test_percentile_uses_linear_interpolation(
    values: list[float], percentage: float, expected: float | None
) -> None:
    assert percentile(values, percentage) == expected


def test_percentile_rejects_percentage_outside_closed_interval() -> None:
    with pytest.raises(ValueError):
        percentile([1.0], -0.1)
    with pytest.raises(ValueError):
        percentile([1.0], 100.1)


def test_aggregate_results_macro_averages_groups_and_tracks_coverage() -> None:
    results = [
        _case(
            "a-1",
            "group-a",
            retrieval_recall_at_5=1.0,
            task_success=1.0,
            latency_ms=100,
            input_tokens=10,
            output_tokens=None,
            estimated_cost=0.2,
        ),
        _case(
            "a-2",
            "group-a",
            retrieval_recall_at_5=0.0,
            task_success=None,
            latency_ms=200,
            input_tokens=None,
            output_tokens=None,
            estimated_cost=None,
        ),
        _case(
            "b-1",
            "group-b",
            retrieval_recall_at_5=1.0,
            task_success=0.0,
            latency_ms=300,
            input_tokens=None,
            output_tokens=30,
            estimated_cost=0.3,
        ),
        _case(
            "failed",
            None,
            status="failed",
            error="timeout",
            latency_ms=999,
            retrieval_recall_at_5=None,
        ),
        _case("skipped", None, status="skipped", error="disabled"),
    ]

    aggregate = aggregate_results(results)

    assert aggregate["raw_case_count"] == 5
    assert aggregate["effective_semantic_group_count"] == 4
    assert aggregate["status_counts"] == {"completed": 3, "failed": 1, "skipped": 1}
    assert aggregate["error_rate"] == 0.2
    assert aggregate["retrieval_recall_at_5"] == 0.75
    assert aggregate["task_success"] == 0.5
    assert aggregate["latency_p50_ms"] == 200
    assert aggregate["latency_p95_ms"] == 290
    assert aggregate["input_tokens"] == 10
    assert aggregate["output_tokens"] == 30
    assert aggregate["input_token_coverage"] == 1 / 3
    assert aggregate["output_token_coverage"] == 1 / 3
    assert aggregate["token_coverage"] == 0.0
    assert aggregate["estimated_cost"] == 0.5
    assert aggregate["cost_coverage"] == 2 / 3


def test_aggregate_results_handles_empty_input_without_fabricated_values() -> None:
    aggregate = aggregate_results([])

    assert aggregate["raw_case_count"] == 0
    assert aggregate["effective_semantic_group_count"] == 0
    assert aggregate["status_counts"] == {"completed": 0, "failed": 0, "skipped": 0}
    assert aggregate["error_rate"] == 0.0
    assert aggregate["retrieval_recall_at_5"] is None
    assert aggregate["latency_p50_ms"] is None
    assert aggregate["input_token_coverage"] == 0.0
    assert aggregate["output_token_coverage"] == 0.0
    assert aggregate["token_coverage"] == 0.0
    assert aggregate["cost_coverage"] == 0.0


def test_aggregate_group_keys_cannot_collide_with_ungrouped_item_ids() -> None:
    results = [
        _case("x", "__item__:y", task_success=1.0),
        _case("y", None, task_success=0.0),
    ]

    aggregate = aggregate_results(results)

    assert aggregate["effective_semantic_group_count"] == 2
    assert aggregate["task_success"] == 0.5


def test_aggregate_quality_metrics_ignore_failed_and_skipped_scores() -> None:
    results = [
        _case("completed", "completed-group", task_success=1.0),
        _case("failed", "failed-group", status="failed", task_success=0.0),
        _case("skipped", "skipped-group", status="skipped", task_success=0.0),
    ]

    assert aggregate_results(results)["task_success"] == 1.0


def test_aggregate_cost_is_none_when_all_completed_costs_are_unknown() -> None:
    results = [
        _case("unknown-1", "group-1", estimated_cost=None),
        _case("unknown-2", "group-2", estimated_cost=None),
    ]

    aggregate = aggregate_results(results)

    assert aggregate["estimated_cost"] is None
    assert aggregate["cost_coverage"] == 0.0


def test_aggregate_preserves_a_known_zero_cost() -> None:
    results = [
        _case("zero", "group-1", estimated_cost=0.0),
        _case("unknown", "group-2", estimated_cost=None),
    ]

    aggregate = aggregate_results(results)

    assert aggregate["estimated_cost"] == 0.0
    assert aggregate["cost_coverage"] == 0.5
