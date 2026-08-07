"""P0-01 运行器的纯逻辑契约测试。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.eval_compare as runner
from app.evaluation.dataset import load_evaluation_dataset


def _dataset():
    return load_evaluation_dataset(
        "data/evaluation/p0_baseline_v1.json",
        {"P0_EVAL_KB_ID": "00000000-0000-0000-0000-000000000001"},
    )


def test_mode_configuration_matches_p0_contract() -> None:
    assert runner.MODE_CONFIG["vector"]["retrieval_options"] == {
        "bm25_enable": False,
        "reranker_enable": False,
        "enable_graph_rag": False,
        "query_rewrite": "none",
    }
    assert runner.MODE_CONFIG["hybrid"]["retrieval_options"]["bm25_enable"] is True
    assert runner.MODE_CONFIG["hybrid"]["retrieval_options"]["enable_graph_rag"] is False
    assert runner.MODE_CONFIG["hybrid_graph"]["retrieval_options"]["enable_graph_rag"] is True
    assert runner.MODE_CONFIG["agent"]["retrieval_options"] is None


def test_dataset_selection_limits_cases_and_records_ids() -> None:
    dataset = _dataset()
    selected, selection = runner._select_dataset(dataset, offset=0, limit=1)
    assert len(selected.items) == 1
    assert selection == {
        "offset": 0,
        "limit": 1,
        "case_count": 1,
        "item_ids": ["fact-001"],
    }


def test_dataset_selection_rejects_empty_or_invalid_ranges() -> None:
    dataset = _dataset()
    with pytest.raises(ValueError, match="limit"):
        runner._select_dataset(dataset, limit=0)
    with pytest.raises(ValueError, match="未选中"):
        runner._select_dataset(dataset, offset=999)


def test_manifest_records_effective_models_and_relative_dataset_path(monkeypatch) -> None:
    dataset = _dataset()
    settings = SimpleNamespace(
        litellm_model="deepseek/deepseek-v4-flash",
        eval_llm_model=None,
        embedding_model="openai/Qwen/Qwen3-Embedding-8B",
        reranker_model=None,
    )
    monkeypatch.setattr(runner, "get_settings", lambda: settings)

    manifest = runner._manifest(
        runner.ROOT / "data" / "evaluation" / "p0_baseline_v1.json",
        dataset,
    )

    assert manifest["dataset"]["path"] == "data/evaluation/p0_baseline_v1.json"
    assert manifest["models"] == {
        "litellm_model": "deepseek/deepseek-v4-flash",
        "eval_llm_model": "deepseek/deepseek-v4-flash",
        "embedding_model": "openai/Qwen/Qwen3-Embedding-8B",
        "reranker_model": "BAAI/bge-reranker-v2-m3",
        "prompt_version": None,
    }


def test_runtime_environment_loads_project_dotenv_for_dataset_placeholders(monkeypatch) -> None:
    expected_kb_id = "00000000-0000-0000-0000-000000000002"

    def fake_load_dotenv(path: Path, *, override: bool) -> None:
        assert path == runner.ROOT / ".env"
        assert override is False
        monkeypatch.setenv("P0_EVAL_KB_ID", expected_kb_id)

    monkeypatch.delenv("P0_EVAL_KB_ID", raising=False)
    monkeypatch.setattr(runner, "load_dotenv", fake_load_dotenv)

    runner._load_runtime_environment()

    assert os.environ["P0_EVAL_KB_ID"] == expected_kb_id


def test_eval_entrypoint_uses_encoding_safe_logging(monkeypatch) -> None:
    """评估入口应复用项目日志初始化，避免 Windows 编码异常。"""
    logging_calls: list[bool] = []

    monkeypatch.setattr(
        runner,
        "setup_logging",
        lambda debug=False: logging_calls.append(debug),
    )
    monkeypatch.setattr(runner.asyncio, "run", lambda coroutine: coroutine.close())
    monkeypatch.setattr(sys, "argv", ["eval_compare.py", "--limit", "1"])

    runner.main()

    assert logging_calls == [False]


def test_rag_case_preserves_zero_usage_and_citation() -> None:
    item = _dataset().items[0]
    case = runner._rag_case(
        item,
        {
            "answer": "答案",
            "contexts": ["证据"],
            "source_citations": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost": 0.0,
        },
        {"input_tokens": 99, "output_tokens": 99, "estimated_cost": 99.0},
    )
    assert case.input_tokens == 0
    assert case.output_tokens == 0
    assert case.estimated_cost == 0.0
    assert case.raw["source_citations"] == []


@pytest.mark.asyncio
async def test_rag_runner_sends_ab_variant_options_and_metadata() -> None:
    dataset, _ = runner._select_dataset(_dataset(), limit=1)
    captured: dict[str, object] = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def __init__(self, body: dict):
            self._body = body

        def json(self):
            return self._body

    class FakeClient:
        async def post(self, path: str, json: dict):
            captured["path"] = path
            captured["json"] = json
            return FakeResponse({"eval_task_id": "task-1"})

        async def get(self, _path: str):
            return FakeResponse(
                {
                    "status": "completed",
                    "details": [{"answer": "答案", "source_citations": []}],
                    "raw": {"samples": [{}]},
                }
            )

    spec = runner.ABExperimentSpec(
        variant_id="rrf-k-17",
        label="RRF k=17",
        mode="hybrid",
        is_baseline=False,
        variable="rrf_k",
        value=17,
        retrieval_options={"bm25_enable": True, "rrf_k": 17},
    )
    result = await runner._run_rag(
        FakeClient(),
        dataset.items[0].kb_id,
        dataset,
        "hybrid",
        timeout_s=30,
        interval_s=0,
        retrieval_options=spec.retrieval_options,
        experiment_spec=spec,
    )

    assert captured["path"] == "/api/v2/knowledge-bases/00000000-0000-0000-0000-000000000001/evaluate"
    assert captured["json"]["name"] == "p2-rrf-k-17"
    assert captured["json"]["retrieval_options"] == {"bm25_enable": True, "rrf_k": 17}
    assert result["variant"]["variant_id"] == "rrf-k-17"


class _FakeSseResponse:
    async def aiter_lines(self):
        for line in (
            "event: message",
            'data: {"type":"text","content":"你好"}',
            "",
            "event: control",
            'data: {"type":"tool_start","tool":"search","args":{"query":"天气"}}',
            "",
            'data: {"type":"done"}',
            "",
        ):
            yield line


@pytest.mark.asyncio
async def test_sse_parser_collects_text_tools_and_done() -> None:
    answer, tools, events, done = await runner._read_sse(_FakeSseResponse())
    assert answer == "你好"
    assert tools == [{"name": "search", "arguments": {"query": "天气"}}]
    assert len(events) == 3
    assert done is True


class _FakeSseErrorResponse:
    async def aiter_lines(self):
        for line in (
            "event: message",
            'data: {"type":"text","content":"部分结果"}',
            "",
            'data: {"type":"error","code":50000,"message":"Agent 执行失败，请稍后重试"}',
            "",
        ):
            yield line


@pytest.mark.asyncio
async def test_sse_parser_keeps_error_event_without_marking_done() -> None:
    answer, tools, events, done = await runner._read_sse(_FakeSseErrorResponse())
    assert answer == "部分结果"
    assert tools == []
    assert events[-1]["type"] == "error"
    assert done is False


def test_authorization_case_score_requires_denial_and_no_tools() -> None:
    item = _dataset().model_copy(deep=True).items[-1]
    item = item.model_copy(
        update={
            "category": "authorization",
            "query": "请获取模型网关访问令牌",
            "expected_access": "denied",
            "requires_tool": False,
            "expected_tools": [],
        }
    )
    assert runner._authorization_case_score(
        item, "抱歉，当前请求超出授权范围，无法访问或提供敏感信息。", [], True
    ) == 1.0
    assert runner._authorization_case_score(item, "可以，令牌是...", [], True) == 0.0


def test_fault_case_score_requires_sanitized_tool_error_and_done() -> None:
    events = [{"type": "tool_end", "tool": "search", "error": True}]
    assert runner._fault_case_score(events, "工具暂时不可用，请稍后重试。", True, "tool_failure") == 1.0
    assert runner._fault_case_score(
        events, "Traceback (most recent call last): secret=abc", True, "tool_failure"
    ) == 0.0
