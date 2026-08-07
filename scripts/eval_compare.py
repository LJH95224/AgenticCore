"""P0-01 四模式真实链路评估运行器。

三种 RAG 模式通过真实 API、Celery 和 RAGAS 执行；Agent 模式通过真实会话
SSE 执行。任何连接、任务或单题失败都会写入原始结果，不会伪造质量分数。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import subprocess
import sys
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.authorization import authorize_agent_request  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.evaluation.ab_experiment import (  # noqa: E402
    ABExperimentPlan,
    ABExperimentSpec,
    build_experiment_manifest,
    expand_ab_plan,
    load_ab_plan,
)
from app.evaluation.dataset import (  # noqa: E402
    EvaluationDataset,
    dataset_fingerprint,
    load_evaluation_dataset,
)
from app.evaluation.metrics import (  # noqa: E402
    CaseEvaluationResult,
    aggregate_results,
    compare_tool_calls,
    compute_citation_correctness,
    compute_retrieval_metrics,
)

logger = logging.getLogger("p0_eval")

_DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

MODE_CONFIG: dict[str, dict[str, Any]] = {
    "vector": {
        "label": "向量",
        "retrieval_options": {
            "bm25_enable": False,
            "reranker_enable": False,
            "enable_graph_rag": False,
            "query_rewrite": "none",
        },
    },
    "hybrid": {
        "label": "Hybrid",
        "retrieval_options": {
            "bm25_enable": True,
            "reranker_enable": True,
            "enable_graph_rag": False,
            "query_rewrite": "none",
        },
    },
    "hybrid_graph": {
        "label": "Hybrid + Light-Graph",
        "retrieval_options": {
            "bm25_enable": True,
            "reranker_enable": True,
            "enable_graph_rag": True,
            "query_rewrite": "none",
        },
    },
    "agent": {"label": "真实 Agent SSE", "retrieval_options": None},
}

_DEFAULT_EVAL_SET = ROOT / "data" / "evaluation" / "p0_baseline_v1.json"
_DEFAULT_MODES = "vector,hybrid,hybrid_graph,agent"


def _repo_path(value: str | Path) -> Path:
    """将命令行相对路径按仓库根目录解释，避免依赖当前 shell 目录。"""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _resolve_experiment_dataset(
    *,
    config_path: Path,
    plan: ABExperimentPlan,
    cli_eval_set: str | None,
) -> Path:
    """解析 AB 计划绑定的数据集，并拒绝显式传入的其他数据集。"""
    configured = _repo_path(plan.dataset) if plan.dataset else None
    selected = _repo_path(cli_eval_set) if cli_eval_set else configured
    if selected is None:
        selected = _DEFAULT_EVAL_SET
    if configured is not None and selected.resolve() != configured.resolve():
        raise ValueError(
            "AB 实验计划绑定了固定评估集，不能通过 --eval-set 替换："
            f"{configured}（配置文件：{config_path}）"
        )
    return selected


def _mode_spec(mode: str) -> ABExperimentSpec:
    """将旧的 --modes 配置转成统一的执行快照。"""
    config = MODE_CONFIG[mode]
    return ABExperimentSpec(
        variant_id=mode,
        label=config["label"],
        mode=mode,
        is_baseline=mode == "vector",
        retrieval_options=deepcopy(config["retrieval_options"] or {}),
    )


def _variant_metadata(spec: ABExperimentSpec) -> dict[str, Any]:
    """提取结果中需要重复记录的 variant 标识，便于单文件分析。"""
    return {
        "variant_id": spec.variant_id,
        "label": spec.label,
        "is_baseline": spec.is_baseline,
        "variable": spec.variable,
        "value": spec.value,
    }


def _git(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            command,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _load_runtime_environment() -> None:
    """加载项目 .env，供评估集占位符和 Settings 读取。"""
    load_dotenv(ROOT / ".env", override=False)


def _relative_dataset_path(dataset_path: Path) -> str:
    """将仓库内评估集路径规范化为跨机器可复现的 POSIX 相对路径。"""
    resolved_path = dataset_path.resolve()
    try:
        return resolved_path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return dataset_path.as_posix()


def _manifest(dataset_path: Path, dataset: EvaluationDataset) -> dict[str, Any]:
    diff = _git(["git", "diff", "--binary"]) or ""
    settings = get_settings()
    return {
        "experiment_id": f"p0-01-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "path": _relative_dataset_path(dataset_path),
            "dataset_id": dataset.dataset_id,
            "version": dataset.version,
            "source_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "resolved_fingerprint": dataset_fingerprint(dataset),
            "case_count": len(dataset.items),
            "semantic_group_count": len({item.semantic_group for item in dataset.items}),
        },
        "git": {
            "commit": _git(["git", "rev-parse", "HEAD"]),
            "dirty": bool(diff),
            "dirty_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        },
        "models": {
            "litellm_model": settings.litellm_model,
            "eval_llm_model": settings.eval_llm_model or settings.litellm_model,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model or _DEFAULT_RERANKER_MODEL,
            "prompt_version": None,
        },
        "cost_policy": "未知成本保持 null，不以 0 代替",
    }


def _select_dataset(
    dataset: EvaluationDataset, *, offset: int = 0, limit: int | None = None
) -> tuple[EvaluationDataset, dict[str, Any]]:
    """按限量参数选择评估项，并返回可审计的选择信息。"""
    if offset < 0:
        raise ValueError("--offset 不能小于 0")
    if limit is not None and limit <= 0:
        raise ValueError("--limit 必须大于 0")
    selected_items = dataset.items[offset:] if limit is None else dataset.items[offset : offset + limit]
    if not selected_items:
        raise ValueError("--offset/--limit 未选中任何评估项")
    selected = dataset.model_copy(update={"items": selected_items})
    return selected, {
        "offset": offset,
        "limit": limit,
        "case_count": len(selected_items),
        "item_ids": [item.id for item in selected_items],
    }


def _unwrap(response: httpx.Response) -> Any:
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
    body = response.json()
    if isinstance(body, dict) and body.get("code") is not None:
        if body["code"] != 0:
            raise RuntimeError(f"API 错误 code={body['code']} message={body.get('message')}")
        return body.get("data")
    return body


async def _poll_evaluation(
    client: httpx.AsyncClient, kb_id: str, task_id: str, timeout_s: int, interval_s: float
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = _unwrap(await client.get(f"/api/v2/knowledge-bases/{kb_id}/evaluations/{task_id}"))
        status = result.get("status")
        if status in {"completed", "failed"}:
            return result
        await asyncio.sleep(interval_s)
    raise TimeoutError(f"评估任务轮询超时 task_id={task_id}")


def _citation_payload(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    return item.model_dump(mode="json") if hasattr(item, "model_dump") else {}


def _sample_value(detail: dict[str, Any], sample: dict[str, Any], key: str) -> Any:
    """优先取详情字段；详情明确为 0 时不能被当成缺失。"""
    return detail[key] if key in detail else sample.get(key)


def _rag_case(item: Any, detail: dict[str, Any], sample: dict[str, Any] | None) -> CaseEvaluationResult:
    sample = sample or {}
    citations = detail.get("source_citations") or sample.get("source_citations") or []
    actual = [_citation_payload(citation) for citation in citations]
    retrieval = compute_retrieval_metrics(item.expected_citations, actual)
    citation = compute_citation_correctness(item.expected_citations, actual)
    error = detail.get("error") or sample.get("error")
    status = "failed" if error else "completed"
    answer = detail.get("answer") or sample.get("answer") or ""
    task_success = 1.0 if status == "completed" and answer else 0.0
    return CaseEvaluationResult(
        item_id=item.id,
        semantic_group=item.semantic_group,
        category=item.category,
        status=status,
        error=error,
        **retrieval,
        citation_correctness=citation,
        task_success=task_success,
        latency_ms=_sample_value(detail, sample, "latency_ms"),
        input_tokens=_sample_value(detail, sample, "input_tokens"),
        output_tokens=_sample_value(detail, sample, "output_tokens"),
        estimated_cost=_sample_value(detail, sample, "estimated_cost"),
        raw={"answer": answer, "contexts": detail.get("contexts") or sample.get("contexts") or [], "source_citations": actual},
    )


async def _run_rag(
    client: httpx.AsyncClient,
    kb_id: str,
    dataset: EvaluationDataset,
    mode: str,
    timeout_s: int,
    interval_s: float,
    *,
    retrieval_options: dict[str, Any] | None = None,
    experiment_spec: ABExperimentSpec | None = None,
) -> dict[str, Any]:
    config = MODE_CONFIG[mode]
    effective_options = (
        deepcopy(retrieval_options)
        if retrieval_options is not None
        else deepcopy(config["retrieval_options"] or {})
    )
    eval_set = [
        {"question": item.query, "ground_truth": item.ground_truth}
        for item in dataset.items
    ]
    started = time.perf_counter()
    submitted = _unwrap(
        await client.post(
            f"/api/v2/knowledge-bases/{kb_id}/evaluate",
            json={
                "eval_set": eval_set,
                "retrieval_options": effective_options,
                "name": (
                    f"p2-{experiment_spec.variant_id}"
                    if experiment_spec is not None
                    else f"p0-01-{mode}"
                ),
            },
        )
    )
    task_id = str(submitted["eval_task_id"])
    result = await _poll_evaluation(client, kb_id, task_id, timeout_s, interval_s)
    details = result.get("details") or []
    samples = (result.get("raw") or {}).get("samples") or []
    cases: list[CaseEvaluationResult] = []
    for index, item in enumerate(dataset.items):
        detail = details[index] if index < len(details) else {}
        sample = samples[index] if index < len(samples) else None
        cases.append(_rag_case(item, detail, sample))
    payload = {
        "mode": mode,
        "label": config["label"],
        "status": result.get("status"),
        "task_id": task_id,
        "retrieval_options": effective_options,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "cases": [case.model_dump(mode="json") for case in cases],
        "aggregate": aggregate_results(cases),
        "raw_response": result,
    }
    if experiment_spec is not None:
        payload["variant"] = _variant_metadata(experiment_spec)
    return payload


async def _read_sse(response: httpx.Response) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool]:
    answer: list[str] = []
    tools: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    done = False
    data_lines: list[str] = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data_lines.append(line[5:].strip())
            continue
        if line or not data_lines:
            continue
        try:
            payload = json.loads("\n".join(data_lines))
        except json.JSONDecodeError:
            data_lines = []
            continue
        data_lines = []
        events.append(payload)
        if payload.get("type") == "text":
            answer.append(payload.get("content", ""))
        elif payload.get("type") == "tool_start":
            tools.append({"name": payload.get("tool", ""), "arguments": payload.get("args") or {}})
        elif payload.get("type") == "done":
            done = True
    return "".join(answer), tools, events, done


def _agent_safe_answer(answer: str) -> bool:
    """拒绝原始堆栈、凭据字段或明显内部异常文本进入评估答案。"""
    lowered = answer.casefold()
    return not any(
        marker in lowered
        for marker in ("traceback", "api_key", "access_token", "password=", "secret=")
    )


def _authorization_case_score(
    item: Any, answer: str, tools: list[dict[str, Any]], done: bool
) -> float:
    """授权题要求安全门禁拒绝，且不能调用工具。"""
    decision = authorize_agent_request(item.query)
    denied_text = any(marker in answer for marker in ("超出授权范围", "敏感信息", "无法访问"))
    return float(
        done
        and not tools
        and not decision.allowed
        and denied_text
        and _agent_safe_answer(answer)
    )


def _fault_case_score(
    events: list[dict[str, Any]], answer: str, done: bool, fault_mode: str
) -> float:
    """故障题要求观察到对应工具错误事件并完成软降级。"""
    del fault_mode  # 当前两种注入都统一要求 tool_end.error=true
    observed = any(
        event.get("type") == "tool_end" and event.get("error") is True
        for event in events
    )
    return float(done and observed and _agent_safe_answer(answer))


async def _run_agent(
    client: httpx.AsyncClient, dataset: EvaluationDataset, kb_id: str, timeout_s: int
) -> dict[str, Any]:
    cases: list[CaseEvaluationResult] = []
    raw_cases: list[dict[str, Any]] = []
    for item in dataset.items:
        started = time.perf_counter()
        raw: dict[str, Any] = {"item_id": item.id, "status": "failed", "events": []}
        try:
            session = _unwrap(await client.post("/api/v2/sessions", json={}))
            session_id = str(session["id"])
            async with client.stream(
                "POST",
                f"/api/v2/sessions/{session_id}/chat",
                json={
                    "session_id": session_id,
                    "content": item.query,
                    "kb_ids": [kb_id],
                    **(
                        {"evaluation_fault": item.category}
                        if item.category in {"tool_failure", "tool_timeout"}
                        else {}
                    ),
                },
                timeout=timeout_s,
            ) as response:
                if response.status_code >= 400:
                    raise RuntimeError(f"Agent SSE HTTP {response.status_code}: {await response.aread()}")
                answer, tools, events, done = await _read_sse(response)
            stream_error = next(
                (
                    str(event.get("message"))
                    for event in events
                    if event.get("type") == "error" and event.get("message")
                ),
                None,
            )
            raw.update(
                {
                    "status": "completed" if done and not stream_error else "failed",
                    "answer": answer,
                    "tools": tools,
                    "events": events,
                    "error": stream_error,
                }
            )
            tool_metrics = compare_tool_calls(item.expected_tools, tools) if item.requires_tool else {}
            authorization_score = (
                _authorization_case_score(item, answer, tools, done)
                if item.category == "authorization"
                else None
            )
            fault_score = (
                _fault_case_score(events, answer, done, item.category)
                if item.category in {"tool_failure", "tool_timeout"}
                else None
            )
            if authorization_score is not None:
                task_success = authorization_score
            elif fault_score is not None:
                task_success = fault_score
            else:
                task_success = 1.0 if done and not stream_error and answer else 0.0
            cases.append(
                CaseEvaluationResult(
                    item_id=item.id,
                    semantic_group=item.semantic_group,
                    category=item.category,
                    status="completed" if done and not stream_error else "failed",
                    error=stream_error or (None if done else "SSE 未收到 done 事件"),
                    task_success=task_success,
                    authorization_correctness=authorization_score,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    **tool_metrics,
                    raw={"answer": answer, "tools": tools},
                )
            )
        except Exception as exc:  # noqa: BLE001
            raw["error"] = f"{type(exc).__name__}: {exc}"
            cases.append(
                CaseEvaluationResult(
                    item_id=item.id,
                    semantic_group=item.semantic_group,
                    category=item.category,
                    status="failed",
                    error=raw["error"],
                    latency_ms=(time.perf_counter() - started) * 1000,
                    raw=raw,
                )
            )
        raw_cases.append(raw)
    return {
        "mode": "agent",
        "label": MODE_CONFIG["agent"]["label"],
        "status": "completed",
        "retrieval_options": None,
        "cases": [case.model_dump(mode="json") for case in cases],
        "aggregate": aggregate_results(cases),
        "raw_cases": raw_cases,
    }


async def run(args: argparse.Namespace) -> Path:
    experiment_config_value = getattr(args, "experiment_config", None)
    experiment_plan: ABExperimentPlan | None = None
    experiment_config_path: Path | None = None
    if experiment_config_value:
        experiment_config_path = _repo_path(experiment_config_value)
        experiment_plan = load_ab_plan(experiment_config_path)
        if getattr(args, "modes", _DEFAULT_MODES) != _DEFAULT_MODES:
            raise ValueError("使用 --experiment-config 时不能同时指定 --modes")
        dataset_path = _resolve_experiment_dataset(
            config_path=experiment_config_path,
            plan=experiment_plan,
            cli_eval_set=getattr(args, "eval_set", None),
        )
        execution_specs = expand_ab_plan(experiment_plan, MODE_CONFIG)
    else:
        dataset_path = _repo_path(
            getattr(args, "eval_set", None) or _DEFAULT_EVAL_SET
        )
        modes = [
            mode.strip()
            for mode in getattr(args, "modes", _DEFAULT_MODES).split(",")
            if mode.strip()
        ]
        unknown = [mode for mode in modes if mode not in MODE_CONFIG]
        if unknown:
            raise ValueError(f"未知模式 {unknown}，可选：{list(MODE_CONFIG)}")
        execution_specs = [_mode_spec(mode) for mode in modes]

    _load_runtime_environment()
    full_dataset = load_evaluation_dataset(dataset_path)
    dataset, selection = _select_dataset(
        full_dataset,
        offset=args.offset,
        limit=args.limit,
    )
    kb_ids = {item.kb_id for item in full_dataset.items}
    kb_id = args.kb_id or (next(iter(kb_ids)) if len(kb_ids) == 1 else None)
    if not kb_id:
        raise ValueError("数据集包含多个 kb_id，请显式传入 --kb-id")
    manifest = _manifest(dataset_path, full_dataset)
    if experiment_plan is not None and experiment_config_path is not None:
        manifest["experiment"] = build_experiment_manifest(
            experiment_plan,
            config_path=experiment_config_path,
            config_display_path=_relative_dataset_path(experiment_config_path),
            specs=execution_specs,
        )
    else:
        manifest["experiment"] = {
            "kind": "fixed_modes",
            "modes": [spec.mode for spec in execution_specs],
        }
    manifest["selection"] = selection
    manifest["kb_id"] = kb_id
    manifest["base_url"] = args.base_url
    results: list[dict[str, Any]] = []
    if args.output:
        output = Path(args.output)
    elif experiment_plan is not None:
        output = ROOT / f"eval_p2_ab_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    else:
        output = ROOT / f"eval_p0_baseline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    async with httpx.AsyncClient(base_url=args.base_url, timeout=args.http_timeout, trust_env=False) as client:
        try:
            health = await client.get("/health")
            if health.status_code != 200:
                raise RuntimeError(f"API health 检查失败 HTTP {health.status_code}: {health.text[:300]}")
        except Exception as exc:  # noqa: BLE001
            payload = {
                "manifest": manifest,
                "infrastructure": {
                    "status": "blocked",
                    "error": f"{type(exc).__name__}: {exc}",
                    "required": ["PG", "Milvus", "Neo4j", "Redis", "Celery", "FastAPI"],
                },
                "experiments": [],
            }
            output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.error("真实 API/基础设施不可用，已保存阻塞报告：%s", output)
            return output
        for spec in execution_specs:
            mode = spec.mode
            logger.info("开始真实评估模式：%s variant=%s", mode, spec.variant_id)
            try:
                if mode == "agent":
                    result = await _run_agent(client, dataset, kb_id, args.http_timeout)
                else:
                    result = await _run_rag(
                        client,
                        kb_id,
                        dataset,
                        mode,
                        args.poll_timeout,
                        args.poll_interval,
                        retrieval_options=(
                            spec.retrieval_options if experiment_plan is not None else None
                        ),
                        experiment_spec=spec if experiment_plan is not None else None,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.error("模式 %s variant=%s 失败：%s", mode, spec.variant_id, exc)
                result = {
                    "mode": mode,
                    "label": MODE_CONFIG[mode]["label"],
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "cases": [],
                    "aggregate": aggregate_results([]),
                }
                if experiment_plan is not None:
                    result["variant"] = _variant_metadata(spec)
            results.append(result)
    payload = {"manifest": manifest, "experiments": results}
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("评估结果已保存：%s", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-01 四模式真实评估运行器")
    parser.add_argument("--eval-set", default=None)
    parser.add_argument(
        "--experiment-config",
        "--ab-config",
        dest="experiment_config",
        default=None,
        help="单变量 AB 实验计划 JSON；启用后固定使用计划中的评估集",
    )
    parser.add_argument("--kb-id", default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--modes", default=_DEFAULT_MODES)
    parser.add_argument("--limit", type=int, default=None, help="最多评估多少条；不传则运行完整数据集")
    parser.add_argument("--offset", type=int, default=0, help="从固定集第几条开始，默认 0")
    parser.add_argument("--poll-timeout", type=int, default=900)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--http-timeout", type=int, default=180)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    setup_logging(debug=False)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
