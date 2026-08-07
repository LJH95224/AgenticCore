"""P2 Hybrid RAG 单变量实验计划的加载、展开和审计元数据。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_ALLOWED_PARAMETERS = frozenset(
    {
        "top_k",
        "bm25_enable",
        "reranker_enable",
        "rrf_k",
        "rerank_top_n",
        "similarity_threshold",
        "query_rewrite",
        "enable_graph_rag",
    }
)


class ABBaseline(BaseModel):
    """单变量实验的固定 baseline。"""

    model_config = ConfigDict(extra="forbid")

    mode: str = Field(min_length=1)
    retrieval_options: dict[str, Any] = Field(default_factory=dict)


class ABVariant(BaseModel):
    """只改变一个检索变量的实验变体。"""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str | None = None
    parameter: str = Field(min_length=1)
    value: Any
    mode: str | None = None


class ABExperimentPlan(BaseModel):
    """可持久化的单变量实验计划。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"]
    experiment_id: str = Field(min_length=1)
    description: str | None = None
    dataset: str | None = None
    baseline: ABBaseline
    variants: list[ABVariant] = Field(min_length=1)


class ABExperimentSpec(BaseModel):
    """运行器实际执行的一条 baseline 或 variant 快照。"""

    model_config = ConfigDict(extra="forbid")

    variant_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    mode: str = Field(min_length=1)
    is_baseline: bool
    variable: str | None = None
    value: Any = None
    retrieval_options: dict[str, Any] = Field(default_factory=dict)


def load_ab_plan(path: str | Path) -> ABExperimentPlan:
    """读取并校验实验计划 JSON。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return ABExperimentPlan.model_validate(raw)


def _as_plan(plan: ABExperimentPlan | Mapping[str, Any]) -> ABExperimentPlan:
    if isinstance(plan, ABExperimentPlan):
        return plan
    return ABExperimentPlan.model_validate(plan)


def _same_json_value(left: Any, right: Any) -> bool:
    """区分 bool 与 int，避免 True 被误判为 1。"""
    return type(left) is type(right) and left == right


def expand_ab_plan(
    plan: ABExperimentPlan | Mapping[str, Any],
    mode_config: Mapping[str, Mapping[str, Any]],
) -> list[ABExperimentSpec]:
    """把计划展开为 baseline + 逐变量变体，并拒绝不可比配置。"""
    resolved_plan = _as_plan(plan)
    baseline_mode = resolved_plan.baseline.mode
    if baseline_mode == "agent":
        raise ValueError("P2 AB 实验不支持 Agent 模式，请使用 RAG 模式")
    if baseline_mode not in mode_config:
        raise ValueError(f"AB baseline 模式不存在：{baseline_mode}")

    configured_options = mode_config[baseline_mode].get("retrieval_options") or {}
    baseline_options = deepcopy(dict(configured_options))
    baseline_options.update(deepcopy(resolved_plan.baseline.retrieval_options))
    specs = [
        ABExperimentSpec(
            variant_id="baseline",
            label=str(mode_config[baseline_mode].get("label") or "baseline"),
            mode=baseline_mode,
            is_baseline=True,
            retrieval_options=baseline_options,
        )
    ]
    seen_ids = {"baseline"}

    for variant in resolved_plan.variants:
        if variant.id in seen_ids:
            raise ValueError(f"AB 变体 id 重复：{variant.id}")
        if variant.mode is not None and variant.mode != baseline_mode:
            raise ValueError("单变量 AB 变体必须与 baseline 使用同一模式")
        if variant.parameter not in _ALLOWED_PARAMETERS:
            raise ValueError(f"实验变量不受支持：{variant.parameter}")
        baseline_value = baseline_options.get(variant.parameter)
        if _same_json_value(baseline_value, variant.value):
            raise ValueError(
                f"AB 变体 {variant.id} 的 {variant.parameter} 与 baseline 值相同"
            )

        options = deepcopy(baseline_options)
        options[variant.parameter] = deepcopy(variant.value)
        specs.append(
            ABExperimentSpec(
                variant_id=variant.id,
                label=variant.label or variant.id,
                mode=baseline_mode,
                is_baseline=False,
                variable=variant.parameter,
                value=deepcopy(variant.value),
                retrieval_options=options,
            )
        )
        seen_ids.add(variant.id)
    return specs


def _spec_manifest(spec: ABExperimentSpec) -> dict[str, Any]:
    return spec.model_dump(mode="json")


def build_experiment_manifest(
    plan: ABExperimentPlan | Mapping[str, Any],
    *,
    config_path: str | Path,
    config_display_path: str,
    specs: list[ABExperimentSpec],
) -> dict[str, Any]:
    """构造可复现的 AB 计划 manifest，不包含运行结果。"""
    resolved_plan = _as_plan(plan)
    if not specs or not specs[0].is_baseline:
        raise ValueError("AB manifest 必须包含首个 baseline spec")
    path = Path(config_path)
    return {
        "kind": "single_variable_ab",
        "schema_version": resolved_plan.schema_version,
        "plan_id": resolved_plan.experiment_id,
        "description": resolved_plan.description,
        "dataset": resolved_plan.dataset,
        "config_path": config_display_path,
        "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "baseline": _spec_manifest(specs[0]),
        "variants": [_spec_manifest(spec) for spec in specs[1:]],
    }


__all__ = [
    "ABExperimentPlan",
    "ABExperimentSpec",
    "build_experiment_manifest",
    "expand_ab_plan",
    "load_ab_plan",
]
