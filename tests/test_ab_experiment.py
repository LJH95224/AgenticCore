"""P2 单变量 AB 实验计划的纯逻辑契约测试。"""

from __future__ import annotations

from pathlib import Path

import pytest


def _plan() -> dict:
    return {
        "schema_version": "1.0",
        "experiment_id": "p2-test",
        "dataset": "data/evaluation/p0_baseline_v1.json",
        "baseline": {
            "mode": "hybrid",
            "retrieval_options": {
                "bm25_enable": True,
                "rrf_k": 60,
                "rerank_top_n": 30,
            },
        },
        "variants": [
            {
                "id": "rrf-k-30",
                "label": "RRF k=30",
                "parameter": "rrf_k",
                "value": 30,
            },
            {
                "id": "bm25-off",
                "label": "关闭 BM25",
                "parameter": "bm25_enable",
                "value": False,
            },
        ],
    }


def test_expand_ab_plan_emits_baseline_and_single_variable_variants():
    from app.evaluation.ab_experiment import expand_ab_plan

    mode_config = {
        "hybrid": {
            "label": "Hybrid",
            "retrieval_options": {"bm25_enable": True, "query_rewrite": "none"},
        }
    }

    specs = expand_ab_plan(_plan(), mode_config)

    assert [spec.variant_id for spec in specs] == ["baseline", "rrf-k-30", "bm25-off"]
    assert specs[0].is_baseline is True
    assert specs[0].retrieval_options["rrf_k"] == 60
    assert specs[1].retrieval_options["rrf_k"] == 30
    assert specs[1].retrieval_options["bm25_enable"] is True
    assert specs[2].retrieval_options["bm25_enable"] is False
    assert specs[2].retrieval_options["rrf_k"] == 60
    assert specs[1].variable == "rrf_k"
    assert specs[1].value == 30


def test_expand_ab_plan_rejects_variant_that_does_not_change_baseline():
    from app.evaluation.ab_experiment import expand_ab_plan

    plan = _plan()
    plan["variants"][0]["value"] = 60

    with pytest.raises(ValueError, match="baseline"):
        expand_ab_plan(plan, {"hybrid": {"label": "Hybrid", "retrieval_options": {}}})


def test_expand_ab_plan_rejects_agent_and_unknown_parameters():
    from app.evaluation.ab_experiment import expand_ab_plan

    plan = _plan()
    plan["baseline"]["mode"] = "agent"
    with pytest.raises(ValueError, match="Agent"):
        expand_ab_plan(plan, {"agent": {"label": "Agent", "retrieval_options": None}})

    plan = _plan()
    plan["variants"][0]["parameter"] = "not_a_retrieval_option"
    with pytest.raises(ValueError, match="变量"):
        expand_ab_plan(plan, {"hybrid": {"label": "Hybrid", "retrieval_options": {}}})


def test_load_plan_and_build_manifest_keep_config_fingerprint():
    from app.evaluation.ab_experiment import (
        build_experiment_manifest,
        expand_ab_plan,
        load_ab_plan,
    )

    config_path = Path("data/evaluation/p2_hybrid_ab_v1.json")
    plan = load_ab_plan(config_path)
    specs = expand_ab_plan(
        plan,
        {"hybrid": {"label": "Hybrid", "retrieval_options": {}}},
    )

    manifest = build_experiment_manifest(
        plan,
        config_path=config_path,
        config_display_path="data/evaluation/p2.json",
        specs=specs,
    )

    assert manifest["kind"] == "single_variable_ab"
    assert manifest["plan_id"] == "p2-hybrid-rag-v1"
    assert manifest["config_path"] == "data/evaluation/p2.json"
    assert manifest["config_sha256"]
    assert manifest["baseline"]["variant_id"] == "baseline"
    variant_ids = {item["variant_id"] for item in manifest["variants"]}
    assert len(variant_ids) == 11
    assert {"rrf-k-30", "bm25-off", "query-rewrite-multi-query"} <= variant_ids
