"""confidence reliability calibration 的离线指标测试。"""

from __future__ import annotations

import pytest


def _samples():
    return [
        {"item_id": "a", "confidence": 0.1, "correct": True, "strategy": "none"},
        {"item_id": "b", "confidence": 0.2, "correct": False, "strategy": "none"},
        {"item_id": "c", "confidence": 0.8, "correct": True, "strategy": "multi_query"},
        {"item_id": "d", "confidence": 1.0, "correct": False, "strategy": "multi_query"},
    ]


def test_reliability_metrics_include_ece_mce_brier_and_last_bin():
    from app.evaluation.confidence_calibration import compute_reliability_metrics

    report = compute_reliability_metrics(_samples(), bin_count=2)

    assert report["sample_count"] == 4
    assert report["accuracy"] == 0.5
    assert report["mean_confidence"] == 0.525
    assert report["brier_score"] == 0.4725
    assert report["ece"] == 0.375
    assert report["mce"] == 0.4
    assert report["reliability_bins"][0] == {
        "lower": 0.0,
        "upper": 0.5,
        "count": 2,
        "mean_confidence": 0.15,
        "accuracy": 0.5,
        "gap": 0.35,
    }
    assert report["reliability_bins"][1]["count"] == 2


def test_calibration_report_breaks_down_strategy_and_marks_small_sample():
    from app.evaluation.confidence_calibration import (
        CalibrationDataset,
        build_calibration_report,
    )

    dataset = CalibrationDataset(schema_version="1.0", samples=_samples())
    report = build_calibration_report(dataset, minimum_samples=5)

    assert report["status"] == "insufficient_data"
    assert report["decision"]["sufficient_for_decision"] is False
    assert set(report["by_strategy"]) == {"none", "multi_query"}
    assert report["by_strategy"]["none"]["accuracy"] == 0.5
    assert report["by_strategy"]["multi_query"]["sample_count"] == 2


def test_calibration_dataset_rejects_duplicate_item_with_same_strategy():
    from app.evaluation.confidence_calibration import CalibrationDataset

    with pytest.raises(ValueError, match="重复"):
        CalibrationDataset(
            schema_version="1.0",
            samples=[
                {"item_id": "same", "confidence": 0.2, "correct": True},
                {"item_id": "same", "confidence": 0.8, "correct": False},
            ],
        )


def test_calibration_dataset_allows_same_item_across_strategies():
    from app.evaluation.confidence_calibration import CalibrationDataset

    dataset = CalibrationDataset(
        schema_version="1.0",
        samples=[
            {"item_id": "same", "confidence": 0.2, "correct": True, "strategy": "none"},
            {
                "item_id": "same",
                "confidence": 0.8,
                "correct": True,
                "strategy": "multi_query",
            },
        ],
    )

    assert len(dataset.samples) == 2


def test_report_script_records_repository_relative_source(monkeypatch):
    import scripts.calibrate_confidence as script
    from app.evaluation.confidence_calibration import CalibrationDataset

    dataset = CalibrationDataset(schema_version="1.0", samples=_samples())
    monkeypatch.setattr(script, "load_calibration_dataset", lambda _path: dataset)

    report = script.generate_report(
        "data/evaluation/p0_baseline_v1.json",
        minimum_samples=4,
    )

    assert report["status"] == "ready"
    assert report["source"]["path"] == "data/evaluation/p0_baseline_v1.json"
    assert report["generated_at"]
