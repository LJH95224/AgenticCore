"""confidence 与人工正确率的离线 reliability calibration。"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator


class CalibrationSample(BaseModel):
    """一条带人工正确率标签的 confidence 样本。"""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    correct: StrictBool
    strategy: str = Field(default="unknown", min_length=1)
    semantic_group: str | None = None


class CalibrationDataset(BaseModel):
    """可复现的人工标注校准集。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"]
    description: str | None = None
    samples: list[CalibrationSample] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_samples(self) -> CalibrationDataset:
        keys = [(sample.strategy, sample.item_id) for sample in self.samples]
        if len(keys) != len(set(keys)):
            raise ValueError("校准样本在同一 strategy 下不能重复")
        return self


def load_calibration_dataset(path: str | Path) -> CalibrationDataset:
    """加载校准 JSON；顶层可为正式对象或 samples 数组。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raw = {"schema_version": "1.0", "samples": raw}
    return CalibrationDataset.model_validate(raw)


def _coerce_samples(
    samples: Sequence[CalibrationSample | Mapping[str, Any]],
) -> list[CalibrationSample]:
    resolved = [
        sample if isinstance(sample, CalibrationSample) else CalibrationSample.model_validate(sample)
        for sample in samples
    ]
    if not resolved:
        raise ValueError("校准样本不能为空")
    return resolved


def _round(value: float) -> float:
    return round(value, 4)


def _metrics_for_samples(samples: list[CalibrationSample], bin_count: int) -> dict[str, Any]:
    sample_count = len(samples)
    accuracy = sum(sample.correct for sample in samples) / sample_count
    mean_confidence = sum(sample.confidence for sample in samples) / sample_count
    brier_score = sum((sample.confidence - float(sample.correct)) ** 2 for sample in samples) / sample_count

    bins: list[dict[str, Any]] = []
    weighted_gap = 0.0
    maximum_gap = 0.0
    for index in range(bin_count):
        lower = index / bin_count
        upper = (index + 1) / bin_count
        bucket = [
            sample
            for sample in samples
            if (lower <= sample.confidence < upper)
            or (index == bin_count - 1 and sample.confidence == upper)
        ]
        if bucket:
            bucket_confidence = sum(sample.confidence for sample in bucket) / len(bucket)
            bucket_accuracy = sum(sample.correct for sample in bucket) / len(bucket)
            gap = abs(bucket_confidence - bucket_accuracy)
            weighted_gap += len(bucket) / sample_count * gap
            maximum_gap = max(maximum_gap, gap)
        else:
            bucket_confidence = None
            bucket_accuracy = None
            gap = None
        bins.append(
            {
                "lower": _round(lower),
                "upper": _round(upper),
                "count": len(bucket),
                "mean_confidence": None if bucket_confidence is None else _round(bucket_confidence),
                "accuracy": None if bucket_accuracy is None else _round(bucket_accuracy),
                "gap": None if gap is None else _round(gap),
            }
        )

    low_confidence = [sample for sample in samples if sample.confidence < 0.5]
    return {
        "sample_count": sample_count,
        "accuracy": _round(accuracy),
        "mean_confidence": _round(mean_confidence),
        "overconfidence": _round(mean_confidence - accuracy),
        "brier_score": _round(brier_score),
        "ece": _round(weighted_gap),
        "mce": _round(maximum_gap),
        "low_confidence_rate": _round(len(low_confidence) / sample_count),
        "low_confidence_accuracy": (
            None
            if not low_confidence
            else _round(sum(sample.correct for sample in low_confidence) / len(low_confidence))
        ),
        "reliability_bins": bins,
    }


def compute_reliability_metrics(
    samples: Sequence[CalibrationSample | Mapping[str, Any]],
    *,
    bin_count: int = 10,
) -> dict[str, Any]:
    """计算固定等宽 bins 的可靠性指标。"""
    if not 1 <= bin_count <= 100:
        raise ValueError("bin_count 必须位于 [1, 100]")
    return _metrics_for_samples(_coerce_samples(samples), bin_count)


def build_calibration_report(
    dataset: CalibrationDataset,
    *,
    bin_count: int = 10,
    minimum_samples: int = 30,
    input_path: str | Path | None = None,
) -> dict[str, Any]:
    """构造离线校准报告，不改变任何线上 confidence 配置。"""
    if minimum_samples < 1:
        raise ValueError("minimum_samples 必须大于 0")
    overall = compute_reliability_metrics(dataset.samples, bin_count=bin_count)
    by_strategy: dict[str, dict[str, Any]] = {}
    grouped: defaultdict[str, list[CalibrationSample]] = defaultdict(list)
    for sample in dataset.samples:
        grouped[sample.strategy].append(sample)
    for strategy in sorted(grouped):
        by_strategy[strategy] = _metrics_for_samples(grouped[strategy], bin_count)

    source: dict[str, Any] | None = None
    if input_path is not None:
        path = Path(input_path)
        source = {
            "path": path.as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return {
        "schema_version": dataset.schema_version,
        "status": (
            "ready"
            if len(dataset.samples) >= minimum_samples
            else "insufficient_data"
        ),
        "description": dataset.description,
        "source": source,
        "decision": {
            "minimum_recommended_samples": minimum_samples,
            "sufficient_for_decision": len(dataset.samples) >= minimum_samples,
        },
        "bin_count": bin_count,
        "overall": overall,
        "by_strategy": by_strategy,
    }


__all__ = [
    "CalibrationDataset",
    "CalibrationSample",
    "build_calibration_report",
    "compute_reliability_metrics",
    "load_calibration_dataset",
]
