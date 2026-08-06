"""入库阶段检查点。

检查点 JSONB 只保存阶段元数据和外存引用，原始文本、向量及模型输出保存在文件
旁路的阶段产物中，避免把大文档复制进 ``kb_files.doc_metadata``。任务重启时可以
据此识别可重放边界，并让外存清理后的重试保持幂等。
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import UTC, datetime

INGEST_CHECKPOINT_KEY = "_ingest_checkpoint"
INGEST_CHECKPOINT_VERSION = "p1-v1"

INGEST_STAGE_PARSED = "parsed"
INGEST_STAGE_SPLIT = "split"
INGEST_STAGE_TABLE_DESCRIPTION = "table_description"
INGEST_STAGE_DUAL_LAYER = "dual_layer"
INGEST_STAGE_DOC_METADATA = "doc_metadata"
INGEST_STAGE_EMBEDDED = "embedded"
INGEST_STAGE_MILVUS = "milvus"
INGEST_STAGE_NER = "ner"
INGEST_STAGE_NEO4J = "neo4j"
INGEST_STAGE_BM25 = "bm25"
INGEST_STAGE_COMPLETED = "completed"

INGEST_STAGE_ORDER = (
    INGEST_STAGE_PARSED,
    INGEST_STAGE_SPLIT,
    INGEST_STAGE_TABLE_DESCRIPTION,
    INGEST_STAGE_DUAL_LAYER,
    INGEST_STAGE_DOC_METADATA,
    INGEST_STAGE_EMBEDDED,
    INGEST_STAGE_MILVUS,
    INGEST_STAGE_NER,
    INGEST_STAGE_NEO4J,
    INGEST_STAGE_BM25,
    INGEST_STAGE_COMPLETED,
)

_REPLAYABLE_STAGE_LIMIT = INGEST_STAGE_EMBEDDED
_REUSABLE_POST_EMBEDDED_ARTIFACTS = frozenset({INGEST_STAGE_NER})


def _utc_now_iso() -> str:
    """生成可写入 JSONB 的 UTC 时间戳。"""
    return datetime.now(UTC).isoformat()


def _empty_checkpoint() -> dict:
    """返回规范化的空检查点。"""
    return {
        "version": INGEST_CHECKPOINT_VERSION,
        "run_id": None,
        "completed_stages": [],
        "artifacts": {},
        "last_completed_stage": None,
        "external_cleanup_required": False,
    }


def read_ingest_checkpoint(doc_metadata: Mapping | None) -> dict:
    """读取并规范化检查点，损坏或旧版本数据按空检查点处理。"""
    if not isinstance(doc_metadata, Mapping):
        return _empty_checkpoint()

    raw = doc_metadata.get(INGEST_CHECKPOINT_KEY)
    if not isinstance(raw, Mapping):
        return _empty_checkpoint()
    if raw.get("version") != INGEST_CHECKPOINT_VERSION:
        return _empty_checkpoint()

    completed = {
        stage
        for stage in raw.get("completed_stages", [])
        if stage in INGEST_STAGE_ORDER
    }
    ordered_completed = [stage for stage in INGEST_STAGE_ORDER if stage in completed]
    raw_artifacts = raw.get("artifacts", {})
    artifacts = {
        stage: dict(reference)
        for stage, reference in raw_artifacts.items()
        if stage in INGEST_STAGE_ORDER and isinstance(reference, Mapping)
    } if isinstance(raw_artifacts, Mapping) else {}
    last_stage = raw.get("last_completed_stage")
    if last_stage not in ordered_completed:
        last_stage = ordered_completed[-1] if ordered_completed else None

    run_id = raw.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        run_id = None

    return {
        "version": INGEST_CHECKPOINT_VERSION,
        "run_id": run_id,
        "completed_stages": ordered_completed,
        "artifacts": artifacts,
        "last_completed_stage": last_stage,
        "external_cleanup_required": bool(raw.get("external_cleanup_required", False)),
        "updated_at": raw.get("updated_at"),
        "last_external_cleanup_at": raw.get("last_external_cleanup_at"),
    }


def record_ingest_stage(
    doc_metadata: Mapping | None,
    stage: str,
    *,
    run_id: str | None = None,
    artifact: Mapping | None = None,
    clear_artifact: bool = False,
) -> dict:
    """记录阶段及产物引用；必要时清理该阶段的旧产物引用。"""
    if stage not in INGEST_STAGE_ORDER:
        raise ValueError(f"未知入库阶段: {stage}")

    metadata = dict(doc_metadata or {})
    checkpoint = read_ingest_checkpoint(metadata)
    resolved_run_id = run_id or checkpoint["run_id"] or uuid.uuid4().hex
    completed = set(checkpoint["completed_stages"])
    completed.add(stage)
    ordered_completed = [stage_name for stage_name in INGEST_STAGE_ORDER if stage_name in completed]
    last_completed_stage = ordered_completed[-1]
    artifacts = dict(checkpoint["artifacts"])
    if clear_artifact:
        artifacts.pop(stage, None)
    if artifact is not None:
        artifacts[stage] = dict(artifact)

    metadata[INGEST_CHECKPOINT_KEY] = {
        "version": INGEST_CHECKPOINT_VERSION,
        "run_id": resolved_run_id,
        "completed_stages": ordered_completed,
        "artifacts": artifacts,
        "last_completed_stage": last_completed_stage,
        "external_cleanup_required": False,
        "updated_at": _utc_now_iso(),
        "last_external_cleanup_at": checkpoint.get("last_external_cleanup_at"),
    }
    return metadata


def reset_after_external_cleanup(doc_metadata: Mapping | None) -> dict:
    """外存清理完成后回退到最后一个可重放的纯计算阶段。"""
    metadata = dict(doc_metadata or {})
    checkpoint = read_ingest_checkpoint(metadata)
    replayable = [
        stage
        for stage in checkpoint["completed_stages"]
        if INGEST_STAGE_ORDER.index(stage)
        <= INGEST_STAGE_ORDER.index(_REPLAYABLE_STAGE_LIMIT)
    ]
    replayable_artifacts = {
        stage: reference
        for stage, reference in checkpoint["artifacts"].items()
        if stage in replayable or stage in _REUSABLE_POST_EMBEDDED_ARTIFACTS
    }
    metadata[INGEST_CHECKPOINT_KEY] = {
        "version": INGEST_CHECKPOINT_VERSION,
        "run_id": checkpoint["run_id"] or uuid.uuid4().hex,
        "completed_stages": replayable,
        "artifacts": replayable_artifacts,
        "last_completed_stage": replayable[-1] if replayable else None,
        "external_cleanup_required": False,
        "updated_at": _utc_now_iso(),
        "last_external_cleanup_at": _utc_now_iso(),
    }
    return metadata


def has_completed_stage(doc_metadata: Mapping | None, stage: str) -> bool:
    """判断某阶段是否已经成功持久化检查点。"""
    return stage in read_ingest_checkpoint(doc_metadata)["completed_stages"]


def can_resume_ingest(status: str, doc_metadata: Mapping | None) -> bool:
    """判断文件状态是否允许沿检查点重试。"""
    if status not in {"processing", "failed"}:
        return False
    checkpoint = read_ingest_checkpoint(doc_metadata)
    return bool(checkpoint["completed_stages"]) and checkpoint["last_completed_stage"] != INGEST_STAGE_COMPLETED


__all__ = [
    "INGEST_CHECKPOINT_KEY",
    "INGEST_CHECKPOINT_VERSION",
    "INGEST_STAGE_BM25",
    "INGEST_STAGE_COMPLETED",
    "INGEST_STAGE_DOC_METADATA",
    "INGEST_STAGE_DUAL_LAYER",
    "INGEST_STAGE_EMBEDDED",
    "INGEST_STAGE_MILVUS",
    "INGEST_STAGE_NEO4J",
    "INGEST_STAGE_NER",
    "INGEST_STAGE_ORDER",
    "INGEST_STAGE_PARSED",
    "INGEST_STAGE_SPLIT",
    "INGEST_STAGE_TABLE_DESCRIPTION",
    "can_resume_ingest",
    "has_completed_stage",
    "read_ingest_checkpoint",
    "record_ingest_stage",
    "reset_after_external_cleanup",
]
