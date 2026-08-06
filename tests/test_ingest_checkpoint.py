"""入库阶段检查点的纯逻辑测试。"""

from __future__ import annotations

import pytest

from app.ingest.checkpoint import (
    INGEST_CHECKPOINT_KEY,
    INGEST_STAGE_COMPLETED,
    INGEST_STAGE_EMBEDDED,
    INGEST_STAGE_NER,
    INGEST_STAGE_PARSED,
    can_resume_ingest,
    has_completed_stage,
    read_ingest_checkpoint,
    record_ingest_stage,
    reset_after_external_cleanup,
)


def test_record_ingest_stage_preserves_metadata_and_is_idempotent():
    metadata = {"doc_type": "报告"}

    metadata = record_ingest_stage(metadata, INGEST_STAGE_PARSED, run_id="run-1")
    metadata = record_ingest_stage(metadata, INGEST_STAGE_EMBEDDED)
    metadata = record_ingest_stage(metadata, INGEST_STAGE_PARSED)

    checkpoint = read_ingest_checkpoint(metadata)

    assert metadata["doc_type"] == "报告"
    assert checkpoint["run_id"] == "run-1"
    assert checkpoint["completed_stages"] == [
        INGEST_STAGE_PARSED,
        INGEST_STAGE_EMBEDDED,
    ]
    assert has_completed_stage(metadata, INGEST_STAGE_EMBEDDED)
    assert metadata[INGEST_CHECKPOINT_KEY]["last_completed_stage"] == INGEST_STAGE_EMBEDDED


def test_record_ingest_stage_rejects_unknown_stage():
    with pytest.raises(ValueError, match="未知入库阶段"):
        record_ingest_stage({}, "not-a-stage")


def test_reset_after_external_cleanup_keeps_replayable_stages_only():
    metadata = record_ingest_stage({}, INGEST_STAGE_PARSED, run_id="run-1")
    metadata = record_ingest_stage(metadata, INGEST_STAGE_EMBEDDED)
    metadata = record_ingest_stage(metadata, INGEST_STAGE_COMPLETED)

    reset = reset_after_external_cleanup(metadata)
    checkpoint = read_ingest_checkpoint(reset)

    assert checkpoint["run_id"] == "run-1"
    assert checkpoint["completed_stages"] == [
        INGEST_STAGE_PARSED,
        INGEST_STAGE_EMBEDDED,
    ]
    assert checkpoint["last_completed_stage"] == INGEST_STAGE_EMBEDDED
    assert checkpoint["external_cleanup_required"] is False
    assert not has_completed_stage(reset, INGEST_STAGE_COMPLETED)


def test_can_resume_requires_interrupted_status_and_checkpoint():
    metadata = record_ingest_stage({}, INGEST_STAGE_PARSED, run_id="run-1")

    assert can_resume_ingest("failed", metadata) is True
    assert can_resume_ingest("processing", metadata) is True
    assert can_resume_ingest("pending", metadata) is False
    assert can_resume_ingest("completed", metadata) is False
    assert can_resume_ingest("failed", {}) is False


def test_record_stage_persists_artifact_refs_and_reset_filters_later_stages():
    parsed_ref = {"version": "p1-v1", "path": ".ingest/run-1/parsed.json"}
    embedded_ref = {"version": "p1-v1", "path": ".ingest/run-1/embedded.json"}

    metadata = record_ingest_stage(
        {}, INGEST_STAGE_PARSED, run_id="run-1", artifact=parsed_ref
    )
    metadata = record_ingest_stage(
        metadata, INGEST_STAGE_EMBEDDED, artifact=embedded_ref
    )
    metadata = record_ingest_stage(metadata, INGEST_STAGE_COMPLETED)

    checkpoint = read_ingest_checkpoint(metadata)
    assert checkpoint["artifacts"] == {
        INGEST_STAGE_PARSED: parsed_ref,
        INGEST_STAGE_EMBEDDED: embedded_ref,
    }

    reset = reset_after_external_cleanup(metadata)
    assert read_ingest_checkpoint(reset)["artifacts"] == {
        INGEST_STAGE_PARSED: parsed_ref,
        INGEST_STAGE_EMBEDDED: embedded_ref,
    }


def test_reset_preserves_successful_ner_artifact_for_pure_stage_reuse():
    """外存清理后保留成功 NER 产物，但不把 NER 标为已完成阶段。"""
    parsed_ref = {"version": "p1-v1", "path": ".ingest/run-1/parsed.json"}
    embedded_ref = {"version": "p1-v1", "path": ".ingest/run-1/embedded.json"}
    ner_ref = {"version": "p1-v1", "path": ".ingest/run-1/ner.json"}

    metadata = record_ingest_stage(
        {}, INGEST_STAGE_PARSED, run_id="run-1", artifact=parsed_ref
    )
    metadata = record_ingest_stage(metadata, INGEST_STAGE_EMBEDDED, artifact=embedded_ref)
    metadata = record_ingest_stage(metadata, INGEST_STAGE_NER, artifact=ner_ref)
    metadata = record_ingest_stage(metadata, INGEST_STAGE_COMPLETED)

    reset = reset_after_external_cleanup(metadata)
    checkpoint = read_ingest_checkpoint(reset)

    assert checkpoint["completed_stages"] == [
        INGEST_STAGE_PARSED,
        INGEST_STAGE_EMBEDDED,
    ]
    assert checkpoint["artifacts"][INGEST_STAGE_NER] == ner_ref


def test_record_ingest_stage_can_clear_stale_artifact():
    """新一轮软失败时可以清掉上一轮成功阶段的旧产物。"""
    ner_ref = {"version": "p1-v1", "path": ".ingest/run-1/ner.json"}
    metadata = record_ingest_stage(
        {}, INGEST_STAGE_NER, run_id="run-1", artifact=ner_ref
    )

    cleared = record_ingest_stage(
        metadata, INGEST_STAGE_NER, clear_artifact=True
    )

    assert INGEST_STAGE_NER not in read_ingest_checkpoint(cleared)["artifacts"]
