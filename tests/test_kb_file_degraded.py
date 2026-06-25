"""KB 文件降级状态派生测试。"""

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

from app.api.v1.endpoints.kb_files import _to_file_detail, _to_file_list_item
from app.services.kb_file_service import compute_file_degraded


def test_compute_file_degraded_returns_false_for_empty_metadata():
    degraded, reasons = compute_file_degraded(None)

    assert degraded is False
    assert reasons == []


def test_compute_file_degraded_detects_neo4j_failure_without_raw_error():
    degraded, reasons = compute_file_degraded(
        {
            "title": "测试文档",
            "_ingest_warnings": {
                "neo4j_failed": True,
                "neo4j_error_type": "ServiceUnavailable",
                "neo4j_error": "bolt://internal-host:7687 password=secret",
            },
        }
    )

    assert degraded is True
    assert reasons == ["neo4j_failed"]
    assert all("secret" not in reason for reason in reasons)
    assert all("internal-host" not in reason for reason in reasons)


def _file(**overrides):
    base = {
        "id": uuid.uuid4(),
        "kb_id": uuid.uuid4(),
        "filename": "a.txt",
        "file_size": 12,
        "mime_type": "text/plain",
        "status": "completed",
        "progress": 100,
        "chunk_count": 3,
        "entity_count": 1,
        "summary_brief": None,
        "doc_metadata": {"_ingest_warnings": {"neo4j_failed": True}},
        "error_message": None,
        "celery_task_id": None,
        "created_at": datetime.now(timezone.utc),
        "completed_at": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_to_file_detail_sets_degraded_fields():
    item = _to_file_detail(_file())

    assert item.degraded is True
    assert item.degraded_reasons == ["neo4j_failed"]


def test_to_file_list_item_sets_degraded_fields():
    item = _to_file_list_item(_file())

    assert item.degraded is True
    assert item.degraded_reasons == ["neo4j_failed"]
