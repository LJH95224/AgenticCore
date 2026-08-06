"""入库阶段中间产物的持久化与反篡改测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.ingest.artifacts import (
    IngestArtifactError,
    IngestArtifactStore,
    cleanup_file_artifacts,
    deserialize_blocks,
    deserialize_chunks,
    serialize_blocks,
    serialize_chunks,
)
from app.ingest.parser import StructuredBlock
from app.ingest.structured_splitter import StructuredChunk


def test_artifact_store_writes_relative_sha256_reference_and_reads_unicode(tmp_path: Path):
    source = tmp_path / "uploads" / "kb-1" / "file-1" / "sample.pdf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    store = IngestArtifactStore(source, run_id="run-1")

    reference = store.write_json("parsed", {"text": "中文 OCR"})

    assert reference["version"] == "p1-v1"
    assert reference["path"] == ".ingest/run-1/parsed.json"
    assert not Path(reference["path"]).is_absolute()
    assert store.read_json(reference) == {"text": "中文 OCR"}
    assert reference["size_bytes"] > 0


def test_artifact_store_rejects_tampered_payload(tmp_path: Path):
    source = tmp_path / "sample.pdf"
    source.write_bytes(b"source")
    store = IngestArtifactStore(source, run_id="run-1")
    reference = store.write_json("split", {"chunks": [1, 2]})

    artifact_path = source.parent / reference["path"]
    artifact_path.write_text("tampered", encoding="utf-8")

    with pytest.raises(IngestArtifactError, match="SHA-256"):
        store.read_json(reference)


def test_cleanup_file_artifacts_removes_only_the_file_artifact_directory(
    tmp_path: Path,
):
    source = tmp_path / "sample.pdf"
    source.write_bytes(b"source")
    sibling = tmp_path / "keep.txt"
    sibling.write_text("keep", encoding="utf-8")
    store = IngestArtifactStore(source, run_id="run-1")
    store.write_json("parsed", {"text": "内容"})

    cleanup_file_artifacts(source)

    assert not (source.parent / ".ingest").exists()
    assert sibling.read_text(encoding="utf-8") == "keep"


def test_structured_artifacts_round_trip_preserves_ocr_metadata():
    blocks = [
        StructuredBlock(
            block_id="block-1",
            block_type="paragraph",
            heading_path=["第一章"],
            content="扫描页文本",
            page_number=3,
            position_index=4,
            extraction_source="ocr",
            ocr_confidence=0.87,
            ocr_low_quality=False,
        )
    ]
    chunks = [
        StructuredChunk(
            chunk_id="chunk-1",
            index=0,
            content="扫描页文本",
            heading_path=["第一章"],
            block_type="paragraph",
            page_number=3,
            position_index=4,
            parent_chunk_id=None,
            is_summary=False,
            extraction_source="ocr",
            ocr_confidence=0.87,
            ocr_low_quality=False,
        )
    ]

    assert deserialize_blocks(serialize_blocks(blocks)) == blocks
    assert deserialize_chunks(serialize_chunks(chunks)) == chunks
