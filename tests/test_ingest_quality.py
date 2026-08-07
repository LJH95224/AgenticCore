"""入库质量指标单测。

指标只依赖解析块和细粒度切片，不连接外部基础设施，作为 P1 的可重复质量基线。
"""

from __future__ import annotations

from app.ingest.ingest_quality import calculate_ingest_quality
from app.ingest.parser import StructuredBlock
from app.ingest.structured_splitter import (
    StructuredChunk,
    deduplicate_layout_noise_chunks,
)


def _block(index: int, content: str) -> StructuredBlock:
    return StructuredBlock(
        block_id=f"block-{index}",
        block_type="paragraph",
        heading_path=[],
        content=content,
        page_number=None,
        position_index=index,
    )


def _chunk(index: int, content: str, *, position_index: int | None = None) -> StructuredChunk:
    return StructuredChunk(
        chunk_id=f"chunk-{index}",
        index=index,
        content=content,
        heading_path=[],
        block_type="paragraph",
        page_number=None,
        position_index=index if position_index is None else position_index,
        parent_chunk_id=None,
        is_summary=False,
    )


def test_quality_report_calculates_order_location_empty_and_duplicate_rates():
    blocks = [_block(0, "第一段"), _block(2, "第二段"), _block(1, "第三段")]
    chunks = [
        _chunk(0, "甲"),
        _chunk(1, " 甲 "),
        _chunk(2, "   "),
        _chunk(3, "乙", position_index=-1),
    ]

    report = calculate_ingest_quality(blocks, chunks)

    assert report.parse_order_rate == 1 / 3
    assert report.locatable_rate == 3 / 4
    assert report.empty_chunk_count == 1
    assert report.empty_chunk_rate == 1 / 4
    assert report.duplicate_chunk_count == 1
    assert report.duplicate_chunk_rate == 1 / 4
    assert report.quality_passed is False
    assert "parse_order_below_target" in report.quality_failures
    assert "empty_chunk_rate_above_target" in report.quality_failures


def test_quality_report_passes_clean_ordered_chunks():
    blocks = [_block(0, "第一段"), _block(1, "第二段")]
    chunks = [_chunk(0, "甲"), _chunk(1, "乙")]

    report = calculate_ingest_quality(blocks, chunks)

    assert report.quality_passed is True
    assert report.page_locatable_rate == 0.0
    assert report.to_dict() == {
        "source_block_count": 2,
        "fine_chunk_count": 2,
        "parse_order_rate": 1.0,
        "locatable_rate": 1.0,
        "page_locatable_rate": 0.0,
        "empty_chunk_count": 0,
        "empty_chunk_rate": 0.0,
        "duplicate_chunk_count": 0,
        "duplicate_chunk_rate": 0.0,
        "deduplicated_layout_noise_count": 0,
        "ocr_block_count": 0,
        "ocr_low_quality_block_count": 0,
        "ocr_low_quality_rate": 0.0,
        "ocr_confidence_average": None,
        "quality_passed": True,
        "quality_failures": [],
    }


def test_quality_report_marks_empty_input_as_not_passed():
    report = calculate_ingest_quality([], [])

    assert report.quality_passed is False
    assert report.parse_order_rate == 0.0
    assert report.locatable_rate == 0.0
    assert "no_source_blocks" in report.quality_failures
    assert "no_chunks" in report.quality_failures


def test_deduplicate_layout_noise_keeps_body_duplicates_and_reindexes():
    chunks = [
        _chunk(0, "30"),
        _chunk(1, " 30 "),
        _chunk(2, "正文重复内容"),
        _chunk(3, "正文重复内容"),
        _chunk(4, "60 ° N"),
        _chunk(5, "60 ° n"),
        _chunk(6, "Suomi-NPP"),
        _chunk(7, "Suomi-NPP"),
    ]

    deduplicated, removed_count = deduplicate_layout_noise_chunks(chunks)

    assert removed_count == 2
    assert [chunk.content for chunk in deduplicated] == [
        "30",
        "正文重复内容",
        "正文重复内容",
        "60 ° N",
        "Suomi-NPP",
        "Suomi-NPP",
    ]
    assert [chunk.index for chunk in deduplicated] == list(range(len(deduplicated)))
