"""入库解析与切片质量指标。

该模块只处理内存中的解析块和细粒度切片，不依赖数据库、向量库或模型服务。
质量报告写入 ``kb_files.doc_metadata._ingest_quality``，用于离线基线和线上巡检。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ingest.parser import StructuredBlock
from app.ingest.structured_splitter import StructuredChunk

# P1 验收门槛。指标记录不阻断单个文档入库，是否阻断由后续治理策略决定。
MIN_PARSE_ORDER_RATE = 0.99
MIN_LOCATABLE_RATE = 1.0
MAX_EMPTY_CHUNK_RATE = 0.01
MAX_DUPLICATE_CHUNK_RATE = 0.02


@dataclass(frozen=True)
class IngestQualityReport:
    """一次文档入库的可重复质量报告。"""

    source_block_count: int
    fine_chunk_count: int
    parse_order_rate: float
    locatable_rate: float
    page_locatable_rate: float
    empty_chunk_count: int
    empty_chunk_rate: float
    duplicate_chunk_count: int
    duplicate_chunk_rate: float
    deduplicated_layout_noise_count: int
    ocr_block_count: int
    ocr_low_quality_block_count: int
    ocr_low_quality_rate: float
    ocr_confidence_average: float | None
    quality_passed: bool
    quality_failures: tuple[str, ...]

    def to_dict(self) -> dict:
        """转换为可直接写入 JSONB 的字典。"""
        return {
            "source_block_count": self.source_block_count,
            "fine_chunk_count": self.fine_chunk_count,
            "parse_order_rate": self.parse_order_rate,
            "locatable_rate": self.locatable_rate,
            "page_locatable_rate": self.page_locatable_rate,
            "empty_chunk_count": self.empty_chunk_count,
            "empty_chunk_rate": self.empty_chunk_rate,
            "duplicate_chunk_count": self.duplicate_chunk_count,
            "duplicate_chunk_rate": self.duplicate_chunk_rate,
            "deduplicated_layout_noise_count": self.deduplicated_layout_noise_count,
            "ocr_block_count": self.ocr_block_count,
            "ocr_low_quality_block_count": self.ocr_low_quality_block_count,
            "ocr_low_quality_rate": self.ocr_low_quality_rate,
            "ocr_confidence_average": self.ocr_confidence_average,
            "quality_passed": self.quality_passed,
            "quality_failures": list(self.quality_failures),
        }


def _safe_rate(count: int, total: int) -> float:
    """计算比例；没有样本时返回 0，避免空样本被误判为通过。"""
    return count / total if total else 0.0


def _normalize_content(content: str) -> str:
    """折叠空白并统一大小写，用于检测重复内容。"""
    return " ".join((content or "").split()).casefold()


def calculate_ingest_quality(
    blocks: list[StructuredBlock],
    chunks: list[StructuredChunk],
    *,
    deduplicated_layout_noise_count: int = 0,
) -> IngestQualityReport:
    """计算解析顺序、可定位、空切片和重复切片指标。

    ``position_index`` 是所有格式共有的源块序号，页码只作为 PDF 的补充信息。
    因此 DOCX/Markdown/TXT 即使没有页码，只要保留源块序号仍然可定位。
    重复切片按规范化后的非空内容统计，重复出现的每一次计数一次。
    ``deduplicated_layout_noise_count`` 记录入库前已移除的 PDF 布局噪声数量。
    """
    source_block_count = len(blocks)
    fine_chunk_count = len(chunks)

    ordered_blocks = sum(
        block.position_index == expected_index
        for expected_index, block in enumerate(blocks)
    )
    parse_order_rate = _safe_rate(ordered_blocks, source_block_count)

    locatable_chunks = sum(chunk.position_index >= 0 for chunk in chunks)
    page_locatable_chunks = sum(chunk.page_number is not None for chunk in chunks)
    locatable_rate = _safe_rate(locatable_chunks, fine_chunk_count)
    page_locatable_rate = _safe_rate(page_locatable_chunks, fine_chunk_count)

    empty_chunk_count = sum(not chunk.content.strip() for chunk in chunks)
    empty_chunk_rate = _safe_rate(empty_chunk_count, fine_chunk_count)

    seen_content: set[str] = set()
    duplicate_chunk_count = 0
    for chunk in chunks:
        normalized = _normalize_content(chunk.content)
        if not normalized:
            continue
        if normalized in seen_content:
            duplicate_chunk_count += 1
        else:
            seen_content.add(normalized)
    duplicate_chunk_rate = _safe_rate(duplicate_chunk_count, fine_chunk_count)

    ocr_blocks = [block for block in blocks if block.extraction_source == "ocr"]
    ocr_block_count = len(ocr_blocks)
    ocr_low_quality_block_count = sum(block.ocr_low_quality for block in ocr_blocks)
    ocr_low_quality_rate = _safe_rate(ocr_low_quality_block_count, ocr_block_count)
    ocr_confidences = [
        block.ocr_confidence
        for block in ocr_blocks
        if block.ocr_confidence is not None
    ]
    ocr_confidence_average = (
        sum(ocr_confidences) / len(ocr_confidences) if ocr_confidences else None
    )

    failures: list[str] = []
    if not blocks:
        failures.append("no_source_blocks")
    elif parse_order_rate < MIN_PARSE_ORDER_RATE:
        failures.append("parse_order_below_target")

    if not chunks:
        failures.append("no_chunks")
    else:
        if locatable_rate < MIN_LOCATABLE_RATE:
            failures.append("locatable_rate_below_target")
        if empty_chunk_rate >= MAX_EMPTY_CHUNK_RATE:
            failures.append("empty_chunk_rate_above_target")
        if duplicate_chunk_rate >= MAX_DUPLICATE_CHUNK_RATE:
            failures.append("duplicate_chunk_rate_above_target")
        if ocr_low_quality_block_count:
            failures.append("ocr_low_quality")

    return IngestQualityReport(
        source_block_count=source_block_count,
        fine_chunk_count=fine_chunk_count,
        parse_order_rate=parse_order_rate,
        locatable_rate=locatable_rate,
        page_locatable_rate=page_locatable_rate,
        empty_chunk_count=empty_chunk_count,
        empty_chunk_rate=empty_chunk_rate,
        duplicate_chunk_count=duplicate_chunk_count,
        duplicate_chunk_rate=duplicate_chunk_rate,
        deduplicated_layout_noise_count=deduplicated_layout_noise_count,
        ocr_block_count=ocr_block_count,
        ocr_low_quality_block_count=ocr_low_quality_block_count,
        ocr_low_quality_rate=ocr_low_quality_rate,
        ocr_confidence_average=ocr_confidence_average,
        quality_passed=not failures,
        quality_failures=tuple(failures),
    )


__all__ = [
    "IngestQualityReport",
    "MAX_DUPLICATE_CHUNK_RATE",
    "MAX_EMPTY_CHUNK_RATE",
    "MIN_LOCATABLE_RATE",
    "MIN_PARSE_ORDER_RATE",
    "calculate_ingest_quality",
]
