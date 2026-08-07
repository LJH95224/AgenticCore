"""OCR 适配器与扫描 PDF 回退的单元测试。"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from app.core.config import Settings
from app.ingest.ingest_quality import calculate_ingest_quality
from app.ingest.ocr import OCRResult
from app.ingest.parser import StructuredBlock, parse_document_structured
from app.ingest.structured_splitter import StructuredChunk


@dataclass
class _FakeOCRAdapter:
    """只返回预设结果的测试适配器，不依赖本机 OCR 引擎。"""

    result: OCRResult
    pages: list[int]

    def recognize(self, page, *, page_number: int) -> OCRResult:
        del page
        self.pages.append(page_number)
        return self.result


def test_ocr_is_disabled_by_default_and_has_conservative_threshold():
    settings = Settings(_env_file=None)

    assert settings.ingest_ocr_enable is False
    assert settings.ingest_ocr_min_confidence == 0.6
    assert settings.ingest_ocr_dpi == 200


def test_ocr_result_marks_missing_or_low_confidence_as_low_quality():
    assert OCRResult(text="内容", confidence=0.59, engine="fake").is_low_quality(0.6)
    assert OCRResult(text="内容", confidence=None, engine="fake").is_low_quality(0.6)
    assert not OCRResult(text="内容", confidence=0.6, engine="fake").is_low_quality(0.6)


def test_structured_pdf_uses_injected_ocr_for_textless_pages(monkeypatch):
    class _FakePage:
        def __init__(self, text: str):
            self.text = text

        def get_text(self, mode: str):
            assert mode == "dict"
            if not self.text:
                return {"blocks": []}
            return {
                "blocks": [
                    {
                        "type": 0,
                        "lines": [
                            {
                                "spans": [
                                    {"text": self.text, "size": 12, "font": "Helvetica"}
                                ]
                            }
                        ],
                    }
                ]
            }

    class _FakeDocument:
        def __init__(self):
            self.pages = [_FakePage("原生文本页"), _FakePage("")]

        def __iter__(self):
            return iter(self.pages)

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "fitz",
        SimpleNamespace(open=lambda _path: _FakeDocument()),
    )
    adapter = _FakeOCRAdapter(
        result=OCRResult(text="扫描页文本", confidence=0.42, engine="fake-ocr"),
        pages=[],
    )

    blocks = parse_document_structured(Path(__file__), filename="scan.pdf", ocr_adapter=adapter)

    assert adapter.pages == [2]
    assert [block.extraction_source for block in blocks] == ["native", "ocr"]
    ocr_block = blocks[1]
    assert ocr_block.content == "扫描页文本"
    assert ocr_block.page_number == 2
    assert ocr_block.ocr_confidence == 0.42
    assert ocr_block.ocr_low_quality is True
    assert ocr_block.position_index == 1


def test_ocr_quality_is_recorded_for_ocr_chunks():
    block = StructuredBlock(
        block_id="block-ocr",
        block_type="paragraph",
        heading_path=[],
        content="扫描页文本",
        page_number=2,
        position_index=0,
        extraction_source="ocr",
        ocr_confidence=0.42,
        ocr_low_quality=True,
    )
    chunk = StructuredChunk(
        chunk_id="chunk-ocr",
        index=0,
        content="扫描页文本",
        heading_path=[],
        block_type="paragraph",
        page_number=2,
        position_index=0,
        parent_chunk_id=None,
        is_summary=False,
        extraction_source="ocr",
        ocr_confidence=0.42,
        ocr_low_quality=True,
    )

    report = calculate_ingest_quality([block], [chunk])

    assert report.ocr_block_count == 1
    assert report.ocr_low_quality_block_count == 1
    assert report.ocr_low_quality_rate == 1.0
    assert report.ocr_confidence_average == 0.42
    assert "ocr_low_quality" in report.quality_failures
