"""P1 离线入库质量基线脚本的契约测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import ingest_quality_baseline as baseline


def test_sample_status_distinguishes_available_and_missing_ocr_fixture():
    assert baseline._sample_status({"available": True, "kind": "pdf"}) == (
        "ready",
        None,
    )
    assert baseline._sample_status({"available": False, "kind": "ocr_pdf"}) == (
        "not_available",
        "fixture_missing",
    )
    assert baseline._sample_status({"available": True, "kind": "ocr_pdf"}) == (
        "not_run",
        "ocr_requires_explicit_run",
    )


def test_relative_repo_path_rejects_path_outside_repository():
    with pytest.raises(ValueError, match="仓库外路径"):
        baseline._relative_repo_path(Path("C:/outside/fixture.pdf"))


def test_build_baseline_records_hashes_and_does_not_fake_ocr_success():
    result = baseline.build_baseline()

    samples = {sample["id"]: sample for sample in result["samples"]}
    assert result["baseline_version"] == "ingest_quality_baseline_v1"
    assert result["summary"] == {
        "sample_count": 4,
        "verified_count": 3,
        "quality_passed_count": 3,
        "not_available_count": 1,
        "not_run_count": 0,
        "parse_failed_count": 0,
    }
    assert samples["docx_product_summary"]["status"] == "verified"
    assert samples["docx_product_summary"]["source_sha256"] == (
        samples["docx_product_summary"]["manifest_sha256"]
    )
    assert samples["ocr_scan_external_fixture"] == {
        "id": "ocr_scan_external_fixture",
        "kind": "ocr_pdf",
        "path": "data/evaluation/fixtures/ocr_scan.pdf",
        "manifest_sha256": None,
        "status": "not_available",
        "reason": "fixture_missing",
    }
