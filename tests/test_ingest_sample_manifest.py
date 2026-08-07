"""P1-02 入库样本 manifest 的可复现性校验。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "evaluation" / "ingest_samples_v1.json"


def test_ingest_sample_manifest_covers_required_sample_kinds():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assert manifest["manifest_version"] == "ingest_samples_v1"
    assert manifest["fixture_policy"]["paths_are_repository_relative"] is True
    assert manifest["fixture_policy"]["new_large_binaries_are_not_committed"] is True
    assert {sample["kind"] for sample in manifest["samples"]} == {
        "docx",
        "pdf",
        "ocr_pdf",
        "large_document",
    }


def test_available_ingest_samples_exist_and_have_sha256():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    for sample in manifest["samples"]:
        relative_path = Path(sample["path"])
        assert not relative_path.is_absolute()
        if not sample["available"]:
            continue
        assert (ROOT / relative_path).is_file(), sample["path"]
        assert len(sample["sha256"]) == 64
