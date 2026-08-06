"""生成 P1 入库样本的离线质量基线。

脚本只读取仓库内样本，不连接 PG、Milvus、Neo4j、Celery 或外部模型端点。
缺失的 OCR fixture 会明确记录为未验证，不会用普通 PDF 结果替代。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "evaluation" / "ingest_samples_v1.json"
DEFAULT_OUTPUT = ROOT / "eval_ingest_quality_baseline_v1.json"

sys.path.insert(0, str(ROOT))

from app.core.logging import setup_logging  # noqa: E402
from app.ingest.ingest_quality import calculate_ingest_quality  # noqa: E402
from app.ingest.parser import ParseError, parse_document_structured  # noqa: E402
from app.ingest.structured_splitter import (  # noqa: E402
    deduplicate_layout_noise_chunks,
    split_structured_blocks,
)

logger = logging.getLogger("ingest_quality_baseline")


def _relative_repo_path(path: Path) -> str:
    """返回仓库相对 POSIX 路径，拒绝仓库外输入。"""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"仓库外路径不允许纳入基线：{path}") from exc


def _sha256(path: Path) -> str:
    """计算样本文件 SHA-256。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _sample_status(sample: dict[str, Any]) -> tuple[str, str | None]:
    """判断样本是否可以在本脚本中执行。"""
    if not sample.get("available", False):
        return "not_available", "fixture_missing"
    if sample.get("kind") == "ocr_pdf":
        return "not_run", "ocr_requires_explicit_run"
    return "ready", None


def _quality_sample(
    sample: dict[str, Any],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    """解析一个样本并生成可序列化质量结果。"""
    relative_path = _relative_repo_path(ROOT / sample["path"])
    path = ROOT / relative_path
    status, reason = _sample_status(sample)
    result: dict[str, Any] = {
        "id": sample["id"],
        "kind": sample["kind"],
        "path": relative_path,
        "manifest_sha256": sample.get("sha256"),
        "status": status,
        "reason": reason,
    }
    if status != "ready":
        return result

    if not path.is_file():
        result["status"] = "not_available"
        result["reason"] = "file_missing"
        return result

    source_sha256 = _sha256(path)
    result["source_sha256"] = source_sha256
    manifest_sha256 = sample.get("sha256")
    if manifest_sha256 and source_sha256 != manifest_sha256.upper():
        result.update(
            {
                "status": "hash_mismatch",
                "reason": "manifest_sha256_mismatch",
            }
        )
        return result
    try:
        blocks = parse_document_structured(path, filename=path.name)
        raw_chunks = split_structured_blocks(
            blocks,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks, removed_count = deduplicate_layout_noise_chunks(raw_chunks)
        report = calculate_ingest_quality(
            blocks,
            chunks,
            deduplicated_layout_noise_count=removed_count,
        )
    except (OSError, ParseError, ValueError) as exc:
        result.update(
            {
                "status": "parse_failed",
                "reason": type(exc).__name__,
                "error": str(exc),
            }
        )
        return result

    result.update(
        {
            "status": "verified",
            "reason": None,
            "source_block_count": len(blocks),
            "raw_fine_chunk_count": len(raw_chunks),
            "fine_chunk_count": len(chunks),
            "quality": report.to_dict(),
        }
    )
    return result


def build_baseline(
    manifest_path: Path = DEFAULT_MANIFEST,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> dict[str, Any]:
    """根据 manifest 生成离线入库质量基线。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = [
        _quality_sample(
            sample,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for sample in manifest["samples"]
    ]
    verified = [sample for sample in samples if sample["status"] == "verified"]
    return {
        "baseline_version": "ingest_quality_baseline_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "manifest_path": _relative_repo_path(manifest_path),
        "manifest_version": manifest["manifest_version"],
        "chunk_config": {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "layout_noise_deduplication": True,
        },
        "samples": samples,
        "summary": {
            "sample_count": len(samples),
            "verified_count": len(verified),
            "quality_passed_count": sum(
                sample["quality"]["quality_passed"] for sample in verified
            ),
            "not_available_count": sum(
                sample["status"] == "not_available" for sample in samples
            ),
            "not_run_count": sum(
                sample["status"] == "not_run" for sample in samples
            ),
            "parse_failed_count": sum(
                sample["status"] == "parse_failed" for sample in samples
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 P1 离线入库质量基线")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    setup_logging(debug=False)
    baseline = build_baseline(
        args.manifest,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    args.output.write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("P1 离线入库质量基线已保存：%s", args.output)


if __name__ == "__main__":
    main()
