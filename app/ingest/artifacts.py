"""入库阶段中间产物的本地持久化。

中间产物用于大文档失败重试时跳过已经完成的纯计算阶段。检查点只保存相对
路径和摘要，实际文档内容保留在上传文件同目录下，避免把大对象写入 JSONB。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from app.ingest.parser import StructuredBlock
from app.ingest.structured_splitter import StructuredChunk

ARTIFACT_VERSION = "p1-v1"
_ARTIFACT_ROOT = ".ingest"
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_STAGE_PATTERN = re.compile(r"^[a-z0-9_]{1,64}$")


class IngestArtifactError(RuntimeError):
    """入库中间产物缺失、被篡改或格式不兼容。"""


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"非法入库 run_id: {run_id!r}")
    return run_id


def _validate_stage(stage: str) -> str:
    if not isinstance(stage, str) or not _STAGE_PATTERN.fullmatch(stage):
        raise ValueError(f"非法入库阶段: {stage!r}")
    return stage


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def cleanup_file_artifacts(source_path: str | Path) -> None:
    """删除指定源文件目录下的阶段产物，不影响同目录其他文件。"""
    artifact_root = Path(source_path).resolve().parent / _ARTIFACT_ROOT
    if artifact_root.exists():
        shutil.rmtree(artifact_root)


class IngestArtifactStore:
    """按文件和 run_id 隔离的 JSON 中间产物存储。"""

    def __init__(self, source_path: str | Path, *, run_id: str):
        self.source_path = Path(source_path).resolve()
        self.run_id = _validate_run_id(run_id)
        self.artifact_dir = self.source_path.parent / _ARTIFACT_ROOT / self.run_id

    def write_json(self, stage: str, payload: Any) -> dict[str, Any]:
        """以原子替换方式写入阶段产物并返回可写入检查点的引用。"""
        stage = _validate_stage(stage)
        envelope = {
            "version": ARTIFACT_VERSION,
            "stage": stage,
            "payload": payload,
        }
        data = (json.dumps(envelope, ensure_ascii=False, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        target = self.artifact_dir / f"{stage}.json"
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.artifact_dir,
                prefix=f".{stage}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                temporary_path = stream.name
            os.replace(temporary_path, target)
        finally:
            if temporary_path and Path(temporary_path).exists():
                Path(temporary_path).unlink(missing_ok=True)

        return {
            "version": ARTIFACT_VERSION,
            "path": (Path(_ARTIFACT_ROOT) / self.run_id / f"{stage}.json").as_posix(),
            "sha256": _sha256(data),
            "size_bytes": len(data),
        }

    def read_json(self, reference: dict[str, Any]) -> Any:
        """校验检查点引用后读取阶段产物。"""
        if not isinstance(reference, dict) or reference.get("version") != ARTIFACT_VERSION:
            raise IngestArtifactError("入库中间产物版本不兼容")

        relative_path = reference.get("path")
        if not isinstance(relative_path, str) or Path(relative_path).is_absolute():
            raise IngestArtifactError("入库中间产物路径不是相对路径")

        artifact_path = (self.source_path.parent / Path(relative_path)).resolve()
        artifact_root = self.artifact_dir.resolve()
        try:
            artifact_path.relative_to(artifact_root)
        except ValueError as exc:
            raise IngestArtifactError("入库中间产物路径越过 run 目录") from exc

        if not artifact_path.is_file():
            raise IngestArtifactError(f"入库中间产物不存在: {relative_path}")
        data = artifact_path.read_bytes()
        expected_sha256 = reference.get("sha256")
        if not isinstance(expected_sha256, str) or _sha256(data) != expected_sha256:
            raise IngestArtifactError(f"入库中间产物 SHA-256 校验失败: {relative_path}")
        expected_size = reference.get("size_bytes")
        if isinstance(expected_size, int) and expected_size != len(data):
            raise IngestArtifactError(f"入库中间产物大小校验失败: {relative_path}")

        try:
            envelope = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise IngestArtifactError(f"入库中间产物 JSON 无法读取: {relative_path}") from exc
        if not isinstance(envelope, dict) or envelope.get("version") != ARTIFACT_VERSION:
            raise IngestArtifactError(f"入库中间产物内容版本不兼容: {relative_path}")
        return envelope.get("payload")


def serialize_blocks(blocks: list[StructuredBlock]) -> list[dict[str, Any]]:
    """把结构化解析块转成 JSON 兼容对象。"""
    return [asdict(block) for block in blocks]


def deserialize_blocks(payload: Any) -> list[StructuredBlock]:
    """从 JSON 兼容对象恢复结构化解析块。"""
    if not isinstance(payload, list):
        raise IngestArtifactError("解析阶段产物不是列表")
    try:
        return [StructuredBlock(**item) for item in payload]
    except (TypeError, ValueError) as exc:
        raise IngestArtifactError("解析阶段产物字段不完整") from exc


def serialize_chunks(chunks: list[StructuredChunk]) -> list[dict[str, Any]]:
    """把结构化切片转成 JSON 兼容对象。"""
    return [asdict(chunk) for chunk in chunks]


def deserialize_chunks(payload: Any) -> list[StructuredChunk]:
    """从 JSON 兼容对象恢复结构化切片。"""
    if not isinstance(payload, list):
        raise IngestArtifactError("切片阶段产物不是列表")
    try:
        return [StructuredChunk(**item) for item in payload]
    except (TypeError, ValueError) as exc:
        raise IngestArtifactError("切片阶段产物字段不完整") from exc


__all__ = [
    "ARTIFACT_VERSION",
    "IngestArtifactError",
    "IngestArtifactStore",
    "cleanup_file_artifacts",
    "deserialize_blocks",
    "deserialize_chunks",
    "serialize_blocks",
    "serialize_chunks",
]
