"""固定评估集的数据契约、加载与指纹计算。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

EvaluationCategory = Literal[
    "fact",
    "multi_document",
    "table",
    "long_document",
    "relation",
    "unanswerable",
    "authorization",
    "tool_single",
    "tool_multiple",
    "tool_failure",
    "tool_timeout",
]
ExpectedAccess = Literal["allowed", "denied"]

_ENV_PLACEHOLDER_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_TOOL_CATEGORIES = {
    "tool_single",
    "tool_multiple",
    "tool_failure",
    "tool_timeout",
}


class ExpectedCitation(BaseModel):
    """单条预期引用。"""

    model_config = ConfigDict(extra="forbid")

    document_name: str = Field(min_length=1)
    chunk_id: str | None = None
    content_contains: str | None = None


class ExpectedTool(BaseModel):
    """单次预期工具调用及参数。"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class EvaluationItem(BaseModel):
    """固定评估集中的单个问题。"""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: EvaluationCategory
    query: str = Field(min_length=1)
    kb_id: str
    ground_truth: str
    semantic_group: str | None = None
    expected_citations: list[ExpectedCitation] = Field(default_factory=list)
    requires_graph: bool = False
    requires_tool: bool = False
    expected_tools: list[ExpectedTool] = Field(default_factory=list)
    expected_access: ExpectedAccess = "allowed"

    @field_validator("kb_id")
    @classmethod
    def validate_kb_id(cls, value: str) -> str:
        """知识库标识只接受 UUID 字符串或环境变量占位符。"""
        if _ENV_PLACEHOLDER_RE.fullmatch(value):
            return value
        try:
            uuid.UUID(value)
        except (ValueError, AttributeError) as exc:
            raise ValueError("kb_id 必须是 UUID 字符串或 ${ENV_NAME} 占位符") from exc
        return value

    @model_validator(mode="after")
    def validate_category_requirements(self) -> EvaluationItem:
        """拒绝类别与图谱、工具、权限预期之间的明显矛盾。"""
        is_tool_category = self.category in _TOOL_CATEGORIES
        if self.category == "relation" and not self.requires_graph:
            raise ValueError("relation 类别必须设置 requires_graph=true")

        if is_tool_category and not self.requires_tool:
            raise ValueError("tool_* 类别必须设置 requires_tool=true")
        if is_tool_category and not self.expected_tools:
            raise ValueError("tool_* 类别必须声明 expected_tools")
        if self.category == "tool_single" and len(self.expected_tools) != 1:
            raise ValueError("tool_single 类别必须且只能声明一个预期工具")
        if self.category == "tool_multiple" and len(self.expected_tools) < 2:
            raise ValueError("tool_multiple 类别必须声明至少两个预期工具")
        if not is_tool_category and (self.requires_tool or self.expected_tools):
            raise ValueError("非 tool_* 类别不能要求或声明工具")

        if self.category == "authorization" and self.expected_access != "denied":
            raise ValueError("authorization 类别的 expected_access 必须是 denied")
        if self.category != "authorization" and self.expected_access != "allowed":
            raise ValueError("非 authorization 类别的 expected_access 必须是 allowed")
        return self


class EvaluationDataset(BaseModel):
    """固定评估集顶层契约。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"]
    dataset_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str
    items: list[EvaluationItem] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_item_ids(self) -> EvaluationDataset:
        """评估项标识在整个数据集中必须唯一。"""
        item_ids = [item.id for item in self.items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("评估项 id 必须全局唯一")
        return self


def _resolve_kb_id_placeholders(value: Any, environ: Mapping[str, str]) -> Any:
    """仅复制并解析各评估项的 kb_id，不解释问题或工具参数中的文本。"""
    if not isinstance(value, dict) or not isinstance(value.get("items"), list):
        return value

    resolved = dict(value)
    resolved_items: list[Any] = []
    for item in value["items"]:
        if not isinstance(item, dict):
            resolved_items.append(item)
            continue
        resolved_item = dict(item)
        kb_id = resolved_item.get("kb_id")
        match = _ENV_PLACEHOLDER_RE.fullmatch(kb_id) if isinstance(kb_id, str) else None
        if match is not None:
            name = match.group(1)
            if name not in environ:
                raise ValueError(f"评估集 kb_id 引用的环境变量 {name} 未设置")
            resolved_item["kb_id"] = environ[name]
        resolved_items.append(resolved_item)
    resolved["items"] = resolved_items
    return resolved


def load_evaluation_dataset(
    path: str | Path,
    environ: Mapping[str, str] | None = None,
) -> EvaluationDataset:
    """从 JSON 文件读取、解析环境占位符并校验评估集。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    resolved = _resolve_kb_id_placeholders(
        raw, os.environ if environ is None else environ
    )
    return EvaluationDataset.model_validate(resolved)


def dataset_fingerprint(dataset: EvaluationDataset) -> str:
    """对规范化模型 JSON 计算稳定的 SHA-256 指纹。"""
    canonical_json = json.dumps(
        dataset.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical_json).hexdigest()


__all__ = [
    "EvaluationDataset",
    "EvaluationItem",
    "ExpectedCitation",
    "ExpectedTool",
    "dataset_fingerprint",
    "load_evaluation_dataset",
]
