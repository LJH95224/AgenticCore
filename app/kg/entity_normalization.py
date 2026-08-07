"""实体名称 Unicode 规范化与显式别名合并。"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_entity_name(name: str) -> str:
    """仅做稳定的 Unicode NFKC 和空白规范化，不做模糊相似度合并。"""
    if not isinstance(name, str):
        return ""
    normalized = unicodedata.normalize("NFKC", name)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def _build_alias_map(aliases: Mapping[str, str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for alias, canonical in (aliases or {}).items():
        normalized_alias = normalize_entity_name(alias)
        normalized_canonical = normalize_entity_name(canonical)
        if not normalized_alias or not normalized_canonical:
            raise ValueError("实体别名和规范名称不能为空")
        result[normalized_alias] = normalized_canonical
    return result


def _resolve_alias(name: str, alias_map: Mapping[str, str]) -> str:
    """解析有限别名链，遇到环时保留当前名称，避免配置阻塞入库。"""
    current = name
    seen: set[str] = set()
    while current in alias_map and current not in seen:
        seen.add(current)
        current = alias_map[current]
    return current


def normalize_entities(
    entities: Sequence[Mapping[str, Any]],
    *,
    aliases: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """规范化并按规范名+类型去重，保留原始别名供图谱检索。"""
    alias_map = _build_alias_map(aliases)
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for entity in entities:
        if not isinstance(entity, Mapping):
            continue
        raw_name = normalize_entity_name(entity.get("name", ""))
        entity_type = normalize_entity_name(entity.get("type", "")).upper()
        if not raw_name or not entity_type:
            continue
        canonical = _resolve_alias(raw_name, alias_map)
        key = (canonical, entity_type)
        current = merged.setdefault(
            key,
            {"name": canonical, "type": entity_type, "aliases": []},
        )

        candidates = [raw_name, *(entity.get("aliases") or [])]
        for candidate in candidates:
            normalized_candidate = normalize_entity_name(candidate)
            if (
                normalized_candidate
                and normalized_candidate != canonical
                and normalized_candidate not in current["aliases"]
            ):
                current["aliases"].append(normalized_candidate)
    return list(merged.values())


__all__ = ["normalize_entities", "normalize_entity_name"]
