"""实体规范化、别名和图谱健康度的纯逻辑测试。"""

from __future__ import annotations

import pytest


def test_normalize_entity_name_only_normalizes_unicode_and_whitespace():
    from app.kg.entity_normalization import normalize_entity_name

    assert normalize_entity_name("  北京　市  ") == "北京 市"
    assert normalize_entity_name("ＡＩ  平台") == "AI 平台"
    assert normalize_entity_name("\n\t") == ""


def test_normalize_entities_applies_explicit_alias_and_merges_variants():
    from app.kg.entity_normalization import normalize_entities

    entities = normalize_entities(
        [
            {"name": "北京市", "type": "LOCATION"},
            {"name": "北京", "type": "LOCATION"},
            {"name": "北京", "type": "ORG"},
        ],
        aliases={"北京市": "北京"},
    )

    assert entities == [
        {"name": "北京", "type": "LOCATION", "aliases": ["北京市"]},
        {"name": "北京", "type": "ORG", "aliases": []},
    ]


def test_normalize_entities_does_not_merge_same_name_across_types():
    from app.kg.entity_normalization import normalize_entities

    result = normalize_entities(
        [
            {"name": "苹果", "type": "ORG"},
            {"name": "苹果", "type": "OTHER"},
        ]
    )

    assert [(item["name"], item["type"]) for item in result] == [
        ("苹果", "ORG"),
        ("苹果", "OTHER"),
    ]


def test_graph_health_summary_calculates_alias_and_orphan_rates():
    from app.kg.health import summarize_graph_health

    result = summarize_graph_health(
        {
            "entity_count": 10,
            "alias_entity_count": 3,
            "alias_count": 4,
            "orphan_entity_count": 2,
            "mention_count": 20,
            "document_count": 5,
        }
    )

    assert result["entity_count"] == 10
    assert result["alias_coverage"] == 0.3
    assert result["orphan_rate"] == 0.2
    assert result["mentions_per_entity"] == 2.0
    assert result["status"] == "warning"


def test_graph_health_summary_empty_graph_is_explicit():
    from app.kg.health import summarize_graph_health

    result = summarize_graph_health({})

    assert result["status"] == "empty"
    assert result["entity_count"] == 0
    assert result["alias_coverage"] == 0.0


def test_graph_health_rejects_negative_counts():
    from app.kg.health import summarize_graph_health

    with pytest.raises(ValueError, match="不能小于 0"):
        summarize_graph_health({"entity_count": -1})


def test_settings_load_explicit_entity_aliases_from_json_env(monkeypatch):
    from app.core.config import Settings

    monkeypatch.setenv("KG_ENTITY_ALIASES", '{"北京市":"北京"}')
    settings = Settings(_env_file=None)

    assert settings.kg_entity_aliases == {"北京市": "北京"}


@pytest.mark.asyncio
async def test_collect_graph_health_reads_counts_and_returns_status(monkeypatch):
    """图谱健康度应读取实体和文档计数，并计算可读状态。"""
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from app.kg.health import collect_graph_health

    class _Result:
        def __init__(self, record):
            self.record = record

        async def single(self):
            return self.record

    class _Session:
        def __init__(self):
            self.queries = []
            self.records = iter(
                [
                    {
                        "entity_count": 4,
                        "alias_entity_count": 2,
                        "alias_count": 3,
                        "orphan_entity_count": 0,
                        "mention_count": 8,
                        "entity_types": ["LOCATION", "LOCATION", "ORG", None],
                    },
                    {"document_count": 2},
                ]
            )

        async def run(self, cypher, **params):
            self.queries.append((cypher, params))
            return _Result(next(self.records))

    class _Driver:
        def __init__(self):
            self.session_instance = _Session()
            self.session_kwargs = []

        def session(self, **kwargs):
            self.session_kwargs.append(kwargs)

            @asynccontextmanager
            async def _context():
                yield self.session_instance

            return _context()

    monkeypatch.setattr(
        "app.kg.health.get_settings",
        lambda: SimpleNamespace(neo4j_database="neo4j"),
    )
    driver = _Driver()

    result = await collect_graph_health(driver, kb_ids=["kb-1"])

    assert result["status"] == "ok"
    assert result["document_count"] == 2
    assert result["alias_coverage"] == 0.5
    assert result["entity_type_counts"] == {"LOCATION": 2, "ORG": 1}
    assert driver.session_kwargs == [{"database": "neo4j"}]
    assert driver.session_instance.queries[0][1] == {"kb_ids": ["kb-1"]}
