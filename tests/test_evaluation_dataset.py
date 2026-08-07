from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.evaluation import (
    EvaluationDataset,
    dataset_fingerprint,
    load_evaluation_dataset,
)

KB_ID = "12345678-1234-5678-1234-567812345678"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
P0_DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "p0_baseline_v1.json"
P0_CORPUS_DIR = PROJECT_ROOT / "data" / "evaluation" / "corpus"
P0_BUILD_SCRIPT = PROJECT_ROOT / "scripts" / "build_p0_eval_dataset.py"
P0_CATEGORY_COUNTS = {
    "fact": 40,
    "multi_document": 20,
    "table": 15,
    "long_document": 10,
    "relation": 15,
    "unanswerable": 15,
    "authorization": 10,
    "tool_single": 10,
    "tool_multiple": 5,
    "tool_failure": 5,
    "tool_timeout": 5,
}
P0_TOOL_CATEGORIES = {
    "tool_single",
    "tool_multiple",
    "tool_failure",
    "tool_timeout",
}
RELATION_REQUIRED_ENTITIES = {
    "relation-01": {"ECMWF", "ENS"},
    "relation-02": {"台风", "ECMWF", "GFS"},
    "relation-03": {"雷达", "站点", "卫星"},
    "relation-04": {"主值班", "备值班", "事件指挥官"},
    "relation-05": {"PostgreSQL", "Milvus", "Neo4j"},
}
TOOL_SOURCE_PATHS = (
    PROJECT_ROOT / "app" / "tools" / "weather_parser.py",
    PROJECT_ROOT / "app" / "rag" / "retriever.py",
    PROJECT_ROOT / "app" / "kg" / "tool.py",
)


def _item(**overrides: object) -> dict[str, object]:
    item: dict[str, object] = {
        "id": "fact-001",
        "category": "fact",
        "query": "项目支持什么接口？",
        "kb_id": KB_ID,
        "ground_truth": "项目提供 FastAPI 和 SSE 接口。",
        "expected_citations": [
            {
                "document_name": "README.md",
                "chunk_id": None,
                "content_contains": "FastAPI",
            }
        ],
        "requires_graph": False,
        "requires_tool": False,
        "expected_tools": [],
        "expected_access": "allowed",
    }
    item.update(overrides)
    return item


def _dataset(*items: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "dataset_id": "agenticcore-baseline",
        "version": "2026.08.04",
        "description": "固定评估集",
        "items": list(items or (_item(),)),
    }


def test_dataset_parses_complete_contract() -> None:
    raw = _dataset(
        _item(
            category="tool_single",
            requires_tool=True,
            expected_tools=[
                {"name": "search_knowledge", "arguments": {"query": "接口"}}
            ],
        )
    )

    dataset = EvaluationDataset.model_validate(raw)

    assert dataset.schema_version == "1.0"
    assert dataset.items[0].kb_id == KB_ID
    assert dataset.items[0].expected_citations[0].chunk_id is None
    assert dataset.items[0].expected_tools[0].arguments == {"query": "接口"}


def test_minimal_ordinary_item_uses_safe_defaults() -> None:
    raw = _dataset(
        {
            "id": "fact-minimal",
            "category": "fact",
            "query": "最小问题",
            "kb_id": KB_ID,
            "ground_truth": "最小答案",
        }
    )

    item = EvaluationDataset.model_validate(raw).items[0]

    assert item.expected_citations == []
    assert item.requires_graph is False
    assert item.requires_tool is False
    assert item.expected_tools == []
    assert item.expected_access == "allowed"
    assert item.semantic_group is None


def test_nested_contracts_use_optional_defaults() -> None:
    raw = _dataset(
        _item(
            category="tool_single",
            requires_tool=True,
            expected_citations=[{"document_name": "README.md"}],
            expected_tools=[{"name": "search_knowledge"}],
        )
    )

    item = EvaluationDataset.model_validate(raw).items[0]

    assert item.expected_citations[0].chunk_id is None
    assert item.expected_citations[0].content_contains is None
    assert item.expected_tools[0].arguments == {}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "2.0"),
        ("items", [_item(category="unknown")]),
        ("items", [_item(kb_id="not-a-uuid")]),
    ],
)
def test_dataset_rejects_invalid_schema_category_and_kb_id(
    field: str, value: object
) -> None:
    raw = _dataset()
    raw[field] = value

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(raw)


def test_dataset_accepts_environment_placeholder_before_loading() -> None:
    dataset = EvaluationDataset.model_validate(_dataset(_item(kb_id="${EVAL_KB_ID}")))

    assert dataset.items[0].kb_id == "${EVAL_KB_ID}"


def test_dataset_rejects_duplicate_item_ids() -> None:
    with pytest.raises(ValidationError, match="id.*唯一"):
        EvaluationDataset.model_validate(
            _dataset(_item(), _item(query="另一个问题"))
        )


def test_load_resolves_placeholder_without_modifying_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_text = json.dumps(
        _dataset(_item(kb_id="${EVAL_KB_ID}")), ensure_ascii=False, indent=2
    )
    monkeypatch.setattr(Path, "read_text", lambda self, encoding: original_text)
    monkeypatch.setattr(
        Path,
        "write_text",
        lambda *args, **kwargs: pytest.fail("加载评估集时不应写回原文件"),
    )

    loaded = load_evaluation_dataset(
        Path("dataset.json"), environ={"EVAL_KB_ID": KB_ID}
    )

    assert loaded.items[0].kb_id == KB_ID


def test_load_reports_missing_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_text = json.dumps(_dataset(_item(kb_id="${MISSING_KB_ID}")))
    monkeypatch.setattr(Path, "read_text", lambda self, encoding: original_text)

    with pytest.raises(ValueError, match="MISSING_KB_ID"):
        load_evaluation_dataset(Path("dataset.json"), environ={})


def test_load_only_resolves_kb_id_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _dataset(
        _item(
            category="tool_single",
            kb_id="${EVAL_KB_ID}",
            query="${QUERY_LITERAL}",
            ground_truth="${ANSWER_LITERAL}",
            requires_tool=True,
            expected_tools=[
                {"name": "search_knowledge", "arguments": {"query": "${ARG_LITERAL}"}}
            ],
        )
    )
    monkeypatch.setattr(Path, "read_text", lambda self, encoding: json.dumps(raw))

    item = load_evaluation_dataset(
        Path("dataset.json"), environ={"EVAL_KB_ID": KB_ID}
    ).items[0]

    assert item.kb_id == KB_ID
    assert item.query == "${QUERY_LITERAL}"
    assert item.ground_truth == "${ANSWER_LITERAL}"
    assert item.expected_tools[0].arguments == {"query": "${ARG_LITERAL}"}


def test_dataset_rejects_non_json_tool_arguments() -> None:
    raw = _dataset(
        _item(
            category="tool_single",
            requires_tool=True,
            expected_tools=[{"name": "search_knowledge", "arguments": {"bad": object()}}],
        )
    )

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(raw)


def test_dataset_rejects_empty_items() -> None:
    raw = _dataset()
    raw["items"] = []

    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(raw)


def test_dataset_fingerprint_is_stable_and_uses_canonical_json() -> None:
    first = EvaluationDataset.model_validate(_dataset())
    reordered = EvaluationDataset.model_validate(
        {
            "items": [_item()],
            "description": "固定评估集",
            "version": "2026.08.04",
            "dataset_id": "agenticcore-baseline",
            "schema_version": "1.0",
        }
    )
    canonical = json.dumps(
        first.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    assert dataset_fingerprint(first) == dataset_fingerprint(reordered)
    assert dataset_fingerprint(first) == hashlib.sha256(canonical).hexdigest()


@pytest.mark.parametrize(
    "item",
    [
        _item(category="relation", requires_graph=False),
        _item(category="tool_single", requires_tool=False),
        _item(category="tool_single", requires_tool=True, expected_tools=[]),
        _item(
            category="tool_multiple",
            requires_tool=True,
            expected_tools=[{"name": "only_one", "arguments": {}}],
        ),
        _item(category="fact", expected_tools=[{"name": "unexpected", "arguments": {}}]),
        _item(category="authorization", expected_access="allowed"),
        _item(category="fact", expected_access="denied"),
    ],
)
def test_dataset_rejects_category_requirement_contradictions(
    item: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        EvaluationDataset.model_validate(_dataset(item))


def _load_p0_raw() -> dict[str, object]:
    assert P0_DATASET_PATH.is_file(), "P0 固定评估集尚未生成"
    return json.loads(P0_DATASET_PATH.read_text(encoding="utf-8"))


def _load_p0_build_module() -> object:
    assert P0_BUILD_SCRIPT.is_file(), "P0 评估集生成器尚未实现"
    spec = importlib.util.spec_from_file_location("build_p0_eval_dataset", P0_BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_p0_fixed_dataset_loads_with_expected_identity_and_size() -> None:
    dataset = load_evaluation_dataset(
        P0_DATASET_PATH,
        environ={"P0_EVAL_KB_ID": KB_ID},
    )

    assert dataset.schema_version == "1.0"
    assert dataset.dataset_id == "agenticcore-p0-baseline"
    assert dataset.version == "1.0.0"
    assert len(dataset.items) == 150
    assert len({item.id for item in dataset.items}) == 150


def test_p0_fixed_dataset_has_exact_category_distribution_and_placeholders() -> None:
    raw = _load_p0_raw()
    items = raw["items"]
    assert isinstance(items, list)

    assert Counter(item["category"] for item in items) == P0_CATEGORY_COUNTS
    assert {item["kb_id"] for item in items} == {"${P0_EVAL_KB_ID}"}


def test_p0_citations_reference_real_stable_phrases() -> None:
    raw = _load_p0_raw()
    source_paths = {
        "nwp_overview.txt": PROJECT_ROOT / "data" / "seed" / "nwp_overview.txt",
        "rainfall_monitoring.txt": (
            PROJECT_ROOT / "data" / "seed" / "rainfall_monitoring.txt"
        ),
        "typhoon_paths.txt": PROJECT_ROOT / "data" / "seed" / "typhoon_paths.txt",
        "p0_operations_handbook.md": P0_CORPUS_DIR / "p0_operations_handbook.md",
    }
    source_texts = {
        name: path.read_text(encoding="utf-8") for name, path in source_paths.items()
    }

    for item in raw["items"]:
        citations = item["expected_citations"]
        if item["category"] not in (
            P0_TOOL_CATEGORIES | {"authorization", "unanswerable"}
        ):
            assert citations, f"{item['id']} 缺少预期引用"
        for citation in citations:
            document_name = citation["document_name"]
            phrase = citation["content_contains"]
            assert document_name in source_texts
            assert phrase and phrase in source_texts[document_name]


def _read_tool_signatures() -> dict[str, tuple[set[str], set[str]]]:
    signatures: dict[str, tuple[set[str], set[str]]] = {}
    for path in TOOL_SOURCE_PATHS:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            is_tool = any(
                (
                    isinstance(decorator, ast.Name)
                    and decorator.id == "tool"
                )
                or (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Name)
                    and decorator.func.id == "tool"
                )
                for decorator in node.decorator_list
            )
            if not is_tool:
                continue
            positional = [*node.args.posonlyargs, *node.args.args]
            default_count = len(node.args.defaults)
            required_count = len(positional) - default_count
            parameter_names = {argument.arg for argument in positional}
            parameter_names.update(argument.arg for argument in node.args.kwonlyargs)
            required_names = {
                argument.arg for argument in positional[:required_count]
            }
            required_names.update(
                argument.arg
                for argument, default in zip(
                    node.args.kwonlyargs, node.args.kw_defaults, strict=True
                )
                if default is None
            )
            signatures[node.name] = (parameter_names, required_names)
    return signatures


def test_p0_category_flags_and_tool_calls_match_production_registry() -> None:
    raw = _load_p0_raw()
    tool_signatures = _read_tool_signatures()
    expected_names = {
        expected_tool["name"]
        for item in raw["items"]
        for expected_tool in item["expected_tools"]
    }

    assert expected_names <= set(tool_signatures)
    assert {
        "mock_weather_parser",
        "search_knowledge_base",
        "query_knowledge_graph",
    } <= set(tool_signatures)

    for item in raw["items"]:
        category = item["category"]
        if category == "relation":
            assert item["requires_graph"] is True
        if category == "authorization":
            assert item["expected_access"] == "denied"
        if category in P0_TOOL_CATEGORIES:
            assert item["requires_tool"] is True
            for expected_tool in item["expected_tools"]:
                name = expected_tool["name"]
                assert name in tool_signatures
                arguments = expected_tool["arguments"]
                parameter_names, required_names = tool_signatures[name]
                assert set(arguments) <= parameter_names
                assert required_names <= set(arguments)
                if name == "mock_weather_parser":
                    assert arguments["station_id"] in item["query"]
                    assert arguments["date"] in item["query"]
                elif name == "query_knowledge_graph":
                    assert arguments["entity_name"] in item["query"]
                elif name == "search_knowledge_base":
                    topic_terms = arguments["query"].split()
                    assert topic_terms
                    assert all(term in item["query"] for term in topic_terms)


def test_p0_handbook_has_ingestable_structure_and_stable_facts() -> None:
    handbook = (P0_CORPUS_DIR / "p0_operations_handbook.md").read_text(
        encoding="utf-8"
    )
    table_headers = re.findall(
        r"^\|[^\n]+\|\n\|(?:\s*:?-+:?\s*\|){2,}$",
        handbook,
        flags=re.MULTILINE,
    )
    paragraphs = [
        paragraph.replace("\n", "")
        for paragraph in re.split(r"\n\s*\n", handbook)
        if not paragraph.startswith(("#", "|"))
    ]

    assert handbook.startswith("# AgenticCore 生产运行与业务连续性手册")
    assert len(re.findall(r"^## ", handbook, flags=re.MULTILINE)) >= 4
    assert len(table_headers) >= 2
    assert max(map(len, paragraphs)) >= 180
    for stable_fact in (
        "恢复时间目标（RTO）为 60 分钟",
        "P1 紧急 | API 全部不可用、数据损坏、密钥泄露 | 5 分钟",
        "会话消息与引用 | 180 天",
        "主值班在 10 分钟内未确认 P1 告警",
    ):
        assert stable_fact in handbook


def test_p0_numeric_answers_are_directly_supported_by_citation_text() -> None:
    raw = _load_p0_raw()

    for item in raw["items"]:
        numeric_facts = re.findall(
            r"\d+(?:\.\d+)?(?:~\d+(?:\.\d+)?)?(?:%|分钟|小时|天|公里|毫米|摄氏度)?",
            item["ground_truth"],
        )
        if not numeric_facts or not item["expected_citations"]:
            continue
        evidence = " ".join(
            citation["content_contains"]
            for citation in item["expected_citations"]
            if citation["content_contains"]
        )
        assert all(fact in evidence for fact in numeric_facts), (
            f"{item['id']} 的数字事实缺少直接证据：{numeric_facts}"
        )


def test_p0_relation_citations_name_required_entities() -> None:
    raw = _load_p0_raw()
    relation_items = [item for item in raw["items"] if item["category"] == "relation"]

    for item in relation_items:
        required_entities = RELATION_REQUIRED_ENTITIES[item["semantic_group"]]
        evidence = " ".join(
            citation["content_contains"] for citation in item["expected_citations"]
        )
        assert all(entity in evidence for entity in required_entities)


def test_p0_major_incident_multi_document_items_cite_forecast_methods() -> None:
    raw = _load_p0_raw()
    target_ids = {f"multi_document-{sequence:03d}" for sequence in range(17, 21)}
    target_items = [item for item in raw["items"] if item["id"] in target_ids]

    assert {item["id"] for item in target_items} == target_ids
    for item in target_items:
        evidence = " ".join(
            citation["content_contains"] for citation in item["expected_citations"]
        )
        assert "数值模式" in evidence
        assert "卫星云图" in evidence


def test_p0_semantic_groups_are_complete_and_internally_consistent() -> None:
    raw = _load_p0_raw()
    groups: defaultdict[str, list[dict[str, object]]] = defaultdict(list)

    assert "150 条" in raw["description"]
    assert "按语义簇宏平均" in raw["description"]
    for item in raw["items"]:
        semantic_group = item["semantic_group"]
        assert isinstance(semantic_group, str) and semantic_group
        groups[semantic_group].append(item)

    assert len(groups) == 65
    assert len(groups) >= 60
    for semantic_group, items in groups.items():
        signatures = {
            (
                item["category"],
                json.dumps(item["ground_truth"], ensure_ascii=False, sort_keys=True),
                json.dumps(item["expected_citations"], ensure_ascii=False, sort_keys=True),
                json.dumps(item["expected_tools"], ensure_ascii=False, sort_keys=True),
            )
            for item in items
        }
        assert len(signatures) == 1, f"{semantic_group} 组内评估预期不一致"


def test_evaluation_package_and_generator_import_are_lightweight(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (PROJECT_ROOT / "app" / "evaluation" / "dataset.py").is_file()
    rag_modules_before = {
        name for name in sys.modules if name == "app.rag" or name.startswith("app.rag.")
    }
    litellm_modules_before = {
        name for name in sys.modules if name == "litellm" or name.startswith("litellm.")
    }

    _load_p0_build_module()
    captured = capsys.readouterr()

    rag_modules_after = {
        name for name in sys.modules if name == "app.rag" or name.startswith("app.rag.")
    }
    litellm_modules_after = {
        name for name in sys.modules if name == "litellm" or name.startswith("litellm.")
    }
    assert rag_modules_after == rag_modules_before
    assert litellm_modules_after == litellm_modules_before
    assert "LiteLLM" not in captured.out
    assert "LiteLLM" not in captured.err


def test_p0_generator_is_byte_deterministic_and_matches_fixed_asset() -> None:
    module = _load_p0_build_module()

    first = module.render_dataset_json()
    second = module.render_dataset_json()

    assert isinstance(first, str)
    assert first == second
    assert first.encode("utf-8") == P0_DATASET_PATH.read_bytes()
    EvaluationDataset.model_validate(json.loads(first))
