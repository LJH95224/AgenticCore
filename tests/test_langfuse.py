"""P5 Langfuse 可选观测旁路的单元测试。"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.core.config import Settings
from app.observability import langfuse as langfuse_mod
from app.observability.tracer import Tracer


class _FakeObservation:
    """模拟 Langfuse span/generation，记录 SDK 适配层收到的调用。"""

    def __init__(self, name: str, kind: str):
        self.name = name
        self.kind = kind
        self.updates: list[dict] = []
        self.ends: list[dict] = []
        self.id = f"obs-{name}"

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def end(self, **kwargs):
        self.ends.append(kwargs)


class _FakeTrace:
    def __init__(self):
        self.spans: list[_FakeObservation] = []
        self.updates: list[dict] = []

    def span(self, **kwargs):
        observation = _FakeObservation(kwargs["name"], "span")
        self.spans.append(observation)
        return observation

    def generation(self, **kwargs):
        observation = _FakeObservation(kwargs["name"], "generation")
        self.spans.append(observation)
        return observation

    def update(self, **kwargs):
        self.updates.append(kwargs)


class _FakeClient:
    def __init__(self):
        self.trace_calls: list[dict] = []
        self.trace_obj = _FakeTrace()
        self.flush_count = 0

    def trace(self, **kwargs):
        self.trace_calls.append(kwargs)
        return self.trace_obj

    def flush(self):
        self.flush_count += 1


class _FakeV4Observation(_FakeObservation):
    """模拟 Langfuse v4 observation 的 start_observation API。"""

    def __init__(self, name: str, kind: str):
        super().__init__(name, kind)
        self.trace_id = "otel-trace"
        self.children: list[_FakeV4Observation] = []

    def start_observation(self, **kwargs):
        child = _FakeV4Observation(kwargs["name"], kwargs["as_type"])
        self.children.append(child)
        return child

    def end(self):
        self.ends.append({})


class _FakeV4Client:
    def __init__(self):
        self.root = _FakeV4Observation("root", "chain")
        self.flush_count = 0

    def start_observation(self, **kwargs):
        self.root = _FakeV4Observation(kwargs["name"], kwargs["as_type"])
        return self.root

    def flush(self):
        self.flush_count += 1


def _enabled_settings():
    return SimpleNamespace(
        langfuse_enabled=True,
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
        langfuse_host="http://127.0.0.1:3000",
        langfuse_environment="test",
        langfuse_release="test-release",
        langfuse_sample_rate=1.0,
        langfuse_flush_at=1,
        langfuse_flush_timeout_s=1.0,
    )


@pytest.fixture(autouse=True)
def reset_langfuse_provider():
    """各测试隔离 SDK 单例，避免配置和 fake client 互相污染。"""
    langfuse_mod.reset_langfuse_client()
    yield
    langfuse_mod.reset_langfuse_client()


def test_settings_exposes_explicit_langfuse_configuration():
    """Settings 应显式承载 Langfuse 配置，默认关闭旁路。"""
    settings = Settings(_env_file=None)

    assert settings.langfuse_enabled is False
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None
    assert settings.langfuse_host == "https://cloud.langfuse.com"


def test_langfuse_sdk_unavailable_fails_open(monkeypatch):
    """SDK 初始化失败时返回 no-op，不影响主链路上下文。"""
    monkeypatch.setattr(langfuse_mod, "get_settings", _enabled_settings)
    monkeypatch.setattr(langfuse_mod, "_create_sdk_client", lambda _settings: None)

    trace = langfuse_mod.start_trace("trace-unavailable", name="query")
    assert trace.enabled is False

    with langfuse_mod.use_trace(trace):
        with langfuse_mod.observe_span("model", kind="generation") as observation:
            observation.end(output={"ok": True})


def test_langfuse_records_query_model_usage_and_latency(monkeypatch):
    """适配器应把 query、generation、token 和错误摘要传给 SDK。"""
    settings = _enabled_settings()
    fake_client = _FakeClient()
    monkeypatch.setattr(langfuse_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(langfuse_mod, "_create_sdk_client", lambda _settings: fake_client)

    trace = langfuse_mod.start_trace("trace-1", name="query", metadata={"session_id": "s1"})
    with langfuse_mod.use_trace(trace):
        with langfuse_mod.observe_span("query", input={"query_len": 3}) as query_span:
            query_span.end(output={"latency_ms": 12})
            with langfuse_mod.observe_span(
                "model",
                kind="generation",
                model="deepseek/deepseek-v4-flash",
                input={"message_count": 2},
            ) as model_span:
                model_span.end(
                    output={"answer_len": 5},
                    usage={"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
                )

    trace.flush()

    assert fake_client.trace_calls[0]["id"] == "trace-1"
    assert [span.name for span in fake_client.trace_obj.spans] == ["query", "model"]
    assert fake_client.trace_obj.spans[1].kind == "generation"
    assert fake_client.trace_obj.spans[1].ends[0]["usage"]["total_tokens"] == 14
    assert fake_client.flush_count == 1


def test_langfuse_v4_observation_api_records_generation(monkeypatch):
    """Langfuse v4 的 chain/generation/tool observation 应正常建树。"""
    settings = _enabled_settings()
    fake_client = _FakeV4Client()
    monkeypatch.setattr(langfuse_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(langfuse_mod, "_create_sdk_client", lambda _settings: fake_client)

    trace = langfuse_mod.start_trace("trace-v4", name="query")
    with langfuse_mod.use_trace(trace):
        with langfuse_mod.observe_span(
            "model", kind="generation", model="deepseek/model"
        ) as model_span:
            model_span.end(usage={"total_tokens": 9})

    assert fake_client.root.name == "query"
    assert fake_client.root.kind == "chain"
    assert fake_client.root.children[0].kind == "generation"
    assert fake_client.root.children[0].updates[0]["usage_details"]["total_tokens"] == 9


@pytest.mark.asyncio
async def test_tracer_mirrors_steps_to_langfuse_without_changing_pg_steps(monkeypatch):
    """Langfuse 旁路不改变现有 PG Trace 的步骤契约。"""
    fake_client = _FakeClient()
    settings = _enabled_settings()
    settings.trace_enable = True
    monkeypatch.setattr(langfuse_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(langfuse_mod, "_create_sdk_client", lambda _settings: fake_client)

    with patch("app.observability.tracer.get_settings", return_value=settings):
        async with Tracer(trace_id="trace-tracer") as tracer:
            with tracer.step("retrieve", step_input={"hit_count": 2}) as step:
                step.step_output = {"hit_count": 2}
        await tracer.flush()

    assert [step.step_type for step in tracer.steps] == ["retrieve"]
    assert [span.name for span in fake_client.trace_obj.spans] == ["retrieve"]
