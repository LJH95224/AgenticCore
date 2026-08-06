"""成本映射与 Windows 日志编码回归测试。"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


class _GbkStream:
    """模拟只能写入 GBK 的 Windows 输出流。"""

    encoding = "gbk"

    def __init__(self) -> None:
        self.written: list[str] = []

    def write(self, message: str) -> int:
        message.encode(self.encoding)
        self.written.append(message)
        return len(message)

    def flush(self) -> None:
        return None


def test_embedding_cost_mapping_registers_explicit_price(monkeypatch) -> None:
    """显式配置每 token 单价后，应注册 LiteLLM 的 Embedding 模型成本。"""
    from app.rag import embedding

    settings = SimpleNamespace(
        embedding_model="openai/Qwen/Qwen3-Embedding-8B",
        embedding_input_cost_per_token=0.0000001,
    )
    register_model = Mock()
    monkeypatch.setattr(embedding.litellm, "model_cost", {})
    monkeypatch.setattr(embedding.litellm, "register_model", register_model)

    embedding._register_embedding_cost_mapping(settings)

    register_model.assert_called_once_with(
        {
            "openai/Qwen/Qwen3-Embedding-8B": {
                "input_cost_per_token": 0.0000001,
                "output_cost_per_token": 0.0,
                "mode": "embedding",
            }
        }
    )


def test_embedding_cost_mapping_skips_unknown_price(monkeypatch) -> None:
    """没有价格配置时不伪造零成本，也不调用 LiteLLM 注册接口。"""
    from app.rag import embedding

    settings = SimpleNamespace(
        embedding_model="openai/Qwen/Qwen3-Embedding-8B",
        embedding_input_cost_per_token=None,
    )
    register_model = Mock()
    monkeypatch.setattr(embedding.litellm, "register_model", register_model)

    embedding._register_embedding_cost_mapping(settings)

    register_model.assert_not_called()


def test_embedding_cost_mapping_is_consumable_by_litellm(monkeypatch) -> None:
    """注册后的映射应能被 LiteLLM 的 Embedding 成本计算器使用。"""
    from app.rag import embedding

    model = "openai/Qwen/Qwen3-Embedding-8B"
    settings = SimpleNamespace(
        embedding_model=model,
        embedding_input_cost_per_token=0.0000001,
    )
    monkeypatch.setattr(embedding.litellm, "model_cost", {})

    embedding._register_embedding_cost_mapping(settings)

    input_cost, output_cost = embedding.litellm.cost_per_token(
        model=model,
        prompt_tokens=1000,
        completion_tokens=0,
        call_type="embedding",
    )
    assert input_cost == pytest.approx(0.0001)
    assert output_cost == 0.0


def test_logging_escapes_unrepresentable_characters() -> None:
    """GBK 输出流遇到 LiteLLM emoji 时应写入可编码的转义文本。"""
    from app.core.logging import _EncodingSafeStream

    stream = _GbkStream()
    safe_stream = _EncodingSafeStream(stream)

    safe_stream.write("LiteLLM 请求完成 ✅\n")

    output = "".join(stream.written)
    assert "LiteLLM 请求完成" in output
    assert "\\u2705" in output


def test_setup_logging_wraps_stdout_without_logging_error(monkeypatch) -> None:
    """应用日志初始化应使用编码安全的 stdout handler。"""
    from app.core.logging import setup_logging

    stream = _GbkStream()
    root = logging.getLogger()
    old_handlers = root.handlers[:]
    old_level = root.level
    try:
        monkeypatch.setattr(sys, "stdout", stream)
        setup_logging()
        logging.getLogger("test.logging.encoding").info("LiteLLM 响应 ✅")
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
        for handler in old_handlers:
            root.addHandler(handler)
        root.setLevel(old_level)

    output = "".join(stream.written)
    assert "LiteLLM 响应" in output
    assert "\\u2705" in output
