from __future__ import annotations

import sys
import types

import pytest


def _install_vertexai_import_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """RAGAS 0.4 仍引用已拆出的 VertexAI 模块，测试中注入不执行的占位模块。"""
    module = types.ModuleType("langchain_community.chat_models.vertexai")

    class ChatVertexAI:
        pass

    module.ChatVertexAI = ChatVertexAI
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_ragas_04_uses_real_wrapper_bases(monkeypatch: pytest.MonkeyPatch) -> None:
    """RAGAS 0.4 的 wrapper 弃用代理不能作为基类，实际基类应可构造。"""
    _install_vertexai_import_stub(monkeypatch)
    try:
        from app.rag.ragas_evaluator import (
            _build_evaluator_embeddings,
            _build_evaluator_llm,
        )

        llm = _build_evaluator_llm(
            "deepseek/deepseek-v4-flash",
            "test-key",
            "https://example.invalid/v1",
        )
        embeddings = _build_evaluator_embeddings(
            "openai/Qwen/Qwen3-Embedding-8B",
            "test-key",
            "https://example.invalid/v1",
        )
    except ImportError as exc:
        pytest.skip(f"当前环境未安装 RAGAS 兼容依赖：{exc}")

    assert llm.__class__.__mro__[1].__module__ == "ragas.llms.base"
    assert embeddings.__class__.__module__ == "ragas.embeddings.base"
