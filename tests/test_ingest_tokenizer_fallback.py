"""tiktoken 资源不可下载时的切片长度 fallback 测试。"""

from __future__ import annotations

import sys
from types import ModuleType

from app.ingest import splitter, structured_splitter


def _offline_tiktoken_module() -> ModuleType:
    module = ModuleType("tiktoken")

    def _raise_offline(_name: str):
        raise ConnectionError("tokenizer resource unavailable")

    module.get_encoding = _raise_offline  # type: ignore[attr-defined]
    return module


def test_structured_splitter_falls_back_when_tokenizer_resource_is_unavailable(
    monkeypatch,
):
    """结构化切片器不能联网下载 tokenizer 时仍应可运行。"""
    monkeypatch.setitem(sys.modules, "tiktoken", _offline_tiktoken_module())
    monkeypatch.setattr(structured_splitter, "_TOKEN_LEN_FN", None)

    length_fn = structured_splitter._get_token_len_fn()

    assert length_fn("中文内容") == len("中文内容")


def test_text_splitter_falls_back_when_tokenizer_resource_is_unavailable(monkeypatch):
    """普通切片器不能联网下载 tokenizer 时仍应退化为字符长度。"""
    monkeypatch.setitem(sys.modules, "tiktoken", _offline_tiktoken_module())

    length_fn = splitter._build_token_len_fn()

    assert length_fn("中文内容") == len("中文内容")
