"""Langfuse 可选旁路适配器（P5）。

PG Trace、Analytics 和 RAGAS 仍是本项目的既有数据链路；本模块只把同一条
调用链复制到 Langfuse。Langfuse 未配置、SDK 未安装或上报失败时，所有公开
接口退化为 no-op，不能阻断查询、Agent 或工具主链路。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_current_trace: ContextVar[LangfuseTrace | None] = ContextVar(
    "current_langfuse_trace", default=None
)
_current_observation: ContextVar[LangfuseObservation | None] = ContextVar(
    "current_langfuse_observation", default=None
)

_sdk_client: Any | None = None
_sdk_config_key: tuple | None = None


def _error_status(exc: BaseException) -> str:
    """只向外部观测端点发送稳定异常类型，避免泄漏原始错误文本。"""
    return type(exc).__name__


class LangfuseObservation:
    """Langfuse span/generation 的兼容包装。"""

    def __init__(self, raw: Any | None = None):
        self._raw = raw
        self._ended = False

    @property
    def enabled(self) -> bool:
        """返回底层 SDK 对象是否可用。"""
        return self._raw is not None

    @property
    def observation_id(self) -> str | None:
        """读取 SDK observation ID，供支持父子关系的版本使用。"""
        value = getattr(self._raw, "id", None)
        return str(value) if value else None

    def update(
        self,
        *,
        output: Any | None = None,
        metadata: dict | None = None,
        model: str | None = None,
        usage: dict | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        """尽力更新 observation；SDK 差异和网络失败都只记录告警。"""
        if self._raw is None or self._ended:
            return

        kwargs = _build_observation_kwargs(
            output=output,
            metadata=metadata,
            model=model,
            usage=usage,
            level=level,
            status_message=status_message,
        )
        if not kwargs:
            return
        try:
            self._raw.update(**_sdk_observation_kwargs(self._raw, kwargs))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse observation 更新失败（已忽略）: %s", _error_status(exc))

    def end(
        self,
        *,
        output: Any | None = None,
        metadata: dict | None = None,
        model: str | None = None,
        usage: dict | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        """结束 observation；重复结束不会重复上报。"""
        if self._raw is None or self._ended:
            return

        kwargs = _build_observation_kwargs(
            output=output,
            metadata=metadata,
            model=model,
            usage=usage,
            level=level,
            status_message=status_message,
        )
        try:
            end_method = getattr(self._raw, "end", None)
            if end_method is not None:
                try:
                    end_method(**kwargs)
                except TypeError:
                    # 兼容只接受无参 end() 的旧 SDK/fake。
                    if kwargs:
                        update_method = getattr(self._raw, "update", None)
                        if update_method is not None:
                            update_method(**_sdk_observation_kwargs(self._raw, kwargs))
                    end_method()
            elif kwargs:
                update_method = getattr(self._raw, "update", None)
                if update_method is not None:
                    update_method(**_sdk_observation_kwargs(self._raw, kwargs))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse observation 结束失败（已忽略）: %s", _error_status(exc))
        finally:
            self._ended = True


class LangfuseTrace:
    """Langfuse trace 的兼容包装，未启用时是安全 no-op。"""

    def __init__(self, client: Any | None = None, raw: Any | None = None):
        self._client = client
        self._raw = raw

    @property
    def enabled(self) -> bool:
        """返回底层 trace 是否可用。"""
        return self._raw is not None

    def start_observation(
        self,
        name: str,
        *,
        input: Any | None = None,
        kind: str = "span",
        model: str | None = None,
        metadata: dict | None = None,
        parent: LangfuseObservation | None = None,
    ) -> LangfuseObservation:
        """创建 span 或 generation，并尽力保留父 observation 关系。"""
        if self._raw is None:
            return LangfuseObservation()

        # Langfuse v4 直接在 observation 上创建子 observation，父子关系由 SDK
        # 自动维护；旧版 SDK 则通过 trace.span/generation 创建。
        nested_method = getattr(self._raw, "start_observation", None)
        if nested_method is not None:
            as_type = {
                "generation": "generation",
                "tool": "tool",
                "agent": "agent",
                "chain": "chain",
            }.get(kind, "span")
            nested_kwargs: dict[str, Any] = {"name": name, "as_type": as_type}
            if input is not None:
                nested_kwargs["input"] = input
            if model:
                nested_kwargs["model"] = model
            if metadata:
                nested_kwargs["metadata"] = metadata
            try:
                return LangfuseObservation(nested_method(**nested_kwargs))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse observation 创建失败（已忽略）: %s", _error_status(exc))
                return LangfuseObservation()

        method_name = "generation" if kind == "generation" else "span"
        method = getattr(self._raw, method_name, None)
        if method is None:
            method = getattr(self._raw, "span", None)
        if method is None:
            return LangfuseObservation()

        kwargs: dict[str, Any] = {"name": name}
        if input is not None:
            kwargs["input"] = input
        if model:
            kwargs["model"] = model
        if metadata:
            kwargs["metadata"] = metadata
        parent_id = parent.observation_id if parent else None
        if parent_id:
            kwargs["parent_observation_id"] = parent_id

        try:
            raw_observation = method(**kwargs)
        except TypeError:
            # 不同 SDK 版本对 parent_observation_id/model 的支持不完全一致；
            # 先去掉可选参数重试，不能因为观测版本差异阻断业务。
            kwargs.pop("parent_observation_id", None)
            try:
                raw_observation = method(**kwargs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse observation 创建失败（已忽略）: %s", _error_status(exc))
                return LangfuseObservation()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse observation 创建失败（已忽略）: %s", _error_status(exc))
            return LangfuseObservation()

        return LangfuseObservation(raw_observation)

    def update(self, *, output: Any | None = None, metadata: dict | None = None) -> None:
        """更新根 trace。"""
        if self._raw is None:
            return
        kwargs = {}
        if output is not None:
            kwargs["output"] = output
        if metadata:
            kwargs["metadata"] = metadata
        if not kwargs:
            return
        try:
            self._raw.update(**kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse trace 更新失败（已忽略）: %s", _error_status(exc))

    def end(
        self,
        *,
        output: Any | None = None,
        metadata: dict | None = None,
    ) -> None:
        """记录根 trace 的最终摘要。"""
        self.update(output=output, metadata=metadata)
        end_method = getattr(self._raw, "end", None)
        if end_method is not None:
            try:
                end_method()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse trace 结束失败（已忽略）: %s", _error_status(exc))

    def flush(self) -> None:
        """将 SDK 队列刷新到 Langfuse。"""
        if self._client is None:
            return
        self._client.flush()


def _build_observation_kwargs(
    *,
    output: Any | None,
    metadata: dict | None,
    model: str | None,
    usage: dict | None,
    level: str | None,
    status_message: str | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if output is not None:
        kwargs["output"] = output
    if metadata:
        kwargs["metadata"] = metadata
    if model:
        kwargs["model"] = model
    if usage:
        kwargs["usage"] = usage
    if level:
        kwargs["level"] = level
    if status_message:
        kwargs["status_message"] = status_message
    return kwargs


def _sdk_observation_kwargs(raw: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """把统一 usage 字段映射为 Langfuse v4 的 usage_details。"""
    if "usage" not in kwargs:
        return kwargs
    if hasattr(raw, "trace_id"):
        mapped = dict(kwargs)
        mapped["usage_details"] = mapped.pop("usage")
        return mapped
    return kwargs


def _settings_key(settings: Any) -> tuple | None:
    """把配置规范化为可比较的 key，并拒绝 MagicMock 等非真实配置值。"""
    if getattr(settings, "langfuse_enabled", False) is not True:
        return None

    public_key = getattr(settings, "langfuse_public_key", None)
    secret_key = getattr(settings, "langfuse_secret_key", None)
    if not isinstance(public_key, str) or not public_key.strip():
        return None
    if not isinstance(secret_key, str) or not secret_key.strip():
        return None

    return (
        public_key,
        secret_key,
        getattr(settings, "langfuse_host", "https://cloud.langfuse.com"),
        getattr(settings, "langfuse_environment", None),
        getattr(settings, "langfuse_release", None),
        getattr(settings, "langfuse_sample_rate", 1.0),
        getattr(settings, "langfuse_flush_at", 1),
    )


def _create_sdk_client(settings: Any) -> Any | None:
    """延迟加载 Langfuse SDK，兼容常见 v2/v4 构造参数差异。"""
    try:
        from langfuse import Langfuse
    except ImportError:
        logger.warning("Langfuse SDK 未安装，观测旁路已关闭")
        return None

    kwargs = {
        "public_key": settings.langfuse_public_key,
        "secret_key": settings.langfuse_secret_key,
        "host": settings.langfuse_host,
        "environment": settings.langfuse_environment,
        "release": settings.langfuse_release,
        "sample_rate": settings.langfuse_sample_rate,
        "flush_at": settings.langfuse_flush_at,
    }
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    try:
        return Langfuse(**kwargs)
    except TypeError:
        # 仅保留跨版本稳定的鉴权和地址字段。
        fallback = {
            key: kwargs[key]
            for key in ("public_key", "secret_key", "host")
            if key in kwargs
        }
        try:
            return Langfuse(**fallback)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse SDK 初始化失败（已忽略）: %s", _error_status(exc))
            return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse SDK 初始化失败（已忽略）: %s", _error_status(exc))
        return None


def get_langfuse_client() -> Any | None:
    """按当前 Settings 获取进程级 Langfuse SDK 客户端。"""
    global _sdk_client, _sdk_config_key

    settings = get_settings()
    config_key = _settings_key(settings)
    if config_key == _sdk_config_key:
        return _sdk_client

    _sdk_config_key = config_key
    _sdk_client = _create_sdk_client(settings) if config_key else None
    return _sdk_client


def reset_langfuse_client() -> None:
    """清理进程级客户端，供测试和配置热切换使用。"""
    global _sdk_client, _sdk_config_key
    _sdk_client = None
    _sdk_config_key = None


def start_trace(
    trace_id: str,
    *,
    name: str,
    input: Any | None = None,
    metadata: dict | None = None,
) -> LangfuseTrace:
    """创建 Langfuse trace；配置或 SDK 不可用时返回 no-op。"""
    client = get_langfuse_client()
    if client is None:
        return LangfuseTrace()

    kwargs: dict[str, Any] = {"id": trace_id, "name": name}
    if input is not None:
        kwargs["input"] = input
    if metadata:
        kwargs["metadata"] = metadata
    try:
        raw_trace = client.trace(**kwargs)
    except TypeError:
        # 兼容旧 SDK 没有自定义 trace id 的情况；仍保留 trace 名和摘要。
        kwargs.pop("id", None)
        try:
            raw_trace = client.trace(**kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse trace 创建失败（已忽略）: %s", _error_status(exc))
            return LangfuseTrace()
    except AttributeError:
        raw_trace = None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse trace 创建失败（已忽略）: %s", _error_status(exc))
        return LangfuseTrace()

    if raw_trace is not None:
        return LangfuseTrace(client=client, raw=raw_trace)

    # Langfuse v4 没有旧版 trace.span API，用 chain observation 作为根节点。
    start_observation = getattr(client, "start_observation", None)
    if start_observation is None:
        return LangfuseTrace()
    root_metadata = dict(metadata or {})
    root_metadata["app_trace_id"] = trace_id
    root_kwargs: dict[str, Any] = {
        "name": name,
        "as_type": "chain",
        "metadata": root_metadata,
    }
    if input is not None:
        root_kwargs["input"] = input
    try:
        return LangfuseTrace(client=client, raw=start_observation(**root_kwargs))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse v4 trace 创建失败（已忽略）: %s", _error_status(exc))
        return LangfuseTrace()


@contextmanager
def use_trace(trace: LangfuseTrace) -> Iterator[LangfuseTrace]:
    """在当前异步任务上下文中激活一个 Langfuse trace。"""
    token = _current_trace.set(trace)
    try:
        yield trace
    finally:
        _current_trace.reset(token)


def activate_trace(trace: LangfuseTrace):
    """激活 trace 并返回 ContextVar token，供 Tracer 生命周期管理。"""
    return _current_trace.set(trace)


def deactivate_trace(token) -> None:
    """按 token 恢复上一个 trace 上下文。"""
    _current_trace.reset(token)


@contextmanager
def observe_span(
    name: str,
    *,
    input: Any | None = None,
    kind: str = "span",
    model: str | None = None,
    metadata: dict | None = None,
) -> Iterator[LangfuseObservation]:
    """在当前 trace 下创建一个 span/generation，并保证异常旁路不外抛。"""
    trace = _current_trace.get()
    if trace is None:
        yield LangfuseObservation()
        return

    parent = _current_observation.get()
    observation = trace.start_observation(
        name,
        input=input,
        kind=kind,
        model=model,
        metadata=metadata,
        parent=parent,
    )
    token = _current_observation.set(observation)
    try:
        yield observation
    except BaseException as exc:
        observation.end(level="ERROR", status_message=_error_status(exc))
        raise
    finally:
        observation.end()
        _current_observation.reset(token)


__all__ = [
    "LangfuseObservation",
    "LangfuseTrace",
    "activate_trace",
    "deactivate_trace",
    "get_langfuse_client",
    "observe_span",
    "reset_langfuse_client",
    "start_trace",
    "use_trace",
]
