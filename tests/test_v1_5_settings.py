"""新增 Settings 字段单测。

只验默认值与从环境变量读取的行为，不连真服务。
"""

import os


def _fresh_settings(**env_overrides):
    """清空 lru_cache + 设环境变量 + 重新拿一个 Settings 实例。"""
    for k, v in env_overrides.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    from app.core.config import get_settings

    get_settings.cache_clear()
    return get_settings()


def _cleanup(*keys):
    for k in keys:
        os.environ.pop(k, None)
    from app.core.config import get_settings

    get_settings.cache_clear()


# ─────────── Redis ───────────


def test_redis_url_default():
    s = _fresh_settings(REDIS_URL=None)
    # 默认走 127.0.0.1 强制 IPv4，规避 Windows + Docker Desktop 上 localhost→IPv6 的转发坑
    assert s.redis_url == "redis://127.0.0.1:6379/0"
    _cleanup("REDIS_URL")


def test_redis_url_override():
    s = _fresh_settings(REDIS_URL="redis://prod-host:6380/2")
    assert s.redis_url == "redis://prod-host:6380/2"
    _cleanup("REDIS_URL")


# ─────────── Celery 缺省与覆盖 ───────────


def test_celery_broker_defaults_to_redis_url():
    s = _fresh_settings(
        REDIS_URL="redis://r:6379/0",
        CELERY_BROKER_URL=None,
        CELERY_RESULT_BACKEND=None,
    )
    assert s.effective_celery_broker_url == "redis://r:6379/0"
    assert s.effective_celery_result_backend == "redis://r:6379/0"
    _cleanup("REDIS_URL", "CELERY_BROKER_URL", "CELERY_RESULT_BACKEND")


def test_celery_broker_and_backend_overrides():
    s = _fresh_settings(
        REDIS_URL="redis://r:6379/0",
        CELERY_BROKER_URL="redis://broker:6379/0",
        CELERY_RESULT_BACKEND="redis://backend:6379/1",
    )
    assert s.effective_celery_broker_url == "redis://broker:6379/0"
    assert s.effective_celery_result_backend == "redis://backend:6379/1"
    _cleanup("REDIS_URL", "CELERY_BROKER_URL", "CELERY_RESULT_BACKEND")


# ─────────── 数据库连接池 ───────────


def test_database_pool_defaults():
    s = _fresh_settings(
        DATABASE_POOL_SIZE=None,
        DATABASE_MAX_OVERFLOW=None,
        DATABASE_POOL_TIMEOUT=None,
        DATABASE_POOL_RECYCLE=None,
    )
    assert s.database_pool_size == 5
    assert s.database_max_overflow == 10
    assert s.database_pool_timeout == 30
    assert s.database_pool_recycle == 1800
    _cleanup(
        "DATABASE_POOL_SIZE",
        "DATABASE_MAX_OVERFLOW",
        "DATABASE_POOL_TIMEOUT",
        "DATABASE_POOL_RECYCLE",
    )


def test_database_pool_overrides():
    s = _fresh_settings(
        DATABASE_POOL_SIZE="8",
        DATABASE_MAX_OVERFLOW="16",
        DATABASE_POOL_TIMEOUT="12",
        DATABASE_POOL_RECYCLE="900",
    )
    assert s.database_pool_size == 8
    assert s.database_max_overflow == 16
    assert s.database_pool_timeout == 12
    assert s.database_pool_recycle == 900
    _cleanup(
        "DATABASE_POOL_SIZE",
        "DATABASE_MAX_OVERFLOW",
        "DATABASE_POOL_TIMEOUT",
        "DATABASE_POOL_RECYCLE",
    )


# ─────────── 文件上传 ───────────


def test_upload_dir_default():
    s = _fresh_settings(UPLOAD_DIR=None)
    assert s.upload_dir == "./uploads"
    _cleanup("UPLOAD_DIR")


def test_max_file_size_default_50mb():
    s = _fresh_settings(MAX_FILE_SIZE_MB=None)
    assert s.max_file_size_mb == 50
    _cleanup("MAX_FILE_SIZE_MB")


def test_max_file_size_override():
    s = _fresh_settings(MAX_FILE_SIZE_MB="200")
    assert s.max_file_size_mb == 200
    _cleanup("MAX_FILE_SIZE_MB")


# ─────────── 会话上下文窗口 ───────────


def test_context_window_default_20():
    s = _fresh_settings(CONTEXT_WINDOW_MESSAGES=None)
    assert s.context_window_messages == 20
    _cleanup("CONTEXT_WINDOW_MESSAGES")


def test_context_window_override():
    s = _fresh_settings(CONTEXT_WINDOW_MESSAGES="50")
    assert s.context_window_messages == 50
    _cleanup("CONTEXT_WINDOW_MESSAGES")


# ─────────── 标题/摘要 LLM 独立切换 ───────────


def test_session_title_and_summary_models_default_none():
    """缺省 None，业务层自行 fallback 到 LITELLM_MODEL。"""
    s = _fresh_settings(SESSION_TITLE_MODEL=None, SESSION_SUMMARY_MODEL=None)
    assert s.session_title_model is None
    assert s.session_summary_model is None
    _cleanup("SESSION_TITLE_MODEL", "SESSION_SUMMARY_MODEL")


def test_session_title_and_summary_models_override():
    s = _fresh_settings(
        SESSION_TITLE_MODEL="deepseek-v4-flash",
        SESSION_SUMMARY_MODEL="zhipu/glm-4-flash",
    )
    assert s.session_title_model == "deepseek-v4-flash"
    assert s.session_summary_model == "zhipu/glm-4-flash"
    _cleanup("SESSION_TITLE_MODEL", "SESSION_SUMMARY_MODEL")

# ─────────── 工具执行超时（R-32）───────────


def test_tool_timeout_settings_have_defaults():
    """R-32: tool_timeout_s 与 milvus_search_timeout_s 必须有默认值。"""
    s = _fresh_settings(MILVUS_SEARCH_TIMEOUT_S=None, TOOL_TIMEOUT_S=None)
    assert s.milvus_search_timeout_s == 5.0
    assert isinstance(s.tool_timeout_s, dict)
    # 内置工具必须有默认超时
    assert s.tool_timeout_s.get("search_knowledge_base") == 10
    assert s.tool_timeout_s.get("query_knowledge_graph") == 8
    # 未知工具的兜底默认
    assert s.tool_timeout_s.get("__default__") == 15
    _cleanup("MILVUS_SEARCH_TIMEOUT_S", "TOOL_TIMEOUT_S")


def test_agent_budget_and_total_timeout_have_defaults():
    """P4：Agent 应有独立的工具调用预算和总超时配置。"""
    s = _fresh_settings(
        AGENT_MAX_TOOL_CALLS=None,
        AGENT_TOTAL_TIMEOUT_S=None,
    )
    assert s.agent_max_tool_calls == 8
    assert s.agent_total_timeout_s == 15.0
    _cleanup("AGENT_MAX_TOOL_CALLS", "AGENT_TOTAL_TIMEOUT_S")
