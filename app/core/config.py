"""应用配置：使用 pydantic-settings 从环境变量 / .env 文件加载。

设计原则：
- 所有可变配置必须在 Settings 中显式声明，禁止散落的 os.getenv。
- 字段命名保持与 .env.example 中的 KEY 对齐，便于运维排查。
"""

import re
from functools import lru_cache
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DATABASE_SCHEMA_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_database_schema_name(value: str, field_name: str) -> str:
    """校验 PostgreSQL schema 名，避免把配置直接拼进 SQL。"""
    if not _DATABASE_SCHEMA_PATTERN.fullmatch(value):
        raise ValueError(
            f"{field_name} 必须是合法 PostgreSQL schema 名（仅允许字母、数字和下划线）"
        )
    return value


def validate_agenticcore_database_url(database_url: str) -> None:
    """校验测试连接串必须指向统一的 agenticcore 数据库。"""
    database_name = unquote(urlsplit(database_url).path.lstrip("/")).split("?", 1)[0]
    if database_name != "agenticcore":
        raise ValueError(
            "PostgreSQL 数据库必须使用 agenticcore，"
            f"当前为 {database_name or '<空>'}"
        )


class Settings(BaseSettings):
    """全局应用配置。"""

    # --- 应用基础 ---
    app_name: str = Field(default="TyAgent", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_debug: bool = Field(default=True, alias="APP_DEBUG")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    # 逗号分隔的前端 Origin 白名单；留空表示不启用 CORS 中间件
    cors_allow_origins: str = Field(default="", alias="CORS_ALLOW_ORIGINS")
    cors_allow_credentials: bool = Field(default=False, alias="CORS_ALLOW_CREDENTIALS")

    # --- 数据库（PostgreSQL，会话与消息存储；必须使用 asyncpg 驱动） ---
    # 注：知识切片库由 Milvus 管理（3.5 阶段引入），知识图谱由 Neo4j 管理（3.6 阶段引入），
    #     PostgreSQL 不再承担向量存储职责。
    # 默认指向 docker-compose 起的本地 postgres:17-alpine（用户/密码/库：postgres/postgres/agenticcore）。
    # ⚠️ Windows 必须用 127.0.0.1（IPv6 vpnkit 转发坑详见 docs/celery_dev_guide.md §5.1b）。
    # ⚠️ 密码若含 @ / # / ? 等特殊字符，必须在 .env 中预先 URL 编码
    # （例如 @ -> %40），否则 asyncpg 会把密码后半段当成主机名。
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/agenticcore",
        alias="DATABASE_URL",
    )
    database_schema: str = Field(default="public", alias="DATABASE_SCHEMA")
    test_database_schema: str = Field(
        default="agenticcore_test", alias="TEST_DATABASE_SCHEMA"
    )
    test_database_url: str | None = Field(default=None, alias="TEST_DATABASE_URL")
    # 数据库启动策略：开发/测试默认 create_all，正式环境必须显式使用 Alembic
    database_bootstrap_mode: Literal["create_all", "alembic_only"] = Field(
        default="create_all", alias="DATABASE_BOOTSTRAP_MODE"
    )

    # 评估故障注入只允许开发/评估环境显式开启，生产环境默认拒绝请求字段。
    evaluation_fault_injection_enable: bool = Field(
        default=False, alias="EVALUATION_FAULT_INJECTION_ENABLE"
    )

    @field_validator("database_schema", "test_database_schema")
    @classmethod
    def validate_schema_name(cls, value: str, info) -> str:
        """拒绝无法安全放入 search_path 的 schema 名。"""
        return _validate_database_schema_name(value, info.field_name)

    @field_validator("test_database_url")
    @classmethod
    def validate_test_database_url(cls, value: str | None) -> str | None:
        """测试连接串只能指向统一的 agenticcore 数据库。"""
        if value:
            validate_agenticcore_database_url(value)
        return value

    @property
    def effective_database_schema(self) -> str:
        """返回当前进程使用的 schema，测试连接自动隔离到测试 schema。"""
        if self.test_database_url:
            return self.test_database_schema
        return self.database_schema

    @property
    def evaluation_fault_injection_allowed(self) -> bool:
        """判断请求级故障注入是否可用。"""
        return self.evaluation_fault_injection_enable or self.app_env.lower() in {
            "development",
            "test",
            "evaluation",
        }
    # PostgreSQL 连接池（FastAPI 全局 AsyncEngine 使用；Celery 单任务资源仍用 NullPool）
    database_pool_size: int = Field(default=5, alias="DATABASE_POOL_SIZE")
    database_max_overflow: int = Field(default=10, alias="DATABASE_MAX_OVERFLOW")
    database_pool_timeout: int = Field(default=30, alias="DATABASE_POOL_TIMEOUT")
    database_pool_recycle: int = Field(default=1800, alias="DATABASE_POOL_RECYCLE")

    # --- LLM 网关（3.2 阶段启用） ---
    # 通过 LiteLLM 统一调用 DeepSeek / Qwen / GLM 等模型，仅需修改 .env 即可切换厂商。
    # 模型命名规范：
    #   - DeepSeek 官方：       deepseek/deepseek-chat、deepseek/deepseek-reasoner
    #   - 阿里 DashScope（Qwen）：dashscope/qwen-max
    #   - 智谱：                zhipu/glm-4
    # 若 LITELLM_MODEL 未带厂商前缀（如直接写 "deepseek-chat"），LLM 客户端会根据
    # LITELLM_API_BASE 推断并自动补前缀，以减少 .env 配置失误。
    litellm_model: str | None = Field(default=None, alias="LITELLM_MODEL")
    litellm_api_key: str | None = Field(default=None, alias="LITELLM_API_KEY")
    litellm_api_base: str | None = Field(default=None, alias="LITELLM_API_BASE")
    # 请求级超时（秒）与重试次数，给 LiteLLM 透传
    litellm_timeout: float = Field(default=60.0, alias="LITELLM_TIMEOUT")
    litellm_num_retries: int = Field(default=2, alias="LITELLM_NUM_RETRIES")

    # --- Agent 控制（P4） ---
    agent_max_iterations: int = Field(default=5, alias="AGENT_MAX_ITERATIONS")
    # 单次请求所有工具调用（含重试和同轮并行调用）的总预算
    agent_max_tool_calls: int = Field(
        default=8, alias="AGENT_MAX_TOOL_CALLS", ge=1, le=50
    )
    # Agent 图执行总硬超时；超时由 runner 转成可落库的降级 done 事件
    agent_total_timeout_s: float = Field(
        default=15.0, alias="AGENT_TOTAL_TIMEOUT_S", gt=0.0, le=300.0
    )

    # --- Milvus 向量库（3.5 阶段启用） ---
    # PyMilvus 2.6+ 的 MilvusClient 同时兼容本地 standalone 与 Zilliz Cloud：
    #   本地：MILVUS_URI=http://localhost:19530，token 留空
    #   云上：MILVUS_URI=https://xxx.zillizcloud.com，token 填集群凭证
    milvus_uri: str = Field(default="http://localhost:19530", alias="MILVUS_URI")
    milvus_token: str | None = Field(default=None, alias="MILVUS_TOKEN")
    milvus_collection: str = Field(default="knowledge_chunks", alias="MILVUS_COLLECTION")

    # --- Embedding 模型（3.5 阶段启用） ---
    # 独立于 chat 模型配置：chat 与 embedding 经常不同源
    # （例如 chat 走 DeepSeek，embedding 走 SiliconFlow 的 Qwen3-Embedding-8B）。
    # 经由 LiteLLM 调用，model 命名需带厂商前缀（通常用 openai/ 走通用 OpenAI 兼容协议）。
    embedding_model: str | None = Field(default=None, alias="EMBEDDING_MODEL")
    embedding_api_key: str | None = Field(default=None, alias="EMBEDDING_API_KEY")
    embedding_api_base: str | None = Field(default=None, alias="EMBEDDING_API_BASE")
    # 必须与 Milvus Collection 中 vector 字段的 dim 严格一致，否则写入/检索都会出错
    embedding_dimension: int = Field(default=4096, alias="EMBEDDING_DIMENSION")
    # 可选：Embedding 每输入 token 的美元成本；未配置时保持成本未知，不伪造零成本
    embedding_input_cost_per_token: float | None = Field(
        default=None,
        alias="EMBEDDING_INPUT_COST_PER_TOKEN",
        ge=0,
    )

    # --- RAG 权限基线（硬编码，接入用户体系后再替换） ---
    # 工具内部检索时会自动追加 ARRAY_CONTAINS(allowed_roles, rag_default_role) 过滤
    rag_default_role: str = Field(default="ALL", alias="RAG_DEFAULT_ROLE")

    # --- Neo4j 知识图谱（3.6 阶段启用） ---
    # 默认账号与本仓库 docker-compose/docker-compose.yml 中 NEO4J_AUTH 对齐：
    #   neo4j / tyagent_neo4j
    # ⚠️ Windows 必须用 127.0.0.1（IPv6 vpnkit 转发坑，详见 docs/celery_dev_guide.md §5.1b）
    neo4j_uri: str = Field(default="bolt://127.0.0.1:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="tyagent_neo4j", alias="NEO4J_PASSWORD")
    # 数据库名（社区版固定 "neo4j"）
    neo4j_database: str = Field(default="neo4j", alias="NEO4J_DATABASE")

    # --- 知识图谱 NER（3.6 阶段启用） ---
    # 留空则复用 LITELLM_MODEL / LITELLM_API_KEY / LITELLM_API_BASE
    # 想用更便宜的轻量模型做 NER 时，可独立指定
    kg_ner_model: str | None = Field(default=None, alias="KG_NER_MODEL")

    # 跳过 NER 步骤（联调时：大文档场景下 LLM NER 极慢，先跳过验证管道
    # 主链路；S5 之后再评估是否换本地 NER 引擎 / 完全砍掉）
    # 设为 true 时，所有 chunk 的 entity_tags 写空数组，Neo4j 不写实体
    skip_ner: bool = Field(default=False, alias="SKIP_NER")

    # ============================================================
    # 新增（2026-06-12 起启用）
    # ============================================================

    # --- Reranker 精排（HRE-05） ---
    # none = 开发期跳过精排；api = 通过 LiteLLM 走在线 Reranker API（推荐起步）
    reranker_type: str = Field(default="none", alias="RERANKER_TYPE")
    # 推荐起步：SiliconFlow BAAI/bge-reranker-v2-m3
    reranker_model: str | None = Field(default=None, alias="RERANKER_MODEL")
    reranker_api_key: str | None = Field(default=None, alias="RERANKER_API_KEY")
    reranker_api_base: str | None = Field(default=None, alias="RERANKER_API_BASE")
    # Reranker 相似度阈值（低于此分数的 chunk 被过滤，默认 0.3）
    reranker_similarity_threshold: float = Field(
        default=0.3, alias="RERANKER_SIMILARITY_THRESHOLD"
    )

    # --- BM25 混合检索（HRE-03/04） ---
    # 启用后，入库时同时写入稀疏向量（BM25），检索时向量+BM25 双路 RRF 融合
    bm25_enable: bool = Field(default=True, alias="BM25_ENABLE")
    # RRF 融合常数 k（默认 60，标准值）
    rrf_k: int = Field(default=60, alias="RRF_K", ge=1, le=1000)
    # Reranker 候选数量；最终返回数量仍由 top_k 控制
    rerank_top_n: int = Field(default=30, alias="RERANK_TOP_N", ge=1, le=100)

    # --- Trace 可观测性（OBS-01/02） ---
    # 启用后，每次 /v2/query 调用自动写 trace 到 agent_traces 表
    trace_enable: bool = Field(default=True, alias="TRACE_ENABLE")
    # Trace 数据保留天数（过期记录由定期清理任务清理）
    trace_retention_days: int = Field(
        default=90, alias="TRACE_RETENTION_DAYS", ge=1, le=3650
    )
    # Analytics 与 Trace 分开保留，避免长期聚合数据被短周期 Trace 策略误删
    analytics_retention_days: int = Field(
        default=90, alias="ANALYTICS_RETENTION_DAYS", ge=1, le=3650
    )
    # 评估任务及其 JSONB 结果保留天数，避免评估数据无限增长
    eval_retention_days: int = Field(
        default=365, alias="EVAL_RETENTION_DAYS", ge=1, le=3650
    )
    # 观测数据过期清理总开关；关闭时保留数据，不影响线上查询链路
    retention_cleanup_enable: bool = Field(
        default=True, alias="RETENTION_CLEANUP_ENABLE"
    )
    # 观测数据清理任务周期，默认每天一次
    retention_cleanup_interval_s: int = Field(
        default=86400, alias="RETENTION_CLEANUP_INTERVAL_S", ge=60
    )
    # 单次删除批量，避免大表过期清理持有长事务锁
    retention_cleanup_batch_size: int = Field(
        default=1000, alias="RETENTION_CLEANUP_BATCH_SIZE", ge=1, le=10000
    )

    # --- Langfuse 线上观测（P5） ---
    # Langfuse 是 PG Trace 的可选旁路；未开启、未配置密钥或 SDK 不可用时 fail-open。
    langfuse_enabled: bool = Field(default=False, alias="LANGFUSE_ENABLED")
    langfuse_public_key: str | None = Field(default=None, alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str | None = Field(default=None, alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com", alias="LANGFUSE_HOST"
    )
    langfuse_environment: str | None = Field(default=None, alias="LANGFUSE_ENVIRONMENT")
    langfuse_release: str | None = Field(default=None, alias="LANGFUSE_RELEASE")
    langfuse_sample_rate: float = Field(
        default=1.0, alias="LANGFUSE_SAMPLE_RATE", ge=0.0, le=1.0
    )
    langfuse_flush_at: int = Field(default=1, alias="LANGFUSE_FLUSH_AT", ge=1, le=1000)
    langfuse_flush_timeout_s: float = Field(
        default=2.0, alias="LANGFUSE_FLUSH_TIMEOUT_S", gt=0.0, le=30.0
    )

    # --- Query 增强（HRE-01 / HRE-02） ---
    # Query 改写器使用的 LLM 模型；留空则复用 LITELLM_MODEL
    # 想用更便宜/更快的轻量模型做 HyDE / multi_query 时，可独立指定
    query_rewriter_model: str | None = Field(default=None, alias="QUERY_REWRITER_MODEL")
    # 全局默认的 Query 改写策略（none / hyde / multi_query）
    # API options.query_rewrite 与 KB.retrieval_config.query_rewrite 都未指定时生效
    query_rewrite_default: str = Field(default="none", alias="QUERY_REWRITE_DEFAULT")
    # Graph RAG 锚定全局开关；KB.retrieval_config.enable_graph_rag 与
    # API options.enable_graph_rag 都可覆盖。Query 无实体或实体不在图谱时自动短路。
    graph_rag_enable: bool = Field(default=True, alias="GRAPH_RAG_ENABLE")
    # 向量优先的 Light-Graph 开关；仅在关系型问题或初始召回置信度不足时触发
    light_graph_enable: bool = Field(default=True, alias="LIGHT_GRAPH_ENABLE")
    # 初始混合检索最高分低于该值时，允许进入 Light-Graph 补召回
    light_graph_trigger_score: float = Field(
        default=0.45, alias="LIGHT_GRAPH_TRIGGER_SCORE", ge=0.0, le=1.0
    )
    # 单次 Query 最多送入 Neo4j 的实体数，避免实体抽取结果放大查询成本
    light_graph_max_entities: int = Field(
        default=5, alias="LIGHT_GRAPH_MAX_ENTITIES", ge=1, le=10
    )
    # 图谱标签补召回的候选上限；最终仍由 top_k 控制上下文数量
    light_graph_expansion_top_k: int = Field(
        default=10, alias="LIGHT_GRAPH_EXPANSION_TOP_K", ge=1, le=50
    )
    # Light-Graph 二阶段总超时，超时直接保留向量初召回结果
    light_graph_timeout_s: float = Field(
        default=3.0, alias="LIGHT_GRAPH_TIMEOUT_S", gt=0.0, le=30.0
    )
    # multi_query 策略下生成的子查询数量（不含原 query），范围 [2, 5]
    multi_query_count: int = Field(default=3, alias="MULTI_QUERY_COUNT", ge=2, le=5)
    # Query NER 单次 LLM 调用硬超时（秒），超时返 [] 软失败
    query_ner_timeout_s: float = Field(default=8.0, alias="QUERY_NER_TIMEOUT_S")
    # 图谱锚定单实体 Cypher 查询硬超时（秒），多实体并发时使用
    graph_anchor_timeout_s: float = Field(default=5.0, alias="GRAPH_ANCHOR_TIMEOUT_S")
    # 显式实体别名映射，JSON 对象格式为 {"别名": "规范名称"}；默认不做猜测合并
    kg_entity_aliases: dict[str, str] = Field(
        default_factory=dict, alias="KG_ENTITY_ALIASES"
    )

    # --- IDP 智能文档处理（IDP-03 / IDP-04 / IDP-05） ---
    # 表格描述 / 段落摘要 / 文档元数据三步统一用此 LLM；留空则复用 LITELLM_MODEL
    # （与 KG_NER_MODEL / QUERY_REWRITER_MODEL 同款解耦风格）
    idp_llm_model: str | None = Field(default=None, alias="IDP_LLM_MODEL")
    # 双层索引开关；False 时 Step 5 跳过粗粒度 chunk 生成（chunk_count 仅含 fine + td）
    idp_dual_index_enable: bool = Field(default=True, alias="IDP_DUAL_INDEX_ENABLE")
    # 单步 LLM 调用硬超时（秒）—— 表格描述 / 段落摘要 / 元数据提取统一用
    idp_llm_timeout_s: float = Field(default=20.0, alias="IDP_LLM_TIMEOUT_S")
    # IDP 并发限制（避免单文档触发大量 LLM 并发压垮厂商限流）
    idp_concurrency: int = Field(default=5, alias="IDP_CONCURRENCY")
    # 文档元数据提取时取前 N 个字符做输入（PRD §IDP-05 推荐前 3000 token，约 8000 中文）
    idp_doc_meta_input_chars: int = Field(default=8000, alias="IDP_DOC_META_INPUT_CHARS")

    # --- 入库 OCR（P1-02） ---
    # 默认关闭；开启后仅对没有原生文本层的 PDF 页面做 OCR 回退。
    ingest_ocr_enable: bool = Field(default=False, alias="INGEST_OCR_ENABLE")
    ingest_ocr_language: str = Field(default="chi_sim+eng", alias="INGEST_OCR_LANGUAGE")
    ingest_ocr_dpi: int = Field(default=200, alias="INGEST_OCR_DPI", ge=72, le=600)
    # OCR 结果置信度统一为 0 到 1；低于阈值的页面只告警，不阻断入库。
    ingest_ocr_min_confidence: float = Field(
        default=0.6, alias="INGEST_OCR_MIN_CONFIDENCE", ge=0.0, le=1.0
    )
    # 可选的 Tesseract 可执行文件路径；为空时使用系统 PATH。
    ingest_ocr_tesseract_cmd: str | None = Field(
        default=None, alias="INGEST_OCR_TESSERACT_CMD"
    )
    # 大文档 NER 每批最多创建的协程数量，避免一次性 materialize 全部任务。
    ingest_ner_batch_size: int = Field(default=32, alias="INGEST_NER_BATCH_SIZE", ge=1, le=500)

    # --- 答案自检（CHC-04） ---
    # 留空则复用 LITELLM_MODEL（与 IDP_LLM_MODEL / KG_NER_MODEL 同款解耦风格）
    faithfulness_model: str | None = Field(default=None, alias="FAITHFULNESS_CHECK_MODEL")
    # 答案自检全局默认开关；API options.enable_faithfulness_check / KB.retrieval_config 都可覆盖
    # PRD §637 默认 false：高频调用不强制多一次 LLM；按需开启
    faithfulness_check_default: bool = Field(default=False, alias="FAITHFULNESS_CHECK_DEFAULT")
    # 自检 LLM 调用硬超时（秒）；超时软失败返 skipped 不阻断主链路
    faithfulness_check_timeout_s: float = Field(default=8.0, alias="FAITHFULNESS_CHECK_TIMEOUT_S")

    # --- 查询接口超时保护 ---
    # /api/v2/query 整体请求硬超时（秒），覆盖所有内部步骤
    # 包含：query_rewrite + NER + graph_anchor + hybrid_search + LLM generate + faithfulness
    # 默认 120s：embedding(30s) + Milvus(5s) + LLM(60s) + 余量(25s)
    query_total_timeout_s: float = Field(default=120.0, alias="QUERY_TOTAL_TIMEOUT_S")

    # --- 工具执行超时（R-32 双层修复） ---
    # Milvus 检索的 gRPC deadline（秒），传给 PyMilvus search/hybrid_search 的 timeout 参数。
    # asyncio.wait_for 无法中断同步 gRPC 调用，必须靠 PyMilvus 层 timeout 真正释放连接。
    milvus_search_timeout_s: float = Field(default=5.0, alias="MILVUS_SEARCH_TIMEOUT_S")
    # 各工具的应用层超时（秒），按工具名配置；未知工具用 __default__ 兜底
    tool_timeout_s: dict = Field(
        default_factory=lambda: {
            "search_knowledge_base": 10,
            "query_knowledge_graph": 8,
            "get_travel_advice": 15,
            "__default__": 15,
        },
        alias="TOOL_TIMEOUT_S",
    )

    # --- RAGAS 评估（EVA-01/02/03） ---
    # 评估时 LLM-as-Judge 用的模型；留空复用 LITELLM_MODEL（与 KG_NER_MODEL 同款解耦）
    eval_llm_model: str | None = Field(default=None, alias="EVAL_LLM_MODEL")
    # 单次评估集硬上限题数（PRD §1147 风险表："评估集硬上限 100 条"，防误传 1000 题烧 token）
    eval_max_questions: int = Field(default=100, alias="EVAL_MAX_QUESTIONS", ge=1, le=500)
    # ragas 内部并发上限（避免厂商限流；评估期不追求时延，串行/小并发更稳）
    eval_concurrency: int = Field(default=3, alias="EVAL_CONCURRENCY", ge=1, le=10)
    # 单题 RAG 跑通 + ragas 打分的硬超时（秒），超时记 None 不阻断整批
    eval_question_timeout_s: float = Field(default=60.0, alias="EVAL_QUESTION_TIMEOUT_S")

    # ============================================================
    # 新增（数据管理层 · 2026-06-11 起启用）
    # ============================================================

    # --- Redis（Celery broker / backend，TASK-01） ---
    # 默认走本地 docker-compose 起的 redis:7-alpine
    # 注意：Windows + Docker Desktop 上，localhost 会优先解析成 IPv6 (::1)，
    # vpnkit 对 IPv6→容器 的转发经常丢应用层数据（TCP 握手成功但读超时），
    # 所以默认值强制用 127.0.0.1 走 IPv4，规避此坑
    redis_url: str = Field(default="redis://127.0.0.1:6379/0", alias="REDIS_URL")

    # --- Celery broker / backend 显式覆盖；留空则复用 redis_url ---
    celery_broker_url: str | None = Field(default=None, alias="CELERY_BROKER_URL")
    celery_result_backend: str | None = Field(default=None, alias="CELERY_RESULT_BACKEND")

    # --- 文件上传（FILE-01 ~ FILE-05） ---
    # 原始文件磁盘存储根目录，按 {kb_id}/{file_id}/ 分层
    upload_dir: str = Field(default="./uploads", alias="UPLOAD_DIR")
    # 单文件大小上限（MB），超出返 413（PRD §7.2）
    max_file_size_mb: int = Field(default=50, alias="MAX_FILE_SIZE_MB")

    # --- 卡死 processing 文件回收 ---
    # ingest_task 心跳超时阈值（秒）：status=processing 且 updated_at 早于 now-阈值
    # 视为卡死。默认 35 min = Celery hard timeout(30min) + 5min 缓冲，防误判合法慢任务。
    ingest_stale_timeout_s: int = Field(default=35 * 60, alias="INGEST_STALE_TIMEOUT_S")
    # 回收周期任务运行间隔（秒），默认 10 min。比阈值短一个数量级才能及时清理。
    ingest_reaper_interval_s: int = Field(default=600, alias="INGEST_REAPER_INTERVAL_S")
    # 回收任务总开关；本地纯单测 / 演示环境可关
    ingest_reaper_enable: bool = Field(default=True, alias="INGEST_REAPER_ENABLE")

    # --- KB / KbFile 删除外存清理补偿 ---
    # cleanup_reaper_task 周期间隔，默认 5 min（比 reaper_task 更勤 — 删除是热数据）
    cleanup_reaper_interval_s: int = Field(default=300, alias="CLEANUP_REAPER_INTERVAL_S")
    # 最大重试次数（默认 10 ≈ 5 min × 10 = 50 min 内自动兜底；超过后仅告警不再重试）
    cleanup_reaper_max_retry: int = Field(default=10, alias="CLEANUP_REAPER_MAX_RETRY")
    # 补偿任务总开关
    cleanup_reaper_enable: bool = Field(default=True, alias="CLEANUP_REAPER_ENABLE")

    # --- 会话上下文窗口（SES-09） ---
    # 从 chat_messages 加载多少条历史进入 LangGraph；system 必含、不计数
    context_window_messages: int = Field(default=20, alias="CONTEXT_WINDOW_MESSAGES")

    # --- 异步任务用的标题 / 摘要 LLM（SES-07 / SES-08 / TASK-04 / TASK-05） ---
    # 留空 → 复用主对话 LITELLM_MODEL；显式配置以便独立切轻量模型对比成本
    session_title_model: str | None = Field(default=None, alias="SESSION_TITLE_MODEL")
    session_summary_model: str | None = Field(default=None, alias="SESSION_SUMMARY_MODEL")

    @property
    def effective_celery_broker_url(self) -> str:
        """返回实际生效的 Celery broker，缺省复用 REDIS_URL。"""
        return self.celery_broker_url or self.redis_url

    @property
    def effective_celery_result_backend(self) -> str:
        """返回实际生效的 Celery result backend，缺省复用 REDIS_URL。"""
        return self.celery_result_backend or self.redis_url

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取全局唯一的 Settings 实例（带进程级缓存）。"""
    return Settings()


def build_pg_connect_args(settings: Settings) -> dict[str, Any]:
    """构造 PostgreSQL asyncpg 连接参数，并固定当前 schema 搜索路径。"""
    if "+asyncpg" not in settings.database_url:
        return {}
    schema = _validate_database_schema_name(
        settings.effective_database_schema, "effective_database_schema"
    )
    return {
        "ssl": False,
        "server_settings": {"search_path": f'"{schema}",public'},
    }


def build_pg_execution_options(settings: Settings) -> dict[str, Any]:
    """构造 SQLAlchemy schema 映射，确保 ORM DDL/DML 只作用于目标 schema。"""
    schema = _validate_database_schema_name(
        settings.effective_database_schema, "effective_database_schema"
    )
    return {"schema_translate_map": {None: schema}}
