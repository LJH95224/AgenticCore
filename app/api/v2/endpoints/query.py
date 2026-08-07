"""统一查询接口 /api/v2/query（UQA-01 + HRE-01/02/06，完整版）。

完整链路：

    三层配置合并 → Query 改写（HyDE / multi_query）→ 混合初召回
        → 按需 Light-Graph 标签补召回融合 → Reranker/LLM（multi_query 时 RRF 二次融合）
        → build_context → LLM 生成 → parse_citations → 返回响应

支持流式（SSE）和非流式两种模式。先实现非流式。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.context import reset_current_kb_ids, set_current_kb_ids
from app.api.deps import get_db
from app.core.async_utils import gather_with_timeout
from app.core.config import get_settings
from app.llm.client import build_completion_kwargs
from app.models.knowledge_base import KnowledgeBase
from app.observability.analytics_writer import write_analytics_snapshot
from app.observability.langfuse import observe_span
from app.observability.tracer import Tracer
from app.rag.citation import (
    build_citation_system_prompt,
    build_context_with_citation,
    parse_citations,
)
from app.rag.confidence import ConfidenceScore, compute_confidence
from app.rag.faithfulness import (
    DISABLED_RESULT,
    FaithfulnessResult,
    append_unverified_warning,
    check_faithfulness,
)
from app.rag.hybrid_retriever import HybridSearchResult, hybrid_search
from app.rag.light_graph import merge_light_graph_results, should_trigger_light_graph
from app.rag.query_ner import anchor_to_graph, extract_query_entities
from app.rag.query_rewriter import RewriteResult, rewrite_query
from app.rag.retrieval_config import ResolvedRetrievalOptions, resolve_options
from app.schemas.v2.query import (
    CitationItem,
    QueryRequest,
    QueryResponse,
)
from app.services import chat_service, session_service

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def v2_query(
    body: QueryRequest,
    db: AsyncSession = Depends(get_db),
) -> QueryResponse:
    """统一查询接口（UQA-01 / HRE-01/02/06）。

    非流式模式：返回完整答案 + 引用列表 + trace_id + Query 增强可观测信息。
    """
    start_time = time.perf_counter()
    settings = get_settings()

    # ── Step 0: 加载 KB（多 KB 时取第一个，本期限制；后续按需演进） ──
    kb_obj: KnowledgeBase | None = None
    if body.kb_ids:
        # session.get 仅按 PK 主键查；取不到返 None,不抛错
        kb_obj = await db.get(KnowledgeBase, body.kb_ids[0])

    # 三层合并配置（API > KB > settings）；query_rewrite 非法值在此抛 BusinessError(40011)
    resolved = resolve_options(options=body.options, kb=kb_obj, settings=settings)

    # ── Step 0b: 校验会话存在（session_id 非空时）──
    # 不存在 → 404，在写任何消息之前抛出，无副作用
    if body.session_id is not None:
        await session_service.get_session_or_raise(db, body.session_id)

    # KB-06 contextvar：让下游 hybrid_search / kg.tool 等通过 contextvar 拿到 kb_ids
    kb_ids_token = set_current_kb_ids(body.kb_ids)
    try:
        # 整体请求硬超时保护：防止单步 LLM/Milvus 卡死导致请求无限挂起
        return await asyncio.wait_for(
            _v2_query_inner(
                body=body, db=db,
                settings=settings, kb_obj=kb_obj, resolved=resolved,
                start_time=start_time,
            ),
            timeout=settings.query_total_timeout_s,
        )
    except TimeoutError:
        total_latency_ms = int((time.perf_counter() - start_time) * 1000)
        logger.error(
            "V2 query 整体超时（%.0fs），kb_ids=%s query=%r",
            settings.query_total_timeout_s,
            body.kb_ids,
            body.query[:60],
        )
        # 超时兜底：若带 session_id，写一条 assistant 超时文案，保证历史完整
        # （user 消息可能已在 _v2_query_inner 写入，assistant 补超时兜底）
        if body.session_id is not None:
            try:
                timeout_answer = (
                    f"抱歉，查询处理超时（{settings.query_total_timeout_s:.0f}s），"
                    "请稍后重试或简化查询。"
                )
                await chat_service.append_session_message(
                    db, body.session_id, role="assistant", content=timeout_answer
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("超时分支写 assistant 消息失败: %s", e)
        return QueryResponse(
            answer=f"抱歉，查询处理超时（{settings.query_total_timeout_s:.0f}s），请稍后重试或简化查询。",
            source_citations=[],
            trace_id="",
            total_latency_ms=total_latency_ms,
            confidence=0.0,
            low_confidence_warning="查询超时，结果可能不完整。",
            faithfulness_check="skipped",
        )
    finally:
        reset_current_kb_ids(kb_ids_token)


async def _v2_query_inner(
    *,
    body: QueryRequest,
    db: AsyncSession,
    settings,
    kb_obj: KnowledgeBase | None,
    resolved: ResolvedRetrievalOptions,
    start_time: float,
) -> QueryResponse:
    """v2_query 的主体逻辑；contextvar 在外层 try/finally 包好。"""
    # ── 会话历史加载 + 写本轮 user 消息（session_id 非空时）──
    # 历史在写本轮 user 之前加载，避免本轮 user 自己被算进上下文窗口
    history_msgs: list[dict] = []
    if body.session_id is not None:
        history_msgs = await chat_service.load_history_for_session(db, body.session_id)
        await chat_service.append_session_message(
            db, body.session_id, role="user", content=body.query
        )

    # ── Trace 上下文 ──
    async with Tracer(
        session_id=body.session_id,
        kb_id=body.kb_ids[0] if body.kb_ids else None,
    ) as tracer:
        # ── Step 1: Query 改写（HRE-01）──
        with tracer.step(
            "query_rewrite",
            step_input={"strategy": resolved.query_rewrite, "query_len": len(body.query)},
        ) as rew_step:
            rewrite_result = await rewrite_query(body.query, resolved.query_rewrite)
            rew_step.step_output = {
                "rewritten_len": len(rewrite_result.rewritten_text or ""),
                "sub_query_count": len(rewrite_result.sub_queries),
            }

        # 向量优先：先做不带图谱硬过滤的初始混合召回。
        ner_entities: list[dict] = []
        entity_tags: list[str] = []
        with tracer.step(
            "retrieve",
            step_input={
                "query_rewrite": resolved.query_rewrite,
                "top_k": resolved.top_k,
                "entity_tag_count": 0,
                "bm25_enabled": resolved.bm25_enable,
                "phase": "initial",
            },
        ) as retrieve_step:
            try:
                results = await _do_retrieve(
                    body=body,
                    rewrite_result=rewrite_result,
                    entity_tags=[],
                    resolved=resolved,
                    settings=settings,
                )
            except Exception as e:  # noqa: BLE001
                logger.error("V2 query 初始检索失败: %s", e, exc_info=True)
                results = []
                retrieve_step.error_message = f"{type(e).__name__}: {e}"
            retrieve_step.step_output = {
                "hit_count": len(results),
                "bm25_enabled": resolved.bm25_enable,
                "phase": "initial",
            }

        graph_enabled = bool(resolved.enable_graph_rag and settings.light_graph_enable)
        graph_triggered = should_trigger_light_graph(
            body.query,
            results,
            enabled=graph_enabled,
            trigger_score=settings.light_graph_trigger_score,
        )
        with tracer.step(
            "light_graph_gate",
            step_input={
                "enabled": graph_enabled,
                "initial_hit_count": len(results),
                "trigger_score": settings.light_graph_trigger_score,
            },
        ) as gate_step:
            gate_step.step_output = {"triggered": graph_triggered}

        if graph_triggered:
            with tracer.step(
                "query_ner",
                step_input={"enabled": True, "query_len": len(body.query)},
            ) as ner_step:
                try:
                    ner_entities = await asyncio.wait_for(
                        extract_query_entities(body.query),
                        timeout=settings.light_graph_timeout_s,
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning("Light-Graph Query NER 失败，回退初始结果: %s", e)
                    ner_step.error_message = f"{type(e).__name__}: {e}"
                    ner_entities = []
                ner_step.step_output = {"entity_count": len(ner_entities)}

            with tracer.step(
                "graph_anchor",
                step_input={"entity_count": len(ner_entities)},
            ) as anchor_step:
                kb_ids_str = [str(k) for k in body.kb_ids] if body.kb_ids else None
                try:
                    limited_entities = ner_entities[: settings.light_graph_max_entities]
                    if limited_entities:
                        entity_tags = await asyncio.wait_for(
                            anchor_to_graph(limited_entities, kb_ids_str),
                            timeout=settings.light_graph_timeout_s,
                        )
                except Exception as e:  # noqa: BLE001
                    logger.warning("Light-Graph 图谱锚定失败，回退初始结果: %s", e)
                    anchor_step.error_message = f"{type(e).__name__}: {e}"
                    entity_tags = []
                anchor_step.step_output = {"tag_count": len(entity_tags)}

            # 图谱标签只做补召回；初始向量结果始终保留。
            if entity_tags:
                with tracer.step(
                    "graph_expand",
                    step_input={"tag_count": len(entity_tags)},
                ) as expand_step:
                    try:
                        expanded = await asyncio.wait_for(
                            _do_retrieve(
                                body=body,
                                rewrite_result=rewrite_result,
                                entity_tags=entity_tags,
                                resolved=resolved,
                                settings=settings,
                                top_k=settings.light_graph_expansion_top_k,
                            ),
                            timeout=settings.light_graph_timeout_s,
                        )
                        results = merge_light_graph_results(
                            results, expanded, top_k=resolved.top_k
                        )
                        expand_step.step_output = {
                            "expanded_hit_count": len(expanded),
                            "merged_hit_count": len(results),
                        }
                    except Exception as e:  # noqa: BLE001
                        logger.warning("Light-Graph 补召回失败，回退初始结果: %s", e)
                        expand_step.error_message = f"{type(e).__name__}: {e}"

        chunks_for_citation = [
            {
                "document_name": (r.metadata or {}).get("filename", r.document_id),
                "page_number": r.page_number,
                "content": r.content,
                "chunk_id": r.chunk_id,
                "heading_path": r.heading_path,
                "rerank_score": r.score,
            }
            for r in results
        ]

        if not results:
            # 检索为空兜底：confidence=0 + warning，自检按开关标 disabled/skipped
            empty_score = compute_confidence(
                cited_chunks=[], top_k=resolved.top_k, hallucination_penalty=0.0,
            )
            empty_faith_status = (
                "skipped" if resolved.enable_faithfulness_check else "disabled"
            )

            # 写聚合统计快照（OBS-03）—— 检索空场景
            try:
                await write_analytics_snapshot(
                    db=db,
                    trace_id=tracer.trace_id,
                    session_id=body.session_id,
                    kb_id=body.kb_ids[0] if body.kb_ids else None,
                    total_latency_ms=int((time.perf_counter() - start_time) * 1000),
                    confidence=empty_score.confidence,
                    enable_faithfulness_check=resolved.enable_faithfulness_check,
                    steps=tracer.steps,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("Analytics 快照写入失败: %s", e)

            # 检索空兜底也写 assistant（与返回 answer 一致），保证历史完整
            if body.session_id is not None:
                try:
                    await chat_service.append_session_message(
                        db,
                        body.session_id,
                        role="assistant",
                        content="抱歉，未检索到相关内容。请尝试更换关键词或放宽搜索范围。",
                    )
                    await chat_service.maybe_trigger_session_title_task(
                        db, body.session_id
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning("V2 query（检索空）写 assistant 消息失败: %s", e)

            return QueryResponse(
                answer="抱歉，未检索到相关内容。请尝试更换关键词或放宽搜索范围。",
                source_citations=[],
                trace_id=tracer.trace_id,
                rewritten_query=rewrite_result.rewritten_text,
                sub_queries=rewrite_result.sub_queries or None,
                ner_entities=ner_entities or None,
                graph_anchored_tags=entity_tags or None,
                confidence=empty_score.confidence,
                low_confidence_warning=empty_score.low_confidence_warning,
                faithfulness_check=empty_faith_status,
                unverified_claims=None,
            )

        # ── Step 5: 构建 context + 引用标记 ──
        with tracer.step("build_context", step_input={"chunks": len(chunks_for_citation)}):
            context = build_context_with_citation(chunks_for_citation)

        # ── Step 6: LLM 生成 ──
        with tracer.step("generate", step_input={"model": settings.litellm_model}) as gen_step:
            answer = await generate_answer(
                query=body.query,
                context=context,
                session_id=body.session_id,
                db=db,
                history=history_msgs,
            )
            gen_step.step_output = {"answer_len": len(answer)}

        # ── Step 7: 解析引用 ──
        with tracer.step("citation_parse", step_input={"answer_len": len(answer)}):
            source_citations = parse_citations(answer, chunks_for_citation)

        # ── Step 8: 答案自检（CHC-04）──
        # 默认 disabled；开启时跑 LLM as Judge，失败软降级为 skipped
        faith_result: FaithfulnessResult = DISABLED_RESULT
        if resolved.enable_faithfulness_check:
            with tracer.step(
                "faithfulness_check",
                step_input={"answer_len": len(answer), "context_len": len(context)},
            ) as f_step:
                faith_result = await check_faithfulness(answer=answer, context=context)
                f_step.step_output = {
                    "status": faith_result.status,
                    "claim_count": len(faith_result.claims),
                    "unverified_count": len(faith_result.unverified),
                    "penalty": faith_result.hallucination_penalty,
                }
            # 有 unverified 时把警告清单追加到 answer 末尾
            if faith_result.unverified:
                answer = append_unverified_warning(answer, faith_result.unverified)

        # ── Step 9: 置信度评分（CHC-03）──
        score: ConfidenceScore = compute_confidence(
            cited_chunks=source_citations,
            top_k=resolved.top_k,
            hallucination_penalty=faith_result.hallucination_penalty,
        )

        # ── 写 assistant 消息 + 触发标题（session_id 非空时）──
        # 此时 answer 已最终确定（含 faithfulness 追加的 warning），与返回给前端的答案一致
        if body.session_id is not None:
            try:
                await chat_service.append_session_message(
                    db, body.session_id, role="assistant", content=answer
                )
                await chat_service.maybe_trigger_session_title_task(
                    db, body.session_id
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("V2 query 写 assistant 消息失败（已忽略）: %s", e)

        # 写聚合统计快照（OBS-03）
        try:
            await write_analytics_snapshot(
                db=db,
                trace_id=tracer.trace_id,
                session_id=body.session_id,
                kb_id=body.kb_ids[0] if body.kb_ids else None,
                total_latency_ms=int((time.perf_counter() - start_time) * 1000),
                confidence=score.confidence,
                enable_faithfulness_check=resolved.enable_faithfulness_check,
                steps=tracer.steps,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Analytics 快照写入失败: %s", e)

    total_latency_ms = int((time.perf_counter() - start_time) * 1000)

    citation_items = [
        CitationItem(
            chunk_id=c.get("chunk_id"),
            document_name=c.get("document_name", ""),
            page_number=c.get("page_number"),
            heading_path=c.get("heading_path", []),
            snippet=c.get("snippet", ""),
            rerank_score=c.get("rerank_score"),
        )
        for c in source_citations
    ]

    return QueryResponse(
        answer=answer,
        source_citations=citation_items,
        trace_id=tracer.trace_id,
        total_latency_ms=total_latency_ms,
        rewritten_query=rewrite_result.rewritten_text,
        sub_queries=rewrite_result.sub_queries or None,
        ner_entities=ner_entities or None,
        graph_anchored_tags=entity_tags or None,
        confidence=score.confidence,
        low_confidence_warning=score.low_confidence_warning,
        faithfulness_check=faith_result.status,
        unverified_claims=faith_result.unverified or None,
    )


# ──────────────────── 内部检索辅助 ────────────────────


async def _do_retrieve(
    *,
    body: QueryRequest,
    rewrite_result: RewriteResult,
    entity_tags: list[str],
    resolved: ResolvedRetrievalOptions,
    settings,
    top_k: int | None = None,
) -> list[HybridSearchResult]:
    """按 query_rewrite 策略分支执行检索。

    - none / hyde：单路 hybrid_search；hyde 时用 rewritten_text 替代 query
    - multi_query：N+1 路并发检索（N 个子查询 + 原 query），RRF 二次融合
    """
    tags_kw = entity_tags or None
    search_top_k = top_k or resolved.top_k
    rerank_candidate_top_n = getattr(resolved, "rerank_top_n", 30)

    if resolved.query_rewrite == "multi_query" and rewrite_result.sub_queries:
        queries = list(rewrite_result.sub_queries) + [body.query]
        return await _multi_query_search(
            queries=queries,
            top_k=search_top_k,
            entity_tags=tags_kw,
            rrf_k=resolved.rrf_k,
            reranker_enable=resolved.reranker_enable,
            similarity_threshold=resolved.similarity_threshold,
            bm25_enable=resolved.bm25_enable,
            rerank_top_n=rerank_candidate_top_n,
        )

    # none / hyde / multi_query 但子查询为空（软降级）→ 单路检索
    search_text = rewrite_result.rewritten_text or body.query
    return await hybrid_search(
        query=search_text,
        top_k=search_top_k,
        entity_tags=tags_kw,
        reranker_enable=resolved.reranker_enable,
        similarity_threshold=resolved.similarity_threshold,
        bm25_enable=resolved.bm25_enable,
        rrf_k=resolved.rrf_k,
        rerank_top_n=rerank_candidate_top_n,
    )


async def _multi_query_search(
    *,
    queries: list[str],
    top_k: int,
    entity_tags: list[str] | None,
    rrf_k: int,
    reranker_enable: bool = True,
    similarity_threshold: float | None = None,
    bm25_enable: bool | None = None,
    rerank_top_n: int = 30,
) -> list[HybridSearchResult]:
    """N 路检索结果 RRF 二次融合，按 chunk_id 去重 + rank-based 重算分数。

    任一路失败（return_exceptions=True 收到 Exception）→ warning 跳过，其他继续。
    """
    coros = [
        hybrid_search(query=q, top_k=top_k, entity_tags=entity_tags,
                      reranker_enable=reranker_enable,
                      similarity_threshold=similarity_threshold,
                      bm25_enable=bm25_enable,
                      rrf_k=rrf_k,
                      rerank_top_n=rerank_top_n)
        for q in queries
    ]
    settings = get_settings()
    try:
        raw = await gather_with_timeout(
            coros,
            timeout_s=min(settings.query_total_timeout_s, max(10.0, len(coros) * 15.0)),
            label="v2_multi_query_search",
            return_exceptions=True,
        )
    except TimeoutError:
        logger.warning("multi_query 整组检索超时（软降级为空结果） queries=%d", len(queries))
        return []

    # RRF 累加：score(c) = Σ 1/(k + rank_i(c))，再除以有效检索路径数归一化到 [0,1]。
    # 归一化后 multi_query 的 confidence 不会因子查询数量增加而虚高。
    rrf_scores: dict[int, float] = {}
    chunk_map: dict[int, HybridSearchResult] = {}
    valid_path_count = 0
    for path_idx, results in enumerate(raw):
        if isinstance(results, Exception):
            logger.warning("multi_query 第 %d 路检索失败（已忽略）：%s",
                           path_idx, results)
            continue
        if not results:
            continue
        valid_path_count += 1
        for rank, item in enumerate(results, start=1):
            cid = item.chunk_id
            if cid is None:
                # 没有 chunk_id 的结果不应进入 RRF（无法去重），跳过
                continue
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            # 同一 chunk 在多路命中，保留分数最高那次的元数据
            if cid not in chunk_map or item.score > chunk_map[cid].score:
                chunk_map[cid] = item

    if valid_path_count == 0:
        return []

    max_rrf_score = valid_path_count / (rrf_k + 1)
    normalized_scores = {
        cid: min(score / max_rrf_score, 1.0)
        for cid, score in rrf_scores.items()
    }

    # 按归一化 RRF 分数降序，取 top_k
    sorted_cids = sorted(normalized_scores.keys(), key=lambda c: normalized_scores[c], reverse=True)
    top_cids = sorted_cids[:top_k]

    # 用归一化 RRF 分数覆盖 score 字段，便于下游 citation / confidence 使用同一量纲
    merged: list[HybridSearchResult] = []
    for cid in top_cids:
        item = chunk_map[cid]
        merged.append(
            HybridSearchResult(
                chunk_id=item.chunk_id,
                content=item.content,
                document_id=item.document_id,
                score=normalized_scores[cid],
                entity_tags=item.entity_tags,
                heading_path=item.heading_path,
                block_type=item.block_type,
                page_number=item.page_number,
                position_index=item.position_index,
                parent_chunk_id=item.parent_chunk_id,
                is_summary=item.is_summary,
                metadata=item.metadata,
                source_collection=item.source_collection,
            )
        )
    return merged


async def generate_answer(
    *,
    query: str,
    context: str,
    session_id: uuid.UUID | None,
    db: AsyncSession,
    history: list[dict] | None = None,
) -> str:
    """调用 LLM 生成答案（query 主链路 + 评估管道共用）。

    使用 LiteLLM acompletion，注入 citation 规则的 system prompt。
    超时保护：litellm_timeout + asyncio.wait_for 双重兜底。
    history：会话历史窗口（OpenAI dict 格式），插入 system 与当前 query 之间；
    load_history_for_session 返回的 history 含 system，这里跳过避免重复 system prompt。
    """
    import litellm

    settings = get_settings()

    system_prompt = (
        "你是一个气象空间智能助手。请基于以下检索结果回答用户问题。\n\n"
        f"{build_citation_system_prompt()}\n\n"
        f"检索结果：\n{context}"
    )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    # 历史窗口：跳过历史中的 system（避免重复 system prompt），仅取 user/assistant/tool
    if history:
        for m in history:
            if m.get("role") == "system":
                continue
            messages.append({"role": m["role"], "content": m.get("content") or ""})
    messages.append({"role": "user", "content": query})

    # LLM 调用硬超时：取 litellm_timeout 的 2 倍作为 wait_for 兜底
    # （litellm 内部超时触发后会重试 num_retries 次；wait_for 防极端情况）
    hard_timeout = settings.litellm_timeout * (settings.litellm_num_retries + 1) + 10

    try:
        # num_retries 不是 litellm.acompletion 的显式参数，
        # 通过模块级设置配置重试次数
        litellm.num_retries = settings.litellm_num_retries
        kwargs = build_completion_kwargs(
            messages=messages,
            model=settings.litellm_model,
            required_model_label="LITELLM_MODEL",
            temperature=0.3,
            max_tokens=2000,
            settings_obj=settings,
        )
        with observe_span(
            "model",
            input={
                "message_count": len(messages),
                "prompt_chars": sum(len(str(message.get("content") or "")) for message in messages),
            },
            kind="generation",
            model=kwargs.get("model"),
        ) as model_span:
            response = await asyncio.wait_for(
                litellm.acompletion(**kwargs),
                timeout=hard_timeout,
            )
            content = response.choices[0].message.content or ""
            model_span.end(
                output={"answer_len": len(content)},
                usage=_extract_litellm_usage(response),
            )
            return content
    except TimeoutError:
        logger.error("V2 query LLM 生成超时（%.0fs），返回兜底文案", hard_timeout)
        return "抱歉，答案生成超时，请稍后重试。"
    except Exception as e:  # noqa: BLE001
        logger.error("V2 query LLM 生成失败: %s", e)
        return f"生成答案时遇到错误：{type(e).__name__}。请稍后重试。"


def _extract_litellm_usage(response) -> dict[str, int] | None:
    """从 LiteLLM 响应中提取标准 token 用量。"""
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    elif hasattr(usage, "dict"):
        usage = usage.dict()
    if not isinstance(usage, dict):
        return None

    result: dict[str, int] = {}
    for source, target in (
        ("prompt_tokens", "input_tokens"),
        ("input_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens"),
        ("output_tokens", "output_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        value = usage.get(source)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[target] = int(value)
    if "total_tokens" not in result:
        total = result.get("input_tokens", 0) + result.get("output_tokens", 0)
        if total:
            result["total_tokens"] = total
    return result or None
