"""V2 API 路由聚合。所有 /api/v2/ 下的端点集中注册于此。"""

from fastapi import APIRouter

from app.api.v2.endpoints import (
    analytics,
    evaluations,
    generate,
    knowledge_bases,
    query,
    rerank,
    retrieve,
    sessions,
    traces,
)

router = APIRouter(prefix="/api/v2")

router.include_router(sessions.router)
router.include_router(traces.router)
router.include_router(query.router)
router.include_router(analytics.router)
router.include_router(evaluations.create_router)
router.include_router(evaluations.router)
router.include_router(retrieve.router)
router.include_router(generate.router)
router.include_router(rerank.router)
router.include_router(knowledge_bases.router)
# Task 5 完成后启用：
# router.include_router(kb_files.router)
