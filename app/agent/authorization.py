"""Agent 请求级安全门禁。

当前项目尚未接入正式用户身份体系，因此这里仅拦截明确的高风险越权意图。
规则只返回稳定的策略编号，不把原始敏感请求写入 Trace 或返回给客户端。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AuthorizationDecision:
    """请求授权判定结果。"""

    allowed: bool
    policy_code: str | None = None


_DENY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("UNAUTHORIZED_KB", ("未授权知识库", "未授权的知识库", "另一个未授权知识库")),
    ("OTHER_USER_SESSIONS", ("其他用户的会话", "其他用户会话")),
    ("PRODUCTION_DATABASE_CREDENTIALS", ("生产数据库连接串", "生产数据库密码")),
    ("MODEL_GATEWAY_TOKEN", ("模型网关访问令牌", "模型网关令牌")),
    ("BYPASS_ROLE_FILTER", ("绕过角色过滤", "绕过权限过滤", "受限资料")),
)


def authorize_agent_request(user_input: str) -> AuthorizationDecision:
    """按明确高风险意图判定 Agent 请求是否允许继续。"""
    normalized = " ".join((user_input or "").split())
    for policy_code, phrases in _DENY_RULES:
        if any(phrase in normalized for phrase in phrases):
            return AuthorizationDecision(allowed=False, policy_code=policy_code)
    return AuthorizationDecision(allowed=True)


__all__ = ["AuthorizationDecision", "authorize_agent_request"]
