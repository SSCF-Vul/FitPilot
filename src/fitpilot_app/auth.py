from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid

from fastapi import Request, Response

from fitpilot_app.config import settings

VISITOR_COOKIE_NAME = "fitpilot_visitor"


def _load_or_create_secret() -> bytes:
    if settings.session_secret:
        return settings.session_secret.encode("utf-8")
    secret_file = settings.session_secret_path
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.exists():
        raw = secret_file.read_text(encoding="utf-8").strip()
        if len(raw) >= 32:
            return raw.encode("utf-8")
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    return generated.encode("utf-8")


_SIGNING_SECRET: bytes | None = None


def _get_secret() -> bytes:
    global _SIGNING_SECRET
    if _SIGNING_SECRET is None:
        _SIGNING_SECRET = _load_or_create_secret()
    return _SIGNING_SECRET


def sign_visitor_id(visitor_id: str) -> str:
    mac = hmac.new(_get_secret(), visitor_id.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    return f"{visitor_id}.{mac}"


def verify_visitor_token(token: str | None) -> str | None:
    if not token or "." not in token:
        return None
    visitor_id, sig = token.rsplit(".", 1)
    if not visitor_id or len(visitor_id) > 64:
        return None
    expected = hmac.new(_get_secret(), visitor_id.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    if hmac.compare_digest(sig, expected):
        return visitor_id
    return None


def resolve_visitor_id(request: Request, response: Response) -> str:
    """
    服务端最小权限访客隔离：
    - 校验 HttpOnly HMAC 签名 Cookie，禁止客户端伪造任意 user_id 越权读写他人数据；
    - 首次访问自动签发独立 guest-<12hex> 身份并写入签名 Cookie。
    """
    raw_cookie = request.cookies.get(VISITOR_COOKIE_NAME)
    verified = verify_visitor_token(raw_cookie)
    if verified:
        return verified

    new_id = f"guest-{uuid.uuid4().hex[:12]}"
    signed = sign_visitor_id(new_id)
    response.set_cookie(
        key=VISITOR_COOKIE_NAME,
        value=signed,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 30,
        path="/",
    )
    return new_id
