"""
Direct local-access helpers for RanSMAP.

The web console deliberately has no sign-in page, session cookie, account gate,
or authentication API. Every request uses the same built-in local researcher
identity. This module also applies the browser security headers used by the
FastAPI application.
"""
from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import Depends, HTTPException, Request, status

# The single identity used by the directly accessible local console.
LOCAL_RESEARCHER: Dict[str, Any] = {
    "id": 0,
    "username": "researcher",
    "display_name": "Researcher",
    "email": "",
    "role": "admin",
    "is_active": True,
    "created_at": None,
}


def _get_admin_key() -> str:
    key = os.environ.get("RANSMAP_ADMIN_KEY", "").strip()
    if not key:
        key_file = Path(__file__).resolve().parent.parent / ".admin_key"
        if key_file.exists():
            try:
                key = key_file.read_text(encoding="utf-8").strip()
            except Exception:
                pass
    return key


def get_current_user(request: Request) -> Dict[str, Any]:
    """Return the local researcher identity for every request."""
    request.state.user = dict(LOCAL_RESEARCHER)
    return dict(LOCAL_RESEARCHER)


def get_optional_user(request: Request) -> Dict[str, Any]:
    """Return the local researcher identity; there is no optional session."""
    request.state.user = dict(LOCAL_RESEARCHER)
    return dict(LOCAL_RESEARCHER)


def require_roles(*roles: str) -> Callable[..., Dict[str, Any]]:
    def dependency(request: Request, user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        admin_key = _get_admin_key()
        if admin_key and ("admin" in roles or "analyst" in roles):
            provided_key = (
                request.headers.get("X-Admin-Key")
                or request.headers.get("Authorization", "").replace("Bearer ", "").strip()
            )
            if not provided_key or not hmac.compare_digest(provided_key, admin_key):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Admin authentication required. Provide valid X-Admin-Key header or Bearer token.",
                )
        if user.get("role") not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to perform this action",
            )
        return user

    return dependency


require_admin = require_roles("admin")
require_contributor = require_roles("admin", "analyst")


def request_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",", 1)[0].strip()
    return request.client.host if request.client else ""


def user_summary(user: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not user:
        return None
    return {
        "id": user.get("id"),
        "username": user.get("username"),
        "display_name": user.get("display_name"),
        "email": user.get("email"),
        "role": user.get("role"),
    }


def security_headers() -> Dict[str, str]:
    return {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
        "Content-Security-Policy": (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        ),
    }


async def local_access_middleware(request: Request, call_next):
    """Attach the local identity and apply browser security headers.

    This middleware never redirects, challenges, or rejects a request based on
    credentials.
    """
    request.state.user = dict(LOCAL_RESEARCHER)
    response = await call_next(request)
    for key, value in security_headers().items():
        response.headers.setdefault(key, value)
    return response
