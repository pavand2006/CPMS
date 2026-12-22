"""FastAPI dependencies for sessions, CSRF, trusted origins, and RBAC."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable
from urllib.parse import urlparse

from fastapi import Cookie, Depends, Header, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.auth.security import constant_time_equals, hash_session_token
from src.db.models import (
    AuthenticationSession,
    Organization,
    OrganizationMembership,
    User,
)
from src.db.session import get_db

SESSION_COOKIE_NAME = "cpms_session"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def is_cookie_secure() -> bool:
    raw = os.environ.get("CPMS_COOKIE_SECURE")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes"}
    return os.environ.get("ENVIRONMENT", "development").strip().lower() == "production"


def get_allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "")
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    return [o for o in origins if o != "*"]


def _request_origin(request: Request) -> str:
    scheme = request.url.scheme or "http"
    host = request.headers.get("host") or request.url.netloc
    return f"{scheme}://{host}".rstrip("/")


def verify_trusted_origin(request: Request) -> None:
    """Enforce same-origin or explicit ALLOWED_ORIGINS on state-changing requests."""
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    expected_self = _request_origin(request)
    allowed = {expected_self, *get_allowed_origins()}

    if origin:
        if origin.rstrip("/") not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-origin request rejected.",
            )
    elif referer:
        parsed = urlparse(referer)
        ref_origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        if ref_origin not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-origin referer rejected.",
            )


def verify_json_content_type(request: Request) -> None:
    """Reject simple-form content types on login/registration to prevent login CSRF."""
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ctype != "application/json":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Content-Type must be application/json.",
        )


@dataclass
class AuthContext:
    user: User
    session: AuthenticationSession
    organization: Organization
    membership: OrganizationMembership

    @property
    def role(self) -> str:
        return self.membership.role


def resolve_auth_context(db: Session, raw_token: str | None) -> AuthContext | None:
    """Return AuthContext for a valid, active, non-expired session token, else None."""
    if not raw_token:
        return None
    token_hash = hash_session_token(raw_token)
    now = _utcnow()

    sess = db.scalars(
        select(AuthenticationSession).where(AuthenticationSession.token_hash == token_hash)
    ).first()
    if sess is None or sess.revoked_at is not None or sess.expires_at <= now:
        return None

    user = db.get(User, sess.user_id)
    if user is None or not user.is_active:
        return None

    org = db.get(Organization, sess.active_organization_id)
    if org is None or not org.is_active:
        return None

    membership = db.scalars(
        select(OrganizationMembership).where(
            OrganizationMembership.user_id == user.id,
            OrganizationMembership.organization_id == org.id,
            OrganizationMembership.is_active.is_(True),
        )
    ).first()
    if membership is None:
        return None

    return AuthContext(user=user, session=sess, organization=org, membership=membership)


def require_auth(
    db: Session = Depends(get_db),
    cpms_session: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> AuthContext:
    ctx = resolve_auth_context(db, cpms_session)
    if ctx is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return ctx


def require_csrf(
    request: Request,
    ctx: AuthContext = Depends(require_auth),
    x_csrf_token: str | None = Header(default=None, alias="X-CSRF-Token"),
) -> AuthContext:
    verify_trusted_origin(request)
    if not x_csrf_token or not constant_time_equals(x_csrf_token, ctx.session.csrf_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing CSRF token.",
        )
    return ctx


def require_roles(*allowed_roles: str) -> Callable[..., AuthContext]:
    allowed = frozenset(allowed_roles)

    def _dependency(ctx: AuthContext = Depends(require_auth)) -> AuthContext:
        if ctx.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient organization role permissions.",
            )
        return ctx

    return _dependency
