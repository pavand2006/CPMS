"""Authentication API routes: register, login, logout, and current-user context."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.auth.deps import (
    SESSION_COOKIE_NAME,
    AuthContext,
    is_cookie_secure,
    require_auth,
    require_csrf,
    verify_json_content_type,
    verify_trusted_origin,
)
from src.auth.rate_limit import (
    LOGIN_MAX_EMAIL,
    LOGIN_MAX_IP,
    LOGIN_MAX_IP_EMAIL,
    LOGIN_WINDOW_SECONDS,
    REGISTER_MAX_IP,
    REGISTER_WINDOW_SECONDS,
    login_limiter,
    register_limiter,
)
from src.auth.security import (
    generate_csrf_token,
    generate_session_token,
    hash_password,
    hash_session_token,
    needs_rehash,
    normalize_email,
    slugify_org_name,
    verify_dummy_password,
    verify_password,
)
from src.db.models import (
    AuthenticationSession,
    Organization,
    OrganizationMembership,
    SecurityAuditEvent,
    User,
)
from src.db.session import get_db

DEFAULT_SESSION_HOURS = 12
REMEMBER_ME_DAYS = 7

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _client_ip(request: Request) -> str:
    # Do not trust arbitrary X-Forwarded-For headers
    return request.client.host if request.client and request.client.host else "unknown"


def _set_session_cookie(response: Response, raw_token: str, max_age_seconds: int) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=is_cookie_secure(),
        path="/",
        max_age=max_age_seconds,
    )


def _set_no_store_headers(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


def _build_me_payload(db: Session, ctx: AuthContext) -> dict:
    rows = db.execute(
        select(OrganizationMembership, Organization)
        .join(Organization, OrganizationMembership.organization_id == Organization.id)
        .where(
            OrganizationMembership.user_id == ctx.user.id,
            OrganizationMembership.is_active.is_(True),
            Organization.is_active.is_(True),
        )
    ).all()

    memberships = [
        {
            "organization_id": org.id,
            "organization_name": org.name,
            "organization_slug": org.slug,
            "role": mem.role,
        }
        for mem, org in rows
    ]
    return {
        "user_id": ctx.user.id,
        "full_name": ctx.user.full_name,
        "email": ctx.user.email,
        "active_organization": {
            "id": ctx.organization.id,
            "name": ctx.organization.name,
            "slug": ctx.organization.slug,
        },
        "current_role": ctx.role,
        "memberships": memberships,
        "csrf_token": ctx.session.csrf_token,
    }


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=15, max_length=128)
    organization_name: str = Field(..., min_length=2, max_length=120)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)
    remember_me: bool = False


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    verify_trusted_origin(request)
    verify_json_content_type(request)
    _set_no_store_headers(response)
    if os.environ.get("CPMS_ALLOW_PUBLIC_REGISTRATION", "true").strip().lower() in {"0", "false", "no"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public registration is disabled for this deployment.",
        )

    ip = _client_ip(request)
    ip_key = f"reg:ip:{ip}"
    allowed, retry_after = register_limiter.check(
        ip_key, limit=REGISTER_MAX_IP, window_seconds=REGISTER_WINDOW_SECONDS
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many registration attempts. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )
    register_limiter.record(ip_key, window_seconds=REGISTER_WINDOW_SECONDS)

    try:
        email_norm = normalize_email(payload.email)
        pw_hash = hash_password(payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    full_name = payload.full_name.strip()
    org_name = payload.organization_name.strip()
    if len(full_name) < 2 or len(org_name) < 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Full name and organization name must be at least 2 characters.",
        )

    user = User(email=email_norm, full_name=full_name, password_hash=pw_hash, is_active=True)
    org = Organization(name=org_name, slug=slugify_org_name(org_name), is_active=True)

    try:
        db.add(user)
        db.add(org)
        db.flush()

        membership = OrganizationMembership(
            user_id=user.id,
            organization_id=org.id,
            role="ADMIN",
            is_active=True,
        )
        db.add(membership)

        raw_token = generate_session_token()
        csrf_token = generate_csrf_token()
        max_age = DEFAULT_SESSION_HOURS * 3600
        sess = AuthenticationSession(
            user_id=user.id,
            active_organization_id=org.id,
            token_hash=hash_session_token(raw_token),
            csrf_token=csrf_token,
            remember_me=False,
            expires_at=_utcnow() + timedelta(seconds=max_age),
        )
        db.add(sess)
        db.add(
            SecurityAuditEvent(
                organization_id=org.id,
                actor_user_id=user.id,
                event_type="user_registered",
                target_type="user",
                target_id=str(user.id),
                details={"role": "ADMIN", "email_verified": False},
            )
        )
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    _set_session_cookie(response, raw_token, max_age)
    ctx = AuthContext(user=user, session=sess, organization=org, membership=membership)
    return _build_me_payload(db, ctx)


@router.post("/login")
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    verify_trusted_origin(request)
    verify_json_content_type(request)
    _set_no_store_headers(response)

    ip = _client_ip(request)
    try:
        email_norm = normalize_email(payload.email)
    except ValueError:
        email_norm = (payload.email or "").strip().lower()

    keys_and_limits = [
        (f"login:ip_email:{ip}:{email_norm}", LOGIN_MAX_IP_EMAIL),
        (f"login:email:{email_norm}", LOGIN_MAX_EMAIL),
        (f"login:ip:{ip}", LOGIN_MAX_IP),
    ]
    for key, lim in keys_and_limits:
        allowed, retry_after = login_limiter.check(
            key, limit=lim, window_seconds=LOGIN_WINDOW_SECONDS
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

    user: Optional[User] = db.scalars(select(User).where(User.email == email_norm)).first()
    if user is None:
        verify_dummy_password(payload.password)
        for key, _ in keys_and_limits:
            login_limiter.record(key, window_seconds=LOGIN_WINDOW_SECONDS)
        db.add(
            SecurityAuditEvent(
                event_type="login_failed",
                details={"reason": "invalid_credentials"},
            )
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    if not verify_password(payload.password, user.password_hash):
        for key, _ in keys_and_limits:
            login_limiter.record(key, window_seconds=LOGIN_WINDOW_SECONDS)
        db.add(
            SecurityAuditEvent(
                actor_user_id=user.id,
                event_type="login_failed",
                details={"reason": "invalid_credentials"},
            )
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    if not user.is_active:
        db.add(
            SecurityAuditEvent(
                actor_user_id=user.id,
                event_type="login_rejected_inactive",
            )
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    row = db.execute(
        select(OrganizationMembership, Organization)
        .join(Organization, OrganizationMembership.organization_id == Organization.id)
        .where(
            OrganizationMembership.user_id == user.id,
            OrganizationMembership.is_active.is_(True),
            Organization.is_active.is_(True),
        )
        .order_by(OrganizationMembership.id.asc())
    ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No active organization membership found.",
        )
    membership, org = row

    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(payload.password)

    login_limiter.reset_key(f"login:ip_email:{ip}:{email_norm}")
    login_limiter.reset_key(f"login:email:{email_norm}")

    raw_token = generate_session_token()
    csrf_token = generate_csrf_token()
    max_age = (REMEMBER_ME_DAYS * 86400) if payload.remember_me else (DEFAULT_SESSION_HOURS * 3600)
    sess = AuthenticationSession(
        user_id=user.id,
        active_organization_id=org.id,
        token_hash=hash_session_token(raw_token),
        csrf_token=csrf_token,
        remember_me=payload.remember_me,
        expires_at=_utcnow() + timedelta(seconds=max_age),
    )
    db.add(sess)
    db.add(
        SecurityAuditEvent(
            organization_id=org.id,
            actor_user_id=user.id,
            event_type="user_logged_in",
            target_type="user",
            target_id=str(user.id),
            details={"remember_me": payload.remember_me},
        )
    )
    db.commit()

    _set_session_cookie(response, raw_token, max_age)
    ctx = AuthContext(user=user, session=sess, organization=org, membership=membership)
    return _build_me_payload(db, ctx)


@router.post("/logout")
def logout(
    response: Response,
    ctx: AuthContext = Depends(require_csrf),
    db: Session = Depends(get_db),
):
    _set_no_store_headers(response)
    ctx.session.revoked_at = _utcnow()
    db.add(
        SecurityAuditEvent(
            organization_id=ctx.organization.id,
            actor_user_id=ctx.user.id,
            event_type="user_logged_out",
            target_type="session",
            target_id=str(ctx.session.id),
        )
    )
    db.commit()
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "logged_out"}


@router.get("/me")
def get_me(
    response: Response,
    ctx: AuthContext = Depends(require_auth),
    db: Session = Depends(get_db),
):
    _set_no_store_headers(response)
    return _build_me_payload(db, ctx)


class SwitchOrgRequest(BaseModel):
    organization_id: int


@router.post("/switch-org")
def switch_organization(
    payload: SwitchOrgRequest,
    response: Response,
    ctx: AuthContext = Depends(require_csrf),
    db: Session = Depends(get_db),
):
    """Switch the active organization on the current authenticated session."""
    from datetime import datetime, timezone

    from src.db.models import Organization, OrganizationMembership, SecurityAuditEvent

    _set_no_store_headers(response)

    target_org = (
        db.query(Organization)
        .filter(
            Organization.id == payload.organization_id,
            Organization.is_active.is_(True),
        )
        .first()
    )
    if target_org is None:
        raise HTTPException(status_code=404, detail="Active organization not found")

    target_membership = (
        db.query(OrganizationMembership)
        .filter(
            OrganizationMembership.user_id == ctx.user.id,
            OrganizationMembership.organization_id == target_org.id,
            OrganizationMembership.is_active.is_(True),
        )
        .first()
    )
    if target_membership is None:
        raise HTTPException(status_code=403, detail="Not an active member of target organization")

    previous_org_id = ctx.session.active_organization_id
    ctx.session.active_organization_id = target_org.id
    db.add(
        SecurityAuditEvent(
            event_type="organization_switched",
            actor_user_id=ctx.user.id,
            organization_id=target_org.id,
            target_type="organization",
            target_id=str(target_org.id),
            details={"from_org_id": previous_org_id, "to_org_id": target_org.id},
            created_at=datetime.now(timezone.utc),
        )
    )
    db.commit()

    updated_ctx = AuthContext(
        user=ctx.user,
        session=ctx.session,
        organization=target_org,
        membership=target_membership,
    )
    return _build_me_payload(db, updated_ctx)
