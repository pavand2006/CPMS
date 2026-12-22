"""Organization management, RBAC, invitations, and audit-log endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import update
from sqlalchemy.orm import Session

from src.auth.deps import AuthContext, require_auth, require_csrf, require_roles
from src.auth.security import (
    generate_session_token,
    hash_session_token,
    normalize_email,
)
from src.db import crud
from src.db.models import (
    AuthenticationSession,
    Invitation,
    OrganizationMembership,
    SecurityAuditEvent,
    User,
)
from src.db.session import get_db

router = APIRouter(tags=["Organizations & RBAC"])

INVITATION_TTL_HOURS = 72
VALID_ROLES = {"ADMIN", "ENGINEER", "VIEWER"}
INVITABLE_ROLES = {"ENGINEER", "VIEWER"}


class MemberRoleUpdateRequest(BaseModel):
    role: Literal["ADMIN", "ENGINEER", "VIEWER"]


class InvitationCreateRequest(BaseModel):
    email: EmailStr
    role: Literal["ENGINEER", "VIEWER"] = Field(default="ENGINEER")


class InvitationAcceptRequest(BaseModel):
    token: str = Field(min_length=16, max_length=256)


def _set_no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


def _active_admin_count(db: Session, organization_id: int) -> int:
    return (
        db.query(OrganizationMembership)
        .filter(
            OrganizationMembership.organization_id == organization_id,
            OrganizationMembership.role == "ADMIN",
            OrganizationMembership.is_active.is_(True),
        )
        .count()
    )


def _serialize_invitation(inv: Invitation, now: datetime) -> dict:
    expires_at = inv.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if inv.revoked_at is not None:
        inv_status = "REVOKED"
    elif inv.accepted_at is not None:
        inv_status = "ACCEPTED"
    elif expires_at <= now:
        inv_status = "EXPIRED"
    else:
        inv_status = "PENDING"
    return {
        "id": inv.id,
        "organization_id": inv.organization_id,
        "email": inv.email,
        "role": inv.role,
        "status": inv_status,
        "invited_by_user_id": inv.invited_by_user_id,
        "created_at": inv.created_at.isoformat(),
        "expires_at": inv.expires_at.isoformat(),
        "accepted_at": inv.accepted_at.isoformat() if inv.accepted_at else None,
        "revoked_at": inv.revoked_at.isoformat() if inv.revoked_at else None,
    }


def accept_invitation_service(
    db: Session,
    *,
    raw_token: str,
    user: User,
    email_verified: bool,
) -> OrganizationMembership:
    """Internal invitation acceptance service requiring verified email ownership."""
    if not email_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Verified email ownership is required to accept an invitation",
        )

    now = datetime.now(timezone.utc)
    token_hash = hash_session_token(raw_token)
    invitation = (
        db.query(Invitation)
        .filter(Invitation.token_hash == token_hash)
        .first()
    )
    if invitation is None:
        raise HTTPException(status_code=404, detail="Invitation not found")

    if invitation.revoked_at is not None:
        raise HTTPException(status_code=409, detail="Invitation has been revoked")
    if invitation.accepted_at is not None:
        raise HTTPException(status_code=409, detail="Invitation has already been accepted")

    expires_at = invitation.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= now:
        raise HTTPException(status_code=410, detail="Invitation has expired")

    if normalize_email(user.email) != normalize_email(invitation.email):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invitation email does not match authenticated user",
        )

    result = db.execute(
        update(Invitation)
        .where(
            Invitation.id == invitation.id,
            Invitation.accepted_at.is_(None),
            Invitation.revoked_at.is_(None),
        )
        .values(accepted_at=now)
    )
    if result.rowcount != 1:
        db.rollback()
        raise HTTPException(status_code=409, detail="Invitation is no longer available")

    membership = (
        db.query(OrganizationMembership)
        .filter(
            OrganizationMembership.user_id == user.id,
            OrganizationMembership.organization_id == invitation.organization_id,
        )
        .first()
    )
    if membership is None:
        membership = OrganizationMembership(
            user_id=user.id,
            organization_id=invitation.organization_id,
            role=invitation.role,
            is_active=True,
            created_at=now,
        )
        db.add(membership)
    else:
        membership.role = invitation.role
        membership.is_active = True

    db.add(
        SecurityAuditEvent(
            event_type="invitation_accepted",
            actor_user_id=user.id,
            organization_id=invitation.organization_id,
            target_type="invitation",
            target_id=str(invitation.id),
            details={"role": invitation.role},
            created_at=now,
        )
    )
    db.commit()
    db.refresh(membership)
    return membership


@router.get("/orgs/current")
def get_current_organization(
    response: Response,
    ctx: AuthContext = Depends(require_auth),
):
    """Return the active organization for the current authenticated session."""
    _set_no_store(response)
    return {
        "id": ctx.organization.id,
        "name": ctx.organization.name,
        "slug": ctx.organization.slug,
        "is_active": ctx.organization.is_active,
        "created_at": ctx.organization.created_at.isoformat(),
        "current_role": ctx.role,
    }


@router.get("/orgs/members")
def list_organization_members(
    response: Response,
    ctx: AuthContext = Depends(require_roles("ADMIN")),
    db: Session = Depends(get_db),
):
    """List memberships for the active organization (ADMIN only)."""
    _set_no_store(response)
    rows = (
        db.query(OrganizationMembership, User)
        .join(User, User.id == OrganizationMembership.user_id)
        .filter(OrganizationMembership.organization_id == ctx.organization.id)
        .order_by(OrganizationMembership.created_at.asc(), User.id.asc())
        .all()
    )
    return {
        "organization_id": ctx.organization.id,
        "total": len(rows),
        "members": [
            {
                "user_id": user.id,
                "full_name": user.full_name,
                "email": user.email,
                "role": membership.role,
                "is_active": membership.is_active,
                "created_at": membership.created_at.isoformat(),
            }
            for membership, user in rows
        ],
    }


@router.patch("/orgs/members/{user_id}")
def update_member_role(
    user_id: int,
    payload: MemberRoleUpdateRequest,
    response: Response,
    ctx: AuthContext = Depends(require_csrf),
    db: Session = Depends(get_db),
):
    """Update a member's organization role (ADMIN only, protects last active ADMIN)."""
    _set_no_store(response)
    if ctx.role != "ADMIN":
        raise HTTPException(status_code=403, detail="Insufficient permissions")

    if payload.role not in VALID_ROLES:
        raise HTTPException(status_code=422, detail="Invalid role")

    crud.begin_immediate_write_tx(db)
    membership = (
        db.query(OrganizationMembership)
        .filter(
            OrganizationMembership.organization_id == ctx.organization.id,
            OrganizationMembership.user_id == user_id,
        )
        .first()
    )
    if membership is None or not membership.is_active:
        raise HTTPException(status_code=404, detail="Active organization member not found")

    if membership.role == "ADMIN" and payload.role != "ADMIN":
        if _active_admin_count(db, ctx.organization.id) <= 1:
            raise HTTPException(
                status_code=409,
                detail="Cannot demote the last active administrator",
            )

    previous_role = membership.role
    membership.role = payload.role
    db.add(
        SecurityAuditEvent(
            event_type="member_role_updated",
            actor_user_id=ctx.user.id,
            organization_id=ctx.organization.id,
            target_type="user",
            target_id=str(user_id),
            details={"previous_role": previous_role, "new_role": payload.role},
            created_at=datetime.now(timezone.utc),
        )
    )
    db.commit()
    return {
        "user_id": user_id,
        "organization_id": ctx.organization.id,
        "role": membership.role,
        "is_active": membership.is_active,
    }


@router.delete("/orgs/members/{user_id}")
def remove_organization_member(
    user_id: int,
    response: Response,
    ctx: AuthContext = Depends(require_csrf),
    db: Session = Depends(get_db),
):
    """Deactivate a member from the active organization and revoke their sessions in it."""
    _set_no_store(response)
    if ctx.role != "ADMIN":
        raise HTTPException(status_code=403, detail="Insufficient permissions")

    crud.begin_immediate_write_tx(db)
    membership = (
        db.query(OrganizationMembership)
        .filter(
            OrganizationMembership.organization_id == ctx.organization.id,
            OrganizationMembership.user_id == user_id,
        )
        .first()
    )
    if membership is None or not membership.is_active:
        raise HTTPException(status_code=404, detail="Active organization member not found")

    if membership.role == "ADMIN" and _active_admin_count(db, ctx.organization.id) <= 1:
        raise HTTPException(
            status_code=409,
            detail="Cannot remove the last active administrator",
        )

    now = datetime.now(timezone.utc)
    membership.is_active = False
    db.execute(
        update(AuthenticationSession)
        .where(
            AuthenticationSession.user_id == user_id,
            AuthenticationSession.active_organization_id == ctx.organization.id,
            AuthenticationSession.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )
    db.add(
        SecurityAuditEvent(
            event_type="member_removed",
            actor_user_id=ctx.user.id,
            organization_id=ctx.organization.id,
            target_type="user",
            target_id=str(user_id),
            details={"deactivated_user_id": user_id},
            created_at=now,
        )
    )
    db.commit()
    return {
        "status": "removed",
        "user_id": user_id,
        "organization_id": ctx.organization.id,
    }


@router.post("/orgs/invitations", status_code=status.HTTP_201_CREATED)
def create_invitation(
    payload: InvitationCreateRequest,
    response: Response,
    ctx: AuthContext = Depends(require_csrf),
    db: Session = Depends(get_db),
):
    """Create a pending organization invitation (ADMIN only; ENGINEER/VIEWER roles only)."""
    _set_no_store(response)
    if ctx.role != "ADMIN":
        raise HTTPException(status_code=403, detail="Insufficient permissions")
    if payload.role not in INVITABLE_ROLES:
        raise HTTPException(status_code=422, detail="Invitations may only grant ENGINEER or VIEWER role")

    normalized = normalize_email(payload.email)
    existing_member = (
        db.query(OrganizationMembership)
        .join(User, User.id == OrganizationMembership.user_id)
        .filter(
            OrganizationMembership.organization_id == ctx.organization.id,
            OrganizationMembership.is_active.is_(True),
            User.email == normalized,
        )
        .first()
    )
    if existing_member is not None:
        raise HTTPException(status_code=409, detail="User is already an active member")

    now = datetime.now(timezone.utc)
    pending_existing = (
        db.query(Invitation)
        .filter(
            Invitation.organization_id == ctx.organization.id,
            Invitation.email == normalized,
            Invitation.accepted_at.is_(None),
            Invitation.revoked_at.is_(None),
            Invitation.expires_at > now,
        )
        .first()
    )
    if pending_existing is not None:
        raise HTTPException(status_code=409, detail="An active pending invitation already exists for this email")

    raw_token = generate_session_token()
    invitation = Invitation(
        organization_id=ctx.organization.id,
        invited_by_user_id=ctx.user.id,
        email=normalized,
        role=payload.role,
        token_hash=hash_session_token(raw_token),
        created_at=now,
        expires_at=now + timedelta(hours=INVITATION_TTL_HOURS),
    )
    db.add(invitation)
    db.flush()
    db.add(
        SecurityAuditEvent(
            event_type="invitation_created",
            actor_user_id=ctx.user.id,
            organization_id=ctx.organization.id,
            target_type="invitation",
            target_id=str(invitation.id),
            details={"role": payload.role},
            created_at=now,
        )
    )
    db.commit()
    db.refresh(invitation)
    result = _serialize_invitation(invitation, now)
    result["delivery_notice"] = (
        "Invitation recorded. Public acceptance remains disabled until email ownership verification is implemented."
    )
    return result


@router.get("/orgs/invitations")
def list_invitations(
    response: Response,
    ctx: AuthContext = Depends(require_roles("ADMIN")),
    db: Session = Depends(get_db),
):
    """List invitations for the active organization without exposing tokens or hashes."""
    _set_no_store(response)
    now = datetime.now(timezone.utc)
    invitations = (
        db.query(Invitation)
        .filter(Invitation.organization_id == ctx.organization.id)
        .order_by(Invitation.created_at.desc(), Invitation.id.desc())
        .all()
    )
    return {
        "organization_id": ctx.organization.id,
        "total": len(invitations),
        "invitations": [_serialize_invitation(inv, now) for inv in invitations],
    }


@router.delete("/orgs/invitations/{invitation_id}")
def revoke_invitation(
    invitation_id: int,
    response: Response,
    ctx: AuthContext = Depends(require_csrf),
    db: Session = Depends(get_db),
):
    """Revoke a pending invitation within the active organization (ADMIN only)."""
    _set_no_store(response)
    if ctx.role != "ADMIN":
        raise HTTPException(status_code=403, detail="Insufficient permissions")

    invitation = (
        db.query(Invitation)
        .filter(
            Invitation.id == invitation_id,
            Invitation.organization_id == ctx.organization.id,
        )
        .first()
    )
    if invitation is None:
        raise HTTPException(status_code=404, detail="Invitation not found")
    if invitation.accepted_at is not None:
        raise HTTPException(status_code=409, detail="Accepted invitation cannot be revoked")
    if invitation.revoked_at is not None:
        raise HTTPException(status_code=409, detail="Invitation is already revoked")

    now = datetime.now(timezone.utc)
    invitation.revoked_at = now
    db.add(
        SecurityAuditEvent(
            event_type="invitation_revoked",
            actor_user_id=ctx.user.id,
            organization_id=ctx.organization.id,
            target_type="invitation",
            target_id=str(invitation.id),
            details={"revoked": True},
            created_at=now,
        )
    )
    db.commit()
    return _serialize_invitation(invitation, now)


@router.post("/orgs/invitations/accept")
def accept_invitation_public(
    _payload: InvitationAcceptRequest,
    response: Response,
    _ctx: AuthContext = Depends(require_csrf),
):
    """Fail-closed placeholder until email ownership verification is implemented."""
    _set_no_store(response)
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Public invitation acceptance is disabled until email ownership verification is implemented",
    )


@router.get("/audit-events")
def list_audit_events(
    response: Response,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    ctx: AuthContext = Depends(require_roles("ADMIN")),
    db: Session = Depends(get_db),
):
    """Return paginated security audit events scoped to the active organization (ADMIN only)."""
    _set_no_store(response)
    events, total = crud.get_audit_events(
        db,
        organization_id=ctx.organization.id,
        page=page,
        page_size=page_size,
    )
    return {
        "organization_id": ctx.organization.id,
        "total": total,
        "page": page,
        "page_size": page_size,
        "events": [
            {
                "id": event.id,
                "event_type": event.event_type,
                "actor_user_id": event.actor_user_id,
                "organization_id": event.organization_id,
                "target_type": event.target_type,
                "target_id": event.target_id,
                "details": event.details,
                "created_at": event.created_at.isoformat(),
            }
            for event in events
        ],
    }
