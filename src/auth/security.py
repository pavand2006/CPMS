"""Password hashing (Argon2id), email normalization, and opaque token utilities."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Tuple

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from email_validator import EmailNotValidError, validate_email

PASSWORD_MIN_LENGTH = 15
PASSWORD_MAX_LENGTH = 128

_HASHER = PasswordHasher()  # Defaults to Argon2id in argon2-cffi
# Precomputed dummy hash used to equalize timing when logging in with unknown emails
DUMMY_PASSWORD_HASH: str = _HASHER.hash("cpms-dummy-timing-equalization-passphrase")


def normalize_email(raw_email: str) -> str:
    """Validate and normalize an email address (lowercase, stripped)."""
    cleaned = (raw_email or "").strip()
    try:
        info = validate_email(cleaned, check_deliverability=False)
    except EmailNotValidError as exc:
        raise ValueError(str(exc)) from exc
    return info.normalized.lower()


def validate_password_policy(password: str) -> str:
    """Enforce passphrase-friendly length bounds without silent truncation."""
    if not isinstance(password, str):
        raise ValueError("Password must be a string.")
    if len(password) < PASSWORD_MIN_LENGTH:
        raise ValueError(
            f"Password must be at least {PASSWORD_MIN_LENGTH} characters long."
        )
    if len(password) > PASSWORD_MAX_LENGTH:
        raise ValueError(
            f"Password must not exceed {PASSWORD_MAX_LENGTH} characters."
        )
    return password


def hash_password(password: str) -> str:
    validate_password_policy(password)
    return _HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    if not password or not password_hash or len(password) > PASSWORD_MAX_LENGTH:
        return False
    try:
        return bool(_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def verify_dummy_password(password: str) -> None:
    """Execute full Argon2id verification on a dummy hash to reduce timing side-channels."""
    verify_password(password[:PASSWORD_MAX_LENGTH], DUMMY_PASSWORD_HASH)


def needs_rehash(password_hash: str) -> bool:
    try:
        return bool(_HASHER.check_needs_rehash(password_hash))
    except Exception:
        return False


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def constant_time_equals(a: str, b: str) -> bool:
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def slugify_org_name(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not base:
        base = "org"
    suffix = secrets.token_hex(3)
    return f"{base[:80]}-{suffix}"
