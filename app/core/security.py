import hashlib
import hmac
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Header, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db

bearer_scheme = HTTPBearer(auto_error=False)

# Simple in-memory PIN failure tracker (per user_id / scope)
_pin_failures: Dict[str, tuple[int, float]] = {}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def hash_secret(plain: str) -> str:
    salt = bcrypt.gensalt(rounds=10)
    return bcrypt.hashpw(plain.encode("utf-8"), salt).decode("utf-8")


def verify_secret(plain: str, hashed: str) -> bool:
    if not hashed or not plain:
        return False
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except ValueError:
        return False


def hash_otp(phone: str, code: str) -> str:
    settings = get_settings()
    msg = f"{phone}:{code}".encode("utf-8")
    return hmac.new(settings.jwt_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_otp_hash(phone: str, code: str, expected_hash: str) -> bool:
    return hmac.compare_digest(hash_otp(phone, code), expected_hash)


def generate_otp_code(length: int = 6) -> str:
    return "".join(str(secrets.randbelow(10)) for _ in range(length))


def create_access_token(
    subject: str,
    actor_type: str,
    role: str,
    extra: Optional[Dict[str, Any]] = None,
    expires_minutes: Optional[int] = None,
) -> str:
    settings = get_settings()
    now = utcnow()
    ttl = expires_minutes or (
        settings.customer_jwt_expire_minutes
        if actor_type == "customer"
        else settings.jwt_expire_minutes
    )
    payload: Dict[str, Any] = {
        "sub": subject,
        "type": actor_type,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl)).timestamp()),
    }
    if extra:
        payload.update(extra)
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> Dict[str, Any]:
    settings = get_settings()
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        ) from exc


def check_pin_rate_limit(scope: str) -> None:
    settings = get_settings()
    attempts, last_ts = _pin_failures.get(scope, (0, 0.0))
    now = time.monotonic()
    if attempts >= settings.pin_max_attempts:
        elapsed = now - last_ts
        if elapsed < settings.pin_lockout_seconds:
            remaining = int(settings.pin_lockout_seconds - elapsed)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Too many wrong PIN attempts. Try again in {remaining}s.",
            )
        _pin_failures.pop(scope, None)


def record_pin_failure(scope: str) -> None:
    attempts, _ = _pin_failures.get(scope, (0, 0.0))
    _pin_failures[scope] = (attempts + 1, time.monotonic())


def clear_pin_failures(scope: str) -> None:
    _pin_failures.pop(scope, None)


def reset_pin_rate_limits() -> None:
    _pin_failures.clear()


def verify_razorpay_signature(body: bytes, signature: str, secret: str) -> bool:
    if not signature or not secret:
        return False
    expected = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.strip())


def sign_qr_payload(trolley_code: str, qr_secret: str) -> str:
    digest = hmac.new(
        qr_secret.encode("utf-8"),
        trolley_code.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]
    return f"ZMAZON:{trolley_code}:{digest}"


def verify_qr_payload(qr_text: str, trolley_code: str, qr_secret: str) -> bool:
    expected = sign_qr_payload(trolley_code, qr_secret)
    return hmac.compare_digest(qr_text.strip(), expected)


async def get_current_staff(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
):
    from app.models.models import User

    if not credentials:
        raise HTTPException(status_code=401, detail="Staff authentication required")
    payload = decode_access_token(credentials.credentials)
    if payload.get("type") != "staff":
        raise HTTPException(status_code=403, detail="Staff token required")
    user = await db.get(User, payload["sub"])
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="Staff account unavailable")
    return user


async def require_admin(user=Depends(get_current_staff)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin role required")
    return user


async def get_current_customer(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
):
    from app.models.models import Customer

    if not credentials:
        raise HTTPException(status_code=401, detail="Customer authentication required")
    payload = decode_access_token(credentials.credentials)
    if payload.get("type") != "customer":
        raise HTTPException(status_code=403, detail="Customer token required")
    customer = await db.get(Customer, payload["sub"])
    if not customer:
        raise HTTPException(status_code=401, detail="Customer not found")
    return customer


async def verify_staff_pin_any(
    pin: str,
    db: AsyncSession,
    scope: str = "global",
):
    from app.models.models import User

    check_pin_rate_limit(scope)
    result = await db.execute(select(User).where(User.is_active.is_(True)))
    users = result.scalars().all()
    for user in users:
        if user.pin_hash and verify_secret(pin, user.pin_hash):
            clear_pin_failures(scope)
            return user
    record_pin_failure(scope)
    raise HTTPException(status_code=403, detail="Invalid staff PIN")


async def verify_edge_or_staff(
    x_edge_secret: Optional[str] = Header(default=None),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Allows authenticated staff/admin OR trusted trolley edge devices."""
    settings = get_settings()
    if x_edge_secret and hmac.compare_digest(x_edge_secret, settings.edge_shared_secret):
        return {"actor_type": "edge", "actor_id": "edge-device"}
    if credentials:
        payload = decode_access_token(credentials.credentials)
        if payload.get("type") == "staff":
            from app.models.models import User
            user = await db.get(User, payload["sub"])
            if user and user.is_active:
                return {"actor_type": "staff", "actor_id": user.id}
    raise HTTPException(status_code=401, detail="Edge secret or staff token required")
