from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import (
    create_access_token,
    generate_otp_code,
    get_current_customer,
    get_current_staff,
    hash_otp,
    hash_secret,
    require_admin,
    utcnow,
    verify_otp_hash,
    verify_secret,
    verify_staff_pin_any,
)
from app.models.models import Customer, OTPCode, ShoppingList, User
from app.services.audit import log_audit

router = APIRouter(prefix="/api/auth", tags=["auth"])


class StaffLoginRequest(BaseModel):
    email: str
    password: str


class StaffCreateRequest(BaseModel):
    email: str
    full_name: str
    role: str = Field(pattern="^(admin|staff)$")
    password: str = Field(min_length=6)
    pin: str = Field(min_length=4, max_length=8)


class PinVerifyRequest(BaseModel):
    pin: str = Field(min_length=4, max_length=8)


class OTPRequest(BaseModel):
    phone: str = Field(min_length=10, max_length=15)


class OTPVerifyRequest(BaseModel):
    phone: str = Field(min_length=10, max_length=15)
    code: str = Field(min_length=4, max_length=8)
    full_name: Optional[str] = None


class CustomerProfileUpdate(BaseModel):
    full_name: str = Field(min_length=1, max_length=120)


def _normalize_phone(phone: str) -> str:
    digits = "".join(ch for ch in phone if ch.isdigit())
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    return digits


@router.post("/staff/login")
async def staff_login(body: StaffLoginRequest, db: AsyncSession = Depends(get_db)):
    email = body.email.strip().lower()
    user = (await db.execute(select(User).where(User.email == email))).scalars().first()
    if not user or not user.is_active or not verify_secret(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    token = create_access_token(subject=user.id, actor_type="staff", role=user.role, extra={"email": user.email})
    await log_audit(db, "staff", user.id, "staff_login", "user", user.id)
    await db.commit()
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role,
        },
    }


@router.get("/staff/me")
async def staff_me(user: User = Depends(get_current_staff)):
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
    }


@router.post("/staff/users")
async def create_staff_user(
    body: StaffCreateRequest,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    email = body.email.strip().lower()
    existing = (await db.execute(select(User).where(User.email == email))).scalars().first()
    if existing:
        raise HTTPException(status_code=409, detail="Staff email already exists")
    user = User(
        email=email,
        full_name=body.full_name.strip(),
        role=body.role,
        password_hash=hash_secret(body.password),
        pin_hash=hash_secret(body.pin),
    )
    db.add(user)
    await db.flush()
    await log_audit(db, "staff", admin.id, "staff_created", "user", user.id, {"role": user.role})
    await db.commit()
    return {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role}


@router.post("/staff/verify-pin")
async def verify_pin(body: PinVerifyRequest, db: AsyncSession = Depends(get_db)):
    user = await verify_staff_pin_any(body.pin, db, scope="pin-check")
    return {"valid": True, "staff_id": user.id, "staff_name": user.full_name, "role": user.role}


@router.post("/customer/otp/request")
async def request_customer_otp(body: OTPRequest, db: AsyncSession = Depends(get_db)):
    settings = get_settings()
    phone = _normalize_phone(body.phone)
    if len(phone) < 10:
        raise HTTPException(status_code=400, detail="Enter a valid 10-digit mobile number")

    code = generate_otp_code(6)
    otp = OTPCode(
        phone=phone,
        code_hash=hash_otp(phone, code),
        expires_at=utcnow() + timedelta(seconds=settings.otp_expire_seconds),
    )
    db.add(otp)
    await db.commit()

    resp = {
        "sent": True,
        "phone": phone,
        "expires_in_seconds": settings.otp_expire_seconds,
        "provider": settings.otp_provider,
        "auto_fill": settings.otp_auto_fill,
    }
    if settings.otp_auto_fill or (settings.is_dev and settings.otp_provider == "dev"):
        resp["auto_fill_otp"] = code
        if settings.is_dev:
            resp["dev_otp"] = code
    return resp


@router.post("/customer/otp/verify")
async def verify_customer_otp(body: OTPVerifyRequest, db: AsyncSession = Depends(get_db)):
    phone = _normalize_phone(body.phone)
    now = utcnow()
    otp = (
        await db.execute(
            select(OTPCode)
            .where(OTPCode.phone == phone, OTPCode.consumed_at.is_(None))
            .order_by(OTPCode.created_at.desc())
        )
    ).scalars().first()

    if not otp:
        raise HTTPException(status_code=400, detail="Request a new OTP first")
    exp = otp.expires_at
    if exp.tzinfo is None:
        exp = exp.replace(tzinfo=now.tzinfo)
    if now > exp:
        raise HTTPException(status_code=400, detail="OTP expired. Please request a new one.")
    if otp.attempts >= 5:
        raise HTTPException(status_code=429, detail="Too many wrong OTP attempts. Request a new OTP.")

    if not verify_otp_hash(phone, body.code.strip(), otp.code_hash):
        otp.attempts += 1
        await db.commit()
        raise HTTPException(status_code=400, detail="Invalid OTP code")

    otp.consumed_at = now
    customer = (await db.execute(select(Customer).where(Customer.phone == phone))).scalars().first()
    if not customer:
        customer = Customer(phone=phone, full_name=(body.full_name or "Shopper").strip(), last_login_at=now)
        db.add(customer)
        await db.flush()
        db.add(ShoppingList(customer_id=customer.id, name="My Shopping List"))
    else:
        customer.last_login_at = now
        if body.full_name and body.full_name.strip():
            customer.full_name = body.full_name.strip()

    token = create_access_token(
        subject=customer.id,
        actor_type="customer",
        role="customer",
        extra={"phone": customer.phone},
    )
    await db.commit()
    return {
        "access_token": token,
        "token_type": "bearer",
        "customer": {
            "id": customer.id,
            "phone": customer.phone,
            "full_name": customer.full_name,
        },
    }


@router.get("/customer/me")
async def customer_me(customer: Customer = Depends(get_current_customer)):
    return {
        "id": customer.id,
        "phone": customer.phone,
        "full_name": customer.full_name,
        "razorpay_customer_id": customer.razorpay_customer_id,
    }


@router.patch("/customer/me")
async def customer_update_me(
    body: CustomerProfileUpdate,
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    customer.full_name = body.full_name.strip()
    await db.commit()
    return {"id": customer.id, "phone": customer.phone, "full_name": customer.full_name}
