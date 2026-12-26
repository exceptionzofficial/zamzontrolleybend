"""Razorpay Test Mode async REST client & RBI e-mandate exit policy evaluator.

Important security rule:
  A bill is NEVER marked paid when creating an order, QR code, or mandate charge.
  Only a verified Razorpay webhook (HMAC-SHA256) or server-to-server capture lookup
  transitions a bill to `paid` and triggers stock deduction.
"""

from __future__ import annotations

import base64
import io
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import httpx
import qrcode

from app.core.config import get_settings
from app.core.security import utcnow
from app.models.models import CustomerPaymentMethod


@dataclass
class RBIDecision:
    auto_charge_allowed: bool
    reason: str
    fallback_mode: str  # "none" | "upi_qr"


def evaluate_rbi_auto_charge(
    payment_method: Optional[CustomerPaymentMethod],
    amount_paise: int,
    afa_threshold_paise: int,
    pre_debit_hours: int,
    allow_instant_exemption: bool = False,
    now: Optional[datetime] = None,
) -> RBIDecision:
    """Evaluate whether saved payment method can be auto-debited at the exit lane
    under Razorpay recurring rules & RBI e-mandate guidelines.
    """
    current = now or utcnow()
    if payment_method is None:
        return RBIDecision(
            auto_charge_allowed=False,
            reason="No saved payment mandate on file. Please pay via UPI QR.",
            fallback_mode="upi_qr",
        )
    if payment_method.status != "active":
        return RBIDecision(
            auto_charge_allowed=False,
            reason=f"Saved payment method is {payment_method.status}. Please pay via UPI QR.",
            fallback_mode="upi_qr",
        )
    if payment_method.rbi_afa_completed_at is None:
        return RBIDecision(
            auto_charge_allowed=False,
            reason="Initial RBI Additional Factor Authentication (AFA) not completed. Pay via UPI QR.",
            fallback_mode="upi_qr",
        )
    if amount_paise > payment_method.max_amount_paise:
        max_rs = payment_method.max_amount_paise / 100
        return RBIDecision(
            auto_charge_allowed=False,
            reason=f"Bill exceeds saved mandate cap (₹{max_rs:,.2f}). Please pay via UPI QR.",
            fallback_mode="upi_qr",
        )
    if amount_paise > afa_threshold_paise:
        cap_rs = afa_threshold_paise / 100
        return RBIDecision(
            auto_charge_allowed=False,
            reason=(
                f"Amount exceeds RBI auto-debit threshold (₹{cap_rs:,.2f}); "
                "fresh AFA authentication required via UPI QR."
            ),
            fallback_mode="upi_qr",
        )
    if not allow_instant_exemption:
        notified_at = payment_method.last_pre_debit_notified_at
        if notified_at is None:
            return RBIDecision(
                auto_charge_allowed=False,
                reason=(
                    f"RBI e-mandate rule requires a {pre_debit_hours}-hour pre-debit notification "
                    "before variable auto-debit. Scan the UPI QR to complete instant checkout."
                ),
                fallback_mode="upi_qr",
            )
        if notified_at.tzinfo is None:
            notified_at = notified_at.replace(tzinfo=timezone.utc)
        if current - notified_at < timedelta(hours=pre_debit_hours):
            return RBIDecision(
                auto_charge_allowed=False,
                reason=(
                    f"RBI {pre_debit_hours}-hour pre-debit notification window has not elapsed yet. "
                    "Scan the UPI QR to complete instant checkout."
                ),
                fallback_mode="upi_qr",
            )

    return RBIDecision(
        auto_charge_allowed=True,
        reason="Active mandate verified within RBI threshold & pre-debit rules.",
        fallback_mode="none",
    )


def _generate_upi_qr_data_url(upi_uri: str) -> str:
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(upi_uri)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#111827", back_color="#FFFFFF")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class RazorpayClient:
    """Async Razorpay Test Mode client using httpx (BSD-3-Clause)."""

    def __init__(self) -> None:
        self.settings = get_settings()

    @property
    def live_mode(self) -> bool:
        return self.settings.has_live_razorpay_keys

    def _auth(self) -> tuple[str, str]:
        return (self.settings.razorpay_key_id, self.settings.razorpay_key_secret)

    async def create_order(self, amount_paise: int, receipt: str, notes: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        if not self.live_mode:
            if not self.settings.razorpay_local_sandbox_fallback:
                from fastapi import HTTPException
                raise HTTPException(
                    status_code=503,
                    detail="Razorpay API keys are not configured yet. Add RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in .env.local to enable live payments.",
                )
            return {
                "id": f"order_sim_{uuid.uuid4().hex[:14]}",
                "amount": amount_paise,
                "currency": "INR",
                "receipt": receipt,
                "status": "created",
                "mode": "local_test_sandbox",
            }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{self.settings.razorpay_api_base}/orders",
                auth=self._auth(),
                json={
                    "amount": amount_paise,
                    "currency": "INR",
                    "receipt": receipt,
                    "notes": notes or {},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            data["mode"] = "razorpay_test_api"
            return data

    async def create_upi_qr(
        self,
        amount_paise: int,
        bill_number: str,
        description: str,
        close_by_minutes: int = 15,
    ) -> Dict[str, Any]:
        close_by = int((utcnow() + timedelta(minutes=close_by_minutes)).timestamp())
        if not self.live_mode:
            if not self.settings.razorpay_local_sandbox_fallback:
                raise RuntimeError("Razorpay test API keys are missing in .env")
            qr_id = f"qr_sim_{uuid.uuid4().hex[:14]}"
            amount_rs = f"{amount_paise / 100:.2f}"
            upi_uri = (
                f"upi://pay?pa=zmazontrolle@razorpay&pn=Zmazon%20Trolle"
                f"&am={amount_rs}&cu=INR&tr={bill_number}&tn={bill_number}"
            )
            return {
                "id": qr_id,
                "image_url": _generate_upi_qr_data_url(upi_uri),
                "upi_uri": upi_uri,
                "payment_amount": amount_paise,
                "status": "active",
                "mode": "local_test_sandbox",
            }

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{self.settings.razorpay_api_base}/payments/qr_codes",
                auth=self._auth(),
                json={
                    "type": "upi_qr",
                    "name": f"Zmazon tro||e! {bill_number}",
                    "usage": "single_use",
                    "fixed_amount": True,
                    "payment_amount": amount_paise,
                    "description": description[:255],
                    "close_by": close_by,
                    "notes": {"bill_number": bill_number},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            data["mode"] = "razorpay_test_api"
            return data

    async def charge_recurring_mandate(
        self,
        razorpay_customer_id: str,
        razorpay_token_id: str,
        order_id: str,
        amount_paise: int,
        email: str = "shopper@zmazontrolle.local",
        contact: str = "9999999999",
        description: str = "Zmazon tro||e! exit checkout",
    ) -> Dict[str, Any]:
        if not self.live_mode:
            if not self.settings.razorpay_local_sandbox_fallback:
                raise RuntimeError("Razorpay test API keys are missing in .env")
            # NOTE: Still returns "authorized/pending" — NOT marked paid until webhook confirms!
            return {
                "razorpay_payment_id": f"pay_sim_{uuid.uuid4().hex[:14]}",
                "order_id": order_id,
                "amount": amount_paise,
                "status": "pending_webhook_confirmation",
                "mode": "local_test_sandbox",
            }

        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                f"{self.settings.razorpay_api_base}/payments/create/recurring",
                auth=self._auth(),
                json={
                    "email": email,
                    "contact": contact,
                    "amount": amount_paise,
                    "currency": "INR",
                    "order_id": order_id,
                    "customer_id": razorpay_customer_id,
                    "token": razorpay_token_id,
                    "recurring": "1",
                    "description": description,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            data["mode"] = "razorpay_test_api"
            return data

    async def fetch_payment(self, razorpay_payment_id: str) -> Dict[str, Any]:
        if not self.live_mode:
            return {"id": razorpay_payment_id, "status": "unknown", "mode": "local_test_sandbox"}
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                f"{self.settings.razorpay_api_base}/payments/{razorpay_payment_id}",
                auth=self._auth(),
            )
            resp.raise_for_status()
            return resp.json()
