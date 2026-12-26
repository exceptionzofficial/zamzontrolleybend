"""Exit lane checkout, idempotent Razorpay webhook processing, and stock deduction."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any, Dict, Optional

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import utcnow, verify_razorpay_signature
from app.core.ws import ws_manager
from app.models.models import (
    Alert,
    Bill,
    BillItem,
    Customer,
    CustomerPaymentMethod,
    Payment,
    Product,
    ShoppingSession,
    StockMovement,
    StoreSetting,
    Trolley,
    WebhookEvent,
)
from app.services.audit import log_audit
from app.services.billing import recompute_bill
from app.services.razorpay_service import RazorpayClient, evaluate_rbi_auto_charge


async def get_rbi_policy_config(db: AsyncSession) -> Dict[str, Any]:
    settings = get_settings()
    row = await db.get(StoreSetting, "rbi_policy")
    if row and isinstance(row.value_json, dict):
        return {
            "afa_threshold_paise": int(row.value_json.get("afa_threshold_paise", settings.rbi_afa_threshold_paise)),
            "pre_debit_hours": int(row.value_json.get("pre_debit_hours", settings.rbi_pre_debit_hours)),
            "allow_instant_exemption": bool(
                row.value_json.get("allow_instant_exemption", settings.rbi_allow_instant_exemption)
            ),
        }
    return {
        "afa_threshold_paise": settings.rbi_afa_threshold_paise,
        "pre_debit_hours": settings.rbi_pre_debit_hours,
        "allow_instant_exemption": settings.rbi_allow_instant_exemption,
    }


async def get_gst_inclusive(db: AsyncSession) -> bool:
    settings = get_settings()
    row = await db.get(StoreSetting, "store_config")
    if row and isinstance(row.value_json, dict) and "gst_inclusive" in row.value_json:
        return bool(row.value_json["gst_inclusive"])
    return settings.gst_inclusive


async def initiate_exit_checkout(
    db: AsyncSession,
    trolley: Trolley,
    session: ShoppingSession,
    bill: Bill,
) -> Dict[str, Any]:
    """Handle trolley detected at the exit lane.

    - Blocks exit if session.payment_blocked is True (unscanned/mismatch item) or open critical alerts exist.
    - Otherwise checks Razorpay token + RBI policy rules:
        - Allowed  -> creates order + triggers recurring mandate charge (awaits webhook confirmation!)
        - Fallback -> creates order + dynamic UPI QR (awaits webhook confirmation!)
    """
    if bill.status == "paid":
        return {"exit_allowed": True, "already_paid": True, "bill_id": bill.id, "bill_number": bill.bill_number}

    open_blockers = (
        await db.execute(
            select(Alert).where(
                Alert.session_id == session.id,
                Alert.status == "open",
                Alert.alert_type.in_(
                    ["unscanned_item", "weight_mismatch", "camera_mismatch", "unknown_barcode"]
                ),
            )
        )
    ).scalars().all()

    if session.payment_blocked or open_blockers:
        reason = session.block_reason or open_blockers[0].message
        session.status = "awaiting_exit"
        session.payment_blocked = True
        session.block_reason = reason
        await db.commit()
        await ws_manager.notify_trolley(
            trolley.id,
            trolley.code,
            "exit_blocked",
            {"session_id": session.id, "reason": reason},
        )
        raise HTTPException(
            status_code=409,
            detail=f"Checkout blocked at exit lane: {reason}",
        )

    gst_inclusive = await get_gst_inclusive(db)
    summary = await recompute_bill(db, bill, gst_inclusive=gst_inclusive)
    if summary.total_paise <= 0:
        raise HTTPException(status_code=400, detail="Cart is empty — nothing to pay.")

    # Reuse active pending payment if already created for the exact amount
    existing_pay = (
        await db.execute(
            select(Payment)
            .where(
                Payment.bill_id == bill.id,
                Payment.amount_paise == summary.total_paise,
                Payment.status.in_(["created", "pending"]),
            )
            .order_by(Payment.created_at.desc())
        )
    ).scalars().first()
    if existing_pay:
        return {
            "exit_allowed": False,
            "awaiting_gateway_confirmation": True,
            "attempt_type": existing_pay.attempt_type,
            "payment_id": existing_pay.id,
            "razorpay_order_id": existing_pay.razorpay_order_id,
            "razorpay_payment_id": existing_pay.razorpay_payment_id,
            "razorpay_qr_id": existing_pay.razorpay_qr_id,
            "qr_image_url": existing_pay.qr_image_url,
            "amount_paise": existing_pay.amount_paise,
            "rbi_decision_reason": existing_pay.rbi_decision_reason,
            "status": existing_pay.status,
            "bill_id": bill.id,
            "bill_number": bill.bill_number,
        }

    # Fetch customer's default active saved payment method
    payment_method: Optional[CustomerPaymentMethod] = None
    customer: Optional[Customer] = None
    if session.customer_id:
        customer = await db.get(Customer, session.customer_id)
        payment_method = (
            await db.execute(
                select(CustomerPaymentMethod)
                .where(
                    CustomerPaymentMethod.customer_id == session.customer_id,
                    CustomerPaymentMethod.status == "active",
                )
                .order_by(CustomerPaymentMethod.is_default.desc(), CustomerPaymentMethod.created_at.desc())
            )
        ).scalars().first()

    rbi_cfg = await get_rbi_policy_config(db)
    decision = evaluate_rbi_auto_charge(
        payment_method=payment_method,
        amount_paise=summary.total_paise,
        afa_threshold_paise=rbi_cfg["afa_threshold_paise"],
        pre_debit_hours=rbi_cfg["pre_debit_hours"],
        allow_instant_exemption=rbi_cfg["allow_instant_exemption"],
    )

    rzp = RazorpayClient()
    order = await rzp.create_order(
        amount_paise=summary.total_paise,
        receipt=bill.bill_number,
        notes={"bill_id": bill.id, "trolley_code": trolley.code},
    )

    bill.status = "pending_payment"
    session.status = "awaiting_payment"

    if decision.auto_charge_allowed and payment_method and customer:
        charge = await rzp.charge_recurring_mandate(
            razorpay_customer_id=customer.razorpay_customer_id or f"cust_sim_{customer.id[:12]}",
            razorpay_token_id=payment_method.razorpay_token_id,
            order_id=order["id"],
            amount_paise=summary.total_paise,
            contact=customer.phone,
            description=f"Zmazon tro||e! {bill.bill_number}",
        )
        payment = Payment(
            bill_id=bill.id,
            customer_id=session.customer_id,
            gateway="razorpay",
            attempt_type="auto_mandate",
            razorpay_order_id=order["id"],
            razorpay_payment_id=charge.get("razorpay_payment_id") or charge.get("id"),
            amount_paise=summary.total_paise,
            status="pending",
            rbi_decision_reason=decision.reason,
        )
    else:
        qr = await rzp.create_upi_qr(
            amount_paise=summary.total_paise,
            bill_number=bill.bill_number,
            description=f"Zmazon tro||e! Bill {bill.bill_number}",
        )
        payment = Payment(
            bill_id=bill.id,
            customer_id=session.customer_id,
            gateway="razorpay",
            attempt_type="upi_qr",
            razorpay_order_id=order["id"],
            razorpay_qr_id=qr.get("id"),
            amount_paise=summary.total_paise,
            status="pending",
            rbi_decision_reason=decision.reason,
            qr_image_url=qr.get("image_url"),
        )

    db.add(payment)
    await db.flush()
    await log_audit(
        db,
        actor_type="system",
        actor_id="exit-lane",
        action=f"exit_payment_{payment.attempt_type}",
        entity_type="payment",
        entity_id=payment.id,
        metadata={
            "bill_id": bill.id,
            "amount_paise": payment.amount_paise,
            "rbi_reason": decision.reason,
            "mode": order.get("mode"),
        },
    )
    await db.commit()

    payload = {
        "exit_allowed": False,
        "awaiting_gateway_confirmation": True,
        "attempt_type": payment.attempt_type,
        "payment_id": payment.id,
        "razorpay_order_id": payment.razorpay_order_id,
        "razorpay_payment_id": payment.razorpay_payment_id,
        "razorpay_qr_id": payment.razorpay_qr_id,
        "qr_image_url": payment.qr_image_url,
        "amount_paise": payment.amount_paise,
        "rbi_decision_reason": payment.rbi_decision_reason,
        "status": payment.status,
        "bill_id": bill.id,
        "bill_number": bill.bill_number,
        "gateway_mode": order.get("mode", "razorpay_test_api"),
    }
    await ws_manager.notify_trolley(trolley.id, trolley.code, "payment_initiated", payload)
    if session.customer_id:
        await ws_manager.notify_customer(session.customer_id, "payment_initiated", payload)
    return payload


async def finalize_payment_captured(
    db: AsyncSession,
    payment: Payment,
    razorpay_payment_id: Optional[str],
    raw_payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Idempotently mark payment captured, bill paid, deduct stock ONCE, and unlock exit."""
    bill = await db.get(Bill, payment.bill_id)
    if not bill:
        raise HTTPException(status_code=404, detail="Bill not found for payment")

    if payment.status == "captured" and bill.status == "paid" and bill.stock_deducted:
        return {"already_processed": True, "bill_id": bill.id, "bill_number": bill.bill_number}

    now = utcnow()
    payment.status = "captured"
    if razorpay_payment_id:
        payment.razorpay_payment_id = razorpay_payment_id
    payment.raw_webhook_json = raw_payload

    bill.status = "paid"
    bill.paid_at = bill.paid_at or now

    # Deduct stock strictly ONCE after gateway confirmation
    if not bill.stock_deducted:
        items = (
            await db.execute(
                select(BillItem).where(BillItem.bill_id == bill.id, BillItem.removed_at.is_(None))
            )
        ).scalars().all()
        for item in items:
            prod = await db.get(Product, item.product_id)
            if prod:
                new_qty = max(Decimal("0.000"), Decimal(str(prod.stock_qty)) - Decimal(str(item.quantity)))
                prod.stock_qty = new_qty
                db.add(
                    StockMovement(
                        product_id=prod.id,
                        bill_id=bill.id,
                        delta_qty=-Decimal(str(item.quantity)),
                        reason="sale",
                        note=f"Sold via {bill.bill_number}",
                    )
                )
                if new_qty <= Decimal(str(prod.low_stock_threshold)):
                    db.add(
                        Alert(
                            trolley_id=bill.trolley_id,
                            session_id=bill.session_id,
                            alert_type="low_stock",
                            severity="info",
                            message=f"Low stock alert: {prod.name} ({new_qty} left)",
                            details_json={"product_id": prod.id, "stock_qty": float(new_qty)},
                            status="open",
                        )
                    )
        bill.stock_deducted = True

    session = await db.get(ShoppingSession, bill.session_id)
    trolley = await db.get(Trolley, bill.trolley_id)
    if session:
        session.status = "paid"
        session.payment_blocked = False
        session.block_reason = None
        session.ended_at = now
    if trolley:
        trolley.status = "available"

    await log_audit(
        db,
        actor_type="webhook",
        actor_id="razorpay",
        action="payment_captured_stock_deducted",
        entity_type="bill",
        entity_id=bill.id,
        metadata={
            "payment_id": payment.id,
            "razorpay_payment_id": payment.razorpay_payment_id,
            "amount_paise": payment.amount_paise,
        },
    )
    await db.flush()

    receipt_event = {
        "exit_allowed": True,
        "bill_id": bill.id,
        "bill_number": bill.bill_number,
        "payment_id": payment.id,
        "razorpay_payment_id": payment.razorpay_payment_id,
        "amount_paise": bill.total_paise,
        "paid_at": bill.paid_at.isoformat() if bill.paid_at else None,
        "stock_deducted": True,
    }
    if trolley:
        await ws_manager.notify_trolley(trolley.id, trolley.code, "payment_captured", receipt_event)
    if bill.customer_id:
        await ws_manager.notify_customer(bill.customer_id, "payment_captured", receipt_event)
    return receipt_event


async def process_razorpay_webhook(
    db: AsyncSession,
    raw_body: bytes,
    signature: str,
    event_id_header: Optional[str] = None,
) -> Dict[str, Any]:
    settings = get_settings()
    if not verify_razorpay_signature(raw_body, signature, settings.razorpay_webhook_secret):
        raise HTTPException(status_code=400, detail="Invalid Razorpay webhook signature")

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Malformed webhook JSON") from exc

    event_type = payload.get("event", "")
    # Resolve unique event id for replay protection
    payment_entity = payload.get("payload", {}).get("payment", {}).get("entity", {})
    qr_entity = payload.get("payload", {}).get("qr_code", {}).get("entity", {})
    event_id = (
        event_id_header
        or payload.get("event_id")
        or f"{event_type}:{payment_entity.get('id') or qr_entity.get('id')}:{payload.get('created_at', '')}"
    )

    existing_evt = (
        await db.execute(select(WebhookEvent).where(WebhookEvent.event_id == event_id))
    ).scalars().first()
    if existing_evt:
        return {"status": "duplicate_ignored", "event_id": event_id}

    webhook_row = WebhookEvent(
        gateway="razorpay",
        event_id=event_id,
        event_type=event_type,
        signature_valid=True,
        payload_json=payload,
        processed_at=utcnow(),
    )
    db.add(webhook_row)

    result: Dict[str, Any] = {"status": "recorded", "event_id": event_id, "event_type": event_type}

    if event_type in {"payment.captured", "qr_code.credited"}:
        order_id = payment_entity.get("order_id")
        rzp_pay_id = payment_entity.get("id")
        qr_id = qr_entity.get("id") or payment_entity.get("qr_code_id")

        payment: Optional[Payment] = None
        if qr_id:
            payment = (
                await db.execute(select(Payment).where(Payment.razorpay_qr_id == qr_id))
            ).scalars().first()
        if not payment and order_id:
            payment = (
                await db.execute(select(Payment).where(Payment.razorpay_order_id == order_id))
            ).scalars().first()
        if not payment and rzp_pay_id:
            payment = (
                await db.execute(select(Payment).where(Payment.razorpay_payment_id == rzp_pay_id))
            ).scalars().first()

        if payment:
            reported_amount = payment_entity.get("amount") or qr_entity.get("payments_amount_received")
            if reported_amount is not None and int(reported_amount) != payment.amount_paise:
                webhook_row.processed_at = utcnow()
                await db.commit()
                raise HTTPException(status_code=400, detail="Webhook amount mismatch")
            result = await finalize_payment_captured(db, payment, rzp_pay_id, payload)
        else:
            result = {"status": "payment_not_found", "event_id": event_id}

    elif event_type == "payment.failed":
        order_id = payment_entity.get("order_id")
        rzp_pay_id = payment_entity.get("id")
        payment = None
        if order_id:
            payment = (
                await db.execute(select(Payment).where(Payment.razorpay_order_id == order_id))
            ).scalars().first()
        if payment and payment.status != "captured":
            payment.status = "failed"
            payment.razorpay_payment_id = rzp_pay_id or payment.razorpay_payment_id
            payment.raw_webhook_json = payload
            bill = await db.get(Bill, payment.bill_id)
            if bill and bill.status != "paid":
                bill.status = "failed"
            trolley = await db.get(Trolley, bill.trolley_id) if bill else None
            if trolley:
                await ws_manager.notify_trolley(
                    trolley.id,
                    trolley.code,
                    "payment_failed",
                    {"payment_id": payment.id, "bill_id": payment.bill_id},
                )
            result = {"status": "marked_failed", "payment_id": payment.id}

    await db.commit()
    return result
