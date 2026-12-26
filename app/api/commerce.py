import hashlib
import hmac
import json
import uuid
from datetime import timedelta
from decimal import Decimal
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import get_current_customer, get_current_staff, utcnow
from app.core.ws import ws_manager
from app.models.models import (
    Bill,
    BillItem,
    Customer,
    CustomerPaymentMethod,
    Payment,
    Product,
    ShoppingList,
    ShoppingListItem,
    ShoppingSession,
    Trolley,
    User,
)
from app.services.cart_engine import get_or_create_bill
from app.services.payment_flow import initiate_exit_checkout, process_razorpay_webhook

router = APIRouter(tags=["commerce"])


# --- Shopping Lists ---
class ListItemIn(BaseModel):
    product_id: Optional[str] = None
    label: str = Field(min_length=1, max_length=160)
    desired_qty: float = Field(default=1.0, gt=0)
    unit_type: str = Field(default="piece", pattern="^(piece|kg)$")


class ListItemPatch(BaseModel):
    checked: Optional[bool] = None
    desired_qty: Optional[float] = Field(default=None, gt=0)
    label: Optional[str] = None


async def _get_or_create_list(db: AsyncSession, customer_id: str) -> ShoppingList:
    lst = (
        await db.execute(select(ShoppingList).where(ShoppingList.customer_id == customer_id))
    ).scalars().first()
    if not lst:
        lst = ShoppingList(customer_id=customer_id, name="My Shopping List")
        db.add(lst)
        await db.flush()
    return lst


async def _serialize_list(db: AsyncSession, lst: ShoppingList) -> dict:
    items = (
        await db.execute(
            select(ShoppingListItem)
            .where(ShoppingListItem.list_id == lst.id)
            .order_by(ShoppingListItem.checked.asc(), ShoppingListItem.created_at.asc())
        )
    ).scalars().all()
    out_items = []
    for i in items:
        prod = await db.get(Product, i.product_id) if i.product_id else None
        out_items.append(
            {
                "id": i.id,
                "product_id": i.product_id,
                "label": i.label,
                "desired_qty": float(i.desired_qty),
                "unit_type": i.unit_type,
                "checked": i.checked,
                "price_paise": prod.price_paise if prod else None,
                "aisle_id": prod.aisle_id if prod else None,
            }
        )
    return {"id": lst.id, "name": lst.name, "items": out_items}


@router.get("/api/shopping-list")
async def get_my_shopping_list(
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    lst = await _get_or_create_list(db, customer.id)
    await db.commit()
    return await _serialize_list(db, lst)


@router.post("/api/shopping-list/items")
async def add_shopping_list_item(
    body: ListItemIn,
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    lst = await _get_or_create_list(db, customer.id)
    item = ShoppingListItem(
        list_id=lst.id,
        product_id=body.product_id or None,
        label=body.label.strip(),
        desired_qty=Decimal(str(body.desired_qty)),
        unit_type=body.unit_type,
    )
    db.add(item)
    await db.commit()
    data = await _serialize_list(db, lst)
    # Notify any trolley paired with this customer
    sess = (
        await db.execute(
            select(ShoppingSession).where(
                ShoppingSession.customer_id == customer.id,
                ShoppingSession.status == "active",
            )
        )
    ).scalars().first()
    if sess:
        t = await db.get(Trolley, sess.trolley_id)
        if t:
            await ws_manager.notify_trolley(t.id, t.code, "shopping_list_updated", data)
    return data


@router.patch("/api/shopping-list/items/{item_id}")
async def update_shopping_list_item(
    item_id: str,
    body: ListItemPatch,
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    item = await db.get(ShoppingListItem, item_id)
    if not item:
        raise HTTPException(status_code=404, detail="List item not found")
    lst = await db.get(ShoppingList, item.list_id)
    if not lst or lst.customer_id != customer.id:
        raise HTTPException(status_code=403, detail="Forbidden")
    if body.checked is not None:
        item.checked = body.checked
    if body.desired_qty is not None:
        item.desired_qty = Decimal(str(body.desired_qty))
    if body.label is not None:
        item.label = body.label.strip()
    await db.commit()
    return await _serialize_list(db, lst)


@router.delete("/api/shopping-list/items/{item_id}")
async def delete_shopping_list_item(
    item_id: str,
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    item = await db.get(ShoppingListItem, item_id)
    if not item:
        raise HTTPException(status_code=404, detail="List item not found")
    lst = await db.get(ShoppingList, item.list_id)
    if not lst or lst.customer_id != customer.id:
        raise HTTPException(status_code=403, detail="Forbidden")
    await db.delete(item)
    await db.commit()
    return await _serialize_list(db, lst)


# --- Saved Payment Methods (Razorpay Tokenization / e-Mandate) ---
class SavePaymentMethodIn(BaseModel):
    method_type: str = Field(pattern="^(card|upi_autopay|emandate)$")
    masked_label: str = Field(min_length=3, max_length=120)
    max_amount_paise: int = Field(default=500000, gt=0)
    razorpay_token_id: Optional[str] = None
    simulate_pre_debit_done: bool = False


@router.get("/api/customer/payment-methods")
async def list_payment_methods(
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    rows = (
        await db.execute(
            select(CustomerPaymentMethod)
            .where(CustomerPaymentMethod.customer_id == customer.id)
            .order_by(CustomerPaymentMethod.is_default.desc(), CustomerPaymentMethod.created_at.desc())
        )
    ).scalars().all()
    return [
        {
            "id": m.id,
            "method_type": m.method_type,
            "masked_label": m.masked_label,
            "razorpay_token_id": m.razorpay_token_id,
            "max_amount_paise": m.max_amount_paise,
            "status": m.status,
            "is_default": m.is_default,
            "rbi_afa_completed_at": m.rbi_afa_completed_at.isoformat() if m.rbi_afa_completed_at else None,
            "last_pre_debit_notified_at": m.last_pre_debit_notified_at.isoformat()
            if m.last_pre_debit_notified_at
            else None,
        }
        for m in rows
    ]


@router.post("/api/customer/payment-methods")
async def save_payment_method(
    body: SavePaymentMethodIn,
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    settings = get_settings()
    existing = (
        await db.execute(
            select(CustomerPaymentMethod).where(CustomerPaymentMethod.customer_id == customer.id)
        )
    ).scalars().all()
    for e in existing:
        e.is_default = False

    if not customer.razorpay_customer_id:
        customer.razorpay_customer_id = f"cust_test_{uuid.uuid4().hex[:12]}"

    now = utcnow()
    pre_debit = (now - timedelta(hours=25)) if (body.simulate_pre_debit_done and settings.is_dev) else None
    pm = CustomerPaymentMethod(
        customer_id=customer.id,
        razorpay_token_id=body.razorpay_token_id or f"tok_test_{uuid.uuid4().hex[:12]}",
        method_type=body.method_type,
        masked_label=body.masked_label.strip(),
        max_amount_paise=body.max_amount_paise,
        status="active",
        rbi_afa_completed_at=now,
        last_pre_debit_notified_at=pre_debit,
        is_default=True,
    )
    db.add(pm)
    await db.commit()
    return {
        "id": pm.id,
        "method_type": pm.method_type,
        "masked_label": pm.masked_label,
        "max_amount_paise": pm.max_amount_paise,
        "status": pm.status,
        "is_default": pm.is_default,
        "rbi_afa_completed_at": pm.rbi_afa_completed_at.isoformat() if pm.rbi_afa_completed_at else None,
        "last_pre_debit_notified_at": pm.last_pre_debit_notified_at.isoformat()
        if pm.last_pre_debit_notified_at
        else None,
    }


@router.post("/api/customer/payment-methods/{pm_id}/simulate-pre-debit")
async def simulate_pre_debit_notice(
    pm_id: str,
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    if not get_settings().is_dev:
        raise HTTPException(status_code=403, detail="Only available in development/test mode")
    pm = await db.get(CustomerPaymentMethod, pm_id)
    if not pm or pm.customer_id != customer.id:
        raise HTTPException(status_code=404, detail="Payment method not found")
    pm.last_pre_debit_notified_at = utcnow() - timedelta(hours=25)
    await db.commit()
    return {"id": pm.id, "last_pre_debit_notified_at": pm.last_pre_debit_notified_at.isoformat()}


@router.delete("/api/customer/payment-methods/{pm_id}")
async def delete_payment_method(
    pm_id: str,
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    pm = await db.get(CustomerPaymentMethod, pm_id)
    if not pm or pm.customer_id != customer.id:
        raise HTTPException(status_code=404, detail="Payment method not found")
    await db.delete(pm)
    await db.commit()
    return {"deleted": True}


# --- Active customer trip ---
@router.get("/api/customer/active-trip")
async def customer_active_trip(
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    sess = (
        await db.execute(
            select(ShoppingSession)
            .where(
                ShoppingSession.customer_id == customer.id,
                ShoppingSession.status.in_(["active", "awaiting_exit", "awaiting_payment"]),
            )
            .order_by(ShoppingSession.started_at.desc())
        )
    ).scalars().first()
    if not sess:
        return {"active": False}
    t = await db.get(Trolley, sess.trolley_id)
    bill = (await db.execute(select(Bill).where(Bill.session_id == sess.id))).scalars().first()
    payment = None
    if bill:
        pay = (
            await db.execute(
                select(Payment).where(Payment.bill_id == bill.id).order_by(Payment.created_at.desc())
            )
        ).scalars().first()
        if pay:
            payment = {
                "id": pay.id,
                "attempt_type": pay.attempt_type,
                "status": pay.status,
                "qr_image_url": pay.qr_image_url,
                "rbi_decision_reason": pay.rbi_decision_reason,
                "amount_paise": pay.amount_paise,
                "razorpay_order_id": pay.razorpay_order_id,
                "razorpay_qr_id": pay.razorpay_qr_id,
            }
    from app.services.cart_engine import serialize_session_state

    return {
        "active": True,
        "trolley_code": t.code if t else "",
        "state": await serialize_session_state(db, sess),
        "latest_payment": payment,
    }


# --- Bills & Receipts ---
async def _serialize_bill_detail(db: AsyncSession, b: Bill) -> dict:
    t = await db.get(Trolley, b.trolley_id)
    c = await db.get(Customer, b.customer_id) if b.customer_id else None
    items = (
        await db.execute(
            select(BillItem)
            .where(BillItem.bill_id == b.id, BillItem.removed_at.is_(None))
            .order_by(BillItem.created_at.asc())
        )
    ).scalars().all()
    pay = (
        await db.execute(
            select(Payment).where(Payment.bill_id == b.id).order_by(Payment.created_at.desc())
        )
    ).scalars().first()
    return {
        "id": b.id,
        "bill_number": b.bill_number,
        "session_id": b.session_id,
        "trolley_code": t.code if t else "",
        "customer_name": c.full_name if c else "Guest",
        "customer_phone": c.phone if c else None,
        "subtotal_paise": b.subtotal_paise,
        "discount_paise": b.discount_paise,
        "taxable_paise": b.taxable_paise,
        "gst_total_paise": b.gst_total_paise,
        "total_paise": b.total_paise,
        "status": b.status,
        "stock_deducted": b.stock_deducted,
        "gst_inclusive": b.gst_inclusive_snapshot,
        "applied_offers": b.applied_offers_json or [],
        "paid_at": b.paid_at.isoformat() if b.paid_at else None,
        "created_at": b.created_at.isoformat(),
        "payment": {
            "id": pay.id,
            "attempt_type": pay.attempt_type,
            "status": pay.status,
            "razorpay_order_id": pay.razorpay_order_id,
            "razorpay_payment_id": pay.razorpay_payment_id,
            "razorpay_qr_id": pay.razorpay_qr_id,
            "rbi_decision_reason": pay.rbi_decision_reason,
            "qr_image_url": pay.qr_image_url,
        }
        if pay
        else None,
        "items": [
            {
                "id": i.id,
                "name": i.product_name_snapshot,
                "barcode": i.barcode_snapshot,
                "unit_type": i.unit_type,
                "quantity": float(i.quantity),
                "measured_weight_g": i.measured_weight_g,
                "unit_price_paise": i.unit_price_paise,
                "discount_paise": i.discount_paise,
                "gst_percent": float(i.gst_percent_snapshot),
                "gst_paise": i.gst_paise,
                "line_total_paise": i.line_total_paise,
                "added_via": i.added_via,
            }
            for i in items
        ],
    }


@router.get("/api/bills")
async def list_bills(
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, le=200),
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Bill).order_by(Bill.created_at.desc()).limit(limit)
    if status:
        stmt = stmt.where(Bill.status == status)
    bills = (await db.execute(stmt)).scalars().all()
    return [await _serialize_bill_detail(db, b) for b in bills]


@router.get("/api/customer/receipts")
async def list_customer_receipts(
    customer: Customer = Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    bills = (
        await db.execute(
            select(Bill)
            .where(Bill.customer_id == customer.id, Bill.status == "paid")
            .order_by(Bill.paid_at.desc())
        )
    ).scalars().all()
    return [await _serialize_bill_detail(db, b) for b in bills]


@router.get("/api/bills/{bill_id}")
async def get_bill(bill_id: str, db: AsyncSession = Depends(get_db)):
    bill = await db.get(Bill, bill_id)
    if not bill:
        raise HTTPException(status_code=404, detail="Bill not found")
    return await _serialize_bill_detail(db, bill)


# --- Exit Lane & Razorpay Webhooks ---
class ExitDetectIn(BaseModel):
    trolley_code: str
    lane_id: str = "EXIT-1"


@router.post("/api/exit/detect")
async def exit_lane_detect(body: ExitDetectIn, db: AsyncSession = Depends(get_db)):
    t = (
        await db.execute(select(Trolley).where(Trolley.code == body.trolley_code.strip().upper()))
    ).scalars().first()
    if not t:
        raise HTTPException(status_code=404, detail="Trolley not found")
    sess = (
        await db.execute(
            select(ShoppingSession)
            .where(
                ShoppingSession.trolley_id == t.id,
                ShoppingSession.status.in_(["active", "awaiting_exit", "awaiting_payment"]),
            )
            .order_by(ShoppingSession.started_at.desc())
        )
    ).scalars().first()
    if not sess:
        raise HTTPException(status_code=404, detail="No active shopping session on this trolley")
    bill = await get_or_create_bill(db, sess, t)
    return await initiate_exit_checkout(db, t, sess, bill)


@router.post("/api/payments/webhook/razorpay")
async def razorpay_webhook(
    request: Request,
    x_razorpay_signature: str = Header(default=""),
    x_razorpay_event_id: Optional[str] = Header(default=None),
    db: AsyncSession = Depends(get_db),
):
    raw_body = await request.body()
    return await process_razorpay_webhook(db, raw_body, x_razorpay_signature, x_razorpay_event_id)


class DevWebhookTriggerIn(BaseModel):
    payment_id: str
    outcome: str = Field(default="captured", pattern="^(captured|failed)$")


@router.post("/api/payments/dev/trigger-signed-webhook")
async def dev_trigger_signed_webhook(body: DevWebhookTriggerIn, db: AsyncSession = Depends(get_db)):
    """DEV/TEST ONLY: constructs a genuine Razorpay webhook payload, signs it with HMAC-SHA256
    using RAZORPAY_WEBHOOK_SECRET, and sends it through the exact same signature verifier!
    """
    settings = get_settings()
    if not settings.is_dev:
        raise HTTPException(status_code=403, detail="Disabled outside development/test mode")

    payment = await db.get(Payment, body.payment_id)
    if not payment:
        raise HTTPException(status_code=404, detail="Payment not found")

    pay_id = payment.razorpay_payment_id or f"pay_wh_{uuid.uuid4().hex[:12]}"
    event_id = f"evt_dev_{uuid.uuid4().hex[:12]}"
    if body.outcome == "captured":
        if payment.attempt_type == "upi_qr" and payment.razorpay_qr_id:
            payload = {
                "event": "qr_code.credited",
                "event_id": event_id,
                "payload": {
                    "payment": {
                        "entity": {
                            "id": pay_id,
                            "order_id": payment.razorpay_order_id,
                            "qr_code_id": payment.razorpay_qr_id,
                            "amount": payment.amount_paise,
                            "status": "captured",
                        }
                    },
                    "qr_code": {
                        "entity": {
                            "id": payment.razorpay_qr_id,
                            "payments_amount_received": payment.amount_paise,
                            "status": "closed",
                        }
                    },
                },
            }
        else:
            payload = {
                "event": "payment.captured",
                "event_id": event_id,
                "payload": {
                    "payment": {
                        "entity": {
                            "id": pay_id,
                            "order_id": payment.razorpay_order_id,
                            "amount": payment.amount_paise,
                            "status": "captured",
                        }
                    }
                },
            }
    else:
        payload = {
            "event": "payment.failed",
            "event_id": event_id,
            "payload": {
                "payment": {
                    "entity": {
                        "id": pay_id,
                        "order_id": payment.razorpay_order_id,
                        "amount": payment.amount_paise,
                        "status": "failed",
                    }
                }
            },
        }

    raw_bytes = json.dumps(payload).encode("utf-8")
    sig = hmac.new(settings.razorpay_webhook_secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest()
    return await process_razorpay_webhook(db, raw_bytes, sig, event_id)
