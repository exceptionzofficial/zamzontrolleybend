import csv
import io
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import get_current_staff, utcnow, verify_staff_pin_any
from app.core.ws import ws_manager
from app.models.models import (
    Alert,
    Bill,
    BillItem,
    Payment,
    Product,
    ShoppingSession,
    StoreSetting,
    Trolley,
    User,
)
from app.services.audit import log_audit
from app.services.cart_engine import serialize_session_state
from app.services.payment_flow import get_gst_inclusive, get_rbi_policy_config

router = APIRouter(tags=["admin_ops"])

BLOCKING_ALERT_TYPES = {"unscanned_item", "weight_mismatch", "camera_mismatch", "unknown_barcode"}


class ClearAlertIn(BaseModel):
    pin: str = Field(min_length=4, max_length=8)


class SettingsUpdateIn(BaseModel):
    gst_inclusive: Optional[bool] = None
    require_weight_sensor: Optional[bool] = None
    afa_threshold_paise: Optional[int] = Field(default=None, gt=0)
    pre_debit_hours: Optional[int] = Field(default=None, ge=0, le=72)
    allow_instant_exemption: Optional[bool] = None


@router.get("/api/alerts")
async def list_alerts(
    status: Optional[str] = Query(default=None),
    trolley_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, le=300),
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Alert).order_by(Alert.created_at.desc()).limit(limit)
    if status:
        stmt = stmt.where(Alert.status == status)
    if trolley_id:
        stmt = stmt.where(Alert.trolley_id == trolley_id)
    rows = (await db.execute(stmt)).scalars().all()
    out = []
    for a in rows:
        t = await db.get(Trolley, a.trolley_id)
        clr_user = await db.get(User, a.cleared_by_user_id) if a.cleared_by_user_id else None
        out.append(
            {
                "id": a.id,
                "trolley_id": a.trolley_id,
                "trolley_code": t.code if t else "",
                "session_id": a.session_id,
                "alert_type": a.alert_type,
                "severity": a.severity,
                "message": a.message,
                "details": a.details_json,
                "status": a.status,
                "cleared_by_name": clr_user.full_name if clr_user else None,
                "cleared_at": a.cleared_at.isoformat() if a.cleared_at else None,
                "created_at": a.created_at.isoformat(),
            }
        )
    return out


@router.post("/api/alerts/{alert_id}/clear")
async def clear_alert_with_pin(
    alert_id: str,
    body: ClearAlertIn,
    db: AsyncSession = Depends(get_db),
):
    """Clears an alert using a valid staff PIN (accessible from Admin OR Trolley touchscreen)."""
    alert = await db.get(Alert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    staff = await verify_staff_pin_any(body.pin, db, scope=f"alert:{alert.trolley_id}")
    if alert.status == "cleared":
        return {"cleared": True, "already_cleared": True, "alert_id": alert.id}

    alert.status = "cleared"
    alert.cleared_by_user_id = staff.id
    alert.cleared_at = utcnow()

    # Unblock session if no other open blocking alerts remain
    if alert.session_id:
        remaining = (
            await db.execute(
                select(Alert).where(
                    Alert.session_id == alert.session_id,
                    Alert.status == "open",
                    Alert.id != alert.id,
                    Alert.alert_type.in_(list(BLOCKING_ALERT_TYPES)),
                )
            )
        ).scalars().all()
        session = await db.get(ShoppingSession, alert.session_id)
        if session and not remaining:
            session.payment_blocked = False
            session.block_reason = None
            await db.flush()
            t = await db.get(Trolley, session.trolley_id)
            if t:
                await ws_manager.notify_trolley(
                    t.id, t.code, "session_updated", await serialize_session_state(db, session)
                )

    await log_audit(
        db,
        "staff",
        staff.id,
        "alert_cleared_pin",
        "alert",
        alert.id,
        {"alert_type": alert.alert_type, "trolley_id": alert.trolley_id},
    )
    await db.commit()
    await ws_manager.notify_admin("alert_cleared", {"alert_id": alert.id, "cleared_by": staff.full_name})
    return {"cleared": True, "alert_id": alert.id, "cleared_by": staff.full_name}


@router.get("/api/reports/summary")
async def sales_summary(
    days: int = Query(default=30, ge=1, le=365),
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    since = utcnow() - timedelta(days=days)
    all_paid = (
        await db.execute(select(Bill).where(Bill.status == "paid").order_by(Bill.paid_at.asc()))
    ).scalars().all()
    paid_bills = []
    for b in all_paid:
        ts = b.paid_at or b.created_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if ts >= since:
            paid_bills.append(b)

    revenue_paise = sum(b.total_paise for b in paid_bills)
    gst_paise = sum(b.gst_total_paise for b in paid_bills)
    discount_paise = sum(b.discount_paise for b in paid_bills)
    bill_count = len(paid_bills)
    avg_basket_paise = revenue_paise // bill_count if bill_count else 0

    daily_map: dict[str, dict] = defaultdict(lambda: {"date": "", "revenue_paise": 0, "gst_paise": 0, "bills": 0})
    top_map: dict[str, dict] = defaultdict(lambda: {"name": "", "qty": 0.0, "revenue_paise": 0})
    gst_slab_map: dict[str, int] = defaultdict(int)

    for b in paid_bills:
        ts = (b.paid_at or b.created_at).strftime("%Y-%m-%d")
        d = daily_map[ts]
        d["date"] = ts
        d["revenue_paise"] += b.total_paise
        d["gst_paise"] += b.gst_total_paise
        d["bills"] += 1

        items = (
            await db.execute(select(BillItem).where(BillItem.bill_id == b.id, BillItem.removed_at.is_(None)))
        ).scalars().all()
        for it in items:
            tp = top_map[it.product_id]
            tp["name"] = it.product_name_snapshot
            tp["qty"] = round(tp["qty"] + float(it.quantity), 3)
            tp["revenue_paise"] += it.line_total_paise
            slab = f"{float(it.gst_percent_snapshot):g}%"
            gst_slab_map[slab] += it.gst_paise

    # Payment split
    pay_rows = (
        await db.execute(select(Payment).where(Payment.status == "captured"))
    ).scalars().all()
    pay_split = defaultdict(int)
    for p in pay_rows:
        pay_split[p.attempt_type] += p.amount_paise

    # Inventory & fleet quick counts
    products = (await db.execute(select(Product).where(Product.is_active.is_(True)))).scalars().all()
    low_stock_count = sum(1 for p in products if float(p.stock_qty) <= float(p.low_stock_threshold))
    open_alerts = len((await db.execute(select(Alert.id).where(Alert.status == "open"))).all())
    trolleys = (await db.execute(select(Trolley))).scalars().all()
    online_trolleys = sum(1 for t in trolleys if t.is_online)

    return {
        "days": days,
        "revenue_paise": revenue_paise,
        "gst_paise": gst_paise,
        "discount_paise": discount_paise,
        "bill_count": bill_count,
        "avg_basket_paise": avg_basket_paise,
        "low_stock_count": low_stock_count,
        "total_products": len(products),
        "open_alerts_count": open_alerts,
        "trolleys_total": len(trolleys),
        "trolleys_online": online_trolleys,
        "daily": sorted(daily_map.values(), key=lambda x: x["date"]),
        "top_products": sorted(top_map.values(), key=lambda x: x["revenue_paise"], reverse=True)[:8],
        "gst_by_slab": [{"slab": k, "gst_paise": v} for k, v in sorted(gst_slab_map.items())],
        "payment_split": [{"method": k, "amount_paise": v} for k, v in pay_split.items()],
    }


@router.get("/api/reports/sales.csv")
async def export_sales_csv(
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    bills = (
        await db.execute(select(Bill).where(Bill.status == "paid").order_by(Bill.paid_at.desc()))
    ).scalars().all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["Bill Number", "Paid At (UTC)", "Subtotal (INR)", "Discount (INR)", "Taxable (INR)", "GST (INR)", "Total (INR)"]
    )
    for b in bills:
        writer.writerow(
            [
                b.bill_number,
                (b.paid_at or b.created_at).isoformat(),
                f"{b.subtotal_paise / 100:.2f}",
                f"{b.discount_paise / 100:.2f}",
                f"{b.taxable_paise / 100:.2f}",
                f"{b.gst_total_paise / 100:.2f}",
                f"{b.total_paise / 100:.2f}",
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=zmazon_trolle_sales.csv"},
    )


@router.get("/api/settings")
async def get_store_settings(db: AsyncSession = Depends(get_db)):
    s = get_settings()
    rbi = await get_rbi_policy_config(db)
    gst_inc = await get_gst_inclusive(db)
    cfg_row = await db.get(StoreSetting, "store_config")
    req_weight = (
        bool(cfg_row.value_json.get("require_weight_sensor", s.require_weight_sensor))
        if (cfg_row and isinstance(cfg_row.value_json, dict))
        else s.require_weight_sensor
    )
    return {
        "app_name": s.app_name,
        "store_width_m": s.store_width_m,
        "store_height_m": s.store_height_m,
        "gst_inclusive": gst_inc,
        "require_weight_sensor": req_weight,
        "scan_timeout_seconds": s.scan_timeout_seconds,
        "vision_backend": s.vision_backend,
        "vision_match_threshold": s.vision_match_threshold,
        "razorpay_mode": s.razorpay_mode,
        "razorpay_live_keys_configured": s.has_live_razorpay_keys,
        "rbi_policy": rbi,
    }


@router.put("/api/settings")
async def update_store_settings(
    body: SettingsUpdateIn,
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    if body.gst_inclusive is not None or body.require_weight_sensor is not None:
        row = await db.get(StoreSetting, "store_config")
        val = dict(row.value_json) if (row and isinstance(row.value_json, dict)) else {}
        if body.gst_inclusive is not None:
            val["gst_inclusive"] = body.gst_inclusive
        if body.require_weight_sensor is not None:
            val["require_weight_sensor"] = body.require_weight_sensor
        if row:
            row.value_json = val
        else:
            db.add(StoreSetting(key="store_config", value_json=val))

    if (
        body.afa_threshold_paise is not None
        or body.pre_debit_hours is not None
        or body.allow_instant_exemption is not None
    ):
        current = await get_rbi_policy_config(db)
        if body.afa_threshold_paise is not None:
            current["afa_threshold_paise"] = body.afa_threshold_paise
        if body.pre_debit_hours is not None:
            current["pre_debit_hours"] = body.pre_debit_hours
        if body.allow_instant_exemption is not None:
            current["allow_instant_exemption"] = body.allow_instant_exemption
        row = await db.get(StoreSetting, "rbi_policy")
        if row:
            row.value_json = current
        else:
            db.add(StoreSetting(key="rbi_policy", value_json=current))

    await log_audit(db, "staff", user.id, "settings_updated", "store_settings", "global", body.model_dump(exclude_none=True))
    await db.commit()
    return await get_store_settings(db)
