"""Persistent cart verification engine mirroring edge/app/state_machine.py rules."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import utcnow
from app.core.ws import ws_manager
from app.models.models import (
    Alert,
    Bill,
    BillItem,
    Product,
    ProductPhoto,
    ShoppingList,
    ShoppingListItem,
    ShoppingSession,
    StoreSetting,
    Trolley,
    TrolleyEvent,
)
from app.services.billing import recompute_bill
from app.services.payment_flow import get_gst_inclusive
from app.services.vision import get_embedding_backend, rank_product_matches, unpack_embedding


async def get_require_weight_sensor(db: AsyncSession) -> bool:
    row = await db.get(StoreSetting, "store_config")
    if row and isinstance(row.value_json, dict) and "require_weight_sensor" in row.value_json:
        return bool(row.value_json["require_weight_sensor"])
    return get_settings().require_weight_sensor


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


async def get_or_create_bill(db: AsyncSession, session: ShoppingSession, trolley: Trolley) -> Bill:
    existing = (
        await db.execute(select(Bill).where(Bill.session_id == session.id))
    ).scalars().first()
    if existing:
        return existing
    stamp = utcnow().strftime("%Y%m%d")
    bill_no = f"ZT-{stamp}-{uuid.uuid4().hex[:6].upper()}"
    bill = Bill(
        bill_number=bill_no,
        session_id=session.id,
        trolley_id=trolley.id,
        customer_id=session.customer_id,
        status="open",
    )
    db.add(bill)
    await db.flush()
    return bill


async def serialize_session_state(db: AsyncSession, session: ShoppingSession) -> Dict[str, Any]:
    """Full live state snapshot pushed to Trolley, Customer Mobile & Admin."""
    trolley = await db.get(Trolley, session.trolley_id)
    bill = (
        await db.execute(select(Bill).where(Bill.session_id == session.id))
    ).scalars().first()

    items_out: List[Dict[str, Any]] = []
    if bill:
        rows = (
            await db.execute(
                select(BillItem)
                .where(BillItem.bill_id == bill.id, BillItem.removed_at.is_(None))
                .order_by(BillItem.created_at.asc())
            )
        ).scalars().all()
        for r in rows:
            prod = await db.get(Product, r.product_id)
            photo = (
                await db.execute(
                    select(ProductPhoto)
                    .where(ProductPhoto.product_id == r.product_id)
                    .order_by(ProductPhoto.is_primary.desc())
                )
            ).scalars().first()
            items_out.append(
                {
                    "id": r.id,
                    "product_id": r.product_id,
                    "name": r.product_name_snapshot,
                    "barcode": r.barcode_snapshot,
                    "unit_type": r.unit_type,
                    "quantity": float(r.quantity),
                    "measured_weight_g": r.measured_weight_g,
                    "unit_price_paise": r.unit_price_paise,
                    "discount_paise": r.discount_paise,
                    "gst_percent": float(r.gst_percent_snapshot),
                    "gst_paise": r.gst_paise,
                    "line_total_paise": r.line_total_paise,
                    "added_via": r.added_via,
                    "image_url": photo.image_url if photo else None,
                    "aisle_id": prod.aisle_id if prod else None,
                }
            )

    alerts = (
        await db.execute(
            select(Alert)
            .where(Alert.session_id == session.id, Alert.status == "open")
            .order_by(Alert.created_at.desc())
        )
    ).scalars().all()

    return {
        "session_id": session.id,
        "trolley_id": session.trolley_id,
        "trolley_code": trolley.code if trolley else "",
        "customer_id": session.customer_id,
        "status": session.status,
        "payment_blocked": session.payment_blocked,
        "block_reason": session.block_reason,
        "expected_weight_g": session.expected_weight_g,
        "measured_weight_g": session.measured_weight_g,
        "pending_scan": session.pending_scan_json,
        "pending_removal": session.pending_removal_json,
        "pending_produce": session.pending_produce_json,
        "bill": {
            "id": bill.id,
            "bill_number": bill.bill_number,
            "status": bill.status,
            "subtotal_paise": bill.subtotal_paise,
            "discount_paise": bill.discount_paise,
            "taxable_paise": bill.taxable_paise,
            "gst_total_paise": bill.gst_total_paise,
            "total_paise": bill.total_paise,
            "gst_inclusive": bill.gst_inclusive_snapshot,
            "applied_offers": bill.applied_offers_json or [],
            "stock_deducted": bill.stock_deducted,
            "items": items_out,
        }
        if bill
        else None,
        "open_alerts": [
            {
                "id": a.id,
                "alert_type": a.alert_type,
                "severity": a.severity,
                "message": a.message,
                "status": a.status,
                "created_at": a.created_at.isoformat(),
            }
            for a in alerts
        ],
    }


async def _check_off_shopping_list(db: AsyncSession, customer_id: Optional[str], product: Product) -> None:
    if not customer_id:
        return
    lists = (
        await db.execute(select(ShoppingList).where(ShoppingList.customer_id == customer_id))
    ).scalars().all()
    if not lists:
        return
    list_ids = [lst.id for lst in lists]
    items = (
        await db.execute(
            select(ShoppingListItem).where(
                ShoppingListItem.list_id.in_(list_ids),
                ShoppingListItem.checked.is_(False),
            )
        )
    ).scalars().all()
    name_lower = product.name.lower()
    for item in items:
        if item.product_id == product.id or item.label.lower() in name_lower or name_lower in item.label.lower():
            item.checked = True


async def _create_alert(
    db: AsyncSession,
    trolley: Trolley,
    session: ShoppingSession,
    alert_type: str,
    severity: str,
    message: str,
    details: Dict[str, Any],
) -> Alert:
    alert = Alert(
        trolley_id=trolley.id,
        session_id=session.id,
        alert_type=alert_type,
        severity=severity,
        message=message,
        details_json=details,
        status="open",
    )
    db.add(alert)
    await db.flush()
    await ws_manager.notify_admin(
        "alert_created",
        {
            "alert_id": alert.id,
            "trolley_code": trolley.code,
            "alert_type": alert_type,
            "severity": severity,
            "message": message,
        },
    )
    return alert


async def _record_event(
    db: AsyncSession,
    trolley: Trolley,
    session: ShoppingSession,
    event_type: str,
    payload: Dict[str, Any],
    client_event_uuid: Optional[str] = None,
) -> bool:
    ev_uuid = client_event_uuid or str(uuid.uuid4())
    existing = (
        await db.execute(select(TrolleyEvent).where(TrolleyEvent.client_event_uuid == ev_uuid))
    ).scalars().first()
    if existing:
        return False
    db.add(
        TrolleyEvent(
            client_event_uuid=ev_uuid,
            trolley_id=trolley.id,
            session_id=session.id,
            event_type=event_type,
            payload_json=payload,
            occurred_at=utcnow(),
            synced_at=utcnow(),
        )
    )
    return True


async def expire_pending_scan_if_needed(db: AsyncSession, session: ShoppingSession, now: Optional[datetime] = None) -> bool:
    """Cancel pending scan if > 10 seconds have passed without placement."""
    pending = session.pending_scan_json
    if not pending:
        return False
    current = now or utcnow()
    expires_at = _parse_iso(pending.get("expires_at"))
    if expires_at and current >= expires_at:
        session.pending_scan_json = None
        trolley = await db.get(Trolley, session.trolley_id)
        if trolley:
            await _record_event(
                db,
                trolley,
                session,
                "scan_timeout_cancelled",
                {"barcode": pending.get("barcode"), "product_name": pending.get("product_name")},
            )
        await db.flush()
        return True
    return False


async def handle_barcode_scan(
    db: AsyncSession,
    session: ShoppingSession,
    barcode: str,
    client_event_uuid: Optional[str] = None,
) -> Dict[str, Any]:
    trolley = await db.get(Trolley, session.trolley_id)
    assert trolley is not None
    await expire_pending_scan_if_needed(db, session)

    recorded = await _record_event(
        db, trolley, session, "barcode_scanned", {"barcode": barcode}, client_event_uuid
    )
    if not recorded:
        return {"status": "duplicate_ignored", "state": await serialize_session_state(db, session)}

    product = (
        await db.execute(select(Product).where(Product.barcode == barcode.strip(), Product.is_active.is_(True)))
    ).scalars().first()
    if not product:
        msg = f"Unknown barcode ({barcode}). Please call a staff member for assistance."
        await _create_alert(db, trolley, session, "unknown_barcode", "warning", msg, {"barcode": barcode})
        await db.commit()
        state = await serialize_session_state(db, session)
        await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
        return {"status": "unknown_barcode", "message": msg, "state": state}

    timeout_s = get_settings().scan_timeout_seconds
    now = utcnow()
    expires_at = now + timedelta(seconds=timeout_s)
    session.pending_scan_json = {
        "product_id": product.id,
        "barcode": product.barcode,
        "product_name": product.name,
        "expected_weight_g": product.weight_grams or 0,
        "tolerance_g": product.weight_tolerance_g,
        "scanned_at": now.isoformat(),
        "expires_at": expires_at.isoformat(),
        "timeout_seconds": timeout_s,
    }
    await db.commit()
    state = await serialize_session_state(db, session)
    await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
    return {
        "status": "scan_pending",
        "message": f"Place {product.name} inside the trolley within {timeout_s} seconds.",
        "state": state,
    }


async def match_camera_candidates(
    db: AsyncSession,
    image_bytes: Optional[bytes] = None,
    camera_label_product_id: Optional[str] = None,
    camera_confidence: Optional[float] = None,
    produce_only: bool = False,
) -> List[Dict[str, Any]]:
    """Run vision matching via real embedding cosine search or simulator candidate injection."""
    if camera_label_product_id:
        prod = await db.get(Product, camera_label_product_id)
        if prod and prod.is_active:
            conf = float(camera_confidence if camera_confidence is not None else 0.94)
            results = [{"product_id": prod.id, "name": prod.name, "score": round(conf, 4), "is_produce": prod.is_produce}]
            if produce_only:
                others = (
                    await db.execute(
                        select(Product)
                        .where(Product.is_produce.is_(True), Product.is_active.is_(True), Product.id != prod.id)
                        .limit(2)
                    )
                ).scalars().all()
                for idx, o in enumerate(others):
                    results.append(
                        {"product_id": o.id, "name": o.name, "score": round(max(0.35, conf - 0.22 - idx * 0.12), 4), "is_produce": True}
                    )
            return results
        return []

    if image_bytes:
        backend = get_embedding_backend()
        q_emb = backend.embed_image_bytes(image_bytes)
        photos_q = select(ProductPhoto.product_id, ProductPhoto.id, ProductPhoto.embedding_blob, Product.name, Product.is_produce).join(
            Product, ProductPhoto.product_id == Product.id
        ).where(Product.is_active.is_(True), ProductPhoto.embedding_blob.is_not(None))
        if produce_only:
            photos_q = photos_q.where(Product.is_produce.is_(True))
        rows = (await db.execute(photos_q)).all()
        gallery = [(r[0], r[1], r[2]) for r in rows]
        meta = {r[0]: (r[3], r[4]) for r in rows}
        matches = rank_product_matches(q_emb, gallery, top_k=get_settings().vision_top_k)
        return [
            {"product_id": m.product_id, "name": meta[m.product_id][0], "score": m.score, "is_produce": meta[m.product_id][1]}
            for m in matches
        ]
    return []


async def handle_basket_event(
    db: AsyncSession,
    session: ShoppingSession,
    weight_delta_g: int,
    direction: str,  # "in" | "out"
    image_bytes: Optional[bytes] = None,
    camera_product_id: Optional[str] = None,
    camera_confidence: Optional[float] = None,
    client_event_uuid: Optional[str] = None,
) -> Dict[str, Any]:
    """Unified basket sensor handler (scale delta + camera direction & match)."""
    trolley = await db.get(Trolley, session.trolley_id)
    assert trolley is not None
    settings = get_settings()
    await expire_pending_scan_if_needed(db, session)

    ev_ok = await _record_event(
        db,
        trolley,
        session,
        f"basket_{direction}",
        {
            "weight_delta_g": weight_delta_g,
            "direction": direction,
            "camera_product_id": camera_product_id,
            "camera_confidence": camera_confidence,
        },
        client_event_uuid,
    )
    if not ev_ok:
        return {"status": "duplicate_ignored", "state": await serialize_session_state(db, session)}

    bill = await get_or_create_bill(db, session, trolley)
    session.measured_weight_g = max(0, session.measured_weight_g + weight_delta_g)

    # --- CASE A: ITEM REMOVED (direction == out or negative delta) ---
    if direction == "out" or weight_delta_g < -10:
        removed_g = abs(weight_delta_g)
        active_items = (
            await db.execute(
                select(BillItem).where(BillItem.bill_id == bill.id, BillItem.removed_at.is_(None))
            )
        ).scalars().all()
        candidates = await match_camera_candidates(
            db, image_bytes=image_bytes, camera_label_product_id=camera_product_id, camera_confidence=camera_confidence
        )
        top_pid = candidates[0]["product_id"] if candidates else None
        matched_item: Optional[BillItem] = None
        if top_pid:
            matched_item = next((i for i in active_items if i.product_id == top_pid), None)
        if not matched_item and active_items:
            # Nearest weight match fallback
            matched_item = min(active_items, key=lambda i: abs((i.measured_weight_g or 0) - removed_g))

        if matched_item:
            session.pending_removal_json = {
                "bill_item_id": matched_item.id,
                "product_id": matched_item.product_id,
                "product_name": matched_item.product_name_snapshot,
                "measured_weight_g": matched_item.measured_weight_g,
                "removed_weight_g": removed_g,
                "confidence": candidates[0]["score"] if candidates else 0.6,
            }
            msg = f"Did you remove {matched_item.product_name_snapshot}? Please confirm."
            status_code = "removal_confirm_required"
        else:
            msg = "Item removed from trolley, no matching bill item found."
            status_code = "removal_no_match"

        await db.commit()
        state = await serialize_session_state(db, session)
        await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
        return {"status": status_code, "message": msg, "state": state}

    # --- CASE B: ITEM PLACED WITH PENDING SCAN ---
    pending = session.pending_scan_json
    if pending:
        product = await db.get(Product, pending["product_id"])
        expected_g = int(pending.get("expected_weight_g") or 0)
        tol_g = int(pending.get("tolerance_g") or settings.default_weight_tolerance_g)
        require_weight = await get_require_weight_sensor(db)
        if not require_weight and weight_delta_g == 0:
            # Option 1 camera-first mode (no load cell attached yet): record expected weight
            weight_ok = True
            effective_weight_g = expected_g
        else:
            weight_ok = expected_g == 0 or abs(weight_delta_g - expected_g) <= tol_g
            effective_weight_g = weight_delta_g

        candidates = await match_camera_candidates(
            db, image_bytes=image_bytes, camera_label_product_id=camera_product_id, camera_confidence=camera_confidence
        )
        cam_ok = False
        top_score = 0.0
        top_name = "unknown item"
        if candidates:
            top = candidates[0]
            top_score = top["score"]
            top_name = top["name"]
            if top["product_id"] == pending["product_id"] and top_score >= settings.vision_match_threshold:
                cam_ok = True
        elif image_bytes is None and camera_product_id is None:
            cam_ok = False

        if product and weight_ok and cam_ok:
            qty = Decimal("1.000") if product.unit_type == "piece" else (Decimal(effective_weight_g) / Decimal("1000")).quantize(Decimal("0.001"))
            item = BillItem(
                bill_id=bill.id,
                product_id=product.id,
                product_name_snapshot=product.name,
                barcode_snapshot=product.barcode,
                unit_type=product.unit_type,
                quantity=qty,
                measured_weight_g=effective_weight_g,
                unit_price_paise=product.price_paise,
                gst_percent_snapshot=product.gst_percent,
                added_via="scan_verified",
                client_item_uuid=client_event_uuid or str(uuid.uuid4()),
            )
            db.add(item)
            await db.flush()
            session.pending_scan_json = None
            session.expected_weight_g += effective_weight_g
            if not require_weight and weight_delta_g == 0:
                session.measured_weight_g += effective_weight_g
            await _check_off_shopping_list(db, session.customer_id, product)
            gst_inc = await get_gst_inclusive(db)
            await recompute_bill(db, bill, gst_inclusive=gst_inc)
            await db.commit()
            state = await serialize_session_state(db, session)
            await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
            if session.customer_id:
                await ws_manager.notify_customer(session.customer_id, "session_updated", state)
            return {"status": "item_added", "message": f"Added {product.name} to your bill.", "state": state}

        # Mismatch: either wrong weight or wrong product seen by camera!
        session.pending_scan_json = None
        reasons = []
        alert_type = "weight_mismatch"
        if not weight_ok:
            reasons.append(f"expected {expected_g}g (±{tol_g}g) but measured {weight_delta_g}g")
        if not cam_ok:
            alert_type = "camera_mismatch" if weight_ok else "weight_mismatch"
            reasons.append(f"camera detected '{top_name}' ({int(top_score * 100)}% match) instead of '{pending['product_name']}'")
        reason_text = f"Mismatch for {pending['product_name']}: " + "; ".join(reasons) + ". Please remove item or call staff."
        session.payment_blocked = True
        session.block_reason = reason_text
        await _create_alert(
            db,
            trolley,
            session,
            alert_type,
            "critical",
            reason_text,
            {
                "expected_product_id": pending["product_id"],
                "expected_weight_g": expected_g,
                "measured_weight_g": weight_delta_g,
                "camera_top_match": candidates[0] if candidates else None,
            },
        )
        await db.commit()
        state = await serialize_session_state(db, session)
        await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
        return {"status": "mismatch_blocked", "message": reason_text, "state": state}

    # --- CASE C: PLACED WITHOUT SCANNING (CHECK LOOSE PRODUCE FIRST!) ---
    candidates = await match_camera_candidates(
        db,
        image_bytes=image_bytes,
        camera_label_product_id=camera_product_id,
        camera_confidence=camera_confidence,
        produce_only=True,
    )
    if candidates and candidates[0]["score"] >= 0.65 and weight_delta_g >= 50:
        session.pending_produce_json = {
            "weight_g": weight_delta_g,
            "suggestions": candidates[:3],
            "detected_at": utcnow().isoformat(),
        }
        await db.commit()
        state = await serialize_session_state(db, session)
        await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
        return {
            "status": "produce_confirm_required",
            "message": "Confirm the fruit or vegetable you placed to calculate price by weight.",
            "state": state,
        }

    # Otherwise: unscanned packaged item -> block payment & alert!
    msg = f"Unscanned item placed ({weight_delta_g}g). Please remove and scan its barcode before paying."
    session.payment_blocked = True
    session.block_reason = msg
    await _create_alert(
        db,
        trolley,
        session,
        "unscanned_item",
        "critical",
        msg,
        {"weight_delta_g": weight_delta_g},
    )
    await db.commit()
    state = await serialize_session_state(db, session)
    await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
    return {"status": "unscanned_blocked", "message": msg, "state": state}


async def confirm_produce_item(
    db: AsyncSession,
    session: ShoppingSession,
    product_id: str,
) -> Dict[str, Any]:
    pending = session.pending_produce_json
    if not pending:
        return {"status": "no_pending_produce", "state": await serialize_session_state(db, session)}

    product = await db.get(Product, product_id)
    if not product or not product.is_active:
        return {"status": "invalid_product", "state": await serialize_session_state(db, session)}

    trolley = await db.get(Trolley, session.trolley_id)
    assert trolley is not None
    bill = await get_or_create_bill(db, session, trolley)
    weight_g = int(pending["weight_g"])
    qty_kg = (Decimal(weight_g) / Decimal("1000")).quantize(Decimal("0.001"))

    item = BillItem(
        bill_id=bill.id,
        product_id=product.id,
        product_name_snapshot=product.name,
        barcode_snapshot=product.barcode,
        unit_type="kg",
        quantity=qty_kg,
        measured_weight_g=weight_g,
        unit_price_paise=product.price_paise,
        gst_percent_snapshot=product.gst_percent,
        added_via="produce_confirmed",
        client_item_uuid=str(uuid.uuid4()),
    )
    db.add(item)
    await db.flush()
    session.pending_produce_json = None
    session.expected_weight_g += weight_g
    await _check_off_shopping_list(db, session.customer_id, product)
    gst_inc = await get_gst_inclusive(db)
    await recompute_bill(db, bill, gst_inclusive=gst_inc)
    await db.commit()
    state = await serialize_session_state(db, session)
    await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
    if session.customer_id:
        await ws_manager.notify_customer(session.customer_id, "session_updated", state)
    return {"status": "produce_added", "message": f"Added {qty_kg} kg {product.name}.", "state": state}


async def confirm_item_removal(
    db: AsyncSession,
    session: ShoppingSession,
    bill_item_id: Optional[str] = None,
    confirm: bool = True,
) -> Dict[str, Any]:
    pending = session.pending_removal_json
    target_id = bill_item_id or (pending.get("bill_item_id") if pending else None)
    trolley = await db.get(Trolley, session.trolley_id)
    assert trolley is not None

    if not confirm or not target_id:
        session.pending_removal_json = None
        await db.commit()
        state = await serialize_session_state(db, session)
        await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
        return {"status": "removal_cancelled", "state": state}

    item = await db.get(BillItem, target_id)
    bill = await db.get(Bill, item.bill_id) if item else None
    if not item or not bill or item.removed_at is not None:
        session.pending_removal_json = None
        await db.commit()
        return {"status": "item_not_found", "state": await serialize_session_state(db, session)}

    item.removed_at = utcnow()
    session.pending_removal_json = None
    session.expected_weight_g = max(0, session.expected_weight_g - item.measured_weight_g)
    gst_inc = await get_gst_inclusive(db)
    await recompute_bill(db, bill, gst_inclusive=gst_inc)
    await db.commit()
    state = await serialize_session_state(db, session)
    await ws_manager.notify_trolley(trolley.id, trolley.code, "session_updated", state)
    if session.customer_id:
        await ws_manager.notify_customer(session.customer_id, "session_updated", state)
    return {"status": "item_removed", "message": f"Removed {item.product_name_snapshot}.", "state": state}
