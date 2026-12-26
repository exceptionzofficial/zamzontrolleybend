import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import (
    get_current_customer,
    get_current_staff,
    sign_qr_payload,
    utcnow,
    verify_qr_payload,
)
from app.core.ws import ws_manager
from app.models.models import (
    Alert,
    BLEBeacon,
    ShoppingList,
    ShoppingListItem,
    ShoppingSession,
    Trolley,
    TrolleyEvent,
    User,
)
from app.services.cart_engine import (
    confirm_item_removal,
    confirm_produce_item,
    expire_pending_scan_if_needed,
    get_or_create_bill,
    handle_barcode_scan,
    handle_basket_event,
    serialize_session_state,
)
from app.services.localization import BeaconReading, estimate_position

router = APIRouter(tags=["trolleys"])


class TrolleyCreateIn(BaseModel):
    code: str
    battery_pct: int = Field(default=100, ge=0, le=100)


class BeaconSampleIn(BaseModel):
    uuid: str
    major: int = 1
    minor: int
    rssi_dbm: float


class HeartbeatIn(BaseModel):
    battery_pct: int = Field(ge=0, le=100)
    is_online: bool = True
    pending_sync_count: int = Field(default=0, ge=0)
    firmware_version: Optional[str] = None
    beacon_samples: Optional[List[BeaconSampleIn]] = None
    pos_x: Optional[float] = None
    pos_y: Optional[float] = None


class PairRequest(BaseModel):
    qr_payload: Optional[str] = None
    trolley_code: Optional[str] = None


class ScanIn(BaseModel):
    barcode: str
    client_event_uuid: Optional[str] = None


class ConfirmProduceIn(BaseModel):
    product_id: str


class ConfirmRemovalIn(BaseModel):
    bill_item_id: Optional[str] = None
    confirm: bool = True


class OfflineEventItem(BaseModel):
    client_event_uuid: str
    seq_no: int = 0
    event_type: str  # barcode_scan | basket_in | basket_out | produce_confirm | removal_confirm
    payload: Dict[str, Any] = Field(default_factory=dict)


class OfflineSyncBatch(BaseModel):
    session_id: Optional[str] = None
    events: List[OfflineEventItem]


async def _find_trolley(db: AsyncSession, trolley_key: str) -> Trolley:
    t = await db.get(Trolley, trolley_key)
    if not t:
        t = (await db.execute(select(Trolley).where(Trolley.code == trolley_key.upper()))).scalars().first()
    if not t:
        raise HTTPException(status_code=404, detail="Trolley not found")
    return t


async def _active_session_for_trolley(db: AsyncSession, trolley_id: str) -> Optional[ShoppingSession]:
    return (
        await db.execute(
            select(ShoppingSession)
            .where(
                ShoppingSession.trolley_id == trolley_id,
                ShoppingSession.status.in_(["active", "awaiting_exit", "awaiting_payment"]),
            )
            .order_by(ShoppingSession.started_at.desc())
        )
    ).scalars().first()


@router.get("/api/trolleys")
async def list_trolleys(db: AsyncSession = Depends(get_db)):
    trolleys = (await db.execute(select(Trolley).order_by(Trolley.code))).scalars().all()
    out = []
    for t in trolleys:
        sess = await _active_session_for_trolley(db, t.id)
        open_alert_count = len(
            (
                await db.execute(
                    select(Alert.id).where(Alert.trolley_id == t.id, Alert.status == "open")
                )
            ).all()
        )
        out.append(
            {
                "id": t.id,
                "code": t.code,
                "qr_payload": sign_qr_payload(t.code, t.qr_secret),
                "status": t.status,
                "battery_pct": t.battery_pct,
                "is_online": t.is_online,
                "pending_sync_count": t.pending_sync_count,
                "pos_x": t.pos_x,
                "pos_y": t.pos_y,
                "firmware_version": t.firmware_version,
                "last_seen_at": t.last_seen_at.isoformat() if t.last_seen_at else None,
                "active_session_id": sess.id if sess else None,
                "payment_blocked": sess.payment_blocked if sess else False,
                "open_alerts": open_alert_count,
            }
        )
    return out


@router.post("/api/trolleys")
async def create_trolley(body: TrolleyCreateIn, user: User = Depends(get_current_staff), db: AsyncSession = Depends(get_db)):
    code = body.code.strip().upper()
    dup = (await db.execute(select(Trolley).where(Trolley.code == code))).scalars().first()
    if dup:
        raise HTTPException(status_code=409, detail="Trolley code already exists")
    t = Trolley(code=code, qr_secret=uuid.uuid4().hex, battery_pct=body.battery_pct)
    db.add(t)
    await db.commit()
    return {
        "id": t.id,
        "code": t.code,
        "qr_payload": sign_qr_payload(t.code, t.qr_secret),
        "status": t.status,
        "battery_pct": t.battery_pct,
    }


@router.get("/api/trolleys/{trolley_key}/state")
async def get_trolley_live_state(trolley_key: str, db: AsyncSession = Depends(get_db)):
    t = await _find_trolley(db, trolley_key)
    sess = await _active_session_for_trolley(db, t.id)
    session_state = None
    if sess:
        expired = await expire_pending_scan_if_needed(db, sess)
        if expired:
            await db.commit()
        session_state = await serialize_session_state(db, sess)

    # Also surface paired customer's shopping list
    shopping_list = []
    if sess and sess.customer_id:
        lst = (
            await db.execute(select(ShoppingList).where(ShoppingList.customer_id == sess.customer_id))
        ).scalars().first()
        if lst:
            items = (
                await db.execute(
                    select(ShoppingListItem)
                    .where(ShoppingListItem.list_id == lst.id)
                    .order_by(ShoppingListItem.checked.asc(), ShoppingListItem.created_at.asc())
                )
            ).scalars().all()
            shopping_list = [
                {
                    "id": i.id,
                    "product_id": i.product_id,
                    "label": i.label,
                    "desired_qty": float(i.desired_qty),
                    "unit_type": i.unit_type,
                    "checked": i.checked,
                }
                for i in items
            ]

    return {
        "trolley": {
            "id": t.id,
            "code": t.code,
            "qr_payload": sign_qr_payload(t.code, t.qr_secret),
            "status": t.status,
            "battery_pct": t.battery_pct,
            "is_online": t.is_online,
            "pending_sync_count": t.pending_sync_count,
            "pos_x": t.pos_x,
            "pos_y": t.pos_y,
            "last_seen_at": t.last_seen_at.isoformat() if t.last_seen_at else None,
        },
        "session": session_state,
        "shopping_list": shopping_list,
    }


@router.post("/api/trolleys/{trolley_key}/heartbeat")
async def trolley_heartbeat(trolley_key: str, body: HeartbeatIn, db: AsyncSession = Depends(get_db)):
    t = await _find_trolley(db, trolley_key)
    settings = get_settings()
    t.battery_pct = body.battery_pct
    t.is_online = body.is_online
    t.pending_sync_count = body.pending_sync_count
    t.last_seen_at = utcnow()
    if body.firmware_version:
        t.firmware_version = body.firmware_version

    if body.beacon_samples:
        beacons = (await db.execute(select(BLEBeacon).where(BLEBeacon.is_active.is_(True)))).scalars().all()
        by_key = {(b.uuid.upper(), b.major, b.minor): b for b in beacons}
        readings: List[BeaconReading] = []
        for s in body.beacon_samples:
            b = by_key.get((s.uuid.upper(), s.major, s.minor))
            if b:
                readings.append(
                    BeaconReading(
                        x=b.map_x,
                        y=b.map_y,
                        rssi_dbm=s.rssi_dbm,
                        tx_power_dbm=b.tx_power_dbm,
                        path_loss_n=b.path_loss_n,
                    )
                )
        pos = estimate_position(
            readings,
            store_width_m=settings.store_width_m,
            store_height_m=settings.store_height_m,
            prev_pos=(t.pos_x, t.pos_y),
        )
        if pos:
            t.pos_x, t.pos_y = pos
    elif body.pos_x is not None and body.pos_y is not None:
        t.pos_x = round(max(0.3, min(settings.store_width_m - 0.3, body.pos_x)), 2)
        t.pos_y = round(max(0.3, min(settings.store_height_m - 0.3, body.pos_y)), 2)

    if body.battery_pct <= 15:
        existing_low = (
            await db.execute(
                select(Alert).where(
                    Alert.trolley_id == t.id,
                    Alert.alert_type == "low_battery",
                    Alert.status == "open",
                )
            )
        ).scalars().first()
        if not existing_low:
            db.add(
                Alert(
                    trolley_id=t.id,
                    alert_type="low_battery",
                    severity="warning",
                    message=f"Trolley {t.code} battery low ({body.battery_pct}%)",
                    details_json={"battery_pct": body.battery_pct},
                    status="open",
                )
            )

    await db.commit()
    payload = {
        "id": t.id,
        "code": t.code,
        "battery_pct": t.battery_pct,
        "is_online": t.is_online,
        "pending_sync_count": t.pending_sync_count,
        "pos_x": t.pos_x,
        "pos_y": t.pos_y,
    }
    await ws_manager.notify_trolley(t.id, t.code, "trolley_heartbeat", payload)
    return payload


@router.post("/api/sessions/pair")
async def pair_customer_to_trolley(
    body: PairRequest,
    customer=Depends(get_current_customer),
    db: AsyncSession = Depends(get_db),
):
    trolley: Optional[Trolley] = None
    if body.qr_payload:
        parts = body.qr_payload.strip().split(":")
        if len(parts) == 3 and parts[0] == "ZMAZON":
            code = parts[1].upper()
            cand = (await db.execute(select(Trolley).where(Trolley.code == code))).scalars().first()
            if cand and verify_qr_payload(body.qr_payload, cand.code, cand.qr_secret):
                trolley = cand
        if not trolley:
            raise HTTPException(status_code=400, detail="Invalid trolley QR code")
    elif body.trolley_code:
        trolley = (
            await db.execute(select(Trolley).where(Trolley.code == body.trolley_code.strip().upper()))
        ).scalars().first()
        if not trolley:
            raise HTTPException(status_code=404, detail="Trolley code not found")
    else:
        raise HTTPException(status_code=400, detail="Provide qr_payload or trolley_code")

    existing = await _active_session_for_trolley(db, trolley.id)
    if existing:
        if existing.customer_id and existing.customer_id != customer.id:
            raise HTTPException(status_code=409, detail="Trolley is already paired with another shopper")
        existing.customer_id = customer.id
        bill = await get_or_create_bill(db, existing, trolley)
        bill.customer_id = customer.id
        session = existing
    else:
        session = ShoppingSession(trolley_id=trolley.id, customer_id=customer.id, status="active")
        db.add(session)
        await db.flush()
        await get_or_create_bill(db, session, trolley)
        trolley.status = "in_use"

    await db.commit()
    state = await serialize_session_state(db, session)
    await ws_manager.notify_trolley(trolley.id, trolley.code, "session_paired", state)
    return state


@router.post("/api/trolleys/{trolley_key}/start-guest-session")
async def start_guest_session(trolley_key: str, db: AsyncSession = Depends(get_db)):
    """Start a walk-up session directly on the trolley (for testing or guest shoppers)."""
    t = await _find_trolley(db, trolley_key)
    existing = await _active_session_for_trolley(db, t.id)
    if existing:
        return await serialize_session_state(db, existing)
    session = ShoppingSession(trolley_id=t.id, customer_id=None, status="active")
    db.add(session)
    await db.flush()
    await get_or_create_bill(db, session, t)
    t.status = "in_use"
    await db.commit()
    state = await serialize_session_state(db, session)
    await ws_manager.notify_trolley(t.id, t.code, "session_paired", state)
    return state


@router.post("/api/sessions/{session_id}/scan")
async def scan_barcode(session_id: str, body: ScanIn, db: AsyncSession = Depends(get_db)):
    session = await db.get(ShoppingSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.status == "paid":
        raise HTTPException(status_code=409, detail="Session already paid")
    return await handle_barcode_scan(db, session, body.barcode, body.client_event_uuid)


@router.post("/api/sessions/{session_id}/basket")
async def basket_event(
    session_id: str,
    weight_delta_g: int = Form(...),
    direction: str = Form("in"),
    camera_product_id: Optional[str] = Form(default=None),
    camera_confidence: Optional[float] = Form(default=None),
    client_event_uuid: Optional[str] = Form(default=None),
    image: Optional[UploadFile] = File(default=None),
    db: AsyncSession = Depends(get_db),
):
    session = await db.get(ShoppingSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.status == "paid":
        raise HTTPException(status_code=409, detail="Session already paid")
    image_bytes = await image.read() if image else None
    return await handle_basket_event(
        db=db,
        session=session,
        weight_delta_g=weight_delta_g,
        direction=direction.lower(),
        image_bytes=image_bytes,
        camera_product_id=camera_product_id or None,
        camera_confidence=camera_confidence,
        client_event_uuid=client_event_uuid or None,
    )


@router.post("/api/sessions/{session_id}/tick")
async def tick_session_timers(session_id: str, db: AsyncSession = Depends(get_db)):
    session = await db.get(ShoppingSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    expired = await expire_pending_scan_if_needed(db, session)
    if expired:
        await db.commit()
        t = await db.get(Trolley, session.trolley_id)
        state = await serialize_session_state(db, session)
        if t:
            await ws_manager.notify_trolley(t.id, t.code, "session_updated", state)
        return {"scan_cancelled": True, "state": state}
    return {"scan_cancelled": False, "state": await serialize_session_state(db, session)}


@router.post("/api/sessions/{session_id}/confirm-produce")
async def confirm_produce(session_id: str, body: ConfirmProduceIn, db: AsyncSession = Depends(get_db)):
    session = await db.get(ShoppingSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return await confirm_produce_item(db, session, body.product_id)


@router.post("/api/sessions/{session_id}/confirm-removal")
async def confirm_removal(session_id: str, body: ConfirmRemovalIn, db: AsyncSession = Depends(get_db)):
    session = await db.get(ShoppingSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return await confirm_item_removal(db, session, body.bill_item_id, body.confirm)


@router.post("/api/trolleys/{trolley_key}/sync-events")
async def sync_offline_events(trolley_key: str, body: OfflineSyncBatch, db: AsyncSession = Depends(get_db)):
    """Idempotent replay of queued offline events from a trolley after network recovery."""
    t = await _find_trolley(db, trolley_key)
    session: Optional[ShoppingSession] = None
    if body.session_id:
        session = await db.get(ShoppingSession, body.session_id)
    if not session:
        session = await _active_session_for_trolley(db, t.id)
    if not session:
        session = ShoppingSession(trolley_id=t.id, status="active", offline_mode=True)
        db.add(session)
        await db.flush()
        await get_or_create_bill(db, session, t)
        t.status = "in_use"

    results = []
    processed = 0
    duplicates = 0
    conflicts = 0

    for ev in sorted(body.events, key=lambda e: e.seq_no):
        already = (
            await db.execute(
                select(TrolleyEvent).where(TrolleyEvent.client_event_uuid == ev.client_event_uuid)
            )
        ).scalars().first()
        if already:
            duplicates += 1
            results.append({"client_event_uuid": ev.client_event_uuid, "status": "duplicate_ignored"})
            continue

        try:
            if ev.event_type == "barcode_scan":
                res = await handle_barcode_scan(db, session, ev.payload["barcode"], ev.client_event_uuid)
            elif ev.event_type in {"basket_in", "basket_out"}:
                direction = "in" if ev.event_type == "basket_in" else "out"
                res = await handle_basket_event(
                    db=db,
                    session=session,
                    weight_delta_g=int(ev.payload.get("weight_delta_g", 0)),
                    direction=direction,
                    camera_product_id=ev.payload.get("camera_product_id"),
                    camera_confidence=ev.payload.get("camera_confidence"),
                    client_event_uuid=ev.client_event_uuid,
                )
            elif ev.event_type == "produce_confirm":
                res = await confirm_produce_item(db, session, ev.payload["product_id"])
            elif ev.event_type == "removal_confirm":
                res = await confirm_item_removal(
                    db, session, ev.payload.get("bill_item_id"), bool(ev.payload.get("confirm", True))
                )
            else:
                conflicts += 1
                db.add(
                    TrolleyEvent(
                        client_event_uuid=ev.client_event_uuid,
                        trolley_id=t.id,
                        session_id=session.id,
                        seq_no=ev.seq_no,
                        event_type=ev.event_type,
                        payload_json=ev.payload,
                        conflict_flag=True,
                    )
                )
                results.append({"client_event_uuid": ev.client_event_uuid, "status": "unknown_event_conflict"})
                continue

            if res.get("status") in {"mismatch_blocked", "unscanned_blocked"}:
                conflicts += 1
            processed += 1
            results.append({"client_event_uuid": ev.client_event_uuid, "status": res.get("status")})
        except Exception as exc:
            conflicts += 1
            db.add(
                Alert(
                    trolley_id=t.id,
                    session_id=session.id,
                    alert_type="sync_conflict",
                    severity="warning",
                    message=f"Offline sync conflict for event {ev.event_type}: {exc}",
                    details_json={"event": ev.model_dump()},
                    status="open",
                )
            )
            results.append({"client_event_uuid": ev.client_event_uuid, "status": "conflict", "error": str(exc)})

    t.is_online = True
    t.pending_sync_count = 0
    t.last_seen_at = utcnow()
    session.offline_mode = False
    await db.commit()

    state = await serialize_session_state(db, session)
    await ws_manager.notify_trolley(t.id, t.code, "session_updated", state)
    return {
        "processed": processed,
        "duplicates": duplicates,
        "conflicts": conflicts,
        "results": results,
        "state": state,
    }
