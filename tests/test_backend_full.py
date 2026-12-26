import hashlib
import hmac
import io
import json
import os
import tempfile
import uuid
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image, ImageDraw
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

# Isolate test DB & uploads before importing app
_tmp_dir = tempfile.mkdtemp(prefix="zmazon_test_")
os.environ["APP_ENV"] = "test"
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{Path(_tmp_dir) / 'test.db'}"
os.environ["UPLOAD_DIR"] = str(Path(_tmp_dir) / "uploads")
os.environ["RAZORPAY_WEBHOOK_SECRET"] = "test_wh_secret_123"
os.environ["RAZORPAY_KEY_ID"] = ""
os.environ["RAZORPAY_KEY_SECRET"] = ""
os.environ["RAZORPAY_LOCAL_SANDBOX_FALLBACK"] = "true"
os.environ["VISION_BACKEND"] = "local_features"
os.environ["REQUIRE_WEIGHT_SENSOR"] = "true"
os.environ["OTP_AUTO_FILL"] = "true"

from app.core.config import get_settings  # noqa: E402
from app.core.database import Base, create_engine_from_url, get_db  # noqa: E402
from app.core.security import reset_pin_rate_limits, utcnow  # noqa: E402
from app.db import seed as seed_mod  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models.models import Alert, Bill, Product, ShoppingSession  # noqa: E402
from app.services.billing import calc_gst_paise  # noqa: E402
from app.services.localization import BeaconReading, distance_to_rssi_dbm, estimate_position  # noqa: E402
from app.services.razorpay_service import evaluate_rbi_auto_charge  # noqa: E402


@pytest.fixture
async def client_and_db():
    get_settings.cache_clear()
    reset_pin_rate_limits()
    settings = get_settings()
    engine = create_engine_from_url(settings.database_url)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # Point seed module to the test engine/sessionmaker
    import app.core.database as db_mod

    old_engine = db_mod.engine
    old_session = db_mod.AsyncSessionLocal
    old_seed_session = seed_mod.AsyncSessionLocal
    db_mod.engine = engine
    db_mod.AsyncSessionLocal = session_factory
    seed_mod.AsyncSessionLocal = session_factory

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    await seed_mod.seed_database()

    app = create_app()

    async def override_get_db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client, session_factory

    await engine.dispose()
    db_mod.engine = old_engine
    db_mod.AsyncSessionLocal = old_session
    seed_mod.AsyncSessionLocal = old_seed_session


def _make_colored_png(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (240, 240), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([40, 40, 200, 200], radius=24, fill=color)
    d.rectangle([70, 95, 170, 145], fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def _staff_token(client: AsyncClient) -> str:
    r = await client.post("/api/auth/staff/login", json={"email": "admin@zmazontrolle.in", "password": "Admin@123"})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


async def _customer_login(client: AsyncClient, phone: str = "9876543210") -> str:
    r1 = await client.post("/api/auth/customer/otp/request", json={"phone": phone})
    assert r1.status_code == 200, r1.text
    otp = r1.json()["dev_otp"]
    r2 = await client.post("/api/auth/customer/otp/verify", json={"phone": phone, "code": otp})
    assert r2.status_code == 200, r2.text
    return r2.json()["access_token"]


def test_gst_math_inclusive_and_exclusive():
    # ₹118 inclusive @ 18% GST -> taxable ₹100, gst ₹18
    taxable, gst = calc_gst_paise(11800, Decimal("18"), gst_inclusive=True)
    assert taxable == 10000 and gst == 1800
    # ₹100 exclusive @ 18% GST -> taxable ₹100, gst ₹18
    taxable2, gst2 = calc_gst_paise(10000, Decimal("18"), gst_inclusive=False)
    assert taxable2 == 10000 and gst2 == 1800
    # 0% GST
    assert calc_gst_paise(2800, Decimal("0"), gst_inclusive=True) == (2800, 0)


def test_ble_trilateration_accuracy():
    true_x, true_y = 7.4, 3.8
    beacons = [
        (0.8, 0.8),
        (6.0, 0.8),
        (11.2, 0.8),
        (0.8, 7.2),
        (6.0, 7.2),
        (11.2, 7.2),
    ]
    readings = [
        BeaconReading(
            x=bx,
            y=by,
            rssi_dbm=distance_to_rssi_dbm(((true_x - bx) ** 2 + (true_y - by) ** 2) ** 0.5),
        )
        for bx, by in beacons
    ]
    pos = estimate_position(readings, 12.0, 8.0)
    assert pos is not None
    err = ((pos[0] - true_x) ** 2 + (pos[1] - true_y) ** 2) ** 0.5
    assert err < 0.5, f"Expected <0.5m error, got {err:.2f}m ({pos})"


def test_rbi_policy_rules():
    from types import SimpleNamespace

    now = utcnow()
    # Missing method -> UPI QR
    d0 = evaluate_rbi_auto_charge(None, 2800, 1_500_000, 24, False, now)
    assert not d0.auto_charge_allowed and d0.fallback_mode == "upi_qr"

    # Active mandate, no 24h pre-debit -> UPI QR
    pm_no_notice = SimpleNamespace(
        status="active",
        rbi_afa_completed_at=now - timedelta(days=3),
        last_pre_debit_notified_at=None,
        max_amount_paise=500_000,
    )
    d1 = evaluate_rbi_auto_charge(pm_no_notice, 2800, 1_500_000, 24, False, now)
    assert not d1.auto_charge_allowed

    # Pre-debit sent 25h ago & within limit -> auto-charge allowed
    pm_ready = SimpleNamespace(
        status="active",
        rbi_afa_completed_at=now - timedelta(days=3),
        last_pre_debit_notified_at=now - timedelta(hours=25),
        max_amount_paise=2_000_000,
    )
    d2 = evaluate_rbi_auto_charge(pm_ready, 2800, 1_500_000, 24, False, now)
    assert d2.auto_charge_allowed

    # Exceeds RBI ₹15,000 threshold -> UPI QR fallback
    d3 = evaluate_rbi_auto_charge(pm_ready, 1_600_000, 1_500_000, 24, False, now)
    assert not d3.auto_charge_allowed and d3.fallback_mode == "upi_qr"


@pytest.mark.asyncio
async def test_salt_1kg_end_to_end_and_webhook_stock_deduction(client_and_db):
    client, session_factory = client_and_db
    cust_tok = await _customer_login(client)
    staff_tok = await _staff_token(client)
    ch = {"Authorization": f"Bearer {cust_tok}"}
    sh = {"Authorization": f"Bearer {staff_tok}"}

    # Find TR-001 QR payload and Salt 1 kg
    trolleys = (await client.get("/api/trolleys")).json()
    tr1 = next(t for t in trolleys if t["code"] == "TR-001")
    salt = (await client.get("/api/products", params={"q": "Salt 1 kg"})).json()[0]
    initial_stock = salt["stock_qty"]

    # Pair customer to TR-001 using signed QR payload
    pair = await client.post("/api/sessions/pair", json={"qr_payload": tr1["qr_payload"]}, headers=ch)
    assert pair.status_code == 200, pair.text
    sess_id = pair.json()["session_id"]

    # Scan Salt 1 kg
    scan = await client.post(f"/api/sessions/{sess_id}/scan", json={"barcode": salt["barcode"]})
    assert scan.status_code == 200
    assert scan.json()["status"] == "scan_pending"

    # Place Salt 1 kg with matching camera + weight (1002g within ±15g)
    basket = await client.post(
        f"/api/sessions/{sess_id}/basket",
        data={"weight_delta_g": "1002", "direction": "in", "camera_product_id": salt["id"], "camera_confidence": "0.95"},
    )
    assert basket.status_code == 200
    assert basket.json()["status"] == "item_added"
    assert basket.json()["state"]["bill"]["total_paise"] == 2800

    # Stock MUST NOT have decreased before payment!
    salt_before = (await client.get(f"/api/products/{salt['id']}")).json()
    assert salt_before["stock_qty"] == initial_stock

    # Detect at exit lane -> default saved mandate has no 24h pre-debit -> UPI QR fallback
    ex = await client.post("/api/exit/detect", json={"trolley_code": "TR-001"})
    assert ex.status_code == 200, ex.text
    ex_data = ex.json()
    assert ex_data["attempt_type"] == "upi_qr"
    assert ex_data["qr_image_url"].startswith("data:image/png;base64,")
    assert ex_data["awaiting_gateway_confirmation"] is True

    # Invalid webhook signature MUST be rejected
    bad_wh = await client.post(
        "/api/payments/webhook/razorpay",
        content=b'{"event":"payment.captured"}',
        headers={"X-Razorpay-Signature": "deadbeef"},
    )
    assert bad_wh.status_code == 400

    # Trigger valid HMAC-signed webhook via dev endpoint
    wh = await client.post(
        "/api/payments/dev/trigger-signed-webhook",
        json={"payment_id": ex_data["payment_id"], "outcome": "captured"},
    )
    assert wh.status_code == 200, wh.text
    assert wh.json()["exit_allowed"] is True
    assert wh.json()["stock_deducted"] is True

    # Stock is now reduced by EXACTLY 1
    salt_after = (await client.get(f"/api/products/{salt['id']}")).json()
    assert salt_after["stock_qty"] == initial_stock - 1

    # Duplicate webhook replay MUST NOT double-deduct stock
    dup_payload = {
        "event": "qr_code.credited",
        "event_id": "evt_replay_fixed_1",
        "payload": {
            "payment": {
                "entity": {
                    "id": "pay_replay_1",
                    "order_id": ex_data["razorpay_order_id"],
                    "qr_code_id": ex_data["razorpay_qr_id"],
                    "amount": 2800,
                    "status": "captured",
                }
            },
            "qr_code": {"entity": {"id": ex_data["razorpay_qr_id"], "payments_amount_received": 2800}},
        },
    }
    raw = json.dumps(dup_payload).encode()
    sig = hmac.new(b"test_wh_secret_123", raw, hashlib.sha256).hexdigest()
    r1 = await client.post("/api/payments/webhook/razorpay", content=raw, headers={"X-Razorpay-Signature": sig})
    r2 = await client.post("/api/payments/webhook/razorpay", content=raw, headers={"X-Razorpay-Signature": sig})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r2.json()["status"] == "duplicate_ignored"
    salt_final = (await client.get(f"/api/products/{salt['id']}")).json()
    assert salt_final["stock_qty"] == initial_stock - 1

    # Receipt appears in customer receipts & shopping list item auto-checked
    receipts = (await client.get("/api/customer/receipts", headers=ch)).json()
    assert len(receipts) >= 1 and receipts[0]["bill_number"] == ex_data["bill_number"]
    slist = (await client.get("/api/shopping-list", headers=ch)).json()
    salt_li = next(i for i in slist["items"] if "Salt" in i["label"])
    assert salt_li["checked"] is True

    # Admin CSV report works
    csv_r = await client.get("/api/reports/sales.csv", headers=sh)
    assert csv_r.status_code == 200 and ex_data["bill_number"] in csv_r.text


@pytest.mark.asyncio
async def test_all_cart_rules_alerts_pin_produce_and_removal(client_and_db):
    client, session_factory = client_and_db
    staff_tok = await _staff_token(client)
    sh = {"Authorization": f"Bearer {staff_tok}"}

    salt = (await client.get("/api/products", params={"q": "Salt 1 kg"})).json()[0]
    tomato = (await client.get("/api/products", params={"q": "Red Tomatoes"})).json()[0]

    # Start guest session on TR-003
    sess = (await client.post("/api/trolleys/TR-003/start-guest-session")).json()
    sid = sess["session_id"]

    # 1. Unknown barcode -> alert
    unk = await client.post(f"/api/sessions/{sid}/scan", json={"barcode": "9999999999999"})
    assert unk.json()["status"] == "unknown_barcode"

    # 2. Scan timeout after 10s
    await client.post(f"/api/sessions/{sid}/scan", json={"barcode": salt["barcode"]})
    async with session_factory() as db:
        srow = await db.get(ShoppingSession, sid)
        srow.pending_scan_json = {
            **srow.pending_scan_json,
            "expires_at": (utcnow() - timedelta(seconds=1)).isoformat(),
        }
        await db.commit()
    tick = await client.post(f"/api/sessions/{sid}/tick")
    assert tick.json()["scan_cancelled"] is True
    assert tick.json()["state"]["pending_scan"] is None

    # 3. Placed WITHOUT scanning -> blocks payment & blocks exit
    unsc = await client.post(
        f"/api/sessions/{sid}/basket",
        data={"weight_delta_g": "500", "direction": "in", "camera_product_id": salt["id"], "camera_confidence": "0.50"},
    )
    assert unsc.json()["status"] == "unscanned_blocked"
    assert unsc.json()["state"]["payment_blocked"] is True
    blocked_exit = await client.post("/api/exit/detect", json={"trolley_code": "TR-003"})
    assert blocked_exit.status_code == 409

    # 4. Staff wrong PIN fails, correct PIN clears all blocking alerts -> unblocks trolley
    alerts = (await client.get("/api/alerts", params={"status": "open"}, headers=sh)).json()
    assert len(alerts) >= 2
    bad_clr = await client.post(f"/api/alerts/{alerts[0]['id']}/clear", json={"pin": "0000"})
    assert bad_clr.status_code == 403
    for a in alerts:
        ok_clr = await client.post(f"/api/alerts/{a['id']}/clear", json={"pin": "1234"})
        assert ok_clr.status_code == 200
    tr_state = (await client.get("/api/trolleys/TR-003/state")).json()
    assert tr_state["session"]["payment_blocked"] is False

    # 5. Weight mismatch -> blocks payment
    await client.post(f"/api/sessions/{sid}/scan", json={"barcode": salt["barcode"]})
    mm = await client.post(
        f"/api/sessions/{sid}/basket",
        data={"weight_delta_g": "700", "direction": "in", "camera_product_id": salt["id"], "camera_confidence": "0.95"},
    )
    assert mm.json()["status"] == "mismatch_blocked"
    assert mm.json()["state"]["payment_blocked"] is True

    # 6. Loose produce (Tomatoes): 500g @ ₹48/kg = ₹24.00 (2400 paise)
    prod_ev = await client.post(
        f"/api/sessions/{sid}/basket",
        data={"weight_delta_g": "500", "direction": "in", "camera_product_id": tomato["id"], "camera_confidence": "0.92"},
    )
    assert prod_ev.json()["status"] == "produce_confirm_required"
    conf = await client.post(f"/api/sessions/{sid}/confirm-produce", json={"product_id": tomato["id"]})
    assert conf.json()["status"] == "produce_added"
    # 10% produce offer applies -> 2400 - 240 = 2160 paise
    assert conf.json()["state"]["bill"]["subtotal_paise"] == 2400
    assert conf.json()["state"]["bill"]["discount_paise"] == 240
    assert conf.json()["state"]["bill"]["total_paise"] == 2160

    # 7. Item removal confirmation
    rem = await client.post(
        f"/api/sessions/{sid}/basket",
        data={"weight_delta_g": "-500", "direction": "out", "camera_product_id": tomato["id"], "camera_confidence": "0.9"},
    )
    assert rem.json()["status"] == "removal_confirm_required"
    rem_ok = await client.post(f"/api/sessions/{sid}/confirm-removal", json={"confirm": True})
    assert rem_ok.json()["status"] == "item_removed"
    assert rem_ok.json()["state"]["bill"]["total_paise"] == 0


@pytest.mark.asyncio
async def test_new_product_photo_embedding_and_offline_sync(client_and_db):
    client, _ = client_and_db
    staff_tok = await _staff_token(client)
    sh = {"Authorization": f"Bearer {staff_tok}"}

    # Register brand new product with NO model retraining, only photo upload!
    new_p = await client.post(
        "/api/products",
        headers=sh,
        json={
            "barcode": "8909999000011",
            "sku": "SKU-NEW-MANGOJUICE",
            "name": "Fresh Mango Juice 1L",
            "category": "Beverages",
            "unit_type": "piece",
            "price_paise": 9900,
            "gst_percent": 12,
            "stock_qty": 25,
            "weight_grams": 1050,
            "weight_tolerance_g": 20,
        },
    )
    assert new_p.status_code == 200, new_p.text
    pid = new_p.json()["id"]

    orange_png = _make_colored_png((245, 130, 10))
    up = await client.post(
        f"/api/products/{pid}/photos",
        headers=sh,
        files={"file": ("mango.png", orange_png, "image/png")},
    )
    assert up.status_code == 200, up.text
    assert up.json()["embedding_dim"] == 128

    # Offline event batch sync with the new product's actual image bytes!
    sess = (await client.post("/api/trolleys/TR-001/start-guest-session")).json()
    e1 = str(uuid.uuid4())
    e2 = str(uuid.uuid4())
    sync1 = await client.post(
        "/api/trolleys/TR-001/sync-events",
        json={
            "session_id": sess["session_id"],
            "events": [
                {"client_event_uuid": e1, "seq_no": 1, "event_type": "barcode_scan", "payload": {"barcode": "8909999000011"}},
                {
                    "client_event_uuid": e2,
                    "seq_no": 2,
                    "event_type": "basket_in",
                    "payload": {"weight_delta_g": 1050, "camera_product_id": pid, "camera_confidence": 0.96},
                },
            ],
        },
    )
    assert sync1.status_code == 200
    assert sync1.json()["processed"] == 2
    assert sync1.json()["state"]["bill"]["total_paise"] == 9900

    # Re-sending exact same batch is 100% idempotent
    sync2 = await client.post(
        "/api/trolleys/TR-001/sync-events",
        json={
            "session_id": sess["session_id"],
            "events": [
                {"client_event_uuid": e1, "seq_no": 1, "event_type": "barcode_scan", "payload": {"barcode": "8909999000011"}},
                {"client_event_uuid": e2, "seq_no": 2, "event_type": "basket_in", "payload": {"weight_delta_g": 1050}},
            ],
        },
    )
    assert sync2.json()["duplicates"] == 2
    assert sync2.json()["state"]["bill"]["total_paise"] == 9900

    # Verify raw photo matching picks our newly added product (zero retraining!)
    basket_img = await client.post(
        f"/api/sessions/{sess['session_id']}/scan",
        json={"barcode": "8909999000011"},
    )
    assert basket_img.status_code == 200
    place_img = await client.post(
        f"/api/sessions/{sess['session_id']}/basket",
        data={"weight_delta_g": "1048", "direction": "in"},
        files={"image": ("cam_crop.png", orange_png, "image/png")},
    )
    assert place_img.status_code == 200
    assert place_img.json()["status"] == "item_added"
    assert place_img.json()["state"]["bill"]["total_paise"] == 19800
