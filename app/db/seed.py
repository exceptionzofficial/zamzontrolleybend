"""Idempotent database seed for Zmazon tro||e! demo store."""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta
from decimal import Decimal

from sqlalchemy import select

from app.core.config import get_settings
from app.core.database import AsyncSessionLocal, init_db
from app.core.security import hash_secret, utcnow
from app.models.models import (
    Aisle,
    BLEBeacon,
    Bill,
    BillItem,
    Customer,
    CustomerPaymentMethod,
    Offer,
    Payment,
    Product,
    ProductPhoto,
    ShoppingList,
    ShoppingListItem,
    ShoppingSession,
    StockMovement,
    StoreSetting,
    Trolley,
    User,
)
from app.services.vision import generate_product_card_png, get_embedding_backend, pack_embedding


AISLES_SEED = [
    ("A1", "Fresh Produce", "Produce", 0.6, 0.8, 3.0, 2.2, "#E6F7EE"),
    ("A2", "Dairy & Bakery", "Dairy", 4.4, 0.8, 3.0, 2.2, "#EEF6FF"),
    ("A3", "Staples & Salt", "Staples", 8.2, 0.8, 3.0, 2.2, "#F4F1EA"),
    ("B1", "Oils & Spices", "Oils", 0.6, 4.0, 3.0, 2.2, "#FFF6E5"),
    ("B2", "Snacks & Drinks", "Snacks", 4.4, 4.0, 3.0, 2.2, "#FCEEEB"),
    ("B3", "Home & Care", "Home Care", 8.2, 4.0, 3.0, 2.2, "#F1F0FB"),
]

BEACONS_SEED = [
    ("B-NW", 1, 101, "A1", 0.8, 0.8),
    ("B-NC", 1, 102, "A2", 6.0, 0.8),
    ("B-NE", 1, 103, "A3", 11.2, 0.8),
    ("B-SW", 1, 104, "B1", 0.8, 7.2),
    ("B-SC", 1, 105, "B2", 6.0, 7.2),
    ("B-SE", 1, 106, "B3", 11.2, 7.2),
]

# (barcode, sku, name, category, unit_type, price_paise, gst_pct, stock, weight_g, tol_g, is_produce, aisle_code, bg, accent, badge)
PRODUCTS_SEED = [
    ("8901058852424", "SKU-SALT-1K", "Salt 1 kg", "Staples", "piece", 2800, 0, 120, 1000, 15, False, "A3", "#E0F2FE", "#0284C7", "SALT"),
    ("8901725181123", "SKU-ATTA-5K", "Whole Wheat Atta 5 kg", "Staples", "piece", 26500, 0, 45, 5000, 40, False, "A3", "#FEF3C7", "#B45309", "ATTA"),
    ("8906010501122", "SKU-RICE-1K", "Basmati Rice 1 kg", "Staples", "piece", 14500, 5, 60, 1000, 20, False, "A3", "#F3F4F6", "#374151", "RICE"),
    ("8901262150118", "SKU-MILK-1L", "Toned Milk 1 L", "Dairy", "piece", 6600, 0, 80, 1030, 20, False, "A2", "#DBEAFE", "#1D4ED8", "MILK"),
    ("8901262010016", "SKU-BUTT-500", "Salted Butter 500 g", "Dairy", "piece", 29500, 12, 34, 500, 12, False, "A2", "#FEF9C3", "#CA8A04", "BUTTER"),
    ("8901491101837", "SKU-BISC-200", "Classic Butter Biscuits", "Snacks", "piece", 4000, 18, 95, 200, 10, False, "B2", "#FFE4E6", "#E11D48", "BISCUIT"),
    ("8901030865214", "SKU-TEA-250", "Assam Leaf Tea 250 g", "Snacks", "piece", 15500, 5, 52, 250, 10, False, "B2", "#ECFDF5", "#047857", "TEA"),
    ("8901058859126", "SKU-COFF-100", "Instant Filter Coffee 100 g", "Snacks", "piece", 21000, 18, 28, 195, 10, False, "B2", "#F5F0EB", "#78350F", "COFFEE"),
    ("8906007281140", "SKU-OIL-1L", "Cold Pressed Sunflower Oil 1 L", "Oils", "piece", 18500, 5, 42, 920, 20, False, "B1", "#FFFBEB", "#D97706", "OIL"),
    ("8901396114123", "SKU-DISH-500", "Lemon Dishwash Gel 500 ml", "Home Care", "piece", 11500, 18, 38, 540, 15, False, "B3", "#ECFCCB", "#4D7C0F", "DISH"),
    (None, "SKU-PRD-APPLE", "Fresh Shimla Apples", "Produce", "kg", 18000, 0, 50, None, 25, True, "A1", "#FEE2E2", "#DC2626", "APPLE"),
    (None, "SKU-PRD-BANANA", "Robusta Bananas", "Produce", "kg", 6000, 0, 65, None, 25, True, "A1", "#FEF9C3", "#EAB308", "BANANA"),
    (None, "SKU-PRD-TOMATO", "Red Tomatoes", "Produce", "kg", 4800, 0, 70, None, 25, True, "A1", "#FFEDD5", "#EA580C", "TOMATO"),
    (None, "SKU-PRD-ONION", "Red Onions", "Produce", "kg", 4200, 0, 90, None, 25, True, "A1", "#FCE7F3", "#9D174D", "ONION"),
]


async def seed_database() -> None:
    await init_db()
    settings = get_settings()
    backend = get_embedding_backend()

    async with AsyncSessionLocal() as db:
        # Store settings
        if not await db.get(StoreSetting, "store_config"):
            db.add(StoreSetting(key="store_config", value_json={"gst_inclusive": settings.gst_inclusive}))
        if not await db.get(StoreSetting, "rbi_policy"):
            db.add(
                StoreSetting(
                    key="rbi_policy",
                    value_json={
                        "afa_threshold_paise": settings.rbi_afa_threshold_paise,
                        "pre_debit_hours": settings.rbi_pre_debit_hours,
                        "allow_instant_exemption": settings.rbi_allow_instant_exemption,
                    },
                )
            )

        # Users (admin & staff)
        if not (await db.execute(select(User).where(User.email == "admin@zmazontrolle.in"))).scalars().first():
            db.add(
                User(
                    email="admin@zmazontrolle.in",
                    full_name="Aarav Mehta (Admin)",
                    role="admin",
                    password_hash=hash_secret("Admin@123"),
                    pin_hash=hash_secret("1234"),
                )
            )
        if not (await db.execute(select(User).where(User.email == "staff@zmazontrolle.in"))).scalars().first():
            db.add(
                User(
                    email="staff@zmazontrolle.in",
                    full_name="Divya Nair (Floor Staff)",
                    role="staff",
                    password_hash=hash_secret("Staff@123"),
                    pin_hash=hash_secret("5678"),
                )
            )

        # Aisles
        aisle_map: dict[str, Aisle] = {}
        for code, name, cat, x, y, w, h, color in AISLES_SEED:
            existing = (await db.execute(select(Aisle).where(Aisle.code == code))).scalars().first()
            if not existing:
                existing = Aisle(code=code, name=name, category=cat, map_x=x, map_y=y, map_w=w, map_h=h, color=color)
                db.add(existing)
                await db.flush()
            aisle_map[code] = existing

        # BLE Beacons
        beacon_uuid = "FDA50693-A4E2-4FB1-AFCF-C6EB07647825"
        for label, major, minor, acode, bx, by in BEACONS_SEED:
            exists = (
                await db.execute(
                    select(BLEBeacon).where(
                        BLEBeacon.uuid == beacon_uuid, BLEBeacon.major == major, BLEBeacon.minor == minor
                    )
                )
            ).scalars().first()
            if not exists:
                db.add(
                    BLEBeacon(
                        label=label,
                        uuid=beacon_uuid,
                        major=major,
                        minor=minor,
                        aisle_id=aisle_map[acode].id,
                        map_x=bx,
                        map_y=by,
                        tx_power_dbm=-59,
                        path_loss_n=2.2,
                    )
                )

        # Products + generated PNG photos + real embeddings
        products_by_sku: dict[str, Product] = {}
        for (
            barcode,
            sku,
            name,
            cat,
            unit_type,
            price_paise,
            gst,
            stock,
            wt,
            tol,
            is_prod,
            acode,
            bg,
            accent,
            badge,
        ) in PRODUCTS_SEED:
            existing = (await db.execute(select(Product).where(Product.sku == sku))).scalars().first()
            if not existing:
                existing = Product(
                    barcode=barcode,
                    sku=sku,
                    name=name,
                    description=f"Fresh quality {name} — Aisle {acode}",
                    category=cat,
                    unit_type=unit_type,
                    price_paise=price_paise,
                    gst_percent=Decimal(str(gst)),
                    stock_qty=Decimal(str(stock)),
                    low_stock_threshold=Decimal("15"),
                    weight_grams=wt,
                    weight_tolerance_g=tol,
                    is_produce=is_prod,
                    aisle_id=aisle_map[acode].id,
                )
                db.add(existing)
                await db.flush()

                sub = f"₹{price_paise / 100:.0f} / {unit_type}"
                png_bytes = generate_product_card_png(name, sub, bg, accent, badge_text=badge)
                filename = f"seed_{sku.lower()}.png"
                (settings.upload_path / filename).write_bytes(png_bytes)
                emb = backend.embed_image_bytes(png_bytes)
                db.add(
                    ProductPhoto(
                        product_id=existing.id,
                        image_url=f"/uploads/{filename}",
                        embedding_blob=pack_embedding(emb),
                        embedding_dim=int(emb.shape[0]),
                        embedding_model=backend.name,
                        is_primary=True,
                    )
                )
                db.add(
                    StockMovement(
                        product_id=existing.id,
                        delta_qty=Decimal(str(stock)),
                        reason="restock",
                        note="Opening inventory seed",
                    )
                )
            products_by_sku[sku] = existing

        # Offers
        if not (await db.execute(select(Offer))).scalars().first():
            db.add_all(
                [
                    Offer(
                        code="FRESH10",
                        title="10% off Fresh Produce",
                        description="Automatic 10% instant savings on all fruits and vegetables.",
                        offer_type="percent",
                        scope="category",
                        category="Produce",
                        value=Decimal("10"),
                        is_active=True,
                    ),
                    Offer(
                        code="CART50",
                        title="₹50 off orders above ₹500",
                        description="Automatically applied at checkout when your basket crosses ₹500.",
                        offer_type="flat_paise",
                        scope="cart",
                        value=Decimal("5000"),
                        min_cart_paise=50000,
                        is_active=True,
                    ),
                    Offer(
                        code="BISC21",
                        title="Buy 2 Get 1 Free — Butter Biscuits",
                        description="Add 3 packs of Classic Butter Biscuits and pay for only 2.",
                        offer_type="buy_x_get_y",
                        scope="product",
                        product_id=products_by_sku["SKU-BISC-200"].id,
                        value=Decimal("0"),
                        buy_qty=2,
                        free_qty=1,
                        is_active=True,
                    ),
                ]
            )

        # Trolleys
        for code, battery, status, px, py in [
            ("TR-001", 94, "available", 1.8, 7.0),
            ("TR-002", 78, "available", 5.8, 3.4),
            ("TR-003", 42, "available", 9.6, 2.8),
        ]:
            if not (await db.execute(select(Trolley).where(Trolley.code == code))).scalars().first():
                db.add(
                    Trolley(
                        code=code,
                        qr_secret=f"seed-secret-{code.lower()}",
                        battery_pct=battery,
                        status=status,
                        pos_x=px,
                        pos_y=py,
                        is_online=True,
                    )
                )

        # Demo Customer + shopping list + saved payment mandate (RBI pre-debit not yet sent!)
        customer = (await db.execute(select(Customer).where(Customer.phone == "9876543210"))).scalars().first()
        if not customer:
            customer = Customer(
                phone="9876543210",
                full_name="Priya Sharma",
                razorpay_customer_id="cust_seed_priya01",
                last_login_at=utcnow(),
            )
            db.add(customer)
            await db.flush()
            sl = ShoppingList(customer_id=customer.id, name="Weekend Groceries")
            db.add(sl)
            await db.flush()
            db.add_all(
                [
                    ShoppingListItem(
                        list_id=sl.id,
                        product_id=products_by_sku["SKU-SALT-1K"].id,
                        label="Salt 1 kg",
                        desired_qty=Decimal("1"),
                        unit_type="piece",
                    ),
                    ShoppingListItem(
                        list_id=sl.id,
                        product_id=products_by_sku["SKU-MILK-1L"].id,
                        label="Toned Milk 1 L",
                        desired_qty=Decimal("1"),
                        unit_type="piece",
                    ),
                    ShoppingListItem(
                        list_id=sl.id,
                        product_id=products_by_sku["SKU-PRD-APPLE"].id,
                        label="Fresh Shimla Apples",
                        desired_qty=Decimal("0.5"),
                        unit_type="kg",
                    ),
                ]
            )
            db.add(
                CustomerPaymentMethod(
                    customer_id=customer.id,
                    razorpay_token_id="tok_seed_hdfc4242",
                    method_type="card",
                    masked_label="HDFC Debit •••• 4242",
                    max_amount_paise=500000,
                    status="active",
                    rbi_afa_completed_at=utcnow() - timedelta(days=5),
                    last_pre_debit_notified_at=None,
                    is_default=True,
                )
            )

        # Sample historical paid bills so Admin Reports render real charts immediately
        if not (await db.execute(select(Bill).where(Bill.status == "paid"))).scalars().first():
            tr = (await db.execute(select(Trolley).where(Trolley.code == "TR-002"))).scalars().first()
            if tr:
                now = utcnow()
                for idx, (days_ago, items_spec) in enumerate(
                    [
                        (2, [("SKU-ATTA-5K", Decimal("1")), ("SKU-OIL-1L", Decimal("1")), ("SKU-SALT-1K", Decimal("1"))]),
                        (1, [("SKU-BISC-200", Decimal("3")), ("SKU-TEA-250", Decimal("1")), ("SKU-MILK-1L", Decimal("2"))]),
                        (0, [("SKU-RICE-1K", Decimal("2")), ("SKU-DISH-500", Decimal("1"))]),
                    ]
                ):
                    paid_time = now - timedelta(days=days_ago, hours=2)
                    sess = ShoppingSession(
                        trolley_id=tr.id,
                        customer_id=customer.id,
                        status="paid",
                        started_at=paid_time - timedelta(minutes=25),
                        ended_at=paid_time,
                    )
                    db.add(sess)
                    await db.flush()
                    subtotal = 0
                    gst_tot = 0
                    bill = Bill(
                        bill_number=f"ZT-SEED-00{idx + 1}",
                        session_id=sess.id,
                        trolley_id=tr.id,
                        customer_id=customer.id,
                        status="paid",
                        stock_deducted=True,
                        paid_at=paid_time,
                        created_at=paid_time,
                    )
                    db.add(bill)
                    await db.flush()
                    for sku, qty in items_spec:
                        p = products_by_sku[sku]
                        gross = int(Decimal(p.price_paise) * qty)
                        base = int(round(gross * 100 / (100 + float(p.gst_percent)))) if p.gst_percent > 0 else gross
                        gst_v = gross - base
                        subtotal += gross
                        gst_tot += gst_v
                        db.add(
                            BillItem(
                                bill_id=bill.id,
                                product_id=p.id,
                                product_name_snapshot=p.name,
                                barcode_snapshot=p.barcode,
                                unit_type=p.unit_type,
                                quantity=qty,
                                measured_weight_g=(p.weight_grams or 500) * int(qty),
                                unit_price_paise=p.price_paise,
                                gst_percent_snapshot=p.gst_percent,
                                gst_paise=gst_v,
                                line_total_paise=gross,
                                client_item_uuid=str(uuid.uuid4()),
                            )
                        )
                    bill.subtotal_paise = subtotal
                    bill.taxable_paise = subtotal - gst_tot
                    bill.gst_total_paise = gst_tot
                    bill.total_paise = subtotal
                    db.add(
                        Payment(
                            bill_id=bill.id,
                            customer_id=customer.id,
                            gateway="razorpay",
                            attempt_type="upi_qr" if idx != 1 else "auto_mandate",
                            razorpay_order_id=f"order_seed_00{idx + 1}",
                            razorpay_payment_id=f"pay_seed_00{idx + 1}",
                            amount_paise=subtotal,
                            status="captured",
                            rbi_decision_reason="Historical seed record",
                        )
                    )

        await db.commit()
    print("Seed complete: Zmazon tro||e! database ready.")


if __name__ == "__main__":
    asyncio.run(seed_database())
