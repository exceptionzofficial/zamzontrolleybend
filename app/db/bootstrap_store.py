"""Clean production bootstrap for Zmazon tro||e! (NO dummy products, bills, or fake customers)."""

from __future__ import annotations

import asyncio
import secrets

from sqlalchemy import select

from app.core.config import get_settings
from app.core.database import AsyncSessionLocal
from app.core.security import hash_secret
from app.models.models import Aisle, BLEBeacon, StoreSetting, Trolley, User

STORE_AISLES = [
    ("A1", "Fresh Produce", "Produce", 0.6, 0.8, 3.0, 2.2, "#E6F7EE"),
    ("A2", "Dairy & Bakery", "Dairy", 4.4, 0.8, 3.0, 2.2, "#EEF6FF"),
    ("A3", "Staples & Essentials", "Staples", 8.2, 0.8, 3.0, 2.2, "#F4F1EA"),
    ("B1", "Oils & Spices", "Oils", 0.6, 4.0, 3.0, 2.2, "#FFF6E5"),
    ("B2", "Snacks & Drinks", "Snacks", 4.4, 4.0, 3.0, 2.2, "#FCEEEB"),
    ("B3", "Home & Personal Care", "Home Care", 8.2, 4.0, 3.0, 2.2, "#F1F0FB"),
]

STORE_BEACONS = [
    ("B-NW", 1, 101, "A1", 0.8, 0.8),
    ("B-NC", 1, 102, "A2", 6.0, 0.8),
    ("B-NE", 1, 103, "A3", 11.2, 0.8),
    ("B-SW", 1, 104, "B1", 0.8, 7.2),
    ("B-SC", 1, 105, "B2", 6.0, 7.2),
    ("B-SE", 1, 106, "B3", 11.2, 7.2),
]


async def bootstrap_store() -> None:
    settings = get_settings()
    async with AsyncSessionLocal() as db:
        # 1. Core store settings
        if not await db.get(StoreSetting, "store_config"):
            db.add(
                StoreSetting(
                    key="store_config",
                    value_json={
                        "gst_inclusive": settings.gst_inclusive,
                        "require_weight_sensor": settings.require_weight_sensor,
                    },
                )
            )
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

        # 2. Admin & Staff accounts (only created from env config when missing)
        created_accounts: list[tuple[str, str, str, str]] = []
        if settings.bootstrap_admin_email and settings.bootstrap_admin_password and settings.bootstrap_admin_pin:
            email = settings.bootstrap_admin_email.strip().lower()
            if not (await db.execute(select(User).where(User.email == email))).scalars().first():
                db.add(
                    User(
                        email=email,
                        full_name=settings.bootstrap_admin_name,
                        role="admin",
                        password_hash=hash_secret(settings.bootstrap_admin_password),
                        pin_hash=hash_secret(settings.bootstrap_admin_pin),
                    )
                )
                created_accounts.append(("admin", email, settings.bootstrap_admin_name, "created"))

        if settings.bootstrap_staff_email and settings.bootstrap_staff_password and settings.bootstrap_staff_pin:
            email = settings.bootstrap_staff_email.strip().lower()
            if not (await db.execute(select(User).where(User.email == email))).scalars().first():
                db.add(
                    User(
                        email=email,
                        full_name=settings.bootstrap_staff_name,
                        role="staff",
                        password_hash=hash_secret(settings.bootstrap_staff_password),
                        pin_hash=hash_secret(settings.bootstrap_staff_pin),
                    )
                )
                created_accounts.append(("staff", email, settings.bootstrap_staff_name, "created"))

        # 3. Clean floorplan aisles & BLE beacons (only if empty)
        aisle_map: dict[str, Aisle] = {}
        for code, name, cat, x, y, w, h, color in STORE_AISLES:
            existing = (await db.execute(select(Aisle).where(Aisle.code == code))).scalars().first()
            if not existing:
                existing = Aisle(code=code, name=name, category=cat, map_x=x, map_y=y, map_w=w, map_h=h, color=color)
                db.add(existing)
                await db.flush()
            aisle_map[code] = existing

        beacon_uuid = "FDA50693-A4E2-4FB1-AFCF-C6EB07647825"
        for label, major, minor, acode, bx, by in STORE_BEACONS:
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

        # 4. Real trolley TR-001 (if none exist)
        if not (await db.execute(select(Trolley))).scalars().first():
            db.add(
                Trolley(
                    code="TR-001",
                    qr_secret=secrets.token_hex(16),
                    battery_pct=100,
                    status="available",
                    is_online=True,
                    pos_x=1.8,
                    pos_y=7.0,
                    firmware_version="1.0.0-web",
                )
            )

        await db.commit()
    print(f"Bootstrap complete (no dummy products/bills/customers). Accounts created: {len(created_accounts)}")
    for role, email, name, status in created_accounts:
        print(f"  - [{role}] {name} <{email}> ({status})")


if __name__ == "__main__":
    asyncio.run(bootstrap_store())
