import base64
import uuid
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import get_current_staff, utcnow
from app.core.ws import ws_manager
from app.models.models import (
    Aisle,
    BLEBeacon,
    Offer,
    Product,
    ProductPhoto,
    StockMovement,
    User,
)
from app.services.audit import log_audit
from app.services.vision import get_embedding_backend, pack_embedding

router = APIRouter(tags=["catalog"])


# --- Schemas ---
class AisleIn(BaseModel):
    code: str
    name: str
    category: str
    map_x: float
    map_y: float
    map_w: float
    map_h: float
    color: str = "#E2F4EC"


class BeaconIn(BaseModel):
    label: str
    uuid: str = "FDA50693-A4E2-4FB1-AFCF-C6EB07647825"
    major: int = 1
    minor: int
    aisle_id: Optional[str] = None
    map_x: float
    map_y: float
    tx_power_dbm: int = -59
    path_loss_n: float = 2.2
    is_active: bool = True


class ProductIn(BaseModel):
    barcode: Optional[str] = None
    sku: str
    name: str
    description: str = ""
    category: str
    unit_type: str = Field(default="piece", pattern="^(piece|kg)$")
    price_paise: int = Field(gt=0)
    gst_percent: float = Field(ge=0, le=28)
    stock_qty: float = Field(default=0, ge=0)
    low_stock_threshold: float = Field(default=10, ge=0)
    weight_grams: Optional[int] = Field(default=None, ge=0)
    weight_tolerance_g: int = Field(default=15, ge=0)
    is_produce: bool = False
    aisle_id: Optional[str] = None
    is_active: bool = True


class ProductPatch(BaseModel):
    barcode: Optional[str] = None
    sku: Optional[str] = None
    name: Optional[str] = None
    description: Optional[str] = None
    category: Optional[str] = None
    unit_type: Optional[str] = Field(default=None, pattern="^(piece|kg)$")
    price_paise: Optional[int] = Field(default=None, gt=0)
    gst_percent: Optional[float] = Field(default=None, ge=0, le=28)
    low_stock_threshold: Optional[float] = Field(default=None, ge=0)
    weight_grams: Optional[int] = Field(default=None, ge=0)
    weight_tolerance_g: Optional[int] = Field(default=None, ge=0)
    is_produce: Optional[bool] = None
    aisle_id: Optional[str] = None
    is_active: Optional[bool] = None


class StockAdjustIn(BaseModel):
    delta_qty: float
    reason: str = Field(default="restock", pattern="^(restock|adjustment|shrinkage)$")
    note: str = ""


class OfferIn(BaseModel):
    code: Optional[str] = None
    title: str
    description: str = ""
    offer_type: str = Field(pattern="^(percent|flat_paise|buy_x_get_y)$")
    scope: str = Field(pattern="^(product|category|cart)$")
    product_id: Optional[str] = None
    category: Optional[str] = None
    value: float = Field(ge=0)
    buy_qty: int = 1
    free_qty: int = 0
    min_cart_paise: int = 0
    max_discount_paise: Optional[int] = None
    starts_at: Optional[datetime] = None
    ends_at: Optional[datetime] = None
    is_active: bool = True


async def serialize_product(db: AsyncSession, p: Product, include_embeddings: bool = False) -> dict:
    photos = (
        await db.execute(
            select(ProductPhoto)
            .where(ProductPhoto.product_id == p.id)
            .order_by(ProductPhoto.is_primary.desc(), ProductPhoto.created_at.asc())
        )
    ).scalars().all()
    aisle = await db.get(Aisle, p.aisle_id) if p.aisle_id else None
    out = {
        "id": p.id,
        "barcode": p.barcode,
        "sku": p.sku,
        "name": p.name,
        "description": p.description,
        "category": p.category,
        "unit_type": p.unit_type,
        "price_paise": p.price_paise,
        "price_rupees": round(p.price_paise / 100, 2),
        "gst_percent": float(p.gst_percent),
        "stock_qty": float(p.stock_qty),
        "low_stock_threshold": float(p.low_stock_threshold),
        "low_stock": float(p.stock_qty) <= float(p.low_stock_threshold),
        "weight_grams": p.weight_grams,
        "weight_tolerance_g": p.weight_tolerance_g,
        "is_produce": p.is_produce,
        "aisle_id": p.aisle_id,
        "aisle": {
            "id": aisle.id,
            "code": aisle.code,
            "name": aisle.name,
            "map_x": aisle.map_x,
            "map_y": aisle.map_y,
            "map_w": aisle.map_w,
            "map_h": aisle.map_h,
            "color": aisle.color,
        }
        if aisle
        else None,
        "is_active": p.is_active,
        "photos": [
            {
                "id": ph.id,
                "image_url": ph.image_url,
                "is_primary": ph.is_primary,
                "has_embedding": ph.embedding_blob is not None,
                "embedding_model": ph.embedding_model,
                "embedding_dim": ph.embedding_dim,
            }
            for ph in photos
        ],
        "primary_image_url": photos[0].image_url if photos else None,
        "updated_at": p.updated_at.isoformat() if p.updated_at else None,
    }
    if include_embeddings:
        out["embeddings"] = [
            {
                "photo_id": ph.id,
                "model": ph.embedding_model,
                "dim": ph.embedding_dim,
                "vector_b64": base64.b64encode(ph.embedding_blob).decode("ascii"),
            }
            for ph in photos
            if ph.embedding_blob
        ]
    return out


# --- Aisles ---
@router.get("/api/aisles")
async def list_aisles(db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(select(Aisle).order_by(Aisle.code))).scalars().all()
    return [
        {
            "id": a.id,
            "code": a.code,
            "name": a.name,
            "category": a.category,
            "map_x": a.map_x,
            "map_y": a.map_y,
            "map_w": a.map_w,
            "map_h": a.map_h,
            "color": a.color,
        }
        for a in rows
    ]


@router.post("/api/aisles")
async def create_aisle(body: AisleIn, user: User = Depends(get_current_staff), db: AsyncSession = Depends(get_db)):
    aisle = Aisle(**body.model_dump())
    db.add(aisle)
    await db.commit()
    return {"id": aisle.id, **body.model_dump()}


# --- BLE Beacons ---
@router.get("/api/beacons")
async def list_beacons(db: AsyncSession = Depends(get_db)):
    rows = (await db.execute(select(BLEBeacon).order_by(BLEBeacon.label))).scalars().all()
    return [
        {
            "id": b.id,
            "label": b.label,
            "uuid": b.uuid,
            "major": b.major,
            "minor": b.minor,
            "aisle_id": b.aisle_id,
            "map_x": b.map_x,
            "map_y": b.map_y,
            "tx_power_dbm": b.tx_power_dbm,
            "path_loss_n": b.path_loss_n,
            "is_active": b.is_active,
        }
        for b in rows
    ]


@router.post("/api/beacons")
async def create_beacon(body: BeaconIn, user: User = Depends(get_current_staff), db: AsyncSession = Depends(get_db)):
    b = BLEBeacon(**body.model_dump())
    db.add(b)
    await db.commit()
    return {"id": b.id, **body.model_dump()}


# --- Products ---
@router.get("/api/products")
async def list_products(
    q: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    produce_only: bool = Query(default=False),
    include_inactive: bool = Query(default=False),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Product)
    if not include_inactive:
        stmt = stmt.where(Product.is_active.is_(True))
    if produce_only:
        stmt = stmt.where(Product.is_produce.is_(True))
    if category:
        stmt = stmt.where(Product.category == category)
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(
            or_(Product.name.ilike(like), Product.barcode.ilike(like), Product.sku.ilike(like), Product.category.ilike(like))
        )
    stmt = stmt.order_by(Product.name.asc())
    products = (await db.execute(stmt)).scalars().all()
    return [await serialize_product(db, p) for p in products]


@router.get("/api/products/{product_id}")
async def get_product(product_id: str, db: AsyncSession = Depends(get_db)):
    p = await db.get(Product, product_id)
    if not p:
        raise HTTPException(status_code=404, detail="Product not found")
    return await serialize_product(db, p)


@router.post("/api/products")
async def create_product(body: ProductIn, user: User = Depends(get_current_staff), db: AsyncSession = Depends(get_db)):
    clean_barcode = body.barcode.strip() if body.barcode and body.barcode.strip() else None
    if clean_barcode:
        dup = (await db.execute(select(Product).where(Product.barcode == clean_barcode))).scalars().first()
        if dup:
            raise HTTPException(status_code=409, detail="Barcode already registered")
    dup_sku = (await db.execute(select(Product).where(Product.sku == body.sku.strip()))).scalars().first()
    if dup_sku:
        raise HTTPException(status_code=409, detail="SKU already registered")

    product = Product(
        barcode=clean_barcode,
        sku=body.sku.strip(),
        name=body.name.strip(),
        description=body.description.strip(),
        category=body.category.strip(),
        unit_type=body.unit_type,
        price_paise=body.price_paise,
        gst_percent=Decimal(str(body.gst_percent)),
        stock_qty=Decimal(str(body.stock_qty)),
        low_stock_threshold=Decimal(str(body.low_stock_threshold)),
        weight_grams=body.weight_grams,
        weight_tolerance_g=body.weight_tolerance_g,
        is_produce=body.is_produce,
        aisle_id=body.aisle_id or None,
        is_active=body.is_active,
    )
    db.add(product)
    await db.flush()
    if body.stock_qty > 0:
        db.add(
            StockMovement(
                product_id=product.id,
                delta_qty=Decimal(str(body.stock_qty)),
                reason="restock",
                note="Initial stock",
                actor_user_id=user.id,
            )
        )
    await log_audit(db, "staff", user.id, "product_created", "product", product.id, {"name": product.name})
    await db.commit()
    out = await serialize_product(db, product)
    await ws_manager.notify_admin("catalog_updated", {"product_id": product.id})
    return out


@router.patch("/api/products/{product_id}")
async def update_product(
    product_id: str,
    body: ProductPatch,
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    product = await db.get(Product, product_id)
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    data = body.model_dump(exclude_unset=True)
    if "barcode" in data:
        data["barcode"] = data["barcode"].strip() if data["barcode"] and data["barcode"].strip() else None
        if data["barcode"]:
            dup = (
                await db.execute(select(Product).where(Product.barcode == data["barcode"], Product.id != product.id))
            ).scalars().first()
            if dup:
                raise HTTPException(status_code=409, detail="Barcode already in use")
    if "gst_percent" in data and data["gst_percent"] is not None:
        data["gst_percent"] = Decimal(str(data["gst_percent"]))
    if "low_stock_threshold" in data and data["low_stock_threshold"] is not None:
        data["low_stock_threshold"] = Decimal(str(data["low_stock_threshold"]))
    for k, v in data.items():
        setattr(product, k, v)
    await log_audit(db, "staff", user.id, "product_updated", "product", product.id, {"fields": list(data.keys())})
    await db.commit()
    await ws_manager.notify_admin("catalog_updated", {"product_id": product.id})
    return await serialize_product(db, product)


@router.post("/api/products/{product_id}/photos")
async def upload_product_photo(
    product_id: str,
    file: UploadFile = File(...),
    is_primary: bool = Query(default=False),
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    product = await db.get(Product, product_id)
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")

    raw = await file.read()
    if len(raw) == 0 or len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image must be between 1 byte and 8 MB")

    # Compute commercial-safe visual embedding on upload (no model retraining required!)
    try:
        backend = get_embedding_backend()
        vec = backend.embed_image_bytes(raw)
        blob = pack_embedding(vec)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image or vision error: {exc}") from exc

    settings = get_settings()
    ext = Path(file.filename or "photo.png").suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
        ext = ".png"
    filename = f"{product.id}_{uuid.uuid4().hex[:10]}{ext}"
    dest = settings.upload_path / filename
    dest.write_bytes(raw)

    existing_photos = (
        await db.execute(select(ProductPhoto).where(ProductPhoto.product_id == product.id))
    ).scalars().all()
    if is_primary or not existing_photos:
        for ep in existing_photos:
            ep.is_primary = False
        is_primary = True

    photo = ProductPhoto(
        product_id=product.id,
        image_url=f"/uploads/{filename}",
        embedding_blob=blob,
        embedding_dim=int(vec.shape[0]),
        embedding_model=backend.name,
        is_primary=is_primary,
    )
    db.add(photo)
    await log_audit(
        db,
        "staff",
        user.id,
        "product_photo_added",
        "product",
        product.id,
        {"model": backend.name, "dim": int(vec.shape[0])},
    )
    await db.commit()
    return {
        "id": photo.id,
        "product_id": product.id,
        "image_url": photo.image_url,
        "is_primary": photo.is_primary,
        "embedding_model": photo.embedding_model,
        "embedding_dim": photo.embedding_dim,
    }


@router.delete("/api/products/{product_id}/photos/{photo_id}")
async def delete_product_photo(
    product_id: str,
    photo_id: str,
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    photo = await db.get(ProductPhoto, photo_id)
    if not photo or photo.product_id != product_id:
        raise HTTPException(status_code=404, detail="Photo not found")
    await db.delete(photo)
    await db.commit()
    return {"deleted": True, "photo_id": photo_id}


@router.post("/api/products/{product_id}/stock-adjust")
async def adjust_stock(
    product_id: str,
    body: StockAdjustIn,
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    product = await db.get(Product, product_id)
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    delta = Decimal(str(body.delta_qty))
    new_qty = Decimal(str(product.stock_qty)) + delta
    if new_qty < 0:
        raise HTTPException(status_code=400, detail="Stock cannot go negative")
    product.stock_qty = new_qty
    db.add(
        StockMovement(
            product_id=product.id,
            delta_qty=delta,
            reason=body.reason,
            note=body.note,
            actor_user_id=user.id,
        )
    )
    await log_audit(db, "staff", user.id, "stock_adjusted", "product", product.id, {"delta": float(delta), "reason": body.reason})
    await db.commit()
    return {"product_id": product.id, "stock_qty": float(product.stock_qty)}


@router.get("/api/stock/movements")
async def list_stock_movements(
    product_id: Optional[str] = Query(default=None),
    limit: int = Query(default=60, le=200),
    user: User = Depends(get_current_staff),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(StockMovement).order_by(StockMovement.created_at.desc()).limit(limit)
    if product_id:
        stmt = stmt.where(StockMovement.product_id == product_id)
    rows = (await db.execute(stmt)).scalars().all()
    out = []
    for r in rows:
        p = await db.get(Product, r.product_id)
        out.append(
            {
                "id": r.id,
                "product_id": r.product_id,
                "product_name": p.name if p else "Deleted",
                "bill_id": r.bill_id,
                "delta_qty": float(r.delta_qty),
                "reason": r.reason,
                "note": r.note,
                "created_at": r.created_at.isoformat(),
            }
        )
    return out


# --- Offers ---
@router.get("/api/offers")
async def list_offers(active_only: bool = Query(default=False), db: AsyncSession = Depends(get_db)):
    stmt = select(Offer).order_by(Offer.created_at.desc())
    if active_only:
        stmt = stmt.where(Offer.is_active.is_(True))
    rows = (await db.execute(stmt)).scalars().all()
    return [
        {
            "id": o.id,
            "code": o.code,
            "title": o.title,
            "description": o.description,
            "offer_type": o.offer_type,
            "scope": o.scope,
            "product_id": o.product_id,
            "category": o.category,
            "value": float(o.value),
            "buy_qty": o.buy_qty,
            "free_qty": o.free_qty,
            "min_cart_paise": o.min_cart_paise,
            "max_discount_paise": o.max_discount_paise,
            "starts_at": o.starts_at.isoformat() if o.starts_at else None,
            "ends_at": o.ends_at.isoformat() if o.ends_at else None,
            "is_active": o.is_active,
        }
        for o in rows
    ]


@router.post("/api/offers")
async def create_offer(body: OfferIn, user: User = Depends(get_current_staff), db: AsyncSession = Depends(get_db)):
    offer = Offer(
        code=body.code.strip().upper() if body.code else None,
        title=body.title.strip(),
        description=body.description.strip(),
        offer_type=body.offer_type,
        scope=body.scope,
        product_id=body.product_id or None,
        category=body.category or None,
        value=Decimal(str(body.value)),
        buy_qty=body.buy_qty,
        free_qty=body.free_qty,
        min_cart_paise=body.min_cart_paise,
        max_discount_paise=body.max_discount_paise,
        starts_at=body.starts_at,
        ends_at=body.ends_at,
        is_active=body.is_active,
    )
    db.add(offer)
    await db.commit()
    return {"id": offer.id, "title": offer.title, "is_active": offer.is_active}


@router.patch("/api/offers/{offer_id}/toggle")
async def toggle_offer(offer_id: str, user: User = Depends(get_current_staff), db: AsyncSession = Depends(get_db)):
    offer = await db.get(Offer, offer_id)
    if not offer:
        raise HTTPException(status_code=404, detail="Offer not found")
    offer.is_active = not offer.is_active
    await db.commit()
    return {"id": offer.id, "is_active": offer.is_active}


@router.get("/api/catalog/edge-sync")
async def edge_catalog_sync(db: AsyncSession = Depends(get_db)):
    """Full catalog + L2 embeddings + store map + offers snapshot for offline trolley cache."""
    products = (await db.execute(select(Product).where(Product.is_active.is_(True)))).scalars().all()
    aisles = (await db.execute(select(Aisle).order_by(Aisle.code))).scalars().all()
    beacons = (await db.execute(select(BLEBeacon).where(BLEBeacon.is_active.is_(True)))).scalars().all()
    offers = (await db.execute(select(Offer).where(Offer.is_active.is_(True)))).scalars().all()
    settings = get_settings()
    return {
        "synced_at": utcnow().isoformat(),
        "store": {"width_m": settings.store_width_m, "height_m": settings.store_height_m},
        "products": [await serialize_product(db, p, include_embeddings=True) for p in products],
        "aisles": [
            {
                "id": a.id,
                "code": a.code,
                "name": a.name,
                "category": a.category,
                "map_x": a.map_x,
                "map_y": a.map_y,
                "map_w": a.map_w,
                "map_h": a.map_h,
                "color": a.color,
            }
            for a in aisles
        ],
        "beacons": [
            {
                "id": b.id,
                "label": b.label,
                "uuid": b.uuid,
                "major": b.major,
                "minor": b.minor,
                "map_x": b.map_x,
                "map_y": b.map_y,
                "tx_power_dbm": b.tx_power_dbm,
                "path_loss_n": b.path_loss_n,
            }
            for b in beacons
        ],
        "offers": [
            {
                "id": o.id,
                "title": o.title,
                "offer_type": o.offer_type,
                "scope": o.scope,
                "product_id": o.product_id,
                "category": o.category,
                "value": float(o.value),
                "buy_qty": o.buy_qty,
                "free_qty": o.free_qty,
                "min_cart_paise": o.min_cart_paise,
                "max_discount_paise": o.max_discount_paise,
            }
            for o in offers
        ],
    }
