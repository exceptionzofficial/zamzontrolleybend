import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    LargeBinary,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base
from app.core.security import utcnow

JSONType = JSON().with_variant(JSONB(), "postgresql")


def new_id() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="staff")  # admin | staff
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    pin_hash: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    phone: Mapped[str] = mapped_column(String(20), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), default="Shopper", nullable=False)
    razorpay_customer_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    payment_methods: Mapped[List["CustomerPaymentMethod"]] = relationship(
        back_populates="customer", cascade="all, delete-orphan"
    )
    shopping_lists: Mapped[List["ShoppingList"]] = relationship(
        back_populates="customer", cascade="all, delete-orphan"
    )


class OTPCode(Base):
    __tablename__ = "otp_codes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    phone: Mapped[str] = mapped_column(String(20), index=True, nullable=False)
    code_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    consumed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class CustomerPaymentMethod(Base):
    __tablename__ = "customer_payment_methods"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    customer_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("customers.id", ondelete="CASCADE"), index=True, nullable=False
    )
    razorpay_token_id: Mapped[str] = mapped_column(String(100), nullable=False)
    method_type: Mapped[str] = mapped_column(String(24), nullable=False)  # card | upi_autopay | emandate
    masked_label: Mapped[str] = mapped_column(String(120), nullable=False)
    max_amount_paise: Mapped[int] = mapped_column(Integer, default=500000, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="active", nullable=False)  # pending | active | revoked | expired
    rbi_afa_completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_pre_debit_notified_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    is_default: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    customer: Mapped["Customer"] = relationship(back_populates="payment_methods")


class Aisle(Base):
    __tablename__ = "aisles"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    code: Mapped[str] = mapped_column(String(16), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    category: Mapped[str] = mapped_column(String(60), nullable=False)
    map_x: Mapped[float] = mapped_column(Float, nullable=False)
    map_y: Mapped[float] = mapped_column(Float, nullable=False)
    map_w: Mapped[float] = mapped_column(Float, nullable=False)
    map_h: Mapped[float] = mapped_column(Float, nullable=False)
    color: Mapped[str] = mapped_column(String(16), default="#E2F4EC", nullable=False)

    products: Mapped[List["Product"]] = relationship(back_populates="aisle")


class BLEBeacon(Base):
    __tablename__ = "ble_beacons"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    uuid: Mapped[str] = mapped_column(String(64), nullable=False)
    major: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    minor: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    aisle_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("aisles.id", ondelete="SET NULL"), nullable=True
    )
    map_x: Mapped[float] = mapped_column(Float, nullable=False)
    map_y: Mapped[float] = mapped_column(Float, nullable=False)
    tx_power_dbm: Mapped[int] = mapped_column(Integer, default=-59, nullable=False)
    path_loss_n: Mapped[float] = mapped_column(Float, default=2.2, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    __table_args__ = (UniqueConstraint("uuid", "major", "minor", name="uq_beacon_id"),)


class Product(Base):
    __tablename__ = "products"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    barcode: Mapped[Optional[str]] = mapped_column(String(64), unique=True, index=True, nullable=True)
    sku: Mapped[str] = mapped_column(String(48), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(160), index=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    category: Mapped[str] = mapped_column(String(60), index=True, nullable=False)
    unit_type: Mapped[str] = mapped_column(String(12), nullable=False, default="piece")  # piece | kg
    price_paise: Mapped[int] = mapped_column(Integer, nullable=False)
    gst_percent: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=Decimal("5.00"))
    stock_qty: Mapped[Decimal] = mapped_column(Numeric(12, 3), nullable=False, default=Decimal("0.000"))
    low_stock_threshold: Mapped[Decimal] = mapped_column(Numeric(12, 3), nullable=False, default=Decimal("10.000"))
    weight_grams: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    weight_tolerance_g: Mapped[int] = mapped_column(Integer, nullable=False, default=15)
    is_produce: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    aisle_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("aisles.id", ondelete="SET NULL"), nullable=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    aisle: Mapped[Optional["Aisle"]] = relationship(back_populates="products")
    photos: Mapped[List["ProductPhoto"]] = relationship(
        back_populates="product", cascade="all, delete-orphan"
    )


class ProductPhoto(Base):
    __tablename__ = "product_photos"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    product_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("products.id", ondelete="CASCADE"), index=True, nullable=False
    )
    image_url: Mapped[str] = mapped_column(String(500), nullable=False)
    embedding_blob: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    embedding_dim: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(64), default="local_features_v1", nullable=False)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    product: Mapped["Product"] = relationship(back_populates="photos")


class Offer(Base):
    __tablename__ = "offers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    code: Mapped[Optional[str]] = mapped_column(String(40), unique=True, nullable=True)
    title: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    offer_type: Mapped[str] = mapped_column(String(20), nullable=False)  # percent | flat_paise | buy_x_get_y
    scope: Mapped[str] = mapped_column(String(20), nullable=False)  # product | category | cart
    product_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("products.id", ondelete="CASCADE"), nullable=True
    )
    category: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    value: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    buy_qty: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    free_qty: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    min_cart_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_discount_paise: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    starts_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ends_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Trolley(Base):
    __tablename__ = "trolleys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    code: Mapped[str] = mapped_column(String(24), unique=True, index=True, nullable=False)
    qr_secret: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="available", nullable=False)
    battery_pct: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    is_online: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    pending_sync_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pos_x: Mapped[float] = mapped_column(Float, default=1.2, nullable=False)
    pos_y: Mapped[float] = mapped_column(Float, default=6.8, nullable=False)
    firmware_version: Mapped[str] = mapped_column(String(32), default="1.0.0-sim", nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ShoppingSession(Base):
    __tablename__ = "shopping_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    trolley_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("trolleys.id", ondelete="CASCADE"), index=True, nullable=False
    )
    customer_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("customers.id", ondelete="SET NULL"), index=True, nullable=True
    )
    status: Mapped[str] = mapped_column(String(24), default="active", index=True, nullable=False)
    # active | awaiting_exit | awaiting_payment | paid | abandoned | cancelled
    payment_blocked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    block_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    offline_mode: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    pending_scan_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    pending_removal_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    pending_produce_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    expected_weight_g: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    measured_weight_g: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class ShoppingList(Base):
    __tablename__ = "shopping_lists"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    customer_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("customers.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(100), default="My Shopping List", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    customer: Mapped["Customer"] = relationship(back_populates="shopping_lists")
    items: Mapped[List["ShoppingListItem"]] = relationship(
        back_populates="shopping_list", cascade="all, delete-orphan"
    )


class ShoppingListItem(Base):
    __tablename__ = "shopping_list_items"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    list_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("shopping_lists.id", ondelete="CASCADE"), index=True, nullable=False
    )
    product_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("products.id", ondelete="SET NULL"), nullable=True
    )
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    desired_qty: Mapped[Decimal] = mapped_column(Numeric(10, 3), default=Decimal("1.000"), nullable=False)
    unit_type: Mapped[str] = mapped_column(String(12), default="piece", nullable=False)
    checked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    shopping_list: Mapped["ShoppingList"] = relationship(back_populates="items")


class Bill(Base):
    __tablename__ = "bills"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    bill_number: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("shopping_sessions.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    trolley_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("trolleys.id", ondelete="RESTRICT"), index=True, nullable=False
    )
    customer_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("customers.id", ondelete="SET NULL"), index=True, nullable=True
    )
    subtotal_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    discount_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    taxable_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    gst_total_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="open", index=True, nullable=False)
    # open | pending_payment | paid | failed | voided
    stock_deducted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    gst_inclusive_snapshot: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    applied_offers_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, default=list, nullable=False)
    paid_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    items: Mapped[List["BillItem"]] = relationship(
        back_populates="bill", cascade="all, delete-orphan"
    )


class BillItem(Base):
    __tablename__ = "bill_items"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    bill_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("bills.id", ondelete="CASCADE"), index=True, nullable=False
    )
    product_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("products.id", ondelete="RESTRICT"), index=True, nullable=False
    )
    product_name_snapshot: Mapped[str] = mapped_column(String(160), nullable=False)
    barcode_snapshot: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    unit_type: Mapped[str] = mapped_column(String(12), nullable=False)
    quantity: Mapped[Decimal] = mapped_column(Numeric(10, 3), nullable=False)
    measured_weight_g: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unit_price_paise: Mapped[int] = mapped_column(Integer, nullable=False)
    discount_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    gst_percent_snapshot: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False)
    gst_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    line_total_paise: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    added_via: Mapped[str] = mapped_column(String(24), default="scan_verified", nullable=False)
    client_item_uuid: Mapped[str] = mapped_column(String(64), unique=True, index=True, default=new_id, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    removed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    bill: Mapped["Bill"] = relationship(back_populates="items")


class StockMovement(Base):
    __tablename__ = "stock_movements"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    product_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("products.id", ondelete="CASCADE"), index=True, nullable=False
    )
    bill_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("bills.id", ondelete="SET NULL"), nullable=True
    )
    delta_qty: Mapped[Decimal] = mapped_column(Numeric(12, 3), nullable=False)
    reason: Mapped[str] = mapped_column(String(32), nullable=False)  # sale | restock | adjustment | shrinkage
    note: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    actor_user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class TrolleyEvent(Base):
    __tablename__ = "trolley_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    client_event_uuid: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    trolley_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("trolleys.id", ondelete="CASCADE"), index=True, nullable=False
    )
    session_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("shopping_sessions.id", ondelete="SET NULL"), index=True, nullable=True
    )
    seq_no: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    event_type: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    synced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    conflict_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    trolley_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("trolleys.id", ondelete="CASCADE"), index=True, nullable=False
    )
    session_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("shopping_sessions.id", ondelete="SET NULL"), index=True, nullable=True
    )
    alert_type: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), default="warning", nullable=False)  # info | warning | critical
    message: Mapped[str] = mapped_column(Text, nullable=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="open", index=True, nullable=False)  # open | cleared
    cleared_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    cleared_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Payment(Base):
    __tablename__ = "payments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    bill_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("bills.id", ondelete="CASCADE"), index=True, nullable=False
    )
    customer_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("customers.id", ondelete="SET NULL"), nullable=True
    )
    gateway: Mapped[str] = mapped_column(String(24), default="razorpay", nullable=False)
    attempt_type: Mapped[str] = mapped_column(String(24), nullable=False)  # auto_mandate | upi_qr
    razorpay_order_id: Mapped[Optional[str]] = mapped_column(String(80), index=True, nullable=True)
    razorpay_payment_id: Mapped[Optional[str]] = mapped_column(String(80), index=True, nullable=True)
    razorpay_qr_id: Mapped[Optional[str]] = mapped_column(String(80), index=True, nullable=True)
    amount_paise: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="created", index=True, nullable=False)
    # created | pending | captured | failed | expired
    rbi_decision_reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    qr_image_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    raw_webhook_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class WebhookEvent(Base):
    __tablename__ = "webhook_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    gateway: Mapped[str] = mapped_column(String(24), default="razorpay", nullable=False)
    event_id: Mapped[str] = mapped_column(String(120), unique=True, index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    signature_valid: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    actor_type: Mapped[str] = mapped_column(String(24), nullable=False)  # staff | customer | edge | system | webhook
    actor_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    action: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(40), nullable=False)
    entity_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class StoreSetting(Base):
    __tablename__ = "store_settings"

    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value_json: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


Index("ix_alerts_trolley_status", Alert.trolley_id, Alert.status)
Index("ix_bills_status_paid_at", Bill.status, Bill.paid_at)
Index("ix_trolley_events_session_seq", TrolleyEvent.session_id, TrolleyEvent.seq_no)
