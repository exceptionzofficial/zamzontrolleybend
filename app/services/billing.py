"""Integer-paise billing, GST (inclusive MRP / exclusive), and offer engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import utcnow
from app.models.models import Bill, BillItem, Offer, Product


def round_paise(val: Decimal) -> int:
    return int(val.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def calc_line_gross_paise(unit_price_paise: int, quantity: Decimal) -> int:
    return round_paise(Decimal(unit_price_paise) * quantity)


def calc_gst_paise(taxable_or_inclusive_paise: int, gst_percent: Decimal, gst_inclusive: bool) -> tuple[int, int]:
    """Returns (taxable_paise, gst_paise).

    - Inclusive MRP: base = total * 100 / (100 + gst%), gst = total - base
    - Exclusive:     base = total, gst = total * gst% / 100
    """
    if taxable_or_inclusive_paise <= 0 or gst_percent <= 0:
        return (taxable_or_inclusive_paise, 0)
    amount = Decimal(taxable_or_inclusive_paise)
    if gst_inclusive:
        base = round_paise((amount * Decimal("100")) / (Decimal("100") + gst_percent))
        return (base, taxable_or_inclusive_paise - base)
    gst = round_paise((amount * gst_percent) / Decimal("100"))
    return (taxable_or_inclusive_paise, gst)


def _offer_is_live(offer: Offer, now: datetime) -> bool:
    if not offer.is_active:
        return False
    starts = offer.starts_at
    ends = offer.ends_at
    if starts is not None:
        if starts.tzinfo is None:
            starts = starts.replace(tzinfo=now.tzinfo)
        if now < starts:
            return False
    if ends is not None:
        if ends.tzinfo is None:
            ends = ends.replace(tzinfo=now.tzinfo)
        if now > ends:
            return False
    return True


def _compute_item_discount(offer: Offer, item: BillItem, gross_paise: int) -> int:
    if offer.offer_type == "percent":
        disc = round_paise(Decimal(gross_paise) * offer.value / Decimal("100"))
    elif offer.offer_type == "flat_paise":
        disc = int(offer.value)
    elif offer.offer_type == "buy_x_get_y":
        group = offer.buy_qty + offer.free_qty
        if group <= 0 or offer.free_qty <= 0:
            return 0
        whole_qty = int(item.quantity)
        free_units = (whole_qty // group) * offer.free_qty
        disc = free_units * item.unit_price_paise
    else:
        return 0
    if offer.max_discount_paise is not None:
        disc = min(disc, offer.max_discount_paise)
    return max(0, min(disc, gross_paise))


@dataclass
class BillSummary:
    subtotal_paise: int
    discount_paise: int
    taxable_paise: int
    gst_total_paise: int
    total_paise: int
    applied_offers: List[Dict[str, Any]]


async def recompute_bill(
    db: AsyncSession,
    bill: Bill,
    gst_inclusive: bool = True,
) -> BillSummary:
    """Recompute all active bill item discounts, GST, and grand total in integer paise."""
    now = utcnow()
    items_res = await db.execute(
        select(BillItem).where(BillItem.bill_id == bill.id, BillItem.removed_at.is_(None))
    )
    active_items: Sequence[BillItem] = items_res.scalars().all()

    if not active_items:
        bill.subtotal_paise = 0
        bill.discount_paise = 0
        bill.taxable_paise = 0
        bill.gst_total_paise = 0
        bill.total_paise = 0
        bill.gst_inclusive_snapshot = gst_inclusive
        bill.applied_offers_json = []
        return BillSummary(0, 0, 0, 0, 0, [])

    product_ids = list({i.product_id for i in active_items})
    prod_res = await db.execute(select(Product).where(Product.id.in_(product_ids)))
    products_by_id: Dict[str, Product] = {p.id: p for p in prod_res.scalars().all()}

    offer_res = await db.execute(select(Offer).where(Offer.is_active.is_(True)))
    live_offers = [o for o in offer_res.scalars().all() if _offer_is_live(o, now)]

    subtotal = 0
    line_gross_map: Dict[str, int] = {}
    line_disc_map: Dict[str, int] = {}
    applied_offers_map: Dict[str, Dict[str, Any]] = {}

    for item in active_items:
        gross = calc_line_gross_paise(item.unit_price_paise, item.quantity)
        line_gross_map[item.id] = gross
        line_disc_map[item.id] = 0
        subtotal += gross

    # 1. Best item-level offer (product or category scope)
    for item in active_items:
        prod = products_by_id.get(item.product_id)
        category = prod.category if prod else ""
        gross = line_gross_map[item.id]
        best_disc = 0
        best_offer: Optional[Offer] = None
        for offer in live_offers:
            if offer.scope == "product" and offer.product_id == item.product_id:
                d = _compute_item_discount(offer, item, gross)
            elif offer.scope == "category" and offer.category and offer.category.lower() == category.lower():
                d = _compute_item_discount(offer, item, gross)
            else:
                continue
            if d > best_disc:
                best_disc = d
                best_offer = offer
        if best_offer and best_disc > 0:
            line_disc_map[item.id] = best_disc
            entry = applied_offers_map.setdefault(
                best_offer.id,
                {"offer_id": best_offer.id, "title": best_offer.title, "discount_paise": 0},
            )
            entry["discount_paise"] += best_disc

    after_item_disc = subtotal - sum(line_disc_map.values())

    # 2. Best cart-level offer (prorated across items for accurate per-slab GST!)
    cart_disc = 0
    best_cart_offer: Optional[Offer] = None
    for offer in live_offers:
        if offer.scope != "cart":
            continue
        if after_item_disc < offer.min_cart_paise:
            continue
        if offer.offer_type == "percent":
            d = round_paise(Decimal(after_item_disc) * offer.value / Decimal("100"))
        elif offer.offer_type == "flat_paise":
            d = int(offer.value)
        else:
            continue
        if offer.max_discount_paise is not None:
            d = min(d, offer.max_discount_paise)
        d = max(0, min(d, after_item_disc))
        if d > cart_disc:
            cart_disc = d
            best_cart_offer = offer

    if best_cart_offer and cart_disc > 0 and after_item_disc > 0:
        allocated = 0
        for idx, item in enumerate(active_items):
            item_net = line_gross_map[item.id] - line_disc_map[item.id]
            if idx == len(active_items) - 1:
                share = cart_disc - allocated
            else:
                share = round_paise(Decimal(cart_disc) * Decimal(item_net) / Decimal(after_item_disc))
                share = min(share, item_net)
            line_disc_map[item.id] += max(0, share)
            allocated += max(0, share)
        applied_offers_map[best_cart_offer.id] = {
            "offer_id": best_cart_offer.id,
            "title": best_cart_offer.title,
            "discount_paise": cart_disc,
        }

    # 3. Compute line GST & totals
    total_discount = 0
    total_taxable = 0
    total_gst = 0
    grand_total = 0

    for item in active_items:
        gross = line_gross_map[item.id]
        disc = min(gross, line_disc_map[item.id])
        net = gross - disc
        taxable, gst = calc_gst_paise(net, Decimal(str(item.gst_percent_snapshot)), gst_inclusive)
        line_total = net if gst_inclusive else net + gst

        item.discount_paise = disc
        item.gst_paise = gst
        item.line_total_paise = line_total

        total_discount += disc
        total_taxable += taxable
        total_gst += gst
        grand_total += line_total

    applied_list = list(applied_offers_map.values())

    bill.subtotal_paise = subtotal
    bill.discount_paise = total_discount
    bill.taxable_paise = total_taxable
    bill.gst_total_paise = total_gst
    bill.total_paise = grand_total
    bill.gst_inclusive_snapshot = gst_inclusive
    bill.applied_offers_json = applied_list

    return BillSummary(
        subtotal_paise=subtotal,
        discount_paise=total_discount,
        taxable_paise=total_taxable,
        gst_total_paise=total_gst,
        total_paise=grand_total,
        applied_offers=applied_list,
    )
