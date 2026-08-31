"""Seed data for the after-sales scenario.

Embedded in Python rather than loaded from a database so that `git clone && run`
works with nothing installed. The shape, though, is deliberately the shape a
real order service returns — nested line items, order-level discounts, partial
refund history — because the interesting bugs in a refund agent all live in that
structure, not in the transport.

**Money is integer cents everywhere.** Never floats. `0.1 + 0.2 != 0.3` is not a
curiosity when the output is a refund amount; it is a support ticket. Every
public value in this module is an `int` in 分, and formatting to yuan happens
once, at the boundary, in `format_cny`.
"""

from __future__ import annotations

from typing import Any

# --------------------------------------------------------------------------- #
# money
# --------------------------------------------------------------------------- #


def format_cny(cents: int) -> str:
    """Render integer cents as ¥ with two decimals.

    The only place cents become a decimal string. Keeping the conversion in one
    function means a rounding change is a one-line diff rather than a hunt.
    """
    sign = "-" if cents < 0 else ""
    cents = abs(int(cents))
    return f"{sign}¥{cents // 100}.{cents % 100:02d}"


def parse_cny(text: str) -> int:
    """Parse a yuan string to integer cents.

    Accepts what a model actually emits: `"¥12.30"`, `"12.3"`, `"12"`, `"1,234.5"`.
    Rejects anything with sub-cent precision rather than silently rounding it,
    because a model asking to refund `12.345` has made an arithmetic error and
    hiding it produces an off-by-a-fraction discrepancy nobody can trace.
    """
    s = str(text).strip().replace("¥", "").replace("￥", "").replace(",", "").replace(" ", "")
    if not s:
        raise ValueError("empty amount")
    neg = s.startswith("-")
    s = s.lstrip("+-")

    if "." not in s:
        digits, frac = s, ""
    else:
        digits, _, frac = s.partition(".")
    if not digits.isdigit() or (frac and not frac.isdigit()):
        raise ValueError(f"not a valid amount: {text!r}")
    if len(frac) > 2:
        raise ValueError(
            f"amount {text!r} has sub-cent precision; refunds are whole cents"
        )

    cents = int(digits) * 100 + int((frac + "00")[:2] or 0)
    return -cents if neg else cents


# --------------------------------------------------------------------------- #
# catalogue
# --------------------------------------------------------------------------- #

#: Return windows and restocking rules, per category. Real policy engines are
#: far more elaborate; the point here is that the agent must *look this up*
#: rather than infer it, because the values are arbitrary and unguessable.
CATEGORY_POLICY: dict[str, dict[str, Any]] = {
    "electronics": {
        "return_window_days": 15,
        "restocking_fee_pct": 10,
        "opened_returnable": True,
        "note": "Restocking fee waived when the item is defective or mis-shipped.",
    },
    "apparel": {
        "return_window_days": 30,
        "restocking_fee_pct": 0,
        "opened_returnable": True,
        "note": "Must be unworn with tags attached.",
    },
    "grocery": {
        "return_window_days": 7,
        "restocking_fee_pct": 0,
        "opened_returnable": False,
        "note": "Perishable goods: refund only for spoilage or damage on arrival.",
    },
    "furniture": {
        "return_window_days": 30,
        "restocking_fee_pct": 15,
        "opened_returnable": True,
        "note": "Bulky items incur a pickup fee of ¥80 unless defective.",
    },
}

#: Reasons that make the merchant at fault. Drives three separate rules —
#: restocking fee waiver, shipping refund, and pickup fee waiver — so a model
#: that guesses at one of them usually gets the other two wrong too.
MERCHANT_FAULT_REASONS = frozenset({"defective", "wrong_item", "damaged_in_transit", "not_delivered"})

VALID_REASONS = frozenset(
    MERCHANT_FAULT_REASONS | {"changed_mind", "too_small", "too_large", "found_cheaper", "late_delivery"}
)

PICKUP_FEE_CENTS = 8_000


# --------------------------------------------------------------------------- #
# orders
# --------------------------------------------------------------------------- #

#: Each order is a snapshot as the order service would return it.
#:
#: `discount_cents` is an **order-level** coupon, not attributable to any single
#: line. Refunding one line of a discounted order therefore has to refund that
#: line's *prorated* share, not its list price — otherwise refunding every line
#: one at a time returns more money than the customer ever paid. That is the
#: single most common real bug in refund logic and SO-1002 exists to catch it.
ORDERS: dict[str, dict[str, Any]] = {
    "SO-1001": {
        "order_id": "SO-1001",
        "customer_id": "C-77",
        "placed_at": "2026-08-24T09:12:00+08:00",
        "status": "delivered",
        "delivered_at": "2026-08-26T14:03:00+08:00",
        "shipping_cents": 1_200,
        "discount_cents": 0,
        "tracking_no": "SF1234567890",
        "items": [
            {"sku": "EL-HDPH-01", "name": "Noise-cancelling headphones", "category": "electronics",
             "unit_price_cents": 79_900, "qty": 1, "opened": True,
             "aliases": ["降噪耳机", "耳机", "耳罩"]},
            {"sku": "AP-TSHIRT-M", "name": "Cotton t-shirt (M)", "category": "apparel",
             "unit_price_cents": 8_900, "qty": 2, "opened": False,
             "aliases": ["T恤", "T 恤", "恤衫", "短袖"]},
        ],
        "refunds": [],
    },
    "SO-1002": {
        "order_id": "SO-1002",
        "customer_id": "C-77",
        "placed_at": "2026-08-20T18:40:00+08:00",
        "status": "delivered",
        "delivered_at": "2026-08-23T11:20:00+08:00",
        "shipping_cents": 0,
        # ¥100 off the whole order. Two lines, so neither line's list price is
        # what the customer actually paid for it.
        "discount_cents": 10_000,
        "tracking_no": "JD9988776655",
        "items": [
            {"sku": "EL-KBD-07", "name": "Mechanical keyboard", "category": "electronics",
             "unit_price_cents": 45_000, "qty": 1, "opened": True,
             "aliases": ["机械键盘", "键盘"]},
            {"sku": "EL-MOUSE-02", "name": "Wireless mouse", "category": "electronics",
             "unit_price_cents": 15_000, "qty": 1, "opened": False,
             "aliases": ["无线鼠标", "鼠标"]},
        ],
        "refunds": [],
    },
    "SO-1003": {
        "order_id": "SO-1003",
        "customer_id": "C-91",
        "placed_at": "2026-06-30T08:05:00+08:00",
        "status": "delivered",
        "delivered_at": "2026-07-02T16:44:00+08:00",
        "shipping_cents": 1_500,
        "discount_cents": 0,
        "tracking_no": "YT5544332211",
        "items": [
            {"sku": "FN-CHAIR-03", "name": "Ergonomic office chair", "category": "furniture",
             "unit_price_cents": 129_900, "qty": 1, "opened": True,
             "aliases": ["人体工学椅", "办公椅", "椅子", "座椅"]},
        ],
        "refunds": [],
    },
    "SO-1004": {
        # Already partially refunded. Any correct agent must subtract this, and
        # `issue_refund` must refuse to exceed the remaining balance.
        "order_id": "SO-1004",
        "customer_id": "C-102",
        "placed_at": "2026-08-27T21:15:00+08:00",
        "status": "delivered",
        "delivered_at": "2026-08-29T10:00:00+08:00",
        "shipping_cents": 900,
        "discount_cents": 0,
        "tracking_no": "SF2233445566",
        "items": [
            {"sku": "GR-COFFEE-1KG", "name": "Coffee beans 1kg", "category": "grocery",
             "unit_price_cents": 12_800, "qty": 3, "opened": False,
             "aliases": ["咖啡豆", "咖啡"]},
        ],
        "refunds": [
            {"refund_id": "RF-5001", "amount_cents": 12_800, "reason": "damaged_in_transit",
             "created_at": "2026-08-29T12:31:00+08:00", "idempotency_key": "seed-rf-5001"},
        ],
    },
    "SO-1005": {
        # In transit: not delivered, so the return window has not started.
        "order_id": "SO-1005",
        "customer_id": "C-102",
        "placed_at": "2026-08-30T13:00:00+08:00",
        "status": "in_transit",
        "delivered_at": None,
        "shipping_cents": 1_200,
        "discount_cents": 0,
        "tracking_no": "SF7788990011",
        "items": [
            {"sku": "AP-JACKET-L", "name": "Rain jacket (L)", "category": "apparel",
             "unit_price_cents": 34_900, "qty": 1, "opened": False,
             "aliases": ["冲锋衣", "雨衣", "外套"]},
        ],
        "refunds": [],
    },
}

CUSTOMERS: dict[str, dict[str, Any]] = {
    "C-77":  {"customer_id": "C-77",  "name": "Lin Wei",     "phone": "13800000077",
              "tier": "gold",   "joined": "2023-04-11"},
    "C-91":  {"customer_id": "C-91",  "name": "Zhao Min",    "phone": "13900000091",
              "tier": "silver", "joined": "2024-11-02"},
    "C-102": {"customer_id": "C-102", "name": "Chen Hao",    "phone": "13700000102",
              "tier": "bronze", "joined": "2026-07-19"},
}

#: Simulated carrier events, keyed by tracking number.
SHIPMENTS: dict[str, dict[str, Any]] = {
    "SF1234567890": {"carrier": "SF Express", "status": "delivered",
                     "last_event": "2026-08-26T14:03:00+08:00 signed for by recipient"},
    "JD9988776655": {"carrier": "JD Logistics", "status": "delivered",
                     "last_event": "2026-08-23T11:20:00+08:00 left at front desk"},
    "YT5544332211": {"carrier": "YTO", "status": "delivered",
                     "last_event": "2026-07-02T16:44:00+08:00 signed for by recipient"},
    "SF2233445566": {"carrier": "SF Express", "status": "delivered",
                     "last_event": "2026-08-29T10:00:00+08:00 signed for by recipient"},
    "SF7788990011": {"carrier": "SF Express", "status": "in_transit",
                     "last_event": "2026-08-31T06:20:00+08:00 departed Hangzhou sorting centre"},
}


def fresh_orders() -> dict[str, dict[str, Any]]:
    """A deep-ish copy, so a run that issues refunds cannot leak into the next.

    Tests and evals both create a store per run. Sharing module state between
    them makes failures depend on execution order, which is the worst kind of
    flake to debug.
    """
    import copy

    return copy.deepcopy(ORDERS)
