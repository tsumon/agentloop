"""Refund arithmetic.

Pure functions over plain dicts, deliberately separated from the tool wrappers
in `tools.py`. The split pays for itself twice: these can be unit-tested without
an agent anywhere in the picture, and the eval harness can assert on an exact
integer instead of grepping prose for a number.

Three rules carry all the subtlety, and each one is a bug I have seen ship:

1. **An order-level coupon must be prorated across lines.** Refund one line of a
   ¥100-off order at list price and the customer nets more than they paid;
   refund every line that way and the merchant funds the coupon twice. The
   shares are allocated by largest remainder so they sum to the coupon exactly —
   rounding each line independently leaves a stray cent that reconciliation
   later has to chase.

2. **Fault determines three separate things.** Whether the restocking fee
   applies, whether shipping comes back, and whether the furniture pickup fee is
   charged. They are easy to reason about one at a time and easy to get
   inconsistent, so they are all derived from one `merchant_at_fault` boolean.

3. **Prior refunds cap the new one.** Without this, "refund the keyboard" twice
   pays out twice. The cap is enforced in `issue_refund`, not here, because this
   module quotes and the tool commits — but the quote reports the remaining
   balance so the model can see it before asking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from .data import (
    CATEGORY_POLICY,
    MERCHANT_FAULT_REASONS,
    PICKUP_FEE_CENTS,
    VALID_REASONS,
    format_cny,
)


class RefundError(Exception):
    """Raised for a request that is arithmetically fine but not allowed.

    Separate from `ToolError` so this module stays importable without the tool
    layer; `tools.py` translates it at the boundary.
    """


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _round_half_up(numerator: int, denominator: int) -> int:
    """Integer division rounding .5 away from zero.

    Python's `round()` is banker's rounding — `round(2.5) == 2` — which is right
    for statistics and wrong for money, where every jurisdiction and every
    finance team expects half-up. Doing it on integers also avoids ever
    materialising a float.
    """
    if denominator == 0:
        return 0
    sign = -1 if (numerator < 0) ^ (denominator < 0) else 1
    n, d = abs(numerator), abs(denominator)
    return sign * ((2 * n + d) // (2 * d))


def allocate_discount(line_subtotals: list[int], discount_cents: int) -> list[int]:
    """Split an order-level discount across lines, summing to it exactly.

    Largest-remainder allocation: floor every share, then hand the leftover cents
    to whichever lines were rounded down hardest. Proportional rounding done
    per-line instead leaves the shares off by a cent or two, and the resulting
    penny discrepancies are the classic thing finance notices six weeks later.
    """
    total = sum(line_subtotals)
    if discount_cents <= 0 or total <= 0:
        return [0] * len(line_subtotals)
    if discount_cents >= total:
        # A coupon bigger than the basket: give everything back, still exactly.
        return list(line_subtotals)

    exact = [discount_cents * sub for sub in line_subtotals]
    floors = [e // total for e in exact]
    remainder = discount_cents - sum(floors)

    # Rank by the fractional part we discarded, largest first. Index breaks ties
    # so the result is deterministic — an eval that depends on allocation order
    # must not flake.
    order = sorted(
        range(len(line_subtotals)),
        key=lambda i: (-(exact[i] % total), i),
    )
    for i in order[:remainder]:
        floors[i] += 1
    return floors


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def days_since(value: Optional[str], now: Optional[datetime] = None) -> Optional[int]:
    ts = _parse_ts(value)
    if ts is None:
        return None
    now = now or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return (now - ts).days


# --------------------------------------------------------------------------- #
# quote
# --------------------------------------------------------------------------- #


@dataclass
class LineQuote:
    sku: str
    name: str
    category: str
    qty_returned: int
    list_cents: int           # unit price * qty returned
    discount_share_cents: int  # prorated coupon attributable to those units
    paid_cents: int           # what the customer actually paid for them
    restocking_fee_cents: int
    refund_cents: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "name": self.name,
            "qty_returned": self.qty_returned,
            "list": format_cny(self.list_cents),
            "coupon_share": format_cny(-self.discount_share_cents),
            "paid": format_cny(self.paid_cents),
            "restocking_fee": format_cny(-self.restocking_fee_cents),
            "refund": format_cny(self.refund_cents),
            "refund_cents": self.refund_cents,
        }


@dataclass
class RefundQuote:
    order_id: str
    reason: str
    merchant_at_fault: bool
    eligible: bool
    blockers: list[str] = field(default_factory=list)
    lines: list[LineQuote] = field(default_factory=list)
    shipping_refund_cents: int = 0
    pickup_fee_cents: int = 0
    already_refunded_cents: int = 0
    order_total_cents: int = 0

    @property
    def subtotal_cents(self) -> int:
        return sum(l.refund_cents for l in self.lines)

    @property
    def total_cents(self) -> int:
        # Clamped at zero: fees can in principle exceed a tiny refund, and paying
        # a negative refund would mean charging the customer for returning
        # something. If that ever happens the right answer is ¥0 plus a blocker,
        # never a debit.
        return max(0, self.subtotal_cents + self.shipping_refund_cents - self.pickup_fee_cents)

    @property
    def remaining_refundable_cents(self) -> int:
        return max(0, self.order_total_cents - self.already_refunded_cents)

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "reason": self.reason,
            "merchant_at_fault": self.merchant_at_fault,
            "eligible": self.eligible,
            "blockers": self.blockers,
            "lines": [l.to_dict() for l in self.lines],
            "items_subtotal": format_cny(self.subtotal_cents),
            "shipping_refund": format_cny(self.shipping_refund_cents),
            "pickup_fee": format_cny(-self.pickup_fee_cents),
            "already_refunded": format_cny(self.already_refunded_cents),
            "remaining_refundable": format_cny(self.remaining_refundable_cents),
            "total_refund": format_cny(self.total_cents),
            "total_refund_cents": self.total_cents,
        }

    def render(self) -> str:
        """Human- and model-readable breakdown.

        Returned as a table rather than JSON because this is what the model
        quotes back to the customer, and a model handed JSON tends to paste the
        JSON. Every number it needs is in a labelled row.
        """
        rows = [f"Refund quote for {self.order_id} — reason: {self.reason}"]
        if not self.eligible:
            rows.append(f"NOT ELIGIBLE: {'; '.join(self.blockers)}")
            rows.append("")

        for l in self.lines:
            rows.append(
                f"  {l.name} x{l.qty_returned}: list {format_cny(l.list_cents)}"
                + (f", coupon share -{format_cny(l.discount_share_cents)}"
                   if l.discount_share_cents else "")
                + f", paid {format_cny(l.paid_cents)}"
                + (f", restocking -{format_cny(l.restocking_fee_cents)}"
                   if l.restocking_fee_cents else "")
                + f"  =>  {format_cny(l.refund_cents)}"
            )

        rows.append(f"  items subtotal: {format_cny(self.subtotal_cents)}")
        if self.shipping_refund_cents:
            rows.append(f"  shipping refunded: {format_cny(self.shipping_refund_cents)}")
        if self.pickup_fee_cents:
            rows.append(f"  pickup fee: -{format_cny(self.pickup_fee_cents)}")
        if self.already_refunded_cents:
            rows.append(
                f"  already refunded on this order: {format_cny(self.already_refunded_cents)} "
                f"(remaining refundable {format_cny(self.remaining_refundable_cents)})"
            )
        rows.append(f"  TOTAL REFUND: {format_cny(self.total_cents)}")

        if self.eligible and self.blockers:
            rows.append("  notes: " + "; ".join(self.blockers))
        return "\n".join(rows)


def order_total_cents(order: dict[str, Any]) -> int:
    """What the customer actually paid: items, less coupon, plus shipping."""
    items = sum(i["unit_price_cents"] * i["qty"] for i in order["items"])
    return items - int(order.get("discount_cents", 0)) + int(order.get("shipping_cents", 0))


def quote_refund(
    order: dict[str, Any],
    returns: Iterable[dict[str, Any]],
    reason: str,
    *,
    now: Optional[datetime] = None,
) -> RefundQuote:
    """Price a proposed return. Never mutates the order.

    Args:
        order: the order record.
        returns: `[{"sku": ..., "qty": ...}, ...]` — what is coming back.
        reason: one of `VALID_REASONS`.
        now: injected for tests, so the return-window arithmetic is not a
            function of the day the suite happens to run.
    """
    if reason not in VALID_REASONS:
        raise RefundError(
            f"unknown reason {reason!r}; valid reasons: {', '.join(sorted(VALID_REASONS))}"
        )

    wanted = {str(r["sku"]): int(r.get("qty", 1)) for r in returns}
    if not wanted:
        raise RefundError("no items specified; pass at least one sku to return")

    by_sku = {i["sku"]: i for i in order["items"]}
    unknown = [s for s in wanted if s not in by_sku]
    if unknown:
        raise RefundError(
            f"sku(s) {', '.join(unknown)} are not on order {order['order_id']}; "
            f"it contains: {', '.join(by_sku)}"
        )
    for sku, qty in wanted.items():
        if qty < 1:
            raise RefundError(f"qty for {sku} must be at least 1")
        if qty > by_sku[sku]["qty"]:
            raise RefundError(
                f"cannot return {qty} of {sku}; the order only has {by_sku[sku]['qty']}"
            )

    at_fault = reason in MERCHANT_FAULT_REASONS
    quote = RefundQuote(
        order_id=order["order_id"],
        reason=reason,
        merchant_at_fault=at_fault,
        eligible=True,
        order_total_cents=order_total_cents(order),
        already_refunded_cents=sum(int(r["amount_cents"]) for r in order.get("refunds", [])),
    )

    # -- eligibility ------------------------------------------------------- #

    status = order.get("status")
    if status != "delivered":
        if reason == "not_delivered":
            quote.blockers.append(
                f"order is {status}; treat as a lost-parcel claim, not a return"
            )
        else:
            quote.eligible = False
            quote.blockers.append(
                f"order is {status}, not delivered — nothing to return yet; "
                "cancel the order instead"
            )

    age = days_since(order.get("delivered_at"), now)
    windows = {by_sku[s]["category"] for s in wanted}
    for cat in sorted(windows):
        pol = CATEGORY_POLICY[cat]
        if age is not None and age > pol["return_window_days"] and not at_fault:
            quote.eligible = False
            quote.blockers.append(
                f"{cat} return window is {pol['return_window_days']} days; "
                f"this order was delivered {age} days ago"
            )
        if not pol["opened_returnable"] and not at_fault:
            opened = [s for s in wanted if by_sku[s]["category"] == cat and by_sku[s].get("opened")]
            if opened:
                quote.eligible = False
                quote.blockers.append(
                    f"{cat} items cannot be returned once opened ({', '.join(opened)})"
                )

    # -- per-line arithmetic ------------------------------------------------ #

    # Coupon shares are computed over *all* lines, then the returned portion of
    # each line takes its pro-rata slice. Allocating over only the returned lines
    # would hand them the whole coupon and refund too little.
    all_subtotals = [i["unit_price_cents"] * i["qty"] for i in order["items"]]
    shares = allocate_discount(all_subtotals, int(order.get("discount_cents", 0)))

    for idx, item in enumerate(order["items"]):
        sku = item["sku"]
        if sku not in wanted:
            continue
        qty = wanted[sku]
        list_cents = item["unit_price_cents"] * qty
        # Within a line, the coupon share splits by quantity.
        share = _round_half_up(shares[idx] * qty, item["qty"])
        paid = list_cents - share

        pol = CATEGORY_POLICY[item["category"]]
        fee_pct = 0 if at_fault else int(pol["restocking_fee_pct"])
        fee = _round_half_up(paid * fee_pct, 100)

        quote.lines.append(
            LineQuote(
                sku=sku,
                name=item["name"],
                category=item["category"],
                qty_returned=qty,
                list_cents=list_cents,
                discount_share_cents=share,
                paid_cents=paid,
                restocking_fee_cents=fee,
                refund_cents=paid - fee,
            )
        )

    # -- order-level adjustments -------------------------------------------- #

    returning_everything = all(
        wanted.get(i["sku"], 0) == i["qty"] for i in order["items"]
    )
    if at_fault and returning_everything:
        quote.shipping_refund_cents = int(order.get("shipping_cents", 0))
    elif at_fault and not returning_everything and order.get("shipping_cents"):
        quote.blockers.append(
            "shipping is only refunded when the whole order goes back"
        )

    if any(l.category == "furniture" for l in quote.lines) and not at_fault:
        quote.pickup_fee_cents = PICKUP_FEE_CENTS
        quote.blockers.append(
            f"furniture pickup fee {format_cny(PICKUP_FEE_CENTS)} applies "
            "(waived only when the merchant is at fault)"
        )

    if quote.total_cents > quote.remaining_refundable_cents:
        quote.eligible = False
        quote.blockers.append(
            f"quote {format_cny(quote.total_cents)} exceeds the remaining refundable "
            f"balance {format_cny(quote.remaining_refundable_cents)} on this order"
        )

    return quote
