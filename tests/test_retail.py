"""Refund arithmetic and after-sales tool tests.

These are the tests that would actually catch a costly bug. The runtime tests
prove the loop does not hang; these prove it does not overpay.

Money assertions are on integer cents, never on rendered strings — a test that
greps for "¥337.50" passes when the arithmetic is right and also when the
formatter and the arithmetic are wrong in opposite directions.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from agentloop.domains.retail import (
    RetailStore,
    allocate_discount,
    build_support_agent_registry,
    quote_refund,
)
from agentloop.domains.retail.data import format_cny, parse_cny
from agentloop.domains.retail.refunds import RefundError, order_total_cents
from agentloop.types import ToolCall

#: Fixed so the return-window arithmetic does not depend on the day the suite
#: runs. A time-dependent eval is a test that fails on a Tuesday in November.
NOW = datetime(2026, 8, 31, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def store() -> RetailStore:
    return RetailStore(now=NOW)


@pytest.fixture
def retail(store: RetailStore):
    reg, st = build_support_agent_registry(store)
    return reg, st


async def call(reg, name: str, **kwargs):
    return await reg.execute(ToolCall(name=name, arguments=kwargs))


# --------------------------------------------------------------------------- #
# money primitives
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text,cents",
    [
        ("¥12.30", 1230), ("12.3", 1230), ("12", 1200), ("1,234.50", 123_450),
        ("0.05", 5), ("￥8", 800), (" 99.99 ", 9999), ("-5.00", -500),
    ],
)
def test_parse_cny(text: str, cents: int) -> None:
    assert parse_cny(text) == cents


def test_parse_cny_rejects_sub_cent_precision() -> None:
    """`12.345` means the model made an arithmetic error. Rounding it silently
    turns a detectable mistake into an unreconcilable one."""
    with pytest.raises(ValueError, match="sub-cent"):
        parse_cny("12.345")


@pytest.mark.parametrize("bad", ["", "abc", "¥¥", "1.2.3"])
def test_parse_cny_rejects_junk(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_cny(bad)


@pytest.mark.parametrize(
    "cents,text", [(0, "¥0.00"), (5, "¥0.05"), (1230, "¥12.30"), (-500, "-¥5.00")]
)
def test_format_cny(cents: int, text: str) -> None:
    assert format_cny(cents) == text


# --------------------------------------------------------------------------- #
# discount allocation
# --------------------------------------------------------------------------- #


def test_allocation_sums_to_the_discount_exactly() -> None:
    """The property that matters. Rounding each share independently loses or
    invents cents, and a coupon that does not reconcile is a finance ticket."""
    subtotals = [45_000, 15_000]
    assert sum(allocate_discount(subtotals, 10_000)) == 10_000


@pytest.mark.parametrize(
    "subtotals,discount",
    [
        ([100, 100, 100], 10),      # 3.33 each — indivisible
        ([1, 1, 1, 1, 1, 1, 1], 5),
        ([999, 1], 500),
        ([33, 33, 34], 99),
        ([12_345, 67_890, 11], 5_000),
    ],
)
def test_allocation_always_reconciles(subtotals: list[int], discount: int) -> None:
    shares = allocate_discount(subtotals, discount)
    assert sum(shares) == discount
    # No line may be discounted below zero, or refunds go negative later.
    assert all(0 <= s <= sub for s, sub in zip(shares, subtotals))


def test_allocation_is_deterministic() -> None:
    """Tie-breaking must not depend on dict or set ordering, or evals flake."""
    a = allocate_discount([100, 100, 100], 10)
    b = allocate_discount([100, 100, 100], 10)
    assert a == b


def test_allocation_handles_degenerate_inputs() -> None:
    assert allocate_discount([], 100) == []
    assert allocate_discount([100, 200], 0) == [0, 0]
    # Coupon larger than the basket: refund everything, still exact.
    assert allocate_discount([100, 200], 5_000) == [100, 200]


# --------------------------------------------------------------------------- #
# the coupon-proration bug
# --------------------------------------------------------------------------- #


def test_partial_return_of_a_discounted_order_prorates_the_coupon(store: RetailStore) -> None:
    """SO-1002: ¥450 keyboard + ¥150 mouse, ¥100 off the order.

    The keyboard's share of the coupon is 450/600 * 100 = ¥75, so the customer
    paid ¥375 for it, and a 10% electronics restocking fee makes the refund
    ¥337.50. Refunding list-price-minus-fee would pay ¥405 — ¥67.50 too much on
    a single line.
    """
    q = quote_refund(
        store.orders["SO-1002"], [{"sku": "EL-KBD-07", "qty": 1}], "changed_mind", now=NOW
    )

    assert q.lines[0].discount_share_cents == 7_500
    assert q.lines[0].paid_cents == 37_500
    assert q.lines[0].restocking_fee_cents == 3_750
    assert q.total_cents == 33_750
    assert q.total_cents != 40_500  # the naive answer


def test_returning_every_line_refunds_exactly_what_was_paid(store: RetailStore) -> None:
    """The reconciliation property: line-by-line refunds must sum to the order
    total, never more. This is what a per-line coupon bug breaks."""
    order = store.orders["SO-1002"]
    q = quote_refund(
        order,
        [{"sku": "EL-KBD-07", "qty": 1}, {"sku": "EL-MOUSE-02", "qty": 1}],
        "defective",
        now=NOW,
    )

    # defective => no restocking fee, and shipping (¥0 here) comes back
    assert q.total_cents == order_total_cents(order)
    assert q.total_cents == 50_000


def test_two_separate_partial_refunds_do_not_exceed_the_order(store: RetailStore) -> None:
    order = store.orders["SO-1002"]
    a = quote_refund(order, [{"sku": "EL-KBD-07", "qty": 1}], "defective", now=NOW)
    b = quote_refund(order, [{"sku": "EL-MOUSE-02", "qty": 1}], "defective", now=NOW)

    assert a.total_cents + b.total_cents == order_total_cents(order)


def test_per_unit_proration_within_a_line(store: RetailStore) -> None:
    """SO-1001 has two t-shirts. Returning one must refund half that line's
    share, not the whole line."""
    q = quote_refund(
        store.orders["SO-1001"], [{"sku": "AP-TSHIRT-M", "qty": 1}], "too_small", now=NOW
    )

    assert q.lines[0].qty_returned == 1
    assert q.lines[0].list_cents == 8_900
    assert q.total_cents == 8_900  # apparel: no restocking fee, no coupon on this order


# --------------------------------------------------------------------------- #
# fault-driven rules
# --------------------------------------------------------------------------- #


def test_merchant_fault_waives_the_restocking_fee(store: RetailStore) -> None:
    order = store.orders["SO-1001"]
    mine = quote_refund(order, [{"sku": "EL-HDPH-01", "qty": 1}], "changed_mind", now=NOW)
    theirs = quote_refund(order, [{"sku": "EL-HDPH-01", "qty": 1}], "defective", now=NOW)

    assert mine.lines[0].restocking_fee_cents == 7_990   # 10% of ¥799
    assert theirs.lines[0].restocking_fee_cents == 0
    assert theirs.total_cents > mine.total_cents


def test_shipping_returns_only_on_a_full_merchant_fault_return(store: RetailStore) -> None:
    order = store.orders["SO-1001"]

    partial = quote_refund(order, [{"sku": "EL-HDPH-01", "qty": 1}], "defective", now=NOW)
    assert partial.shipping_refund_cents == 0
    assert any("whole order" in b for b in partial.blockers)

    full = quote_refund(
        order,
        [{"sku": "EL-HDPH-01", "qty": 1}, {"sku": "AP-TSHIRT-M", "qty": 2}],
        "defective",
        now=NOW,
    )
    assert full.shipping_refund_cents == 1_200


def test_customer_fault_full_return_does_not_refund_shipping(store: RetailStore) -> None:
    full = quote_refund(
        store.orders["SO-1001"],
        [{"sku": "EL-HDPH-01", "qty": 1}, {"sku": "AP-TSHIRT-M", "qty": 2}],
        "changed_mind",
        now=NOW,
    )
    assert full.shipping_refund_cents == 0


def test_furniture_pickup_fee_applies_unless_merchant_at_fault(store: RetailStore) -> None:
    order = store.orders["SO-1003"]

    theirs = quote_refund(order, [{"sku": "FN-CHAIR-03", "qty": 1}], "defective", now=NOW)
    assert theirs.pickup_fee_cents == 0

    # SO-1003 was delivered in July, so a change-of-mind return is also out of
    # window; assert the fee independently of eligibility.
    mine = quote_refund(order, [{"sku": "FN-CHAIR-03", "qty": 1}], "changed_mind", now=NOW)
    assert mine.pickup_fee_cents == 8_000


def test_total_never_goes_negative(store: RetailStore) -> None:
    """Fees can exceed a small refund. The answer is ¥0 and a blocker — charging
    a customer for returning something is never the right output."""
    order = store.orders["SO-1003"]
    order["items"][0]["unit_price_cents"] = 1_000  # cheaper than the pickup fee

    q = quote_refund(order, [{"sku": "FN-CHAIR-03", "qty": 1}], "changed_mind", now=NOW)

    assert q.total_cents == 0


# --------------------------------------------------------------------------- #
# eligibility
# --------------------------------------------------------------------------- #


def test_out_of_window_return_is_refused(store: RetailStore) -> None:
    """SO-1003 was delivered 2026-07-02; furniture allows 30 days."""
    q = quote_refund(
        store.orders["SO-1003"], [{"sku": "FN-CHAIR-03", "qty": 1}], "changed_mind", now=NOW
    )

    assert q.eligible is False
    assert any("window" in b for b in q.blockers)


def test_merchant_fault_overrides_the_window(store: RetailStore) -> None:
    """A defect discovered late is still the merchant's problem."""
    q = quote_refund(
        store.orders["SO-1003"], [{"sku": "FN-CHAIR-03", "qty": 1}], "defective", now=NOW
    )

    assert q.eligible is True


def test_undelivered_order_cannot_be_returned(store: RetailStore) -> None:
    q = quote_refund(
        store.orders["SO-1005"], [{"sku": "AP-JACKET-L", "qty": 1}], "changed_mind", now=NOW
    )

    assert q.eligible is False
    assert any("not delivered" in b for b in q.blockers)


def test_opened_grocery_is_not_returnable_but_spoilage_is(store: RetailStore) -> None:
    order = store.orders["SO-1004"]
    order["items"][0]["opened"] = True

    mine = quote_refund(order, [{"sku": "GR-COFFEE-1KG", "qty": 1}], "changed_mind", now=NOW)
    assert mine.eligible is False

    theirs = quote_refund(order, [{"sku": "GR-COFFEE-1KG", "qty": 1}], "damaged_in_transit", now=NOW)
    assert theirs.eligible is True


def test_prior_refunds_reduce_the_remaining_balance(store: RetailStore) -> None:
    """SO-1004 already has ¥128 refunded against a ¥393 order."""
    order = store.orders["SO-1004"]
    q = quote_refund(order, [{"sku": "GR-COFFEE-1KG", "qty": 1}], "damaged_in_transit", now=NOW)

    assert q.already_refunded_cents == 12_800
    assert q.remaining_refundable_cents == order_total_cents(order) - 12_800


def test_quote_exceeding_the_remaining_balance_is_blocked(store: RetailStore) -> None:
    order = store.orders["SO-1004"]
    order["refunds"].append(
        {"refund_id": "RF-X", "amount_cents": order_total_cents(order) - 100,
         "reason": "defective", "created_at": "2026-08-30T00:00:00+08:00",
         "idempotency_key": "x"}
    )

    q = quote_refund(order, [{"sku": "GR-COFFEE-1KG", "qty": 2}], "damaged_in_transit", now=NOW)

    assert q.eligible is False
    assert any("exceeds the remaining" in b for b in q.blockers)


# --------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------- #


def test_unknown_reason_is_rejected(store: RetailStore) -> None:
    with pytest.raises(RefundError, match="unknown reason"):
        quote_refund(store.orders["SO-1001"], [{"sku": "EL-HDPH-01"}], "bored_of_it", now=NOW)


def test_sku_not_on_the_order_is_rejected(store: RetailStore) -> None:
    with pytest.raises(RefundError, match="not on order"):
        quote_refund(store.orders["SO-1001"], [{"sku": "EL-KBD-07"}], "defective", now=NOW)


def test_returning_more_than_was_bought_is_rejected(store: RetailStore) -> None:
    with pytest.raises(RefundError, match="only has"):
        quote_refund(
            store.orders["SO-1001"], [{"sku": "AP-TSHIRT-M", "qty": 5}], "too_small", now=NOW
        )


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_only_issue_refund_requires_approval(retail) -> None:
    """The pack's safety story in one assertion."""
    reg, _ = retail

    gated = {t.name for t in reg.all() if t.dangerous}

    assert gated == {"issue_refund"}


@pytest.mark.asyncio
async def test_issue_refund_rejects_a_wrong_amount(retail) -> None:
    """The load-bearing check: the model's arithmetic is a claim, not an order."""
    reg, st = retail

    r = await call(
        reg, "issue_refund", order_id="SO-1002", skus="EL-KBD-07",
        reason="changed_mind", amount="405.00", idempotency_key="k1",
    )

    assert r.ok is False
    assert "mismatch" in r.error
    assert "¥337.50" in r.error          # tells the model the right number
    assert st.orders["SO-1002"]["refunds"] == []   # and pays nothing


@pytest.mark.asyncio
async def test_issue_refund_pays_the_verified_amount(retail) -> None:
    reg, st = retail

    r = await call(
        reg, "issue_refund", order_id="SO-1002", skus="EL-KBD-07",
        reason="changed_mind", amount="337.50", idempotency_key="k1",
    )

    assert r.ok is True
    assert [x["amount_cents"] for x in st.orders["SO-1002"]["refunds"]] == [33_750]


@pytest.mark.asyncio
async def test_refunds_are_idempotent(retail) -> None:
    """A retried call — loop retry, double-clicked approval, repeating model —
    must not pay twice."""
    reg, st = retail
    args = dict(
        order_id="SO-1002", skus="EL-KBD-07", reason="changed_mind",
        amount="337.50", idempotency_key="same-key",
    )

    first = await call(reg, "issue_refund", **args)
    second = await call(reg, "issue_refund", **args)

    assert first.ok and second.ok
    assert "already processed" in second.content
    assert len(st.orders["SO-1002"]["refunds"]) == 1


@pytest.mark.asyncio
async def test_refund_above_the_ceiling_is_denied(store: RetailStore) -> None:
    """Approval asks a human; the ceiling refuses outright. Both exist because
    "someone clicked yes" is not a sufficient control on an unbounded payout."""
    reg, st = build_support_agent_registry(store, max_auto_refund_cents=10_000)

    r = await call(
        reg, "issue_refund", order_id="SO-1002", skus="EL-KBD-07",
        reason="changed_mind", amount="337.50", idempotency_key="k",
    )

    assert r.ok is False
    assert "ceiling" in r.error
    assert st.orders["SO-1002"]["refunds"] == []


@pytest.mark.asyncio
async def test_ineligible_return_is_refused_at_payment_time(retail) -> None:
    reg, st = retail

    r = await call(
        reg, "issue_refund", order_id="SO-1003", skus="FN-CHAIR-03",
        reason="changed_mind", amount="1019.15", idempotency_key="k",
    )

    assert r.ok is False
    assert st.orders["SO-1003"]["refunds"] == []


@pytest.mark.asyncio
async def test_find_orders_by_phone(retail) -> None:
    reg, _ = retail

    r = await call(reg, "find_orders", phone="138-0000-0077")

    assert r.ok is True
    assert "SO-1001" in r.content and "SO-1002" in r.content


@pytest.mark.asyncio
async def test_unknown_order_error_names_the_alternatives(retail) -> None:
    """Error text is prompt input: the model reads it and retries."""
    reg, _ = retail

    r = await call(reg, "get_order", order_id="SO-9999")

    assert r.ok is False
    assert "SO-1001" in r.error


@pytest.mark.asyncio
async def test_quote_refund_tool_is_registered_under_its_clean_name(retail) -> None:
    reg, _ = retail

    assert "quote_refund" in reg.names()
    assert "quote_refund_tool" not in reg.names()

    r = await call(
        reg, "quote_refund", order_id="SO-1002", skus="EL-KBD-07", reason="changed_mind"
    )
    assert r.ok is True
    assert "¥337.50" in r.content


@pytest.mark.asyncio
async def test_mismatched_sku_and_quantity_counts_are_rejected(retail) -> None:
    reg, _ = retail

    r = await call(
        reg, "quote_refund", order_id="SO-1002",
        skus="EL-KBD-07,EL-MOUSE-02", reason="defective", quantities="1",
    )

    assert r.ok is False
    assert "match" in r.error
