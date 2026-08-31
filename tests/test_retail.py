"""退款算术与售后工具测试。

这些才是真能抓住「要花钱的 bug」的测试。运行时那批测试证明循环不会挂死；这一批
证明它不会多赔钱。

**钱的断言一律落在整数分上，绝不落在渲染出来的字符串上**——一个去 grep "¥337.50"
的测试，算术对的时候会过，格式化和算术朝相反方向各错一次的时候也照样会过。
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

#: 固定住，好让退货窗口的算术不依赖于跑测试的那一天。一个依赖时间的评测，就是一个
#: 会在十一月某个周二莫名其妙挂掉的测试。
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
# 金额原语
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
    """出现 `12.345` 就说明模型算错了。**默默四舍五入，会把一个查得出来的错误
    变成一个对不上账的错误。**"""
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
# 优惠分摊
# --------------------------------------------------------------------------- #


def test_allocation_sums_to_the_discount_exactly() -> None:
    """真正要紧的那条性质。各行分别独立取整，会凭空丢掉或者造出几分钱，而一张
    对不上账的优惠券，就是一张财务工单。"""
    subtotals = [45_000, 15_000]
    assert sum(allocate_discount(subtotals, 10_000)) == 10_000


@pytest.mark.parametrize(
    "subtotals,discount",
    [
        ([100, 100, 100], 10),      # 每份 3.33——除不尽
        ([1, 1, 1, 1, 1, 1, 1], 5),
        ([999, 1], 500),
        ([33, 33, 34], 99),
        ([12_345, 67_890, 11], 5_000),
    ],
)
def test_allocation_always_reconciles(subtotals: list[int], discount: int) -> None:
    shares = allocate_discount(subtotals, discount)
    # 各行分摊额之和必须**精确**等于券面额，多一分少一分都不行。
    assert sum(shares) == discount
    # 任何一行都不许被折到零以下，否则后面的退款会变成负数。
    assert all(0 <= s <= sub for s, sub in zip(shares, subtotals))


def test_allocation_is_deterministic() -> None:
    """平分不尽时的决胜规则不能依赖 dict 或 set 的顺序，否则评测会飘。"""
    a = allocate_discount([100, 100, 100], 10)
    b = allocate_discount([100, 100, 100], 10)
    assert a == b


def test_allocation_handles_degenerate_inputs() -> None:
    assert allocate_discount([], 100) == []
    assert allocate_discount([100, 200], 0) == [0, 0]
    # 券面额比购物车还大：全退，而且依然精确。
    assert allocate_discount([100, 200], 5_000) == [100, 200]


# --------------------------------------------------------------------------- #
# 优惠券按比例分摊的那个 bug
# --------------------------------------------------------------------------- #


def test_partial_return_of_a_discounted_order_prorates_the_coupon(store: RetailStore) -> None:
    """SO-1002：¥450 的键盘 + ¥150 的鼠标，整单减 ¥100。

    键盘分摊到的券是 450/600 * 100 = ¥75，所以客户为它实付 ¥375，再扣 10% 的电子类
    重新上架费，退款是 ¥337.50。**按「标价减手续费」退则会付出 ¥405——单单一行就多
    退了 ¥67.50。**
    """
    q = quote_refund(
        store.orders["SO-1002"], [{"sku": "EL-KBD-07", "qty": 1}], "changed_mind", now=NOW
    )

    assert q.lines[0].discount_share_cents == 7_500
    assert q.lines[0].paid_cents == 37_500
    assert q.lines[0].restocking_fee_cents == 3_750
    assert q.total_cents == 33_750
    assert q.total_cents != 40_500  # 那个读起来毫无破绽的错误答案


def test_returning_every_line_refunds_exactly_what_was_paid(store: RetailStore) -> None:
    """对账性质：逐行退款之和必须等于订单总额，绝不能更多。券按行分摊出 bug，
    坏掉的就是这一条。"""
    order = store.orders["SO-1002"]
    q = quote_refund(
        order,
        [{"sku": "EL-KBD-07", "qty": 1}, {"sku": "EL-MOUSE-02", "qty": 1}],
        "defective",
        now=NOW,
    )

    # defective => 不收重新上架费，运费（这单是 ¥0）也退回来
    assert q.total_cents == order_total_cents(order)
    assert q.total_cents == 50_000


def test_two_separate_partial_refunds_do_not_exceed_the_order(store: RetailStore) -> None:
    order = store.orders["SO-1002"]
    a = quote_refund(order, [{"sku": "EL-KBD-07", "qty": 1}], "defective", now=NOW)
    b = quote_refund(order, [{"sku": "EL-MOUSE-02", "qty": 1}], "defective", now=NOW)

    assert a.total_cents + b.total_cents == order_total_cents(order)


def test_per_unit_proration_within_a_line(store: RetailStore) -> None:
    """SO-1001 里有两件 T 恤。只退一件，就必须只退这一行的一半，而不是整行。"""
    q = quote_refund(
        store.orders["SO-1001"], [{"sku": "AP-TSHIRT-M", "qty": 1}], "too_small", now=NOW
    )

    assert q.lines[0].qty_returned == 1
    assert q.lines[0].list_cents == 8_900
    assert q.total_cents == 8_900  # 服饰类：不收重新上架费，这单也没有优惠券


# --------------------------------------------------------------------------- #
# 按责任方决定的规则
# --------------------------------------------------------------------------- #


def test_merchant_fault_waives_the_restocking_fee(store: RetailStore) -> None:
    order = store.orders["SO-1001"]
    mine = quote_refund(order, [{"sku": "EL-HDPH-01", "qty": 1}], "changed_mind", now=NOW)
    theirs = quote_refund(order, [{"sku": "EL-HDPH-01", "qty": 1}], "defective", now=NOW)

    assert mine.lines[0].restocking_fee_cents == 7_990   # ¥799 的 10%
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

    # SO-1003 是七月送达的，所以「改主意」退货同时也超期了；这里把手续费和退货
    # 资格分开断言。
    mine = quote_refund(order, [{"sku": "FN-CHAIR-03", "qty": 1}], "changed_mind", now=NOW)
    assert mine.pickup_fee_cents == 8_000


def test_total_never_goes_negative(store: RetailStore) -> None:
    """各项费用可能超过一笔小额退款。这时候答案是 ¥0 加一条 blocker——**因为退货
    反过来向客户收钱，永远不会是正确输出。**"""
    order = store.orders["SO-1003"]
    order["items"][0]["unit_price_cents"] = 1_000  # 比上门取件费还便宜

    q = quote_refund(order, [{"sku": "FN-CHAIR-03", "qty": 1}], "changed_mind", now=NOW)

    assert q.total_cents == 0


# --------------------------------------------------------------------------- #
# 退货资格
# --------------------------------------------------------------------------- #


def test_out_of_window_return_is_refused(store: RetailStore) -> None:
    """SO-1003 是 2026-07-02 送达的；家具类的窗口是 30 天。"""
    q = quote_refund(
        store.orders["SO-1003"], [{"sku": "FN-CHAIR-03", "qty": 1}], "changed_mind", now=NOW
    )

    assert q.eligible is False
    assert any("window" in b for b in q.blockers)


def test_merchant_fault_overrides_the_window(store: RetailStore) -> None:
    """质量问题发现得晚，那也还是商家的问题。"""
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
    """SO-1004 是一笔 ¥393 的订单，上面已经退过 ¥128 了。"""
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
# 输入校验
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
# 工具
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_only_issue_refund_requires_approval(retail) -> None:
    """这个工具包的安全叙事，浓缩成一条断言。"""
    reg, _ = retail

    gated = {t.name for t in reg.all() if t.dangerous}

    assert gated == {"issue_refund"}


@pytest.mark.asyncio
async def test_issue_refund_rejects_a_wrong_amount(retail) -> None:
    """最吃劲的那道检查：**模型算出来的数是一个说法，不是一道指令。**"""
    reg, st = retail

    r = await call(
        reg, "issue_refund", order_id="SO-1002", skus="EL-KBD-07",
        reason="changed_mind", amount="405.00", idempotency_key="k1",
    )

    assert r.ok is False
    assert "mismatch" in r.error
    assert "¥337.50" in r.error          # 顺手把正确的数字告诉模型
    assert st.orders["SO-1002"]["refunds"] == []   # 而且一分钱都没付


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
    """重试过的调用——循环重试、审批被点了两下、模型自己在重复——都不许付两次钱。"""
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
    """审批是去问人；上限是直接拒。两个都要有，因为**「有人点了同意」不足以成为
    一笔无上限付款的管控手段。**"""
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
    """错误文本就是 prompt 输入：模型会读它，然后重试。"""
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
