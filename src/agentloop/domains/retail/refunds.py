"""退款金额计算。

输入输出都是普通 dict 的纯函数，刻意和 `tools.py` 里的工具封装分开。这一刀切下去
赚了两次：这些函数可以在画面里完全没有 Agent 的情况下做单测；评测框架也可以直接
断言一个精确的整数，而不是在一堆文字里 grep 数字。

所有微妙之处都压在三条规则上，而且每一条我都见过它上线出事：

1. **订单级优惠券必须按行分摊。** 一张整单减 ¥100 的订单，按标价退掉其中一行，
   客户到手的钱就比他付的多；每一行都这么退，商家等于把这张券补贴了两遍。分摊用
   **最大余数法**，保证各行之和**正好**等于券的金额——如果每行各自四舍五入，会剩下
   一分钱的零头，最后是对账的人满世界追着它跑。

2. **责任归属一次决定三件事。** 收不收手续费、退不退运费、收不收家具上门费。这三件
   事分开想都很容易想明白，也很容易彼此不一致，所以它们全都由同一个
   `merchant_at_fault` 布尔值推出来。

3. **已退金额封住这次能退的上限。** 没有这一条，「退键盘」说两遍就会打两次款。
   上限是在 `issue_refund` 里执行的，不在这里——这个模块只报价，工具才落账——但
   报价里会带上剩余可退余额，让模型在开口之前就看得见。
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
    """请求本身算得通、但规则上不允许时抛这个。

    和 `ToolError` 分开，是为了让这个模块脱离工具层也能被 import；`tools.py` 会在
    边界上把它翻译过去。
    """


# --------------------------------------------------------------------------- #
# 辅助函数
# --------------------------------------------------------------------------- #


def _round_half_up(numerator: int, denominator: int) -> int:
    """整数除法，遇 .5 向远离零的方向进位。

    Python 的 `round()` 是银行家舍入——`round(2.5) == 2`——这在统计上是对的，在金额
    上是错的：不管哪国法规、哪个财务团队，默认的都是四舍五入。全程用整数做，还顺带
    保证了从头到尾没有一个浮点数被造出来过。
    """
    if denominator == 0:
        return 0
    sign = -1 if (numerator < 0) ^ (denominator < 0) else 1
    n, d = abs(numerator), abs(denominator)
    return sign * ((2 * n + d) // (2 * d))


def allocate_discount(line_subtotals: list[int], discount_cents: int) -> list[int]:
    """把订单级优惠拆到各行上，各行之和**正好**等于优惠总额。

    最大余数法：每一行先向下取整，剩下的零头分给「被砍得最狠」的那几行。换成每行
    各自按比例四舍五入，各份之和就会差个一两分，而这种一分钱的差额，正是财务六周
    之后才发现的经典问题。
    """
    total = sum(line_subtotals)
    if discount_cents <= 0 or total <= 0:
        return [0] * len(line_subtotals)
    if discount_cents >= total:
        # 券比整篮商品还大：全额退回，同样是精确的。
        return list(line_subtotals)

    exact = [discount_cents * sub for sub in line_subtotals]
    floors = [e // total for e in exact]
    remainder = discount_cents - sum(floors)

    # 按刚才丢掉的小数部分排序，大的在前。相等时用下标兜底，保证结果确定——一个
    # 依赖分摊顺序的评测不能 flaky。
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
# 报价
# --------------------------------------------------------------------------- #


@dataclass
class LineQuote:
    sku: str
    name: str
    category: str
    qty_returned: int
    list_cents: int           # 单价 * 退货件数
    discount_share_cents: int  # 摊到这些件上的优惠券份额
    paid_cents: int           # 客户实际为这些件付了多少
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
        # 夹到零：手续费原则上可能超过一笔很小的退款，而退一个负数等于因为客户退货
        # 反过来向他收钱。真出现这种情况，正确答案是 ¥0 加一条拦截理由，绝不是一笔
        # 扣款。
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
        """人和模型都读得懂的明细。

        返回表格而不是 JSON，因为这段东西是模型要转述给客户的，而你递给模型 JSON，
        它就倾向于把 JSON 原样粘出去。它需要的每个数字都在一行带标签的文字里。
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
    """客户实际付了多少：商品金额，减优惠券，加运费。"""
    items = sum(i["unit_price_cents"] * i["qty"] for i in order["items"])
    return items - int(order.get("discount_cents", 0)) + int(order.get("shipping_cents", 0))


def quote_refund(
    order: dict[str, Any],
    returns: Iterable[dict[str, Any]],
    reason: str,
    *,
    now: Optional[datetime] = None,
) -> RefundQuote:
    """给一次拟退货算钱。绝不修改 order。

    Args:
        order: 订单记录。
        returns: `[{"sku": ..., "qty": ...}, ...]` —— 要退回来的东西。
        reason: `VALID_REASONS` 之一。
        now: 测试注入用，这样退货窗口的算法就不取决于测试套件恰好在哪天跑。
    """
    if reason not in VALID_REASONS:
        raise RefundError(
            f"unknown reason {reason!r}; valid reasons: {', '.join(sorted(VALID_REASONS))}"
        )

    wanted: dict[str, int] = {}
    for returned in returns:
        sku = str(returned["sku"])
        if sku in wanted:
            raise RefundError(f"duplicate return sku {sku}")
        wanted[sku] = int(returned.get("qty", 1))
    previously_returned: dict[str, int] = {}
    for receipt in order.get("refunds", []):
        for line in receipt.get("return_lines", []):
            sku = str(line["sku"])
            previously_returned[sku] = previously_returned.get(sku, 0) + int(line["qty"])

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
        remaining_qty = by_sku[sku]["qty"] - previously_returned.get(sku, 0)
        if qty > remaining_qty:
            raise RefundError(
                f"cannot return {qty} of {sku}; the order only has {remaining_qty} units remaining unreturned"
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

    if any("return_lines" not in receipt for receipt in order.get("refunds", [])):
        quote.eligible = False
        quote.blockers.append("prior refund lacks item quantities; reconcile with a human before another refund")

    # -- 是否可退 ----------------------------------------------------------- #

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

    # -- 逐行计算 ----------------------------------------------------------- #

    # 优惠券份额是在**所有**行上算出来的，然后每行里被退掉的那部分再按比例切一刀。
    # 如果只在被退的那几行之间分摊，等于把整张券都压在它们身上，退出去的钱就少了。
    all_subtotals = [i["unit_price_cents"] * i["qty"] for i in order["items"]]
    shares = allocate_discount(all_subtotals, int(order.get("discount_cents", 0)))

    for idx, item in enumerate(order["items"]):
        sku = item["sku"]
        if sku not in wanted:
            continue
        qty = wanted[sku]
        list_cents = item["unit_price_cents"] * qty
        # 在一行内部，优惠券份额再按件数分。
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

    # -- 订单级调整 --------------------------------------------------------- #

    returning_everything = all(
        wanted.get(i["sku"], 0) + previously_returned.get(i["sku"], 0) == i["qty"] for i in order["items"]
    )
    if at_fault and returning_everything:
        quote.shipping_refund_cents = max(0, int(order.get("shipping_cents", 0)) -
            sum(int(r.get("shipping_refund_cents", 0)) for r in order.get("refunds", [])))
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
