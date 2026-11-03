"""售后工具：真会交到一个客服 Agent 手上的那一套。

领域工具包里真正值得琢磨的设计问题不是「Agent 能做什么」，而是「什么事必须让它
没办法误伤」。这里有三个答案：

* **有且只有一个工具会动钱。** `issue_refund` 是整个包里唯一 `dangerous=True` 的
  工具，其余全是读。这样审批提示才稀少到人还愿意读一眼。

* **`issue_refund` 在服务端重新算一遍，不信模型的算术。** 模型确实会传一个金额
  过来，但那被当成**一个待核对的声明**，不是一条待执行的指令。和重算出来的报价对
  不上，这次调用就被拒掉，并且把两个数都告诉它。一个模型说多少就打多少的退款
  Agent，离一个很难受的下午只差一个飘掉的小数点。

* **退款是幂等的。** 一次被重试的工具调用——循环自己的重试、被重复提交的审批、
  自己复读的模型——都不能打两次款。调用方要传一个幂等键；重复的请求返回的是原来
  那张凭证。

store 挂在 registry 上而不是模块全局，这样同一个进程里的两个 Agent 不会从对方的
账本上退钱。
"""

from __future__ import annotations

import threading

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from ...errors import ToolDenied, ToolError
from ...tools.registry import ToolRegistry
from .data import (
    CATEGORY_POLICY,
    CUSTOMERS,
    SHIPMENTS,
    VALID_REASONS,
    format_cny,
    fresh_orders,
    parse_cny,
)
from .refunds import RefundError, order_total_cents, quote_refund

# --------------------------------------------------------------------------- #
# 订单存储
# --------------------------------------------------------------------------- #


@dataclass
class RetailStore:
    """一次 Agent 会话用的内存订单簿。

    真上线的时候把它换成订单服务就行，工具签名一个都不用改——把数据访问收在一个小
    对象后面、而不是让工具直接摸模块状态，图的就是这个。
    """

    orders: dict[str, dict[str, Any]] = field(default_factory=fresh_orders)
    tickets: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    #: 注入进来的，这样评测结果就不取决于今天是几号。
    now: Optional[datetime] = None

    #: 退款凭证，按幂等键索引
    _receipts: dict[str, dict[str, Any]] = field(default_factory=dict)

    _lock: Any = field(default_factory=threading.RLock, repr=False)

    def clock(self) -> datetime:
        return self.now or datetime.now(timezone.utc)

    def get(self, order_id: str) -> dict[str, Any]:
        key = str(order_id).strip().upper()
        if key not in self.orders:
            raise ToolError(
                f"no order {order_id!r}. Known orders: {', '.join(sorted(self.orders))}. "
                "If the customer gave a phone number, call find_orders first."
            )
        return self.orders[key]


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #


def _render_order(order: dict[str, Any]) -> str:
    lines = [
        f"Order {order['order_id']}  ({order['status']})",
        f"  customer: {order['customer_id']}",
        f"  placed:   {order['placed_at']}",
        f"  delivered:{order.get('delivered_at') or ' —'}",
        f"  tracking: {order.get('tracking_no') or '—'}",
        "  items:",
    ]
    for i in order["items"]:
        # 把别名也渲染出来，让模型能直接把客户自己的说法——「键盘」、"the keyboard"
        # ——映射到 SKU 上，不用再查一次。别名之所以属于观察内容，理由和价格一样：
        # 不该指望模型本来就知道。
        alias = "|".join(i.get("aliases") or [])
        lines.append(
            f"    {i['sku']}  {i['name']}"
            + (f" [别名: {alias}]" if alias else "")
            + f"  x{i['qty']}  "
            f"{format_cny(i['unit_price_cents'])} each  "
            f"[{i['category']}{', opened' if i.get('opened') else ''}]"
        )
    if order.get("discount_cents"):
        lines.append(f"  order coupon: -{format_cny(order['discount_cents'])} (applies across all lines)")
    lines.append(f"  shipping: {format_cny(order.get('shipping_cents', 0))}")
    lines.append(f"  order total paid: {format_cny(order_total_cents(order))}")

    refunds = order.get("refunds") or []
    if refunds:
        done = sum(r["amount_cents"] for r in refunds)
        lines.append(f"  refunds already issued: {format_cny(done)}")
        for r in refunds:
            lines.append(f"    {r['refund_id']}  {format_cny(r['amount_cents'])}  {r['reason']}  {r['created_at']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #


def build_retail_registry(
    store: Optional[RetailStore] = None,
    *,
    registry: Optional[ToolRegistry] = None,
    max_auto_refund_cents: int = 50_000,
) -> tuple[ToolRegistry, RetailStore]:
    """构建售后工具包。

    Args:
        store: 要操作的订单簿。不传就新建一个。
        registry: 加到一个已有的 registry 上而不是新建，这样通用工具
            （calculator、now）能和这些工具并排放着。
        max_auto_refund_cents: 这个 Agent 打款金额的硬上限。和审批不是一回事：
            审批是去问人，这个是直接拒绝。两者都要有，因为「有个人点了同意」这种
            控制手段，你不会想让它成为模型和一笔无上限打款之间唯一的闸门。
    """
    reg = registry or ToolRegistry()
    st = store or RetailStore()

    # -- 查询 --------------------------------------------------------------- #

    @reg.tool(tags=["retail"])
    def get_order(order_id: str) -> str:
        """Look up one order: status, line items, prices, coupon and any refunds
        already issued. Start here for almost any after-sales question — the
        prices you need for a refund are on the order, not in your memory.

        Args:
            order_id: e.g. "SO-1002".
        """
        return _render_order(st.get(order_id))

    @reg.tool(tags=["retail"])
    def find_orders(phone: str = "", customer_id: str = "") -> str:
        """Find a customer's orders by phone number or customer id. Use when the
        customer does not quote an order number.

        Args:
            phone: mobile number as the customer gave it.
            customer_id: e.g. "C-77", if already known.
        """
        cid = customer_id.strip().upper()
        if not cid:
            digits = re.sub(r"\D", "", phone)
            if not digits:
                raise ToolError("give either a phone number or a customer_id")
            match = next((c for c in CUSTOMERS.values() if c["phone"] == digits), None)
            if match is None:
                raise ToolError(f"no customer with phone {phone!r}")
            cid = match["customer_id"]

        if cid not in CUSTOMERS:
            raise ToolError(f"no customer {cid!r}")

        cust = CUSTOMERS[cid]
        found = [o for o in st.orders.values() if o["customer_id"] == cid]
        if not found:
            return f"{cust['name']} ({cid}, {cust['tier']} tier) has no orders."

        head = f"{cust['name']} ({cid}, {cust['tier']} tier, joined {cust['joined']}) — {len(found)} order(s):"
        rows = [
            f"  {o['order_id']}  {o['status']:<11} {o['placed_at'][:10]}  "
            f"{format_cny(order_total_cents(o))}"
            for o in sorted(found, key=lambda o: o["placed_at"], reverse=True)
        ]
        return "\n".join([head, *rows])

    @reg.tool(tags=["retail"])
    def return_policy(category: str = "") -> str:
        """The return rules: windows, restocking fees, and what voids a return.
        Look this up rather than assuming — the numbers differ per category and
        are not guessable.

        Args:
            category: one of electronics, apparel, grocery, furniture. Omit for all.
        """
        cats = [category.strip().lower()] if category.strip() else sorted(CATEGORY_POLICY)
        unknown = [c for c in cats if c not in CATEGORY_POLICY]
        if unknown:
            raise ToolError(
                f"unknown category {unknown[0]!r}; known: {', '.join(sorted(CATEGORY_POLICY))}"
            )
        out = []
        for c in cats:
            p = CATEGORY_POLICY[c]
            out.append(
                f"{c}: return within {p['return_window_days']} days of delivery; "
                f"restocking fee {p['restocking_fee_pct']}%; "
                f"opened items {'returnable' if p['opened_returnable'] else 'NOT returnable'}. "
                f"{p['note']}"
            )
        out.append(
            "Merchant-fault reasons (" + ", ".join(sorted(VALID_REASONS & {"defective", "wrong_item", "damaged_in_transit", "not_delivered"}))
            + ") waive the restocking fee, refund shipping when the whole order goes back, "
            "and waive the furniture pickup fee."
        )
        return "\n".join(out)

    @reg.tool(reads_external=True, tags=["retail"])
    def track_shipment(tracking_no: str) -> str:
        """Check a parcel's status with the carrier.

        Args:
            tracking_no: the carrier tracking number from the order.
        """
        key = tracking_no.strip().upper()
        if key not in SHIPMENTS:
            raise ToolError(f"carrier has no record of {tracking_no!r}")
        s = SHIPMENTS[key]
        return f"{key} via {s['carrier']}: {s['status']}\n  last event: {s['last_event']}"

    # -- 报价 --------------------------------------------------------------- #

    # 这里显式指定 name，因为 Python 标识符必须和从 `refunds` 导入的 `quote_refund`
    # 区分开；而模型看到的仍然是那个干净的名字。
    @reg.tool(name="quote_refund", tags=["retail"])
    def quote_refund_tool(order_id: str, skus: str, reason: str, quantities: str = "") -> str:
        """Price a proposed return exactly: coupon proration, restocking fees,
        shipping and prior refunds. Always call this before issue_refund — it is
        the authoritative amount, and doing the arithmetic yourself will be wrong
        on any order with a coupon.

        Args:
            order_id: e.g. "SO-1002".
            skus: comma-separated SKUs being returned, e.g. "EL-KBD-07,EL-MOUSE-02".
            reason: one of defective, wrong_item, damaged_in_transit, not_delivered,
                changed_mind, too_small, too_large, found_cheaper, late_delivery.
            quantities: comma-separated counts matching skus. Defaults to 1 each.
        """
        order = st.get(order_id)
        sku_list = [s.strip().upper() for s in skus.split(",") if s.strip()]
        if not sku_list:
            raise ToolError("skus is empty; pass at least one SKU from the order")

        if quantities.strip():
            try:
                qtys = [int(q.strip()) for q in quantities.split(",") if q.strip()]
            except ValueError:
                raise ToolError(f"quantities must be integers, got {quantities!r}") from None
            if len(qtys) != len(sku_list):
                raise ToolError(
                    f"got {len(sku_list)} skus but {len(qtys)} quantities; they must match"
                )
        else:
            qtys = [1] * len(sku_list)

        try:
            q = quote_refund(
                order,
                [{"sku": s, "qty": n} for s, n in zip(sku_list, qtys)],
                reason.strip().lower(),
                now=st.clock(),
            )
        except RefundError as exc:
            raise ToolError(str(exc)) from None

        return q.render()

    # -- 唯一那个危险工具 --------------------------------------------------- #

    @reg.tool(dangerous=True, tags=["retail", "money"])
    def issue_refund(
        order_id: str,
        skus: str,
        reason: str,
        amount: str,
        idempotency_key: str,
        quantities: str = "",
    ) -> str:
        """Simulate a refund in the in-memory demo ledger. No money is moved. Call quote_refund first and pass its exact total as
        `amount`; the amount is verified server-side and the call is rejected if
        it disagrees.

        Args:
            order_id: e.g. "SO-1002".
            skus: comma-separated SKUs being returned.
            reason: the same reason you passed to quote_refund.
            amount: the total from quote_refund, e.g. "¥398.00" or "398.00".
            idempotency_key: a stable id for this refund, so a retry cannot pay
                twice. Reuse the same key if you are retrying the same refund.
            quantities: comma-separated counts matching skus. Defaults to 1 each.
        """
        with st._lock:
            key = idempotency_key.strip()
            if not key:
                raise ToolError("idempotency_key is required so a retry cannot pay twice")
            fingerprint = (order_id.strip().upper(), skus.strip().upper(),
                           reason.strip().lower(), parse_cny(amount), quantities.strip())
            if key in st._receipts:  # noqa: SLF001
                prior = st._receipts[key]  # noqa: SLF001
                if prior.get("request_fingerprint") != fingerprint:
                    raise ToolError("idempotency key conflicts with a different refund request")
                return (
                    f"already processed (idempotency key {key!r}): "
                    f"refund {prior['refund_id']} of {format_cny(prior['amount_cents'])} "
                    f"on {prior['order_id']}. No second payment was made."
                )

            order = st.get(order_id)
            sku_list = [s.strip().upper() for s in skus.split(",") if s.strip()]
            if quantities.strip():
                try:
                    qtys = [int(q.strip()) for q in quantities.split(",") if q.strip()]
                except ValueError:
                    raise ToolError(f"quantities must be integers, got {quantities!r}") from None
            else:
                qtys = [1] * len(sku_list)
            if len(qtys) != len(sku_list):
                raise ToolError(f"got {len(sku_list)} skus but {len(qtys)} quantities")

            try:
                claimed = parse_cny(amount)
            except ValueError as exc:
                raise ToolError(f"could not read amount {amount!r}: {exc}") from None

            try:
                q = quote_refund(
                    order,
                    [{"sku": s, "qty": n} for s, n in zip(sku_list, qtys)],
                    reason.strip().lower(),
                    now=st.clock(),
                )
            except RefundError as exc:
                raise ToolError(str(exc)) from None

            if not q.eligible:
                raise ToolDenied(
                    "this return is not eligible, so no refund was issued:\n"
                    + "\n".join(f"  - {b}" for b in q.blockers)
                )

            # 就是这一步，让模型的算术不再承重。
            if claimed != q.total_cents:
                raise ToolError(
                    f"amount mismatch: you asked to refund {format_cny(claimed)} but the "
                    f"authoritative quote is {format_cny(q.total_cents)}. Nothing was paid. "
                    f"Re-read the quote and retry with the exact total.\n\n{q.render()}"
                )

            if q.total_cents > max_auto_refund_cents:
                raise ToolDenied(
                    f"refund {format_cny(q.total_cents)} exceeds this agent's ceiling of "
                    f"{format_cny(max_auto_refund_cents)}. Escalate to a human instead."
                )

            refund_id = f"RF-{5100 + len(st._receipts) + len(order['refunds'])}"  # noqa: SLF001
            receipt = {
                "request_fingerprint": fingerprint,
                "return_lines": [{"sku": line.sku, "qty": line.qty_returned} for line in q.lines],
                "shipping_refund_cents": q.shipping_refund_cents,
                "refund_id": refund_id,
                "order_id": order["order_id"],
                "amount_cents": q.total_cents,
                "reason": q.reason,
                "created_at": st.clock().isoformat(timespec="seconds"),
                "idempotency_key": key,
            }
            order["refunds"].append(receipt)
            st._receipts[key] = receipt  # noqa: SLF001

            return (
                f"refunded {format_cny(q.total_cents)} on {order['order_id']} "
                f"(receipt {refund_id}, reason {q.reason}). "
                f"Remaining refundable on this order: "
                f"{format_cny(order_total_cents(order) - sum(r['amount_cents'] for r in order['refunds']))}."
            )

    @reg.tool(tags=["retail"])
    def escalate_to_human(order_id: str, summary: str, urgency: Literal["low", "normal", "high"] = "normal") -> str:
        """Hand the case to a human agent. Use when the policy does not cover the
        situation, the customer disputes the outcome, or the amount is above your
        ceiling. Escalating is always a valid answer and is better than guessing.

        Args:
            order_id: the order in question.
            summary: what you established and what you need a human to decide.
            urgency: low, normal or high.
        """
        order = st.get(order_id)
        ticket = {
            "ticket_id": f"TK-{9000 + len(st.tickets)}",
            "order_id": order["order_id"],
            "summary": summary,
            "urgency": urgency,
            "created_at": st.clock().isoformat(timespec="seconds"),
        }
        st.tickets.append(ticket)
        return f"escalated as {ticket['ticket_id']} ({urgency}). A human will pick this up."

    return reg, st


def build_support_agent_registry(
    store: Optional[RetailStore] = None, **kwargs: Any
) -> tuple[ToolRegistry, RetailStore]:
    """零售工具包，外加一个客服 Agent 仍然需要的那几个通用工具。

    `calculator` 是**故意**放进来的，哪怕算钱的活是 `quote_refund` 干的：客户会问
    一些顺带的问题（「这个分三份一份多少」），没有计算器模型就会心算，然后算错。
    `now` 要加是因为退货窗口是相对今天算的，而模型心目中的「今天」停在它训练数据
    结束的那一天。
    """
    from ...tools.builtins import SandboxConfig, build_default_registry

    base = build_default_registry(
        SandboxConfig(root=None, allow_network=False, allow_python=False)
    )
    return build_retail_registry(store, registry=base, **kwargs)
