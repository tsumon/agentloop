"""After-sales tools: the ones a support agent would actually be given.

The interesting design question in a domain tool pack is not "what can the agent
do" but "what must it be unable to do by accident". Three answers show up here:

* **Exactly one tool moves money.** `issue_refund` is the only `dangerous=True`
  tool in the pack. Everything else reads. That keeps approval prompts rare
  enough that a human still reads them.

* **`issue_refund` re-prices server-side and ignores the model's arithmetic.**
  The model passes an amount, but it is treated as a *claim to check*, not an
  instruction to execute. If it disagrees with the recomputed quote the call is
  rejected with both numbers. A refund agent that pays out whatever the model
  says is one hallucinated decimal point away from a very bad afternoon.

* **Refunds are idempotent.** A retried tool call — the loop's own retry, a
  double-submitted approval, a model that repeats itself — must not pay twice.
  Callers pass an idempotency key; a repeat returns the original receipt.

The store is per-registry rather than module-global so two agents in one process
cannot refund out of each other's ledger.
"""

from __future__ import annotations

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
# store
# --------------------------------------------------------------------------- #


@dataclass
class RetailStore:
    """In-memory order book for one agent session.

    A real deployment swaps this for the order service; the tool signatures do
    not change, which is the point of keeping the data access behind a small
    object rather than reaching into module state from inside the tools.
    """

    orders: dict[str, dict[str, Any]] = field(default_factory=fresh_orders)
    tickets: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    #: Injected so eval runs are not a function of today's date.
    now: Optional[datetime] = None

    #: refund receipts keyed by idempotency key
    _receipts: dict[str, dict[str, Any]] = field(default_factory=dict)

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
# rendering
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
        # Aliases are rendered so the model can map a customer's own words —
        # "键盘", "the keyboard" — onto a SKU without a second lookup. They are
        # part of the observation for the same reason the prices are: the model
        # should not have to already know them.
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
# registry
# --------------------------------------------------------------------------- #


def build_retail_registry(
    store: Optional[RetailStore] = None,
    *,
    registry: Optional[ToolRegistry] = None,
    max_auto_refund_cents: int = 50_000,
) -> tuple[ToolRegistry, RetailStore]:
    """Build the after-sales tool pack.

    Args:
        store: order book to operate on. A fresh one is created if omitted.
        registry: add to an existing registry instead of a new one, so the
            generic tools (calculator, now) can sit alongside these.
        max_auto_refund_cents: hard ceiling this agent may ever pay out. Distinct
            from approval: approval asks a human, this refuses outright. Both
            exist because "a human clicked yes" is not a control you want as the
            only thing between a model and an unbounded payout.
    """
    reg = registry or ToolRegistry()
    st = store or RetailStore()

    # -- lookup ------------------------------------------------------------- #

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

    # -- quoting ------------------------------------------------------------ #

    # Named explicitly because the Python identifier has to differ from the
    # `quote_refund` helper imported from `refunds`; the model sees the clean name.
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

    # -- the one dangerous tool --------------------------------------------- #

    @reg.tool(dangerous=True, tags=["retail", "money"])
    def issue_refund(
        order_id: str,
        skus: str,
        reason: str,
        amount: str,
        idempotency_key: str,
        quantities: str = "",
    ) -> str:
        """Pay a refund to the customer. This moves real money and cannot be
        undone from here. Call quote_refund first and pass its exact total as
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
        key = idempotency_key.strip()
        if not key:
            raise ToolError("idempotency_key is required so a retry cannot pay twice")
        if key in st._receipts:  # noqa: SLF001
            prior = st._receipts[key]  # noqa: SLF001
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

        # The check that makes the model's arithmetic non-load-bearing.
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
    """The retail pack plus the generic tools a support agent still needs.

    `calculator` is included on purpose even though `quote_refund` does the
    money arithmetic: customers ask incidental questions ("how much per item if
    I split this three ways") and without it the model does mental arithmetic
    and gets it wrong. `now` is included because return windows are relative to
    today and the model's idea of today is whenever its training data stopped.
    """
    from ...tools.builtins import SandboxConfig, build_default_registry

    base = build_default_registry(
        SandboxConfig(root=None, allow_network=False, allow_python=False)
    )
    return build_retail_registry(store, registry=base, **kwargs)
