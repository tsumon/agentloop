"""E-commerce after-sales: order lookup, refund quoting, refund payment.

Chosen over a toy domain because refunds put money on the line, which turns
three of the runtime's features from demos into requirements:

* **Approval gating** — `issue_refund` is the only tool that pays out, so the
  `dangerous` flag has an obvious referent and the human prompt is rare enough
  to still be read.
* **Server-side verification** — the model's arithmetic is checked against a
  recomputed quote before any money moves, so a hallucinated decimal point is a
  rejected tool call instead of an incident.
* **Mechanical evals** — "did it refund the right number of cents" needs no
  LLM judge. Coupon proration alone produces answers that are wrong in ways
  prose grading would wave through.
"""

from __future__ import annotations

from .data import CATEGORY_POLICY, CUSTOMERS, ORDERS, format_cny, parse_cny
from .refunds import RefundError, RefundQuote, allocate_discount, quote_refund
from .tools import RetailStore, build_retail_registry, build_support_agent_registry

__all__ = [
    "CATEGORY_POLICY",
    "CUSTOMERS",
    "ORDERS",
    "RefundError",
    "RefundQuote",
    "RetailStore",
    "allocate_discount",
    "build_retail_registry",
    "build_support_agent_registry",
    "format_cny",
    "parse_cny",
    "quote_refund",
]
