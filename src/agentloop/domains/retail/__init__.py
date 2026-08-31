"""电商售后：查订单、算退款、打款。

之所以不挑一个玩具场景，是因为退款真的要动钱，而这一下就把运行时的三个特性从
「演示」变成了「必需」：

* **审批门控** —— `issue_refund` 是唯一会打款的工具，所以 `dangerous` 这个 flag
  有了明确的指向，人工确认也稀少到还会有人真去读。
* **服务端校验** —— 动钱之前，模型算出来的金额要和重新算一遍的报价对上，所以小数点
  飘掉只会变成一次被拒的工具调用，而不是一次事故。
* **机械化评测** —— 「退的分数对不对」根本不需要 LLM 裁判。光是优惠券分摊这一项，
  就能产出那种「按文字判分一路放行、实际算错」的答案。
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
