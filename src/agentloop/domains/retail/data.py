"""售后场景的种子数据。

直接写在 Python 里而不是从数据库读，是为了让 `git clone && run` 在什么都没装的
情况下就能跑起来。但数据的形状是**刻意**照着真实订单服务的返回来的——嵌套的行项目、
订单级优惠、部分退款历史——因为退款 Agent 里所有有意思的 bug 都长在这个结构上，
不在传输层。

**金额全程是整数分。** 绝不用浮点。当输出是一笔退款金额的时候，`0.1 + 0.2 != 0.3`
就不是什么趣闻了，它是一张工单。这个模块对外的每一个金额都是以分为单位的 `int`，
换算成元只在边界上发生一次，在 `format_cny` 里。
"""

from __future__ import annotations

from typing import Any

# --------------------------------------------------------------------------- #
# 金额
# --------------------------------------------------------------------------- #


def format_cny(cents: int) -> str:
    """把整数分渲染成带两位小数的 ¥ 金额。

    分变成小数字符串的唯一出口。把换算收在一个函数里，意味着改一次舍入规则是一行
    diff，而不是一场全局搜捕。
    """
    sign = "-" if cents < 0 else ""
    cents = abs(int(cents))
    return f"{sign}¥{cents // 100}.{cents % 100:02d}"


def parse_cny(text: str) -> int:
    """把元的字符串解析成整数分。

    接受模型实际会吐出来的那些写法：`"¥12.30"`、`"12.3"`、`"12"`、`"1,234.5"`。
    遇到比分更细的精度直接拒绝，而不是悄悄四舍五入——模型要求退 `12.345`，说明它
    算错了，替它遮掉只会留下一笔差着零头、谁也追不到源头的账。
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
# 商品目录
# --------------------------------------------------------------------------- #

#: 分品类的退货窗口和手续费规则。真实的策略引擎比这复杂得多；这里的重点是 Agent
#: 必须**去查**这张表，而不是靠推断——这些数值是拍脑袋定的，猜不出来。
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

#: 判定为商家责任的原因。它同时驱动三条互相独立的规则——免手续费、退运费、免上门费
#: ——所以模型只要猜错其中一条，另外两条通常也跟着一起错。
MERCHANT_FAULT_REASONS = frozenset({"defective", "wrong_item", "damaged_in_transit", "not_delivered"})

VALID_REASONS = frozenset(
    MERCHANT_FAULT_REASONS | {"changed_mind", "too_small", "too_large", "found_cheaper", "late_delivery"}
)

PICKUP_FEE_CENTS = 8_000


# --------------------------------------------------------------------------- #
# 订单
# --------------------------------------------------------------------------- #

#: 每条订单都是一份快照，形状就是订单服务会返回的那个样子。
#:
#: `discount_cents` 是**订单级**优惠券，摊不到任何单独一行上。所以退一张带券订单里
#: 的某一行，要退的是这一行**按比例分摊之后**的金额，而不是它的标价——否则把每一行
#: 挨个退一遍，退出去的钱会比客户付的还多。这是退款逻辑里最常见的线上 bug，
#: SO-1002 这条数据就是专门用来抓它的。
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
        # 整单减 ¥100。两行商品，所以哪一行的标价都不等于客户实际为它付的钱。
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
        # 已经退过一部分。任何正确的 Agent 都必须把这笔减掉，而且 `issue_refund`
        # 必须拒绝超出剩余可退余额的请求。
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
             "created_at": "2026-08-29T12:31:00+08:00", "idempotency_key": "seed-rf-5001",
             "return_lines": [{"sku": "GR-COFFEE-1KG", "qty": 1}], "shipping_refund_cents": 0},
        ],
    },
    "SO-1005": {
        # 在途：还没签收，所以退货窗口根本还没开始算。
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

#: 模拟的物流轨迹，按运单号索引。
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
    """一份（差不多算）深的拷贝，这样某次运行退过的款不会漏到下一次去。

    测试和评测都是一次运行建一个 store。让它们共享模块级状态，会让失败取决于执行
    顺序，而那是最难查的一类 flaky。
    """
    import copy

    return copy.deepcopy(ORDERS)
