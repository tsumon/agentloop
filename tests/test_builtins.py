"""内置工具集，以及离线 mock 的工具路由测试。

两件事放在同一个文件里，是因为它们是同一个承诺的两半：`git clone && run`，不用 key，
第一次就能看到一条正确的 agent 追踪。

沙箱那部分是安全的那一半。每一条被拦下的用例都是**真手法**，不是假想——`..` 穿越、
符号链接穿越、打云元数据的 SSRF。路由那部分是演示的那一半：**如果 mock 一上来就为
一道算术题去搜网页，项目自己最醒目的那句宣传，在别人读到第一行代码之前就已经被
屏幕上的画面否掉了。**
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentloop.errors import ToolDenied
from agentloop.providers.mock import MockProvider, _as_arithmetic
from agentloop.tools.builtins import (
    SandboxConfig,
    assert_url_allowed,
    build_default_registry,
    resolve_in_sandbox,
)
from agentloop.types import Message


# --------------------------------------------------------------------------- #
# 风险分级
# --------------------------------------------------------------------------- #


def test_only_irreversible_tools_require_approval(sandbox: SandboxConfig) -> None:
    """把 `dangerous` 和 `reads_external` 的分界钉死。

    `write_file` 和 `python` 会改东西。`http_get` 和 `web_search` 只是读。把这对
    只读工具标成 dangerous，就等于每次搜索前都弹一个确认框，而**一个一直在弹的
    提示，等于没人看的提示**——所以这里直接断言分级本身，而不是指望一句注释守得住
    这条线。
    """
    cfg = SandboxConfig(root=sandbox.root, allow_network=True, allow_python=True)
    reg = build_default_registry(cfg)

    risk = {t.name: t.risk for t in reg.all()}

    assert risk["write_file"] == "write"
    assert risk["python"] == "write"
    assert risk["http_get"] == "read"
    assert risk["web_search"] == "read"
    assert risk["calculator"] == "pure"
    assert risk["read_file"] == "pure"
    assert risk["list_files"] == "pure"
    assert risk["now"] == "pure"


def test_disabled_capabilities_are_absent_not_merely_denied(
    sandbox: SandboxConfig,
) -> None:
    """部署层面禁掉的工具，就不该向模型宣传它的存在。

    注册上去、等调用时再拒绝，等于为一次模型根本无从预料的拒绝，白白搭进一步和
    一些 token。
    """
    reg = build_default_registry(sandbox)  # 网络和 python 都关着

    names = set(reg.names())
    assert "http_get" not in names
    assert "web_search" not in names
    assert "python" not in names
    assert "calculator" in names


def test_no_root_means_no_file_tools(tmp_path: Path) -> None:
    reg = build_default_registry(SandboxConfig(root=None))

    assert "read_file" not in reg.names()
    assert "write_file" not in reg.names()
    assert "calculator" in reg.names()


# --------------------------------------------------------------------------- #
# 沙箱围栏
# --------------------------------------------------------------------------- #


def test_relative_paths_inside_root_resolve(sandbox: SandboxConfig) -> None:
    assert resolve_in_sandbox(sandbox, "notes.txt").name == "notes.txt"
    assert resolve_in_sandbox(sandbox, "data/rows.csv").name == "rows.csv"
    # 没跑出去的 `..` 是可以的——护栏管的是**落点**，不是这个字符串长得可不可疑。
    assert resolve_in_sandbox(sandbox, "data/../notes.txt").name == "notes.txt"


@pytest.mark.parametrize(
    "path",
    [
        "../../etc/passwd",
        "/etc/passwd",
        "data/../../../../tmp/x",
        "../",
    ],
)
def test_traversal_is_denied(sandbox: SandboxConfig, path: str) -> None:
    with pytest.raises(ToolDenied):
        resolve_in_sandbox(sandbox, path)


def test_symlink_escape_is_denied(sandbox: SandboxConfig) -> None:
    """字符串前缀检查会默默放行的那种情况。

    `resolve()` 必须跑在围栏判断*之前*，否则链接到底指向哪儿，压根就没被看过。
    """
    assert sandbox.root is not None
    link = sandbox.root / "evil-link"
    link.symlink_to("/etc")

    with pytest.raises(ToolDenied):
        resolve_in_sandbox(sandbox, "evil-link/passwd")


def test_sibling_directory_sharing_a_prefix_is_denied(tmp_path: Path) -> None:
    """针对 `/tmp/root` 写的检查，绝不能让 `/tmp/root-evil` 混过去。"""
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "root-evil").mkdir()
    cfg = SandboxConfig(root=root)

    with pytest.raises(ToolDenied):
        resolve_in_sandbox(cfg, "../root-evil")


# --------------------------------------------------------------------------- #
# SSRF
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",  # 云实例元数据
        "http://127.0.0.1:6379/",
        "http://localhost:8000/",
        "http://[::1]/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "file:///etc/passwd",
        "gopher://evil/",
        "ftp://internal/",
    ],
)
def test_internal_targets_are_blocked(url: str) -> None:
    cfg = SandboxConfig(root=None, allow_network=True)

    with pytest.raises(ToolDenied):
        assert_url_allowed(cfg, url)


def test_allowlist_when_set_excludes_everything_else() -> None:
    cfg = SandboxConfig(root=None, allow_network=True, allowed_hosts=("example.org",))

    with pytest.raises(ToolDenied):
        assert_url_allowed(cfg, "https://not-example.org/")


# --------------------------------------------------------------------------- #
# mock 的工具路由
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "question,expected",
    [
        ("what is 12.5% of 3200", "12.5 / 100 * 3200"),
        ("what is 12.5 percent of 3,200?", "12.5 / 100 * 3200"),
        ("20% off 250", "20 / 100 * 250"),
        ("2^10 + 5*3", "2^10 + 5*3"),
        ("what is 2 + 2", "2 + 2"),
    ],
)
def test_arithmetic_is_recognised(question: str, expected: str) -> None:
    assert _as_arithmetic(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "what is the capital of France",
        "read step 3 of the guide",
        "tell me about GPT-4",
        "list the files in the workspace",
    ],
)
def test_non_arithmetic_is_not_mistaken_for_a_sum(question: str) -> None:
    """守另一个方向：贪心的表达式正则会把版本号和列表序号也匹配进来，把这些丢给
    计算器，产出的是一个自信满满的错误答案，而不是一次看得见的失败。"""
    assert _as_arithmetic(question) is None


@pytest.mark.asyncio
async def test_mock_prefers_the_calculator_over_search_for_arithmetic(
    sandbox: SandboxConfig,
) -> None:
    """引出这一切的那次回归："what is 12.5% of 3,200" 里带着 "what is" 这两个词，
    早先的判断顺序让搜索那条 pattern 把它抢走了。"""
    cfg = SandboxConfig(root=sandbox.root, allow_network=True, allow_python=True)
    reg = build_default_registry(cfg)
    provider = MockProvider()

    resp = await provider.complete(
        [Message.user("what is 12.5% of 3,200?")], reg.schemas()
    )

    assert [c.name for c in resp.message.tool_calls] == ["calculator"]
    assert resp.message.tool_calls[0].arguments["expression"] == "12.5 / 100 * 3200"


@pytest.mark.asyncio
async def test_mock_still_routes_genuine_lookups_to_search(
    sandbox: SandboxConfig,
) -> None:
    cfg = SandboxConfig(root=sandbox.root, allow_network=True)
    reg = build_default_registry(cfg)

    resp = await MockProvider().complete(
        [Message.user("search for the latest news on tokamak records")], reg.schemas()
    )

    assert [c.name for c in resp.message.tool_calls] == ["web_search"]


# --------------------------------------------------------------------------- #
# mock 的零售路由，中英文都要覆盖
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text,reason",
    [
        # 那次回归：所有中文的「商家责任」表述以前都会一路掉到 `changed_mind` 这个
        # 默认值上，于是一次真实的质量问题被按「买家后悔」定价，还被当成超期给拒了。
        # **默认落到对客户最不利的那个原因上，是错误的失败方向。**
        ("椅子送到就是坏的", "defective"),
        ("键盘有质量问题", "defective"),
        ("咖啡压坏了", "damaged_in_transit"),
        ("发错货了", "wrong_item"),
        ("一直没收到", "not_delivered"),
        ("尺码小了", "too_small"),
        ("改主意了", "changed_mind"),
        ("the chair was delivered damaged", "damaged_in_transit"),
        ("customer changed their mind", "changed_mind"),
    ],
)
def test_reason_inference_covers_both_languages(text: str, reason: str) -> None:
    from agentloop.providers.mock import _infer_reason

    assert _infer_reason(text) == reason


@pytest.mark.parametrize(
    "request_text,expected",
    [
        ("订单 SO-1002 的客户想退键盘", ["EL-KBD-07"]),
        ("想退鼠标", ["EL-MOUSE-02"]),
        ("the keyboard is broken", ["EL-KBD-07"]),
        # 没点名具体商品：这时候退回到「整单」是对的。
        ("退整单", ["EL-KBD-07", "EL-MOUSE-02"]),
        ("退键盘和鼠标", ["EL-KBD-07", "EL-MOUSE-02"]),
    ],
)
def test_sku_matching_works_without_word_boundaries(
    request_text: str, expected: list[str]
) -> None:
    """中文不带空格，所以按英文单词切分什么也匹配不上，每个请求都退回到「整单」——
    一次本该 ¥337.50 的退货，被报成了 ¥450。"""
    from agentloop.domains.retail.data import ORDERS
    from agentloop.domains.retail.tools import _render_order
    from agentloop.providers.mock import _pick_skus

    rendered = _render_order(ORDERS["SO-1002"])

    assert _pick_skus(rendered, request_text) == expected


@pytest.mark.parametrize(
    "text,should_pay",
    [
        ("帮他把退款办了", True),
        ("退款给他", True),
        ("能退多少钱？先别发起退款。", False),
        ("先算一下，不要发起退款", False),
        ("quote it but do not issue the refund yet", False),
        ("sort out a refund for the customer", True),
    ],
)
def test_payout_intent_respects_negation(text: str, should_pay: bool) -> None:
    """正则路由读不懂否定——付款那个动词就明晃晃地摆在 "do not issue the refund
    yet" 里面，于是第一版在一个明说了「先别退」的任务上，老老实实把钱打了出去。"""
    import re

    from agentloop.providers.mock import _retail_turn  # noqa: F401

    # 走真实路径来验，而不是把那段正则再实现一遍。
    from agentloop.domains.retail.data import ORDERS
    from agentloop.domains.retail.tools import _render_order

    observations = [
        Message(role="tool", name="get_order", content=_render_order(ORDERS["SO-1002"])),
        Message(role="tool", name="quote_refund", content="TOTAL REFUND: ¥337.50"),
    ]
    msg = _retail_turn(
        f"订单 SO-1002 {text}", observations, {"issue_refund", "quote_refund", "get_order"}
    )
    called = [c.name for c in (msg.tool_calls if msg else [])]

    assert ("issue_refund" in called) is should_pay


def test_a_failed_tool_late_in_the_run_is_not_reported_as_a_missing_order() -> None:
    """那个作用域 bug："order not found" 那条分支判断的是历史里*任何地方*有没有
    出现过 get_order，于是一次被拒的退款把自己报成了「订单不存在」，顺手吞掉了本该
    跟上的人工升级。"""
    from agentloop.domains.retail.data import ORDERS
    from agentloop.domains.retail.tools import _render_order
    from agentloop.providers.mock import _retail_turn

    observations = [
        Message(role="tool", name="get_order", content=_render_order(ORDERS["SO-1003"])),
        Message(role="tool", name="quote_refund", content="TOTAL REFUND: ¥1314.00"),
        Message(
            role="tool",
            name="issue_refund",
            content="ERROR: ToolDenied: refund ¥1314.00 exceeds this agent's ceiling",
        ),
    ]

    msg = _retail_turn(
        "订单 SO-1003 帮他把退款办了",
        observations,
        {"issue_refund", "quote_refund", "get_order", "escalate_to_human"},
    )

    assert msg is not None
    assert [c.name for c in msg.tool_calls] == ["escalate_to_human"]

