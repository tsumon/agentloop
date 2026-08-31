"""Tests for the built-in tool set and the offline mock's tool routing.

Two concerns live here because they are two halves of the same promise: that
`git clone && run` shows a correct agent trace on the first try, with no key.

The sandbox tests are the security half. Each blocked case is a real technique,
not a hypothetical — traversal via `..`, traversal via symlink, SSRF against
cloud metadata. The routing tests are the demo half: if the mock opens by
searching the web for an arithmetic question, the project's own headline claim
is refuted on screen before anyone reads a line of code.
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
# risk classification
# --------------------------------------------------------------------------- #


def test_only_irreversible_tools_require_approval(sandbox: SandboxConfig) -> None:
    """Locks in the split between `dangerous` and `reads_external`.

    `write_file` and `python` change things. `http_get` and `web_search` only
    read. Marking the read-only pair dangerous would put a confirmation dialog
    in front of every search, and a prompt that fires constantly is a prompt
    nobody reads — so this asserts the classification directly rather than
    trusting a comment to hold the line.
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
    """A tool the deployment forbids should not be advertised to the model.

    Registering it and refusing at call time wastes a step and some tokens on a
    refusal the model could not have predicted.
    """
    reg = build_default_registry(sandbox)  # network and python off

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
# sandbox containment
# --------------------------------------------------------------------------- #


def test_relative_paths_inside_root_resolve(sandbox: SandboxConfig) -> None:
    assert resolve_in_sandbox(sandbox, "notes.txt").name == "notes.txt"
    assert resolve_in_sandbox(sandbox, "data/rows.csv").name == "rows.csv"
    # `..` that stays inside is fine — the guard is about the destination, not
    # about whether the string looks suspicious.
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
    """The case a string-prefix check silently lets through.

    `resolve()` has to run *before* the containment test, or the link's target
    is never examined.
    """
    assert sandbox.root is not None
    link = sandbox.root / "evil-link"
    link.symlink_to("/etc")

    with pytest.raises(ToolDenied):
        resolve_in_sandbox(sandbox, "evil-link/passwd")


def test_sibling_directory_sharing_a_prefix_is_denied(tmp_path: Path) -> None:
    """`/tmp/root-evil` must not pass a check written against `/tmp/root`."""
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
        "http://169.254.169.254/latest/meta-data/",  # cloud instance metadata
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
# mock tool routing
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
    """Guards the other direction: a greedy expression regex matches version
    numbers and list positions, and sending those to the calculator produces a
    confident wrong answer rather than a visible failure."""
    assert _as_arithmetic(question) is None


@pytest.mark.asyncio
async def test_mock_prefers_the_calculator_over_search_for_arithmetic(
    sandbox: SandboxConfig,
) -> None:
    """The regression that started this: "what is 12.5% of 3,200" contains the
    words "what is", and an earlier ordering let the search pattern win it."""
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
# mock retail routing, in both languages
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text,reason",
    [
        # The regression: every Chinese merchant-fault phrasing used to fall
        # through to the `changed_mind` default, so a genuine defect claim was
        # priced as buyer's remorse and refused as out-of-window. Defaulting to
        # the reason worst for the customer is the wrong way for this to fail.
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
        # No item named: falling back to the whole order is correct here.
        ("退整单", ["EL-KBD-07", "EL-MOUSE-02"]),
        ("退键盘和鼠标", ["EL-KBD-07", "EL-MOUSE-02"]),
    ],
)
def test_sku_matching_works_without_word_boundaries(
    request_text: str, expected: list[str]
) -> None:
    """Chinese has no spaces, so the English word-split matched nothing and every
    request fell back to "the whole order" — quoting ¥450 for a ¥337.50 return."""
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
    """A regex router cannot read negation — the payout verb sits right there in
    "do not issue the refund yet", and the first version duly paid out on a task
    that said not to."""
    import re

    from agentloop.providers.mock import _retail_turn  # noqa: F401

    # Exercised through the real path rather than by re-implementing the regex.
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
    """The scoping bug: the "order not found" branch tested whether a get_order
    appeared *anywhere* in the history, so a denied refund reported itself as a
    missing order and swallowed the escalation that should have followed."""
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

