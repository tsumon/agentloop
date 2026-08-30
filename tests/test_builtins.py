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
