"""Shared fixtures.

Everything here is offline and deterministic. No test in this suite touches the
network or needs an API key — that is a hard rule, because a test suite that
only runs when someone's credit card works is a test suite nobody runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make `src/` importable without requiring an editable install, so `pytest` works
# on a fresh clone.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentloop.providers.mock import MockProvider  # noqa: E402
from agentloop.tools.builtins import SandboxConfig, build_default_registry  # noqa: E402
from agentloop.tools.registry import ToolRegistry  # noqa: E402


@pytest.fixture
def sandbox(tmp_path: Path) -> SandboxConfig:
    """A sandbox rooted in a temp dir, with the network and subprocess off.

    Network and Python execution are disabled by default so a careless test
    cannot start making real requests; the tests that need them opt in.
    """
    (tmp_path / "notes.txt").write_text("hello sandbox\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "rows.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    return SandboxConfig(
        root=tmp_path,
        allow_network=False,
        allow_python=False,
    )


@pytest.fixture
def registry(sandbox: SandboxConfig) -> ToolRegistry:
    return build_default_registry(sandbox)


@pytest.fixture
def echo_registry() -> ToolRegistry:
    """A tiny registry for loop tests that should not depend on real tools."""
    reg = ToolRegistry()

    @reg.tool
    def echo(text: str) -> str:
        """Return the text back.

        Args:
            text: Anything.
        """
        return f"echo: {text}"

    @reg.tool(dangerous=True)
    def wipe(target: str) -> str:
        """Pretend to delete something. Marked dangerous so approval tests have
        something to gate.

        Args:
            target: What to wipe.
        """
        return f"wiped {target}"

    @reg.tool
    def explode() -> str:
        """Always raises, to test that tool failures become observations."""
        raise RuntimeError("boom")

    return reg


@pytest.fixture
def mock() -> MockProvider:
    return MockProvider()
