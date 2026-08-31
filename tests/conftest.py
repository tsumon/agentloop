"""共用 fixture。

这里的东西全部离线、确定性。整个套件没有一个测试碰网络或者需要 API key——这是
硬规定，因为**一个只有信用卡能用时才跑得起来的测试套件，没人会跑**。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 让 `src/` 可以被 import，而不必先做一次 editable 安装——这样刚 clone 下来直接跑
# `pytest` 就行。
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentloop.providers.mock import MockProvider  # noqa: E402
from agentloop.tools.builtins import SandboxConfig, build_default_registry  # noqa: E402
from agentloop.tools.registry import ToolRegistry  # noqa: E402


@pytest.fixture
def sandbox(tmp_path: Path) -> SandboxConfig:
    """根落在临时目录里的沙箱，网络和子进程都关掉。

    网络和 Python 执行默认关闭，这样一个写得不小心的测试没法真的发出请求；需要
    它们的测试自己显式打开。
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
    """给循环测试用的迷你注册表——那些测试不该依赖真实工具。"""
    reg = ToolRegistry()

    @reg.tool
    def echo(text: str) -> str:
        """把文本原样送回来。

        Args:
            text: 随便什么。
        """
        return f"echo: {text}"

    @reg.tool(dangerous=True)
    def wipe(target: str) -> str:
        """假装删掉点什么。标成 dangerous，好让审批相关的测试有东西可门控。

        Args:
            target: 要删掉的东西。
        """
        return f"wiped {target}"

    @reg.tool
    def explode() -> str:
        """必定抛异常，用来验证工具失败会变成观察。"""
        raise RuntimeError("boom")

    return reg


@pytest.fixture
def mock() -> MockProvider:
    return MockProvider()
