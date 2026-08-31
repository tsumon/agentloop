"""领域工具包。

`agentloop.tools.builtins` 里的通用工具是用来演示运行时的；这里的工具包是用来证明
这套运行时撞上真实业务问题也活得下来。每个包都自成一体——数据、规则、工具全在里面
——所以既能单独读懂，也能在不碰循环的前提下换成真的线上服务。
"""

from __future__ import annotations

__all__ = ["retail"]
