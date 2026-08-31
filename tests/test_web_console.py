"""Web 控制台的冒烟测试。

前端此前**完全没有自动化覆盖**，而它恰恰是最容易悄悄坏掉的一层：改一个事件的
字段名，Python 测试全绿，界面却在浏览器里静默抛异常——而抛异常的表现是「一直
转圈」，看起来和模型在思考一模一样。

这里不做像素级断言，只回答两个问题：

1. **JS 语法有效吗？** 用 node 检查。语法错误会让整个页面一行都不执行。
2. **每一类事件的渲染路径都跑得通吗？** 用真实形状的 payload 喂每个 handler，
   任何一个抛异常就算失败。

需要 node；没有就跳过，因为**测试套件不能对环境提要求**——这条和「不联网、不要
API key」是同一条规矩。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "src" / "agentloop" / "web" / "index.html"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="需要 node 才能检查 JS"
)


def _extract(tag: str) -> str:
    html = WEB.read_text(encoding="utf-8")
    if tag == "script":
        return html[html.index("<script>") + 8 : html.rindex("</script>")]
    return html[html.index("<style>") + 7 : html.index("</style>")]


def test_console_javascript_is_syntactically_valid(tmp_path: Path) -> None:
    """语法错误会让整个页面一行 JS 都不执行——而页面看起来还是「加载好了」。"""
    js = tmp_path / "app.mjs"
    js.write_text(_extract("script"), encoding="utf-8")

    r = subprocess.run(["node", "--check", str(js)], capture_output=True, text=True)

    assert r.returncode == 0, f"JS 语法错误:\n{r.stderr}"


def test_every_event_type_renders_without_throwing(tmp_path: Path) -> None:
    """给每一类事件喂一份真实形状的 payload，看渲染路径会不会抛。

    payload 的字段是照着 `loop.py` 实际 emit 的样子写的。改了事件结构而忘了改
    界面，这个测试就会红——那正是它存在的理由。
    """
    harness = textwrap.dedent(
        """
        import fs from 'fs';
        const html = fs.readFileSync(process.argv[2], 'utf8');
        let js = html.slice(html.indexOf('<script>') + 8, html.lastIndexOf('</script>'));

        // 极简 DOM 桩。两个细节是必须的，否则断言会假阴性：
        //   1. 每个造出来的节点都登记进 `all`——真正的输出大多写在
        //      `createElement` 出来的行里，只看 getElementById 拿到的那几个会漏。
        //   2. `querySelector` 按选择器缓存，返回同一个对象——每次返回新对象的话，
        //      写进去的 textContent 转头就丢了。
        const all = [];
        const mk = () => {
          const node = {
            innerHTML: '', textContent: '', className: '', style: {}, dataset: {},
            hidden: false, value: '', checked: true, onclick: null, children: [],
            classList: { add() {}, remove() {}, contains: () => false },
            appendChild(c) { this.children.push(c); return c; },
            _q: {},
            querySelector(sel) { return this._q[sel] ||= mk(); },
            querySelectorAll() { return []; },
            addEventListener() {}, focus() {}, closest() { return null; },
            setAttribute() {}, getAttribute() { return null; },
          };
          all.push(node);
          return node;
        };
        const store = {};
        global.document = {
          getElementById(id) { return store[id] ||= mk(); },
          createElement() { return mk(); },
          addEventListener() {}, body: { scrollHeight: 100 },
        };
        global.window = { addEventListener() {}, scrollTo() {}, innerHeight: 800, scrollY: 0 };
        global.fetch = async () => ({ ok: true, json: async () => ({
          active: {}, available: [], sandbox: {}, tools: [],
        }) });
        global.AbortController = class { constructor() { this.signal = {}; } abort() {} };
        global.performance = { now: () => Date.now() };
        global.TextDecoder = class { decode() { return ''; } };

        js = js.replace(/^"use strict";/, '');
        const api = new Function(js + 'return { handlers, begin };')();
        api.begin();

        const events = JSON.parse(process.argv[3]);
        const failures = [];
        for (const [name, data] of events) {
          const h = api.handlers[name];
          if (!h) { failures.push(`没有处理器: ${name}`); continue; }
          try { h(data, { step: 1, data }); }
          catch (e) { failures.push(`${name}: ${e.message}`); }
        }

        // 光「不抛异常」是不够的：JS 读不存在的属性只会得到 undefined，
        // 悄悄渲染成空白。所以还要断言关键数值真的落到了 DOM 上——
        // 这才抓得住「改了事件结构、忘了改界面」这类最常见的回归。
        const dump = all.map(n => `${n.innerHTML}\\u0000${n.textContent}`).join('\\u0000');
        for (const must of JSON.parse(process.argv[4])) {
          if (!dump.includes(must)) failures.push(`界面上没有出现: ${must}`);
        }
        if (/\\bundefined\\b/.test(dump)) failures.push('界面上渲染出了字面的 undefined');

        if (failures.length) { console.error(failures.join('\\n')); process.exit(1); }
        """
    )

    # 字段照 loop.py 实际 emit 的形状写。
    events = [
        ["meta", {"run_id": "run_abc", "provider": {"model": "m", "is_mock": False},
                  "tools": ["get_order"], "config": {}, "prompt_version": "v1"}],
        ["step_start", {}],
        ["llm_start", {"model": "m", "messages": 2, "tools": 1}],
        ["llm_delta", {"text": "先查订单。"}],
        # content 和流式吐出来的文字一致——真实 provider 就是这样：组装好的消息
        # 是权威版本，界面会用它覆盖掉流式累积的内容。写成空串是不真实的，
        # 会让「流式文字被清掉」这个假象看起来像 bug。
        ["llm_message", {"message": {"content": "先查订单。", "tool_calls":
                         [{"id": "c1", "name": "get_order", "arguments": {"order_id": "SO-1002"}}]},
                         "usage": {"total_tokens": 341}, "latency_ms": 596, "cost_usd": 0.0}],
        ["tool_start", {"name": "get_order", "arguments": {"order_id": "SO-1002"}, "call_id": "c1"}],
        # tool_end 由 `**tr.to_dict()` 展开，所以它**也带着 arguments**——界面会用
        # 它覆盖 tool_start 渲染的那份。fixture 里写成空字典是不真实的。
        ["tool_end", {"call_id": "c1", "name": "get_order", "ok": True,
                      "content": "Order SO-1002", "error": None, "latency_ms": 3,
                      "arguments": {"order_id": "SO-1002"}}],
        ["tool_end", {"call_id": "c2", "name": "issue_refund", "ok": False,
                      "content": "", "error": "amount mismatch", "latency_ms": 1,
                      "arguments": {"order_id": "SO-1002", "amount": "405.00"}}],
        ["guard", {"guard": "approval_required", "name": "issue_refund",
                   "call_id": "c3", "arguments": {}, "detail": "needs approval"}],
        ["guard", {"guard": "loop_detected", "detail": "get_order repeated 3x"}],
        ["guard", {"guard": "compacted", "detail": "8 messages -> summary"}],
        ["error", {"error": "ValueError: boom", "fatal": True}],
        ["step_end", {"had_tool_calls": True, "tools_used": ["get_order"], "all_ok": True}],
        ["run_end", {"output": "退款 ¥337.50", "stop_reason": "final_answer", "steps": 3,
                     "usage": {"total_tokens": 1313}, "elapsed_ms": 427,
                     "cost_usd": 0.0, "error": None}],
        ["done", {"run_id": "run_abc"}],
    ]

    script = tmp_path / "harness.mjs"
    script.write_text(harness, encoding="utf-8")

    # 这些串必须真的出现在渲染结果里。每一条都对应一个「事件字段改了名、界面
    # 静默读到 undefined」会丢掉的东西。
    must_appear = [
        "final_answer",      # run_end.stop_reason
        "退款 ¥337.50",       # run_end.output
        "get_order",         # tool_start.name / llm_message 的 tool_calls
        # 用参数的**键名**做标记。它只会从 tool_start/tool_end 的 arguments 渲染
        # 出来，不会碰巧出现在别处。注意不能断言 `"order_id": "SO-1002"` 原文——
        # `esc()` 会把引号转义成 &quot;，断言原文永远匹配不上。
        "order_id",
        "amount mismatch",   # tool_end.error
        "1,313",             # run_end.usage.total_tokens（带千分位）
        "427ms",             # run_end.elapsed_ms
        "issue_refund",      # 审批提示里的工具名
        "先查订单。",          # llm_delta.text
    ]

    r = subprocess.run(
        [
            "node",
            str(script),
            str(WEB),
            json.dumps(events, ensure_ascii=False),
            json.dumps(must_appear, ensure_ascii=False),
        ],
        capture_output=True,
        text=True,
    )

    assert r.returncode == 0, f"事件渲染有问题:\n{r.stderr}"


def test_css_declares_every_variable_it_uses() -> None:
    """`var(--typo)` 不会报错，只会让那条属性静默失效——颜色变成继承值，
    看起来只是「有点不对」，很难定位。"""
    import re

    css = re.sub(r"/\*.*?\*/", "", _extract("style"), flags=re.S)
    declared = set(re.findall(r"(--[\w-]+)\s*:", css))
    used = set(re.findall(r"var\((--[\w-]+)", css))

    assert not (used - declared), f"未定义的 CSS 变量: {used - declared}"


def test_every_id_the_script_looks_up_exists_in_the_markup() -> None:
    """`$("typo")` 返回 null，然后在第一次用到它的时候才抛——离真正的错误很远。"""
    import re

    html = WEB.read_text(encoding="utf-8")
    markup_ids = set(re.findall(r'id="([^"]+)"', html))
    looked_up = set(re.findall(r'\$\("([^"]+)"\)', _extract("script")))

    assert not (looked_up - markup_ids), f"脚本引用了不存在的 id: {looked_up - markup_ids}"
