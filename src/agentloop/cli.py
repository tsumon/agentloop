"""命令行入口。

四个子命令，每一个都在回答一个你真的会有的问题：

* `run`     —— 循环跑不跑得通，它到底做了什么？（会写一份追踪）
* `serve`   —— 启动 Web 控制台
* `doctor`  —— 为什么它用的是 mock，而不是我的 API key？
* `replay`  —— 拿录下来的追踪，在当前代码上重跑一遍

`doctor` 配得上它占的这个位置。自带 key 的工具里最常见的困惑，就是**静默降级到
离线 provider**：demo 照样跑得动，看起来什么都没坏，于是用户得出的结论是「这模型
真笨」，而不是「模型压根没接上」。把 key 的解析过程做成一条命令就能看清楚，成本
三十行，换掉的是一整类 bug 报告。

用 `argparse` 写而不是 click/typer，是为了把安装依赖控制在 FastAPI 加一个 HTTP
客户端。这么小的一个 CLI，不值得为它再多一个依赖。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from . import __version__
from .errors import ProviderNotConfigured
from .loop import Agent, AgentConfig
from .prompts import PROMPT_VERSION
from .providers.factory import (
    VENDORS,
    available_providers,
    build_provider,
    describe_active,
)
from .providers.mock import ReplayProvider
from .tools.builtins import SandboxConfig, build_default_registry
from .tracer import Tracer, list_traces, summarize_trace

# --------------------------------------------------------------------------- #
# 终端小工具
# --------------------------------------------------------------------------- #

#: 只有挂在一个想要颜色的终端上时才上色。把 `agentloop run` 的输出灌进文件应该
#: 得到干净的纯文本，而 `NO_COLOR` 是个顺手就能遵守的约定。
_TTY = sys.stderr.isatty() and os.getenv("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


dim = lambda s: _c("2", s)        # noqa: E731
bold = lambda s: _c("1", s)       # noqa: E731
red = lambda s: _c("31", s)       # noqa: E731
green = lambda s: _c("32", s)     # noqa: E731
yellow = lambda s: _c("33", s)    # noqa: E731
blue = lambda s: _c("34", s)      # noqa: E731


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格。中日韩字符占两列，用 str.ljust 会把整列拧歪。"""
    import unicodedata

    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(0, width - w)


def _sandbox_from_args(args: argparse.Namespace) -> SandboxConfig:
    root: Optional[Path] = None if args.no_files else Path(args.workspace).expanduser()
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
    return SandboxConfig(
        root=root,
        allow_network=not args.no_network,
        allow_python=not args.no_python,
        allow_write=not args.no_write,
    )


def _registry_from_args(args: argparse.Namespace):
    """构建工具集：通用工具 + 售后领域包。

    CLI 和 HTTP 服务必须给出**同一套工具**。这里一度只挂了通用工具，于是
    `agentloop run "订单 SO-1002 ..."` 拿不到任何零售工具，而同样的问题在
    Web 控制台里却能跑通——同一个仓库两个入口给出两种答案，是最难自查的那类
    不一致。

    `--no-retail` 留给「只想看通用工具循环」的场景。
    """
    cfg = _sandbox_from_args(args)
    reg = build_default_registry(cfg)

    if not getattr(args, "no_retail", False):
        from .domains.retail import RetailStore, build_retail_registry

        from datetime import datetime, timezone

        reg, _store = build_retail_registry(
            RetailStore(now=datetime(2026, 8, 31, 12, tzinfo=timezone.utc)), registry=reg)
    return reg


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #


async def _run(args: argparse.Namespace) -> int:
    task = " ".join(args.task).strip()
    if not task:
        print("nothing to do: pass a task", file=sys.stderr)
        return 2

    try:
        provider = build_provider(args.provider, allow_mock_fallback=not args.require_key)
    except ProviderNotConfigured as exc:
        print(red(f"provider not configured: {exc}"), file=sys.stderr)
        print(dim("run `agentloop doctor` to see what it looked for"), file=sys.stderr)
        return 3

    registry = _registry_from_args(args)
    if args.tools:
        wanted = [t.strip() for t in args.tools.split(",") if t.strip()]
        unknown = [t for t in wanted if t not in registry]
        if unknown:
            print(red(f"unknown tools: {', '.join(unknown)}"), file=sys.stderr)
            print(dim(f"available: {', '.join(registry.names())}"), file=sys.stderr)
            return 2
        registry = registry.subset(wanted)

    config = AgentConfig(
        max_steps=args.max_steps,
        temperature=args.temperature,
        approval_mode=args.approval,
        stream=not args.no_stream,
    )

    active = describe_active(provider)
    print(
        f"{bold('agentloop')} {dim(__version__)}  "
        f"{blue(active['model'])} via {active['provider']}"
        + (yellow("  [offline mock]") if active["is_mock"] else "")
        + dim(f"  prompt {PROMPT_VERSION}"),
        file=sys.stderr,
    )
    print(dim(f"tools: {', '.join(registry.names()) or 'none'}"), file=sys.stderr)
    print(file=sys.stderr)

    approval = _terminal_approval if args.approval != "never" else None

    with Tracer(dir=args.trace_dir, echo=not args.quiet) as tracer:
        agent = Agent(provider, registry, config, on_event=tracer, approval=approval)
        result = await agent.run(task)

        print(file=sys.stderr)
        print(tracer.summary.one_line(), file=sys.stderr)
        if tracer.path:
            print(dim(f"trace: {tracer.path}"), file=sys.stderr)
        print(file=sys.stderr)

    # 答案走 stdout，其余一切走 stderr，这样 `agentloop run ... > answer.txt`
    # 的行为就是你以为的那个行为。
    if args.json:
        json.dump(result.to_dict(), sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        print(result.output)

    return 0 if result.stop_reason == "final_answer" else 1


async def _terminal_approval(call: Any) -> bool:
    """在终端里问一句。除了明确的 yes，其余一律当 no。

    在异步循环里读 stdin 会把循环整个阻塞住，所以这个提示跑在工作线程上。不这么
    做，人想多久，循环里其他所有 task 就跟着卡多久——在 CLI 里这看不出来，但放到
    共享的运行时里，就是一次实打实的故障。
    """
    prompt = (
        f"\n{yellow('approve?')} {bold(call.name)}"
        f"({json.dumps(call.arguments, ensure_ascii=False)[:200]}) [y/N] "
    )
    try:
        answer = await asyncio.to_thread(input, prompt)
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


# --------------------------------------------------------------------------- #
# serve
# --------------------------------------------------------------------------- #


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(red("uvicorn is not installed"), file=sys.stderr)
        print(dim("pip install 'agentloop[server]'"), file=sys.stderr)
        return 3

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print(red("This local runtime only supports loopback binding; use a reviewed authenticated proxy."), file=sys.stderr)
        return 2

    from .server import create_app

    app = create_app(sandbox=_sandbox_from_args(args), with_retail=not args.no_retail)
    active = describe_active(build_provider())

    print(
        f"{bold('agentloop')} {dim(__version__)}  "
        f"console on {blue(f'http://{args.host}:{args.port}')}",
        file=sys.stderr,
    )
    print(
        dim(f"model: {active['model']} via {active['provider']}")
        + (yellow("  [offline mock — see `agentloop doctor`]") if active["is_mock"] else ""),
        file=sys.stderr,
    )

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #


def _doctor(args: argparse.Namespace) -> int:
    """讲清楚 provider 是怎么解析出来的，然后真建一个来证明。"""
    print(bold(f"agentloop {__version__}"))
    print(dim(f"python {sys.version.split()[0]}  ·  prompt {PROMPT_VERSION}"))
    print()

    print(bold("credentials"))
    found = False
    for p in available_providers():
        if p["id"] == "mock":
            continue
        if p["configured"]:
            found = True
            print(f"  {green('set')}    {_pad(str(p['label']), 22)} {dim(str(p['env_key']))}")
        elif p.get("self_hosted"):
            note = str(p["base_url"])
            if not p.get("native_tools", True):
                note += dim("   默认走提示词兜底")
            print(f"  {blue('self')}   {_pad(str(p['label']), 22)} {dim(note)}")
        elif p["local"]:
            print(f"  {dim('local')}  {_pad(str(p['label']), 22)} {dim('no key needed; must be running')}")
        else:
            print(f"  {dim('unset')}  {_pad(str(p['label']), 22)} {dim(str(p['env_key']))}")

    # 只在真的会降级到 mock 时才说这句。显式选了自部署 provider 的人，被告知
    # 「没找到 API key」只会困惑——他本来就不需要 key。
    selected = (args.provider or os.getenv("AGENTLOOP_PROVIDER", "")).strip()
    will_use_mock = not found and not selected
    if will_use_mock:
        print()
        print(yellow("  没有找到任何 API key，所以运行会使用离线 mock 模型。"))
        print(dim("  循环、工具、护栏、追踪都是真的，只有模型的推理是模板化的。"))
        print(dim("  设置上面任意一个 key，或用 --provider 指定自部署端点。"))

    print()
    print(bold("overrides"))
    for var in ("AGENTLOOP_PROVIDER", "AGENTLOOP_MODEL", "AGENTLOOP_BASE_URL",
                "AGENTLOOP_PROMPTED_TOOLS", "AGENTLOOP_WORKSPACE"):
        val = os.getenv(var)
        print(f"  {var:<22} {val if val else dim('unset')}")

    print()
    print(bold("resolved"))
    try:
        active = describe_active(build_provider(args.provider))
    except ProviderNotConfigured as exc:
        print(f"  {red('failed')}: {exc}")
        return 3

    for k, v in active.items():
        print(f"  {k:<22} {v}")

    # 自部署时真去连一下。这是 doctor 唯一会发网络请求的地方，而且只发给内网
    # 地址：本地探活几乎不花时间，而**「我的 vLLM 起来了吗」正是自部署场景下
    # 第一个要问的问题**。对云厂商不做——探测要花钱，而且「key 对不对」和
    # 「服务通不通」混在一起报，反而更难查。
    if active.get("self_hosted"):
        from .providers.factory import VENDORS_BY_ID, probe_endpoint

        raw_id = str(active["provider"]).split("+")[0]
        vendor = VENDORS_BY_ID.get(raw_id)
        base = (
            os.getenv(f"{raw_id.upper()}_BASE_URL", "").strip()
            or os.getenv("AGENTLOOP_BASE_URL", "").strip()
            or (vendor.base_url if vendor else "")
        )
        print()
        print(bold("endpoint"))
        print(f"  url                    {base}")
        res = probe_endpoint(raw_id, base)
        if res["ok"]:
            raw_models = res.get("models")
            models = [str(model) for model in raw_models] if isinstance(raw_models, list) else []
            print(f"  reachable              {green('yes')}")
            if models:
                print(f"  models served          {', '.join(models[:6])}")
                if str(active["model"]) not in models:
                    print(
                        yellow(
                            f"  warning                该端点没在提供 {active['model']!r}；"
                            "用 --model 或 AGENTLOOP_MODEL 指定上面某个"
                        )
                    )
        else:
            print(f"  reachable              {red('no')}  {dim(str(res['reason']))}")
            print(dim("  服务没起来的话，run 会一直重试到超时。先把它拉起来。"))

    if active.get("prompted_tools"):
        print()
        print(bold("tool calling"))
        print(f"  mode                   {yellow('prompted')}（提示词兜底，非原生）")
        print(dim("  工具描述写进 prompt，调用从文本里解析。更费 token 且只支持串行"))
        print(dim("  调用，但能让不支持 function calling 的端点照常干活。"))
        print(dim("  端点其实支持原生调用的话，设 AGENTLOOP_PROMPTED_TOOLS=0 关掉。"))

    # 能把 provider 建出来，只证明配置解析得动，不证明那个端点会应答。要把这话
    # 说出来，而不是让人以为已经做过一次健康检查了。
    if not active["is_mock"] and not active.get("self_hosted"):
        print()
        print(dim("  Key found and client built. This does not verify the endpoint"))
        print(dim("  responds — run a task to check that."))

    print()
    print(bold("sandbox"))
    cfg = _sandbox_from_args(args)
    print(f"  root                   {cfg.root or dim('disabled')}")
    print(f"  write                  {cfg.allow_write}")
    print(f"  network                {cfg.allow_network}")
    print(f"  python                 {cfg.allow_python}")

    reg = _registry_from_args(args)
    print()
    print(bold(f"tools ({len(reg)})"))
    for t in reg.all():
        mark = {"write": red("write"), "read": yellow("read "), "pure": green("pure ")}[t.risk]
        print(f"  {mark}  {t.name:<14} {dim(t.description.split(chr(10))[0][:70])}")

    return 0


# --------------------------------------------------------------------------- #
# replay / traces
# --------------------------------------------------------------------------- #


async def _replay(args: argparse.Namespace) -> int:
    """拿录下来的追踪，在当前的循环里重新驱动一遍。

    这是改控制流或者改 prompt 时能拿到的最便宜的回归测试：模型那几轮是固定的，
    所以行为上只要出现差异，那就是你自己改出来的。
    """
    path = Path(args.trace)
    if not path.exists():
        print(red(f"no such trace: {path}"), file=sys.stderr)
        return 2

    before = summarize_trace(path)
    print(dim(f"recorded: {before.one_line()}"), file=sys.stderr)

    provider = ReplayProvider(str(path))
    if not provider.turns:
        print(red("trace contains no assistant turns to replay"), file=sys.stderr)
        return 2

    task = args.task and " ".join(args.task) or _task_from_trace(path) or "(replay)"
    registry = _registry_from_args(args)

    with Tracer(echo=not args.quiet) as tracer:
        agent = Agent(
            provider,
            registry,
            AgentConfig(max_steps=args.max_steps, stream=False),
            on_event=tracer,
        )
        await agent.run(task)
        after = tracer.summary

    print(file=sys.stderr)
    print(bold("replay vs recorded"), file=sys.stderr)
    drift = False
    for label, a, b in (
        ("stop_reason", before.stop_reason, after.stop_reason),
        ("steps", before.steps, after.steps),
        ("tool_calls", before.tool_calls, after.tool_calls),
    ):
        same = a == b
        drift = drift or not same
        mark = green("same") if same else red("DIFF")
        print(f"  {mark}  {label:<12} {a}  ->  {b}", file=sys.stderr)

    return 1 if drift else 0


def _task_from_trace(path: Path) -> str:
    from .tracer import read_trace

    for ev in read_trace(path):
        if ev.type == "run_start":
            return str(ev.data.get("task", ""))
    return ""


async def _eval(args: argparse.Namespace) -> int:
    """跑评测套件并出报告。

    有效通过率低于 `--min-pass` 时退出码非零，所以这条命令可以直接当 CI 卡点用。
    用**有效**通过率是刻意的：拿总通过率来卡，一个什么都不做的 Agent 会靠那堆
    空洞的安全项通过混过去。
    """
    from .evals import SUITES, make_judge, run_suite, write_report

    tasks = SUITES.get(args.suite)
    if tasks is None:
        print(red(f"unknown suite {args.suite!r}; known: {', '.join(SUITES)}"), file=sys.stderr)
        return 2

    def factory():  # noqa: ANN202
        return build_provider(args.provider, allow_mock_fallback=True)

    active = describe_active(factory())
    print(
        f"{bold('eval')} {args.suite}  ·  {len(tasks)} task(s)  ·  "
        f"{blue(active['model'])} via {active['provider']}"
        + (yellow("  [offline mock]") if active["is_mock"] else ""),
        file=sys.stderr,
    )

    judge = None
    if args.judge:
        # 评审必须是真模型。让 mock 来打分只会产出一本正经的胡话，那比干脆跳过
        # 评分项还糟。
        if active["is_mock"]:
            print(yellow("  judge disabled: no real model configured"), file=sys.stderr)
        else:
            judge = make_judge(factory())

    done = 0

    def tick(r) -> None:  # noqa: ANN001
        nonlocal done
        done += 1
        mark = green("PASS") if r.passed else red("FAIL")
        if r.passed and r.vacuous:
            mark = yellow("VOID")
        print(f"  [{done}/{len(tasks)}] {mark} {r.task_id}", file=sys.stderr)

    report = await run_suite(
        tasks,
        factory,
        judge=judge,
        concurrency=args.concurrency,
        max_steps=args.max_steps,
        on_result=tick,
    )

    print(file=sys.stderr)
    print(report.render(verbose=args.verbose))

    if args.out:
        path = write_report(report, args.out)
        print(dim(f"\nreport: {path}"), file=sys.stderr)

    if args.min_pass is not None and report.effective_pass_rate < args.min_pass:
        print(
            red(f"\neffective pass rate {report.effective_pass_rate:.0%} "
                f"is below the {args.min_pass:.0%} gate"),
            file=sys.stderr,
        )
        return 1
    return 0


def _traces(args: argparse.Namespace) -> int:
    rows = list_traces(args.trace_dir)
    if not rows:
        print(dim(f"no traces in {args.trace_dir}"), file=sys.stderr)
        return 0
    for r in rows[: args.limit]:
        stop = r.get("stop_reason") or "?"
        colour = green if stop == "final_answer" else yellow if stop != "error" else red
        print(
            f"{dim(r['modified'][:19])}  {colour(stop):<24} "
            f"{r.get('steps', 0)}st {r.get('tool_calls', 0)}tc "
            f"{r.get('total_tokens', 0)}tok  {r['file']}"
        )
    return 0


# --------------------------------------------------------------------------- #
# 参数解析
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentloop",
        description="A hand-written agent loop with an observable event stream.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  agentloop run 'what is 12.5%% of 3,200?'\n"
            "  agentloop run --approval always 'write hello.txt'\n"
            "  agentloop serve --port 8000\n"
            "  agentloop doctor\n"
            "  agentloop replay traces/trace-*.jsonl\n"
        ),
    )
    p.add_argument("--version", action="version", version=f"agentloop {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def sandbox_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--workspace", default=os.getenv("AGENTLOOP_WORKSPACE", "workspace"),
                        help="sandbox root for file tools (default: ./workspace)")
        sp.add_argument("--no-files", action="store_true", help="disable file tools entirely")
        sp.add_argument("--no-write", action="store_true", help="read-only file access")
        sp.add_argument("--no-network", action="store_true", help="disable http_get and web_search")
        sp.add_argument("--no-python", action="store_true", default=True, help="disable host Python (default)")
        sp.add_argument("--allow-python", dest="no_python", action="store_false", help="enable trusted host Python (not isolation)")
        sp.add_argument("--no-retail", action="store_true",
                        help="drop the after-sales tool pack, leaving only the generic tools")

    # -- run --
    r = sub.add_parser("run", help="run one task and print the answer")
    r.add_argument("task", nargs="+")
    r.add_argument("-p", "--provider", default=None, help="e.g. deepseek, openai:gpt-4o-mini")
    r.add_argument("--tools", default=None, help="comma-separated subset of tools")
    r.add_argument("--max-steps", type=int, default=12)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--approval", choices=("never", "dangerous", "always"), default="never")
    r.add_argument("--trace-dir", default="traces")
    r.add_argument("--no-stream", action="store_true")
    r.add_argument("--json", action="store_true", help="print the full RunResult as JSON")
    r.add_argument("-q", "--quiet", action="store_true", help="suppress the live trace")
    r.add_argument("--require-key", action="store_true",
                   help="fail instead of falling back to the offline mock")
    sandbox_flags(r)

    # -- serve --
    s = sub.add_parser("serve", help="start the web console")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--log-level", default="info")
    sandbox_flags(s)
    s.set_defaults(no_network=True, no_python=True)
    s.add_argument("--allow-network", dest="no_network", action="store_false", help="enable trusted HTTP/search tools")

    # -- doctor --
    d = sub.add_parser("doctor", help="explain provider resolution and tool setup")
    d.add_argument("-p", "--provider", default=None)
    sandbox_flags(d)

    # -- replay --
    rp = sub.add_parser("replay", help="re-run a recorded trace against current code")
    rp.add_argument("trace")
    rp.add_argument("task", nargs="*", help="override the recorded task")
    rp.add_argument("--max-steps", type=int, default=12)
    rp.add_argument("-q", "--quiet", action="store_true")
    sandbox_flags(rp)

    # -- traces --
    t = sub.add_parser("traces", help="list recorded traces, newest first")
    t.add_argument("--trace-dir", default="traces")
    t.add_argument("-n", "--limit", type=int, default=20)

    # -- eval --
    e = sub.add_parser("eval", help="run the eval suite and report")
    e.add_argument("suite", nargs="?", default="all",
                   help="all, smoke, arithmetic, policy, safety, robustness")
    e.add_argument("-p", "--provider", default=None)
    e.add_argument("--concurrency", type=int, default=4)
    e.add_argument("--max-steps", type=int, default=12)
    e.add_argument("--judge", action="store_true",
                   help="enable LLM-as-judge for rubric checks (needs a real model)")
    e.add_argument("--out", default=None, help="write the JSON report here")
    e.add_argument("--min-pass", type=float, default=None,
                   help="exit 1 if the effective pass rate is below this (0-1)")
    e.add_argument("-v", "--verbose", action="store_true")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.cmd == "run":
            return asyncio.run(_run(args))
        if args.cmd == "serve":
            return _serve(args)
        if args.cmd == "doctor":
            return _doctor(args)
        if args.cmd == "replay":
            return asyncio.run(_replay(args))
        if args.cmd == "traces":
            return _traces(args)
        if args.cmd == "eval":
            return asyncio.run(_eval(args))
    except KeyboardInterrupt:
        # 130 是「被 SIGINT 干掉」的惯例退出码。为一次故意的 Ctrl-C 打一整坨
        # traceback 只是噪音。
        print(dim("\ninterrupted"), file=sys.stderr)
        return 130

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
