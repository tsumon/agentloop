"""Command line entry point.

Four subcommands, each one answering a question you actually have:

* `run`     — does the loop work, and what did it do? (writes a trace)
* `serve`   — start the web console
* `doctor`  — why is it using the mock instead of my API key?
* `replay`  — re-run a recorded trace against the current code

`doctor` earns its place. The single most common confusion with a
bring-your-own-key tool is silently falling back to the offline provider: the
demo works, so nothing looks broken, and the user concludes the model is stupid
rather than absent. Making key resolution inspectable in one command costs
thirty lines and removes that whole class of bug report.

Written against `argparse` rather than click/typer to keep the install to
FastAPI plus an HTTP client. A CLI this small does not justify a dependency.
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
# terminal helpers
# --------------------------------------------------------------------------- #

#: Colour only when attached to a terminal that wants it. Piping `agentloop run`
#: into a file should produce clean text, and `NO_COLOR` is a convention worth
#: honouring for free.
_TTY = sys.stderr.isatty() and os.getenv("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


dim = lambda s: _c("2", s)        # noqa: E731
bold = lambda s: _c("1", s)       # noqa: E731
red = lambda s: _c("31", s)       # noqa: E731
green = lambda s: _c("32", s)     # noqa: E731
yellow = lambda s: _c("33", s)    # noqa: E731
blue = lambda s: _c("34", s)      # noqa: E731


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

    registry = build_default_registry(_sandbox_from_args(args))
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

    # The answer goes to stdout, everything else to stderr, so
    # `agentloop run ... > answer.txt` does the obvious thing.
    if args.json:
        json.dump(result.to_dict(), sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        print(result.output)

    return 0 if result.stop_reason == "final_answer" else 1


async def _terminal_approval(call: Any) -> bool:
    """Ask on the terminal. Anything but an explicit yes is a no.

    Reading from stdin inside an async loop would block it, so the prompt runs
    on a worker thread. Not doing this stalls every other task in the loop for
    as long as the human takes to answer, which in a CLI is invisible but in a
    shared runtime is a real outage.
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

    from .server import create_app

    app = create_app(sandbox=_sandbox_from_args(args))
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
    """Explain provider resolution, then prove it by building one."""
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
            print(f"  {green('set')}    {p['label']:<18} {dim(str(p['env_key']))}")
        elif p["local"]:
            print(f"  {dim('local')}  {p['label']:<18} {dim('no key needed; must be running')}")
        else:
            print(f"  {dim('unset')}  {p['label']:<18} {dim(str(p['env_key']))}")

    if not found:
        print()
        print(yellow("  No API key found, so runs use the offline mock provider."))
        print(dim("  The loop, tools, guards and traces are all real; only the"))
        print(dim("  model's reasoning is templated. Set any key above to fix."))

    print()
    print(bold("overrides"))
    for var in ("AGENTLOOP_PROVIDER", "AGENTLOOP_MODEL", "AGENTLOOP_WORKSPACE"):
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

    # Building the provider proves the config parses; it does not prove the
    # endpoint answers. Say so rather than implying a health check happened.
    if not active["is_mock"]:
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

    reg = build_default_registry(cfg)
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
    """Re-drive a recorded trace through the current loop.

    The cheapest regression test there is for a control-flow or prompt change:
    the model's turns are fixed, so any behavioural difference is yours.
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
    registry = build_default_registry(_sandbox_from_args(args))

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
    """Run the eval suite and report.

    Exits non-zero when the effective pass rate falls below `--min-pass`, so this
    is directly usable as a CI gate. The *effective* rate is used deliberately:
    gating on the headline number would let a do-nothing agent through on the
    strength of its vacuous safety passes.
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
        # The judge must be a real model. Letting the mock grade would produce
        # confident nonsense, which is worse than skipping the rubric checks.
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
# parser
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
        sp.add_argument("--no-python", action="store_true", help="disable the python sandbox")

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
        # 130 is the conventional "killed by SIGINT" status. Printing a
        # traceback for a deliberate Ctrl-C is noise.
        print(dim("\ninterrupted"), file=sys.stderr)
        return 130

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
