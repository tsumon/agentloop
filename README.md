**English** · [简体中文](README.zh-CN.md)

# agentloop

**A readable agent runtime with approval gates, observable tool calls, and evaluations that check what actually changed.**

<p align="center">
  <img src="assets/readme/hero.svg" width="100%" alt="agentloop console illustration: look up an order, quote a refund, request approval, and inspect the result.">
</p>

A hand-written ReAct loop, without LangChain or LlamaIndex. Follow the control flow from a model response to a validated tool call, an approval decision, and a recorded result. The worked example is an **e-commerce refund simulation**: seeded orders and a local ledger, not a payment gateway. No real money is transferred. CLI/server retail fixtures use a fixed demo clock (`2026-08-31T12:00:00Z`) so return-policy examples stay reproducible, not current-day business decisions.

**Scope:** a single-process development runtime and local console, not a hosted, authenticated, multi-tenant service. The offline examples require no API key. Real-provider adapters are optional; offline tests do not establish live-provider compatibility or model quality.

## Release packages

Authorized repository users can download the wheel, source archive and SHA-256 manifest from [v0.1.0](https://github.com/tsumon/agentloop/releases/tag/v0.1.0) once the release workflow completes. Verify with `sha256sum -c SHA256SUMS`, then install the downloaded wheel with `python -m pip install './agentloop-0.1.0-py3-none-any.whl[server]'`. This release stays in this private repository; it is not a PyPI publication or a deployed service.

## Start locally

Requires Python 3.10 or newer. From your authorized checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[server,dev]'
export AGENTLOOP_PROVIDER=mock
agentloop run 'What is 12.5% of 3,200?' --provider mock --no-files --no-network --no-python
agentloop serve --host 127.0.0.1 --no-files --no-network --no-python
```

Open **http://127.0.0.1:8000**. On Windows, activate with `.venv\Scripts\Activate.ps1` and set `$env:AGENTLOOP_PROVIDER = "mock"` in PowerShell. The commands above deliberately disable generic file, HTTP/search, and Python tools; retail simulation tools remain available.

Try asking the console to quote a refund for the keyboard in `SO-1002`. To explore the simulated payout, use dangerous-tool approval mode and inspect the proposed tool arguments before approving. Do not use real customer information in the demo.

## Why the refund example matters

Order `SO-1002` contains a ¥450 keyboard and a ¥150 mouse, with a ¥100 order-wide coupon. Returning the keyboard means allocating its share of the coupon before applying the restocking fee:

<p align="center">
  <img src="assets/readme/ledger.svg" width="100%" alt="Keyboard refund: ¥450 list price minus ¥75 coupon share equals ¥375 paid; minus ¥37.50 restocking fee gives ¥337.50.">
</p>

The correct simulated refund is **¥337.50**, not ¥405.00. A plausible answer is not enough:

- Money is represented in integer cents; largest-remainder allocation reconciles coupon shares.
- `issue_refund` recomputes the quote before accepting the model's proposed amount.
- Idempotency keys and the ledger protect the local simulated transaction from duplicate refunds.
- Evaluations inspect the ledger and required/forbidden tool calls, rather than trusting the final prose.

This is a demonstration of safeguards, not a claim of exactly-once payments across external systems.

## Architecture

```mermaid
flowchart LR
    Entry[CLI or local web console] --> Loop[Agent loop]
    Loop <--> Provider[Mock or provider adapter]
    Loop --> Registry[Schema validation and tool registry]
    Registry --> Approval[Approval decision for gated calls]
    Approval --> Tools[Generic tools and retail simulation]
    Tools --> Loop
    Loop --> Events[Event stream]
    Events --> UI[SSE console]
    Events --> Audit[Trace and audit inspection]
    Events --> Evals[Trajectory and side-effect checks]
```

| Boundary | Implementation |
| --- | --- |
| Run lifecycle, budgets, repetition detection and compaction | [`loop.py`](src/agentloop/loop.py) |
| Provider-neutral messages, tool calls and results | [`types.py`](src/agentloop/types.py) |
| Model wire formats and deterministic fixtures | [`providers/`](src/agentloop/providers/) |
| Tool schemas, validation and application-level guards | [`tools/`](src/agentloop/tools/) |
| Refund policy and simulated ledger | [`domains/retail/`](src/agentloop/domains/retail/) |
| SSE transport and approval endpoints | [`server.py`](src/agentloop/server.py) |
| JSONL recording and replay support | [`tracer.py`](src/agentloop/tracer.py) |
| Side-effect and trajectory evaluation | [`evals/`](src/agentloop/evals/) |

Normal loop outcomes have named stop reasons: `final_answer`, `max_steps`, `token_budget`, `timeout`, `loop_detected`, or `error`. Process termination and cancellation still require lifecycle handling; a named outcome is not a guarantee that a killed process completes its trace.

## CLI and library

```bash
agentloop doctor --provider mock
agentloop run 'Quote the keyboard refund for SO-1002' --provider mock --approval dangerous --no-files --no-network --no-python
agentloop eval smoke --provider mock --min-pass 1
agentloop eval all --provider mock --min-pass 1 --out eval-report.json
agentloop traces --trace-dir traces
agentloop --help
```

`--min-pass` gates the **effective** pass rate. Vacuous passes, such as doing nothing on an all-negative safety task, do not count. The broader mock suite is diagnostic; a deterministic fixture is not a general-purpose model, and its full-suite score should not be presented as a live-model benchmark.

Minimal library use, without file, network or code-execution tools:

```python
import asyncio
from agentloop import Agent, MockProvider, SandboxConfig, build_default_registry

registry = build_default_registry(SandboxConfig(
    root=None, allow_write=False, allow_network=False, allow_python=False,
))
result = asyncio.run(Agent(MockProvider(), registry).run("What is 12.5% of 3,200?"))
print(result.output)
print(result.stop_reason)
```

### Traces are evidence, replay is execution

CLI runs write JSONL traces under `traces/` by default. Traces can contain prompts, tool arguments, outputs, and personal data: keep them private and apply your own retention policy.

`agentloop replay PATH` uses recorded model turns with the **current tools**. It can execute tools again; it is not a read-only viewer, an automatic crash recovery mechanism, or a safe way to retry an external payment. Only replay trusted fixtures in an isolated disposable workspace. For inspection, read the trace or use `agentloop traces`.

### Durable audit and interrupted runs

The HTTP server supports opt-in SQLite audit storage via `AGENTLOOP_DATABASE=/private/path/runs.db`; the default is `:memory:` and does not survive restart. `GET /api/runs` and `GET /api/runs/{id}` expose run status, events and approval records. On restart, unfinished runs are marked `interrupted` and pending approvals expire. **Recovery never automatically resumes execution, replays tools or approves an old call.**

File-backed persistence currently requires POSIX (Linux/macOS); Windows supports the in-memory demo only. A file database has a single-process ownership lock, not multi-worker or multi-replica coordination. Retail data and the refund ledger remain an independent in-memory simulation and reset on restart. Audit durability is not business-transaction durability. After interruption, inspect recorded events and business state before deciding whether to start a new run.

## Optional real providers

The provider factory supports OpenAI-compatible endpoints, Anthropic, and explicitly selected local/self-hosted adapters. See [`factory.py`](src/agentloop/providers/factory.py) for the registry and [`.env.example`](.env.example) for configuration names.

Resolution order is explicit `--provider`, `AGENTLOOP_PROVIDER`, the first configured vendor credential, then offline mock. Pin `mock` for no-cost demonstrations even if your shell already has API keys. A `.env` file is a reference, not an automatically loaded configuration file: export values in your shell or use your deployment's environment management.

For a live run, supply credentials securely through your environment, choose a provider/model, and use `--require-key` to avoid silent fallback. Requests can incur provider charges and transmit task/tool content to that provider. `doctor` resolving a hosted client does **not** verify that its credentials, endpoint or tool calling work. Self-hosted diagnostics can probe the configured endpoint. No paid-provider smoke test is part of offline CI.

## Security and deployment boundaries

- **Local only by default.** Keep the console on `127.0.0.1`. Do not expose it to the internet or other untrusted users without a separate authentication, authorization and isolation layer.
- **Approvals are a policy choice.** Use `--approval dangerous` for CLI demonstrations involving writes. Do not mistake `never` for “deny all”: it skips approval prompts. An approval mechanism alone does not authenticate the person answering it.
- **File guards are not an OS sandbox.** Path containment checks constrain the built-in file tools; they do not isolate arbitrary Python or external programs from the host.
- **Python is opt-in risk.** The Python tool uses a subprocess and resource limits, not a container, VM, seccomp policy or security boundary. Keep `--no-python` enabled for untrusted input; use OS-level isolation before enabling it.
- **Network controls have limits.** Address checks and request bounds reduce common SSRF risks, but are not a substitute for an egress firewall and host isolation. Use `--no-network` when not needed.
- **State is local.** Run audit persistence does not make the in-process approval waiter or retail fixtures a distributed workflow engine. Restart recovery must never silently re-authorize or replay side effects.
- **Production work remains.** Tenant isolation, durable business transactions, external payment reconciliation, deployment hardening and live-provider validation are outside this demo's guarantees.

`AGENTLOOP_API_TOKEN` optionally enables a shared Bearer token check for API requests. This is not a user account, role model or tenant boundary. Keep tokens out of URLs, screenshots and commits; non-local deployments still need TLS and full access control.

`agentloop serve` refuses non-loopback bind addresses and disables network/Python tools by default. For trusted local experiments, `--allow-network` and `--allow-python` explicitly opt them in. If embedding through ASGI, use the factory entry point `uvicorn agentloop.server:create_app --factory --host 127.0.0.1`; apply the same local-only and isolation constraints.

For CLI tool restrictions, use `--no-files`, `--no-write`, `--no-network`, `--no-python`, and `--no-retail`. Direct server construction also accepts the `AGENTLOOP_WORKSPACE` and `AGENTLOOP_ALLOW_*` environment settings described in `.env.example`; check `agentloop doctor` and `/api/tools` rather than assuming a flag and an environment variable have identical precedence.

## Verify before release

```bash
python -m pytest -q
python -m ruff check src tests --select E9,F63,F7,F82
python -m mypy src/agentloop
python scripts/verify_restart.py
agentloop eval all --provider mock --min-pass 1
python -m pip install build twine
python -m build
python -m twine check dist/*
```

The [CI workflow](.github/workflows/ci.yml) defines offline tests, type checks, crash/restart verification and the full mock evaluation gate across Python 3.10–3.12, plus package build and installed-wheel checks. A workflow file is not evidence of a successful hosted CI run. See the [release checklist](docs/release.md) for the verification and publication boundary.

Local verification on **2026-11-03**, Python 3.12: **289 tests**, **14/14 mock evaluations**, fatal Ruff and mypy (29 source files) passed. A real localhost HTTP/SSE crash/restart test passed, as did build, package metadata checks and clean-wheel CLI/web/API checks. [Hosted CI](https://github.com/tsumon/agentloop/actions/runs/41566854308) passed all four jobs on candidate `8567b034ca4adb548948ea4a4b16d9856f32f84c`, including Python 3.10, 3.11 and 3.12. These results are not live-model or production-security validation.

## Read next

- [Release and verification checklist](docs/release.md)
- [Technology choices](docs/技术选型.md) (Chinese; design background)
- [Detailed diagrams](docs/脑图.md) (Chinese; design background)

Licensed under [MIT](LICENSE). The locally built wheel includes the license text.
