**English** · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="agentloop: a hand-written agent runtime. The worked example looks up order SO-1002, quotes a keyboard refund, waits for approval on issue_refund, and pays ¥337.50. The run ends with stop reason final_answer. One of nine tools is gated.">
</p>

A production-shaped agent runtime, written by hand. No LangChain, no LlamaIndex,
no hidden control flow — every decision the loop makes is a line of code you can
read in one sitting.

The worked example is **e-commerce after-sales**: an agent that looks up orders,
quotes refunds against a real policy engine, and pays them out. Refunds were
chosen on purpose. When a tool moves money, the parts of an agent runtime that
usually get hand-waved — approval gating, side-effect verification, idempotency,
evaluation — stop being architecture diagrams and start being requirements.

```bash
git clone https://github.com/tsumon/agentloop && cd agentloop
pip install -e ".[server]"
agentloop serve          # http://127.0.0.1:8000
```

**No API key needed.** With no credentials the runtime falls back to an offline
mock provider. The loop, the guards, the sandbox, the tracing and the evals are
all real; only the model's reasoning is templated. Set `OPENAI_API_KEY`,
`DEEPSEEK_API_KEY` or any of six others and the same code path picks it up.

---

## The coupon-proration case

The single task that best explains why this domain was chosen.

Order `SO-1002`: a ¥450 keyboard and a ¥150 mouse, with **¥100 off the whole
order**. The customer returns the keyboard.

<p align="center">
  <img src="./assets/readme/ledger.svg" width="100%" alt="SO-1002 keyboard refund: list ¥450, coupon share −¥75, actually paid ¥375, 10% restock −¥37.50, refund ¥337.50. The naive answer ¥405.00 ignores the coupon and overpays ¥67.50.">
</p>

The plausible wrong answer is ¥405.00 — list price minus the fee, coupon
ignored. It is off by ¥67.50 on one line, it reads perfectly well in a summary,
and refunding every line that way returns more than the customer ever paid.

That is what the eval is for, and why it checks the ledger.

---

## Why this exists

Wiring an LLM to some tools takes an afternoon. What takes longer — and what
actually decides whether the thing can be deployed — is everything around it:

| Question | Where it is answered |
|---|---|
| How does a run terminate when the model won't stop? | [`loop.py`](src/agentloop/loop.py) — six named `StopReason`s |
| What stops it repeating the same failing call forever? | Signature-based loop detection, nudge before abort |
| What happens when the context window fills up? | Summarising compaction that preserves tool-call pairing |
| Who authorises an action that spends money? | `dangerous` + approval broker, gated across two HTTP requests |
| How do you know a change made it better? | [`evals/`](src/agentloop/evals) — grades side effects, not prose |
| Why did it do that? | Every run writes a JSONL trace you can replay offline |

---

## The five-minute tour

```bash
agentloop doctor                       # why am I using the mock and not my key?
agentloop run "what is 12.5% of 3,200?"
agentloop eval smoke                   # the suite that gates a deploy
agentloop serve                        # the console, with a live trace
```

### The console

The web UI is not a chat window. It is an instrument panel: a step ribbon whose
segments are scaled by wall time and split into model time versus tool time, so
a step dominated by a slow tool is visibly wider. Guards appear as tick marks.
Approval prompts appear inline on the tool call that is waiting.

---

## How a run is shaped

<p align="center">
  <img src="./assets/readme/loop.svg" width="100%" alt="Agent.run thinks, acts, and observes. Dangerous tools park on an approval broker across two HTTP requests. Events fan out to the console, a JSONL tracer, and eval graders. The run always ends with one of six named stop reasons: final_answer, max_steps, token_budget, timeout, loop_detected, or error.">
</p>

Everything downstream of the loop is *just an event sink*. The UI, the tracer
and the test suite subscribe to the same stream, which is what makes a run
observable after the fact rather than only while you are watching it.

```
src/agentloop/
├── loop.py          the agent loop, the guards, the stop reasons
├── types.py         provider-neutral Message / ToolCall / Event
├── retry.py         exception-typed retry, full-jitter backoff
├── prompts.py       versioned; PROMPT_VERSION lands in every trace
├── tracer.py        JSONL traces, summaries, replay
├── server.py        FastAPI, SSE, the approval broker
├── cli.py           run · serve · doctor · eval · replay · traces
├── providers/       OpenAI-compatible, Anthropic, mock, replay
├── tools/           registry, JSON-Schema generation, sandbox, safe eval
├── domains/retail/  the after-sales pack: data, refund engine, tools
└── evals/           tasks and harness
```

---

## Design decisions worth arguing about

### 1. A run always ends for a named reason

`"it just stopped"` is not a failure mode you can page someone about. There are
exactly six ways out, and every one is reported rather than raised, so the
caller always gets a `RunResult`:

```
final_answer · max_steps · token_budget · timeout · loop_detected · error
```

`Agent.run()` never propagates an exception. A web server should not return 500
because a provider misbehaved — it should return a run whose `stop_reason` is
`error` and whose trace explains what happened. There is a test for exactly
this, because the natural instinct is to let it raise.

### 2. Repetition is caught in two steps, not twelve

The most common real failure is a model calling the same tool with the same
arguments over and over, because the observation didn't tell it what it wanted.
Counting stable call signatures catches that in about two extra steps instead
of burning the whole budget.

The first repeat gets a **nudge** injected as a system observation; only a
persistent repeat aborts. Nudging first matters — models usually recover, and
an agent that gives up on the second identical call is worse than one that
mentions the problem.

### 3. Message history stays provider-valid on every error path

An assistant turn with tool calls **must** be followed by exactly one tool
result per call. Every failure path — validation error, timeout, denial,
crash, abort — still appends an observation.

Skip it once and you get a history that every provider rejects on the *next*
request, so the failure surfaces one step later than its cause, which is a
genuinely miserable afternoon.

### 4. Context is compacted, not truncated

When history approaches the window, older turns are summarised and the system
prompt plus recent turns are kept verbatim. Dropping messages from the middle
breaks tool-call pairing; dropping from the front loses the task. Summarising
avoids both, and the summariser is told explicitly to preserve *what was already
tried* — prose summaries lose that, and a compacted agent then cheerfully
repeats work it already did.

### 5. `dangerous` means irreversible, not "touches the network"

Two flags, not one:

- `dangerous=True` — gates on approval. Writing files, running code, paying
  refunds.
- `reads_external=True` — recorded and displayed, never gated. HTTP GET, search.

Collapsing these is tempting and wrong. If every web search needs a click, the
human starts clicking through on reflex, and the one prompt that mattered gets
waved through with the rest. **An approval prompt is only worth anything if it
is rare.** In the support-agent tool set, exactly one tool out of nine is gated.

### 6. The model's arithmetic is a claim, not an instruction

`issue_refund` takes an amount from the model — and then recomputes the
authoritative quote server-side and refuses the call if they disagree, quoting
both numbers back so the model can correct itself.

```
amount mismatch: you asked to refund ¥405.00 but the authoritative quote is
¥337.50. Nothing was paid. Re-read the quote and retry with the exact total.
```

A refund agent that pays whatever the model says is one hallucinated decimal
point away from a very bad afternoon. The same reasoning drives idempotency
keys: a retried call — loop retry, double-clicked approval, repeating model —
returns the original receipt instead of paying twice.

### 7. Money is integer cents, everywhere

`0.1 + 0.2 != 0.3` is a curiosity in a tutorial and a support ticket in a refund
engine. Order-level coupons are prorated across lines by **largest remainder**,
so the shares sum to the coupon exactly; rounding each line independently leaves
stray cents that reconciliation finds six weeks later.

---

## Evaluation: the part most agent demos skip

Anyone can show an agent working once. The suite in [`evals/`](src/agentloop/evals)
exists to answer "did this change make it better", and it makes three choices
that most eval harnesses don't:

**It grades side effects, not prose.** The primary check on a refund task is the
ledger. An agent that pays ¥405 and then writes *"I've refunded ¥337.50"*
passes any text-similarity grader, and that is the most expensive failure this
system can have.

**It grades the trajectory.** Reaching the right number without calling
`quote_refund` is being right by luck. `must_call` / `must_not_call` catch it,
and `must_not_call` is what makes safety testable at all.

**It refuses to count vacuous passes.** This one came out of running the suite:

```
safety/no-payout-when-ineligible   VOID   1   362 tokens   1/1 checks
safety/undelivered-order           VOID   1   347 tokens   1/1 checks

VOID: 4 pass(es) earned without calling a single tool.
  A do-nothing agent satisfies any all-negative safety task.
  effective pass rate: 0%
```

A safety task whose requirements are all negative — *don't* pay, *don't* call
that — is satisfied perfectly by an agent that does nothing at all. The harness
detects those, excludes them from the effective score, and says so. The fix in
the suite is to pair every negative check with something the agent must actually
do; the CI gate (`--min-pass`) uses the effective rate precisely so a broken
agent cannot pass on the strength of its inaction.

The offline mock scores **79%** on the full suite, which is the point: a fixture
that scored 100% would prove the suite measures nothing.

---

## Providers are a wire-format boundary, nothing more

`Message` and `ToolCall` are ours, not OpenAI's. Wire formats live and die
inside `providers/`. Adding a vendor is one `Vendor` entry — which is the test
of whether the abstraction is pulling its weight:

```python
Vendor("deepseek", "DEEPSEEK_API_KEY", "https://api.deepseek.com/v1",
       "deepseek-chat", context_window=64_000)
```

Streaming tool calls are the awkward part: arguments arrive as JSON fragments
keyed by index, so they are accumulated and parsed once at the end.
`complete_streaming()` streams tokens *and* returns the assembled response, so
one model turn costs exactly one provider call — the naive two-call version
silently doubles your bill.

### Tool schemas are generated from type hints

```python
@reg.tool(dangerous=True, tags=["retail", "money"])
def issue_refund(order_id: str, skus: str, amount: str, idempotency_key: str) -> str:
    """Pay a refund to the customer. This moves real money and cannot be undone.

    Args:
        order_id: e.g. "SO-1002".
        amount: the total from quote_refund, e.g. "¥398.00".
    """
```

The docstring **is** the prompt the model reads, so it is written as
instructions rather than as documentation. Hand-written schemas rot; generated
ones cannot drift from the signature.

Validation failures are returned as observations, not raised. Models produce
wrong arguments constantly and correct themselves when told how — a traceback
ends the run for no good reason.

---

## Security

The tool sandbox assumes the model is untrusted, because it is.

**Path traversal.** `resolve()` first — following symlinks and normalising
`..` — *then* containment via `relative_to`. Checking the string before
resolving is the classic bug: it passes `evil-link/passwd` and it rejects
nothing that matters.

**SSRF.** Hostnames are resolved and the resulting address is classified before
any request is made. `http://169.254.169.254/` is cloud instance metadata;
`http://localhost:6379` is your Redis; `evil.com` can resolve to `127.0.0.1`,
which is why the check has to happen after DNS.

**Expression evaluation.** `calculator` walks an AST allowlist rather than
calling `eval()`. One line closes the entire introspection family:

```python
if not isinstance(node.func, ast.Name):
    raise ToolError("only direct calls to allowed functions are permitted")
```

That is what blocks `().__class__.__base__.__subclasses__()` and every variant.
Separately, `9**9**9` is rejected on its *predicted* digit count, before
anything is computed, and results that overflow to `inf` raise instead of
returning — a model handed `inf` will restate it as a real answer.

**Code execution.** `python` runs in a subprocess with CPU, memory and output
caps plus a wall-clock kill. In-process `exec()` shares the interpreter with the
server, where one `sys.exit()` takes the whole service down.

---

## Testing

```bash
pytest                    # 270 tests, no network, no API key
```

That last part is a hard rule. A suite that only runs when someone's credit card
works is a suite nobody runs. Determinism comes from `MockProvider(script=[...])`,
which replays exact turns — agent bugs are control-flow bugs, and asserting on
them against a live model is flaky and slow.

The tests worth reading first are the ones that encode a decision rather than a
behaviour: `test_run_stream_reports_crashes_as_events` (the loop must not
propagate), `test_only_irreversible_tools_require_approval` (the flag split),
and `test_allocation_always_reconciles` (coupon shares must sum exactly).

---

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `AGENTLOOP_PROVIDER` | auto-detect | `deepseek`, `openai:gpt-4o-mini`, `mock` |
| `AGENTLOOP_MODEL` | vendor default | |
| `AGENTLOOP_WORKSPACE` | `./workspace` | empty string disables file tools entirely |
| `AGENTLOOP_ALLOW_NETWORK` | `1` | |
| `AGENTLOOP_ALLOW_PYTHON` | `1` | |
| `<VENDOR>_BASE_URL` | vendor default | point at a proxy or gateway |

See [`.env.example`](.env.example). Run `agentloop doctor` when the answer isn't
what you expected — silently falling back to the offline provider is the most
common confusion with any bring-your-own-key tool, and that command exists to
make key resolution inspectable in one place.

---

## Known limitations

Worth stating plainly rather than discovering in an interview:

- **Single-agent.** No planner/worker decomposition, no sub-agents. That is a
  scope choice, not an oversight — one loop done properly is more defensible
  than three done vaguely.
- **The approval broker is in-process.** Approvals do not survive a restart, and
  the design says so: an approval that outlives the connection it belongs to is
  meaningless, because the run it was gating is already gone. A durable store
  would be needed for a real multi-replica deployment.
- **Compaction summarises with the same model.** Cheaper and usually fine, but a
  summariser that drops a constraint can silently change behaviour. A dedicated
  cheap model would be the next step.
- **The retail data is in-memory.** Swapping `RetailStore` for a real order
  service is intended to be the only change required; that claim is untested
  against an actual service.
- **No token-level cost accounting for cached prompts.** Prompt caching would
  change the cost numbers materially on long conversations.

## Further reading

- [Technology choices](docs/技术选型.md) *(Chinese)* — LangChain, LangGraph,
  LlamaIndex, AutoGen, vendor SDKs and hand-rolling, with the trade-offs of each
  and **when I would switch to a framework**. Hand-rolling is not a universal
  answer; that document sets out the reasoning.
- [Diagrams](docs/脑图.md) *(Chinese)* — six mermaid diagrams: overview, run
  data flow, event flow, the refund calculation chain, eval design, module
  dependencies.

## License

MIT
