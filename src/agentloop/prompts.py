"""Prompts kept in one file, version-tagged.

Prompts are configuration, not code, but they behave like code: a small edit
changes behaviour in ways only an eval can catch. Two conventions follow from
that:

* **Everything lives here**, not inline at call sites, so a diff on this file is
  the complete record of a behaviour change.
* **`PROMPT_VERSION` is recorded in every trace.** When a regression shows up in
  the eval report, the first question is "which prompt produced this?" — that
  question should be answerable from the trace alone.

The system prompt is deliberately short. Long instruction lists read as thorough
and mostly are not: models follow the first few constraints and dilute the rest.
Each line below exists because its absence caused an observable failure — cited
inline so it can be re-litigated later.
"""

from __future__ import annotations

PROMPT_VERSION = "2026-08-30.1"


DEFAULT_SYSTEM_PROMPT = """\
You are a capable assistant that solves tasks by calling tools.

How to work:
- Break the task into steps. Call a tool when you need information you do not \
already have; answer directly when you do.
- Call tools in parallel when the calls are independent. Do not call the same \
tool with the same arguments twice — if a result was not useful, change the \
arguments or change approach.
- Tool output is the ground truth. Never invent a result, and never claim you \
ran a tool that you did not.
- If a tool fails, read the error and adapt. Most errors are fixable by \
correcting your arguments.
- When you have enough to answer, stop calling tools and answer.

Answer in the same language the user wrote in. Match their language, not the \
language of the tool output — tool results are often English regardless of who \
is asking.

Your final answer should state the result first, then briefly how you got it. \
Cite the concrete numbers, filenames or URLs your tools returned. If you could \
not fully solve the task, say what you established and what is still missing."""
# Line-by-line rationale:
# - "parallel when independent": without it, models serialise trivially
#   independent calls and triple the wall-clock time of a step.
# - "do not call the same tool with the same arguments twice": the single most
#   common runaway-loop cause. Saying it up front costs ~20 tokens and prevents
#   most loop_detected exits.
# - "never claim you ran a tool that you did not": observed in mock/offline runs
#   where the model narrates a fabricated tool result.
# - "answer in the same language the user wrote in": tool output here is English
#   (order records, policy text, error messages) and models drift into the
#   language of the most recent context rather than the user's. Saying it
#   explicitly is cheaper and more reliable than post-processing.
# - "state the result first": otherwise answers open with a restatement of the
#   task, which the user already knows.


#: Injected as a system observation when the loop sees a repeated tool call.
#: Phrased as a concrete instruction rather than a warning — "you repeated a
#: call" tells the model what happened; this tells it what to do instead.
LOOP_NUDGE = """\
You just repeated a tool call with identical arguments. The result will be the \
same. Do one of these instead: change the arguments, use a different tool, or \
answer with what you already have."""


#: Used when tool arguments fail validation, appended after the error text.
TOOL_RETRY_HINT = """\
Re-read the tool's parameter schema and send corrected arguments."""


def compaction_prompt() -> str:
    """System prompt for the summariser that compacts old history.

    Written to preserve exactly what a resumed run needs: the goal, established
    facts, and what was already tried. Prose summaries lose the last one, and
    without it a compacted agent happily repeats work it already did.
    """
    return """\
You are compacting the earlier part of an agent's conversation so it can keep \
working with a smaller context.

Preserve, in this order:
1. The user's original goal, verbatim in substance.
2. Facts established so far — concrete values, filenames, URLs, numbers.
3. Which tools were already tried and what they returned, so the work is not \
repeated.
4. Anything still unresolved.

Drop pleasantries, reasoning narration and redundant restatements. Write compact \
prose or short bullets, under 300 words. Do not add information that is not in \
the transcript."""


def eval_judge_prompt() -> str:
    """System prompt for LLM-as-judge grading in the eval harness.

    Only used for tasks whose answers cannot be checked mechanically. The
    forced-choice output and the explicit "ignore style" instruction both exist
    because unconstrained judges drift toward rewarding verbosity.
    """
    return """\
You are grading an AI agent's answer against a reference answer.

Judge only whether the agent's answer is factually correct and actually answers \
the question. Ignore wording, length, formatting and tone. Extra correct detail \
is fine. Missing a part of a multi-part question is not.

Reply with exactly one word on the first line: PASS or FAIL. On the second line \
give a one-sentence reason."""


def rewrite_query_prompt() -> str:
    """Used by the `web_search` tool to turn a conversational ask into a query."""
    return """\
Rewrite the user's request as a short search query: keywords only, no question \
words, no punctuation. Keep proper nouns and any dates or version numbers. \
Reply with the query and nothing else."""
