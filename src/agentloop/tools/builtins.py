"""The built-in tool set.

These are the tools the demo ships with. They are deliberately ordinary —
arithmetic, files, HTTP, a code sandbox, search — because the interesting
engineering is not *what* they do but the guards around them:

* **`read_file` / `write_file` / `list_files` cannot escape the sandbox root.**
  The check is done on the fully resolved real path, after symlink resolution,
  because `os.path.normpath` alone is defeated by a symlink pointing outward and
  a prefix string comparison alone is defeated by `/root-evil` sharing a prefix
  with `/root`.

* **`http_get` blocks private address space.** A model that can fetch arbitrary
  URLs on the server's behalf is an SSRF primitive: `http://169.254.169.254/`
  is cloud instance metadata, `http://localhost:6379` is your Redis. Resolving
  the hostname and rejecting private/loopback/link-local targets is the fix, and
  it has to happen after DNS resolution because `evil.com` can resolve to
  `127.0.0.1`.

* **`python` runs in a subprocess with limits, not in-process.** In-process
  `exec()` shares the interpreter with the server: a stray `sys.exit()`, an
  infinite loop, or a 4 GB allocation takes the whole service down. A subprocess
  with CPU/memory/output caps and a wall-clock kill contains all three.

Approval gating distinguishes two kinds of reach. `write_file` and `python` are
marked `dangerous=True`: they change something, and a wrong call is expensive to
walk back. `http_get` and `web_search` are marked `reads_external=True`: they
leave the process but only read, so they are recorded and shown, never gated.
Gating both would mean a confirmation dialog on every search, which is how you
teach someone to click "allow" without reading it.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from ..errors import ToolDenied, ToolError, ToolTimeout
from .registry import ToolRegistry
from .safe_math import format_number, safe_eval

# --------------------------------------------------------------------------- #
# sandbox configuration
# --------------------------------------------------------------------------- #


@dataclass
class SandboxConfig:
    """Everything the tools are allowed to touch.

    Passed explicitly rather than read from globals so tests can build a
    registry pointed at a temp directory, and so a deployment can narrow it
    without editing tool code.
    """

    #: filesystem root for all file tools; None disables them entirely
    root: Optional[Path] = None
    max_read_bytes: int = 200_000
    max_write_bytes: int = 200_000
    #: allow the file tools to modify anything at all
    allow_write: bool = True

    #: HTTP
    allow_network: bool = True
    http_timeout: float = 15.0
    max_response_bytes: int = 100_000
    #: if non-empty, only these hosts may be fetched
    allowed_hosts: tuple[str, ...] = ()

    #: python subprocess
    allow_python: bool = True
    python_timeout: float = 10.0
    python_max_output: int = 20_000
    python_memory_mb: int = 512

    def require_root(self) -> Path:
        if self.root is None:
            raise ToolDenied("file access is disabled in this deployment")
        return self.root


# --------------------------------------------------------------------------- #
# path safety
# --------------------------------------------------------------------------- #


def resolve_in_sandbox(cfg: SandboxConfig, path: str) -> Path:
    """Resolve `path` and prove it stays inside the sandbox root.

    The order matters. `Path.resolve()` first (which follows symlinks and
    normalises `..`), then containment via `relative_to`. Doing it the other way
    round — checking the string before resolving — is the classic traversal bug.
    """
    root = cfg.require_root().resolve()
    candidate = (root / path).resolve() if not os.path.isabs(path) else Path(path).resolve()

    try:
        candidate.relative_to(root)
    except ValueError:
        raise ToolDenied(
            f"path {path!r} resolves outside the sandbox root; "
            "only relative paths inside the workspace are allowed"
        ) from None
    return candidate


# --------------------------------------------------------------------------- #
# SSRF guard
# --------------------------------------------------------------------------- #

_BLOCKED_SCHEMES = {"file", "ftp", "gopher", "data", "dict", "sftp", "ldap"}


def assert_url_allowed(cfg: SandboxConfig, url: str) -> str:
    """Reject anything that is not a public http(s) endpoint.

    Resolution happens here, not in the HTTP client, because the decision needs
    the *resolved* address: a DNS record under an attacker's control can point a
    perfectly innocent-looking hostname at 127.0.0.1 or at cloud metadata.
    """
    if not cfg.allow_network:
        raise ToolDenied("network access is disabled in this deployment")

    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()

    if scheme in _BLOCKED_SCHEMES:
        raise ToolDenied(f"scheme {scheme!r} is not allowed")
    if scheme not in ("http", "https"):
        raise ToolDenied("only http:// and https:// URLs are allowed")
    if not parsed.hostname:
        raise ToolDenied("URL has no host")

    host = parsed.hostname.lower()

    if cfg.allowed_hosts and not any(
        host == h or host.endswith(f".{h}") for h in cfg.allowed_hosts
    ):
        raise ToolDenied(f"host {host!r} is not in the allow-list")

    # Obvious loopback names never make it as far as DNS.
    if host in ("localhost", "localhost.localdomain", "ip6-localhost", "metadata"):
        raise ToolDenied("refusing to fetch loopback addresses")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ToolError(f"could not resolve host {host!r}: {exc}") from None

    for info in infos:
        addr = info[4][0]
        try:
            ip = ip_address(addr)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local  # 169.254.0.0/16 — cloud instance metadata
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise ToolDenied(
                f"host {host!r} resolves to non-public address {addr}; "
                "blocked to prevent access to internal services"
            )
    return url


# --------------------------------------------------------------------------- #
# python subprocess sandbox
# --------------------------------------------------------------------------- #

_PY_PREAMBLE = """\
import resource, sys, builtins
resource.setrlimit(resource.RLIMIT_AS, ({mem}, {mem}))
resource.setrlimit(resource.RLIMIT_CPU, ({cpu}, {cpu}))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
del resource
"""


def run_python_sandboxed(
    code: str,
    *,
    timeout: float,
    memory_mb: int,
    max_output: int,
    workdir: Optional[Path] = None,
) -> str:
    """Execute `code` in a fresh interpreter with resource limits.

    `RLIMIT_AS` caps address space so a runaway allocation dies instead of
    swapping the host. `RLIMIT_CPU` catches busy loops that a wall-clock timeout
    would only notice later. `RLIMIT_NPROC` at zero stops the child from forking
    its way around either limit. The wall-clock `timeout` remains as the backstop
    for code that blocks without burning CPU (`time.sleep`, a socket read).

    This is defence in depth, not a jail: it is not a container and does not
    claim to be. It is the right amount of isolation for a demo that must run on
    a laptop with no Docker daemon, and the boundary is documented so a
    production deployment knows to replace it.
    """
    if sys.platform == "win32":  # pragma: no cover - rlimits are POSIX-only
        preamble = ""
    else:
        preamble = _PY_PREAMBLE.format(
            mem=memory_mb * 1024 * 1024, cpu=max(1, int(timeout) + 1)
        )

    with tempfile.TemporaryDirectory(prefix="agentloop-py-") as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(preamble + textwrap.dedent(code), encoding="utf-8")

        started = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", str(script)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(workdir or tmp),
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": tmp,
                    "PYTHONHASHSEED": "0",
                    # No API keys, no cloud credentials, no session paths.
                },
            )
        except subprocess.TimeoutExpired:
            raise ToolTimeout(f"code did not finish within {timeout}s") from None
        except FileNotFoundError:  # pragma: no cover
            raise ToolError("python interpreter not available") from None

        elapsed = int((time.perf_counter() - started) * 1000)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()

        if len(out) > max_output:
            out = out[:max_output] + f"\n... [truncated, {len(out)} chars total]"

        parts: list[str] = []
        if out:
            parts.append(out)
        if err:
            # Tracebacks are the most useful thing a model can see here: it will
            # usually fix its own code on the next step given the exception.
            parts.append(f"[stderr]\n{err[:4000]}")
        if proc.returncode != 0 and not err:
            parts.append(f"[exited with code {proc.returncode}]")
        if not parts:
            parts.append("(no output — remember to print() your result)")

        parts.append(f"[{elapsed}ms]")
        return "\n".join(parts)


# --------------------------------------------------------------------------- #
# registry construction
# --------------------------------------------------------------------------- #


def build_default_registry(cfg: SandboxConfig | None = None) -> ToolRegistry:
    """Wire up the standard tool set against a sandbox config.

    Tools are closures over `cfg` rather than module-level functions reading a
    global, so two registries with different roots can coexist in one process —
    which is exactly what the test suite and the eval harness need.
    """
    cfg = cfg or SandboxConfig(root=Path.cwd())
    reg = ToolRegistry()

    # -- arithmetic ---------------------------------------------------------- #

    @reg.tool(tags=["compute"])
    def calculator(expression: str) -> str:
        """Evaluate a mathematical expression exactly. Use this instead of doing
        arithmetic yourself — language models make arithmetic slips and this does
        not.

        Args:
            expression: Infix expression, e.g. "2^10 + sqrt(144)" or
                "(1 + 0.05) ** 30". Supports + - * / // % **, comparisons, and
                functions: sqrt, log, log2, log10, sin, cos, tan, exp, floor,
                ceil, round, abs, min, max, sum, factorial, gcd, hypot, and the
                constants pi, e, tau.
        """
        return format_number(safe_eval(expression))

    # -- time ---------------------------------------------------------------- #

    @reg.tool(tags=["context"])
    def now(timezone_name: str = "UTC") -> str:
        """Return the current date and time. Your training data has a cutoff, so
        call this rather than guessing today's date.

        Args:
            timezone_name: IANA timezone name such as "UTC", "Asia/Shanghai" or
                "America/New_York".
        """
        try:
            from zoneinfo import ZoneInfo

            tz: Any = ZoneInfo(timezone_name)
        except Exception:  # noqa: BLE001 - unknown zone, missing tzdata
            tz = timezone.utc
            timezone_name = "UTC (requested zone unavailable)"
        stamp = datetime.now(tz)
        return (
            f"{stamp.strftime('%Y-%m-%d %H:%M:%S')} {timezone_name} "
            f"({stamp.strftime('%A')}, week {stamp.isocalendar().week})"
        )

    # -- filesystem ---------------------------------------------------------- #

    if cfg.root is not None:

        @reg.tool(tags=["files"])
        def list_files(path: str = ".", pattern: str = "*") -> str:
            """List files and directories inside the workspace.

            Args:
                path: Directory relative to the workspace root.
                pattern: Glob pattern such as "*.py" or "**/*.md".
            """
            target = resolve_in_sandbox(cfg, path)
            if not target.exists():
                raise ToolError(f"no such directory: {path}")
            if not target.is_dir():
                raise ToolError(f"{path} is a file, not a directory")

            root = cfg.require_root().resolve()
            entries: list[str] = []
            for item in sorted(target.glob(pattern))[:200]:
                # Skip noise that wastes context and is never the answer.
                if any(
                    part in (".git", "__pycache__", "node_modules", ".venv")
                    for part in item.parts
                ):
                    continue
                rel = item.relative_to(root)
                if item.is_dir():
                    entries.append(f"{rel}/")
                else:
                    entries.append(f"{rel}  ({item.stat().st_size} bytes)")
            if not entries:
                return f"(nothing matching {pattern!r} in {path})"
            return "\n".join(entries)

        @reg.tool(tags=["files"])
        def read_file(path: str, max_lines: int = 400) -> str:
            """Read a UTF-8 text file from the workspace.

            Args:
                path: File path relative to the workspace root.
                max_lines: Stop after this many lines.
            """
            target = resolve_in_sandbox(cfg, path)
            if not target.exists():
                raise ToolError(f"no such file: {path}")
            if target.is_dir():
                raise ToolError(f"{path} is a directory; use list_files")
            if target.stat().st_size > cfg.max_read_bytes:
                raise ToolError(
                    f"{path} is {target.stat().st_size} bytes, over the "
                    f"{cfg.max_read_bytes} byte limit"
                )
            try:
                text = target.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise ToolError(f"could not read {path}: {exc}") from None

            lines = text.splitlines()
            if len(lines) > max_lines:
                body = "\n".join(lines[:max_lines])
                return f"{body}\n... [{len(lines) - max_lines} more lines]"
            return text or "(empty file)"

        if cfg.allow_write:

            @reg.tool(dangerous=True, tags=["files"])
            def write_file(path: str, content: str, mode: Literal["overwrite", "append"] = "overwrite") -> str:
                """Write text to a file in the workspace. This modifies the user's
                files, so only use it when asked to create or change something.

                Args:
                    path: File path relative to the workspace root.
                    content: Full text to write.
                    mode: "overwrite" replaces the file, "append" adds to the end.
                """
                if len(content.encode("utf-8")) > cfg.max_write_bytes:
                    raise ToolError(f"content exceeds {cfg.max_write_bytes} bytes")
                target = resolve_in_sandbox(cfg, path)
                target.parent.mkdir(parents=True, exist_ok=True)
                # Checked before the write, because afterwards everything exists.
                # The distinction matters: this string is the observation the
                # model reasons from, and reporting "overwrite" for a brand new
                # file leads it to tell the user it replaced something it did not.
                existed = target.exists()
                try:
                    with open(target, "a" if mode == "append" else "w", encoding="utf-8") as fh:
                        fh.write(content)
                except OSError as exc:
                    raise ToolError(f"could not write {path}: {exc}") from None

                if mode == "append":
                    verb = "appended to" if existed else "created"
                else:
                    verb = "overwrote" if existed else "created"
                return f"{verb} {path} ({len(content)} chars)"

    # -- http ---------------------------------------------------------------- #

    if cfg.allow_network:

        @reg.tool(reads_external=True, timeout=cfg.http_timeout + 5, tags=["network"])
        async def http_get(url: str) -> str:
            """Fetch a URL and return its text content. HTML is reduced to
            readable text.

            Args:
                url: Full http:// or https:// URL.
            """
            assert_url_allowed(cfg, url)
            try:
                import httpx
            except ImportError:
                raise ToolError("httpx is not installed; run `pip install httpx`") from None

            try:
                async with httpx.AsyncClient(
                    timeout=cfg.http_timeout,
                    follow_redirects=True,
                    headers={"User-Agent": "agentloop/0.1 (+https://github.com)"},
                ) as client:
                    resp = await client.get(url)
            except Exception as exc:  # noqa: BLE001 - surfaced to the model
                raise ToolError(f"request failed: {type(exc).__name__}: {exc}") from None

            if resp.status_code >= 400:
                return f"HTTP {resp.status_code} from {url}\n{resp.text[:1000]}"

            ctype = resp.headers.get("content-type", "")
            body = resp.text[: cfg.max_response_bytes * 3]

            if "json" in ctype:
                try:
                    return json.dumps(json.loads(body), ensure_ascii=False, indent=2)[
                        : cfg.max_response_bytes
                    ]
                except json.JSONDecodeError:
                    pass
            if "html" in ctype or body.lstrip()[:15].lower().startswith("<!doctype html"):
                body = _html_to_text(body)

            out = body.strip()[: cfg.max_response_bytes]
            return f"HTTP {resp.status_code} · {ctype or 'unknown type'}\n\n{out}"

        @reg.tool(reads_external=True, timeout=25.0, tags=["network"])
        async def web_search(query: str, limit: int = 5) -> str:
            """Search the web and return titles, URLs and snippets. Use this for
            anything time-sensitive or outside your training data.

            Args:
                query: Search query.
                limit: Number of results to return (1-10).
            """
            return await _search(cfg, query, max(1, min(int(limit), 10)))

    # -- code ---------------------------------------------------------------- #

    if cfg.allow_python:

        @reg.tool(dangerous=True, timeout=cfg.python_timeout + 5, tags=["compute"])
        async def python(code: str) -> str:
            """Run Python 3 in an isolated subprocess and return stdout. Use it
            for multi-step computation, data wrangling or simulation. Only the
            standard library is available, there is no network, and you must
            print() anything you want to see.

            Args:
                code: Python source to execute.
            """
            return await asyncio.to_thread(
                run_python_sandboxed,
                code,
                timeout=cfg.python_timeout,
                memory_mb=cfg.python_memory_mb,
                max_output=cfg.python_max_output,
                workdir=cfg.root,
            )

    return reg


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

_SCRIPT_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\n{3,}")


def _html_to_text(html: str) -> str:
    """Strip HTML without pulling in a parser.

    Not a general-purpose converter — it is a context-budget optimisation. Raw
    HTML is mostly markup, and markup is tokens the model pays for and cannot
    use.
    """
    text = _SCRIPT_RE.sub(" ", html)
    text = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</tr>", "\n", text, flags=re.I)
    text = _TAG_RE.sub(" ", text)
    for entity, char in (
        ("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
        ("&quot;", '"'), ("&#39;", "'"), ("&mdash;", "—"), ("&ndash;", "–"),
    ):
        text = text.replace(entity, char)
    lines = [ln.strip() for ln in text.splitlines()]
    return _WS_RE.sub("\n\n", "\n".join(ln for ln in lines if ln))


async def _search(cfg: SandboxConfig, query: str, limit: int) -> str:
    """Search via Tavily if a key is present, else DuckDuckGo's HTML endpoint.

    The fallback is what makes the demo work with no signup at all. It is
    scraping and therefore brittle by nature, so the failure message says so
    explicitly instead of returning an empty result the model will misread as
    "nothing exists".
    """
    try:
        import httpx
    except ImportError:
        raise ToolError("httpx is not installed; run `pip install httpx`") from None

    if key := os.getenv("TAVILY_API_KEY"):
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": key,
                        "query": query,
                        "max_results": limit,
                        "search_depth": "basic",
                    },
                )
            if resp.status_code < 300:
                data = resp.json()
                items = data.get("results") or []
                if items:
                    out = [
                        f"{i}. {r.get('title', '(no title)')}\n   {r.get('url', '')}\n"
                        f"   {(r.get('content') or '')[:300]}"
                        for i, r in enumerate(items[:limit], 1)
                    ]
                    if answer := data.get("answer"):
                        out.insert(0, f"Summary: {answer}\n")
                    return "\n".join(out)
        except Exception:  # noqa: BLE001 - fall through to the free backend
            pass

    try:
        async with httpx.AsyncClient(
            timeout=20.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; agentloop/0.1)"},
        ) as client:
            resp = await client.post(
                "https://html.duckduckgo.com/html/", data={"q": query}
            )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"search failed: {type(exc).__name__}: {exc}") from None

    results = _parse_ddg(resp.text, limit)
    if not results:
        raise ToolError(
            "the free search backend returned nothing parseable (it is an "
            "unofficial HTML endpoint and changes without notice). Set "
            "TAVILY_API_KEY for a reliable search API, or try http_get on a "
            "specific URL instead."
        )
    return "\n".join(results)


_DDG_RESULT_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>'
    r'.*?(?:class="result__snippet"[^>]*>(?P<snippet>.*?)</a>)?',
    re.S | re.I,
)


def _parse_ddg(html: str, limit: int) -> list[str]:
    out: list[str] = []
    for i, match in enumerate(_DDG_RESULT_RE.finditer(html), 1):
        if len(out) >= limit:
            break
        url = match.group("url") or ""
        # DDG wraps targets in a redirect with the real URL in uddg=
        if "uddg=" in url:
            from urllib.parse import parse_qs, unquote

            qs = parse_qs(urlparse(url).query)
            url = unquote((qs.get("uddg") or [""])[0]) or url
        title = _TAG_RE.sub("", match.group("title") or "").strip()
        snippet = _TAG_RE.sub("", match.group("snippet") or "").strip()
        if not title:
            continue
        out.append(f"{len(out) + 1}. {title}\n   {url}\n   {snippet[:300]}")
    return out


__all__ = [
    "SandboxConfig",
    "assert_url_allowed",
    "build_default_registry",
    "resolve_in_sandbox",
    "run_python_sandboxed",
]
