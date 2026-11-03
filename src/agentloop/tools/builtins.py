"""内置工具集。

这是 demo 自带的一套工具。它们**故意**都很平淡——算术、文件、HTTP、代码沙箱、
搜索——因为有工程含量的不是它们*做什么*，而是它们外面那圈护栏：

* **`read_file` / `write_file` / `list_files` 逃不出沙箱根目录。** 检查是在完全
  解析过、跟完 symlink 之后的真实路径上做的。只用 `os.path.normpath` 会被一个
  指向外面的 symlink 破掉；只做前缀字符串比较则会被 `/root-evil` 和 `/root`
  共享前缀这种情况破掉。

* **`http_get` 屏蔽私有地址段。** 一个能替服务器抓任意 URL 的模型就是一个 SSRF
  原语：`http://169.254.169.254/` 是云上的实例元数据，`http://localhost:6379`
  是你的 Redis。解析主机名、然后拒掉私有 / 回环 / 链路本地的目标，才是解法；而且
  必须在 DNS 解析**之后**做，因为 `evil.com` 完全可以解析到 `127.0.0.1`。

* **`python` 跑在带资源限制的子进程里，不在本进程内。** 进程内的 `exec()` 和
  服务器共用同一个解释器：一句走神的 `sys.exit()`、一个死循环、或者一次 4 GB
  的分配，都能把整个服务带走。带 CPU / 内存 / 输出上限、外加墙钟强杀的子进程，
  三种情况全都兜住了。

审批门控区分两种「向外伸手」。`write_file` 和 `python` 标了 `dangerous=True`：
它们改变了什么东西，而一次错误调用的回滚代价很高。`http_get` 和 `web_search`
标的是 `reads_external=True`：它们离开了本进程但只是读，所以只记录、只展示，
从不拦截。两者都拦的话，就意味着每次搜索都弹一个确认框，而那正是把人训练成
不看内容就点「允许」的做法。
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
# 沙箱配置
# --------------------------------------------------------------------------- #


@dataclass
class SandboxConfig:
    """工具被允许碰的一切。

    显式传进来，而不是从全局变量里读，这样测试可以造一个指向临时目录的注册表，
    部署时也能收紧权限而不用改工具代码。
    """

    #: 所有文件工具的文件系统根目录；None 表示彻底禁用它们
    root: Optional[Path] = None
    max_read_bytes: int = 200_000
    max_write_bytes: int = 200_000
    #: 是否允许文件工具做任何修改
    allow_write: bool = True

    #: HTTP
    allow_network: bool = True
    http_timeout: float = 15.0
    max_response_bytes: int = 100_000
    #: 非空时，只有这些 host 能被抓取
    allowed_hosts: tuple[str, ...] = ()

    #: python 子进程
    allow_python: bool = True
    python_timeout: float = 10.0
    python_max_output: int = 20_000
    python_memory_mb: int = 512

    def require_root(self) -> Path:
        if self.root is None:
            raise ToolDenied("file access is disabled in this deployment")
        return self.root


# --------------------------------------------------------------------------- #
# 路径安全
# --------------------------------------------------------------------------- #


def resolve_in_sandbox(cfg: SandboxConfig, path: str) -> Path:
    """解析 `path`，并证明它没跑出沙箱根目录。

    顺序很关键。先 `Path.resolve()`（它会跟完 symlink 并规范化 `..`），再用
    `relative_to` 判断包含关系。反过来做——解析之前先检查字符串——就是那个经典的
    路径穿越漏洞。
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
# SSRF 护栏
# --------------------------------------------------------------------------- #

_BLOCKED_SCHEMES = {"file", "ftp", "gopher", "data", "dict", "sftp", "ldap"}


def assert_url_allowed(cfg: SandboxConfig, url: str) -> str:
    """拒掉一切不是公网 http(s) 端点的东西。

    解析放在这里做而不是交给 HTTP 客户端，是因为这个判断需要的是*解析之后*的
    地址：一条攻击者控制的 DNS 记录，能把一个看着人畜无害的主机名指到 127.0.0.1
    或者云元数据上。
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

    # 一眼就是回环的名字，根本走不到 DNS 那一步。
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
            or ip.is_link_local  # 169.254.0.0/16 —— 云上的实例元数据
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
# python 子进程沙箱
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
    """在一个全新的解释器里执行 `code`，并加上资源限制。

    `RLIMIT_AS` 卡住地址空间，让失控的内存分配直接死掉，而不是把宿主机拖进
    swap。`RLIMIT_CPU` 抓的是死循环——光靠墙钟超时只会晚一些才发现。
    `RLIMIT_NPROC` 设成 0，是为了不让子进程靠 fork 绕开上面两条限制。墙钟
    `timeout` 继续留着兜底，管的是那些不烧 CPU 也能一直阻塞的代码
    （`time.sleep`、一次 socket 读）。

    这是纵深防御，不是牢笼：它不是容器，也不自称是。对于一个必须能在没装
    Docker 的笔记本上跑起来的 demo，这是合适的隔离强度；边界写在文档里，
    生产部署的人自然知道要把这块换掉。
    """
    if sys.platform == "win32":  # pragma: no cover - rlimit 是 POSIX 独有的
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
            with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", str(script)],
                    stdout=stdout, stderr=stderr,
                    timeout=timeout,
                    cwd=str(workdir or tmp),
                    env={"PATH": "/usr/bin:/bin", "HOME": tmp, "PYTHONHASHSEED": "0"},
                )
                stdout.seek(0)
                stderr.seek(0)
                out = stdout.read(max_output + 1).decode("utf-8", errors="replace").strip()
                err = stderr.read(4000).decode("utf-8", errors="replace").strip()
        except subprocess.TimeoutExpired:
            raise ToolTimeout(f"code did not finish within {timeout}s") from None
        except FileNotFoundError:  # pragma: no cover
            raise ToolError("python interpreter not available") from None

        elapsed = int((time.perf_counter() - started) * 1000)

        if len(out) > max_output:
            out = out[:max_output] + "\n... [truncated]"

        parts: list[str] = []
        if out:
            parts.append(out)
        if err:
            # traceback 是模型在这里能看到的最有用的东西：给它异常信息，
            # 下一步它通常就自己把代码改对了。
            parts.append(f"[stderr]\n{err[:4000]}")
        if proc.returncode != 0 and not err:
            parts.append(f"[exited with code {proc.returncode}]")
        if not parts:
            parts.append("(no output — remember to print() your result)")

        parts.append(f"[{elapsed}ms]")
        return "\n".join(parts)


# --------------------------------------------------------------------------- #
# 构造注册表
# --------------------------------------------------------------------------- #


def build_default_registry(cfg: SandboxConfig | None = None) -> ToolRegistry:
    """按一份沙箱配置把标准工具集接起来。

    这些工具是对 `cfg` 的闭包，而不是读全局变量的模块级函数，所以两个根目录不同
    的注册表可以在同一个进程里共存——而这正是测试套件和 eval harness 需要的。
    """
    cfg = cfg or SandboxConfig(root=Path.cwd())
    reg = ToolRegistry()

    # -- 算术 --------------------------------------------------------------- #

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

    # -- 时间 --------------------------------------------------------------- #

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
        except Exception:  # noqa: BLE001 - 时区名不认识、或者缺 tzdata
            tz = timezone.utc
            timezone_name = "UTC (requested zone unavailable)"
        stamp = datetime.now(tz)
        return (
            f"{stamp.strftime('%Y-%m-%d %H:%M:%S')} {timezone_name} "
            f"({stamp.strftime('%A')}, week {stamp.isocalendar().week})"
        )

    # -- 文件系统 ----------------------------------------------------------- #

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
                # 跳过那些既浪费上下文、又永远不会是答案的噪音。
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
                # 在写之前先看，因为写完之后什么都存在了。
                # 这个区分是有意义的：这条字符串是模型据以推理的观察，把一个
                # 全新文件报成 "overwrite"，会让它转头告诉用户自己覆盖了一份
                # 根本不存在的东西。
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

    # -- http --------------------------------------------------------------- #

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
                    follow_redirects=False,
                    headers={"User-Agent": "agentloop/0.1 (+https://github.com)"},
                ) as client:
                    async with client.stream("GET", url) as response:
                        if response.is_redirect:
                            raise ToolDenied("redirects are disabled; inspect and request the destination explicitly")
                        chunks = bytearray()
                        async for chunk in response.aiter_bytes():
                            remaining = cfg.max_response_bytes - len(chunks)
                            chunks.extend(chunk[:remaining])
                            if len(chunks) >= cfg.max_response_bytes:
                                break
                        headers = {key: value for key, value in response.headers.items()
                                   if key.lower() not in {"content-encoding", "content-length"}}
                        resp = httpx.Response(response.status_code, headers=headers,
                                              content=bytes(chunks), request=response.request)
            except ToolDenied:
                raise
            except Exception as exc:  # noqa: BLE001 - 呈现给模型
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

    # -- 代码 --------------------------------------------------------------- #

    if cfg.allow_python:

        @reg.tool(dangerous=True, timeout=cfg.python_timeout + 5, tags=["compute"])
        async def python(code: str) -> str:
            """Run Python 3 in an isolated subprocess and return stdout. Use it
            for multi-step computation, data wrangling or simulation. Only the
            standard library is available, network and host filesystem access are NOT isolated, and you must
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
# 辅助函数
# --------------------------------------------------------------------------- #

_SCRIPT_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\n{3,}")


def _html_to_text(html: str) -> str:
    """不引入解析器就把 HTML 标签剥掉。

    它不是一个通用转换器——它是一次上下文预算的优化。原始 HTML 大部分是标记，
    而标记就是模型付了钱又用不上的 token。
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
    """有 key 就走 Tavily，否则退到 DuckDuckGo 的 HTML 端点。

    这个 fallback 正是这个 demo 完全不用注册任何账号就能跑起来的原因。它本质上是
    爬网页，所以天生脆。因此失败消息里把这一点明说出来，而不是返回一个空结果——
    空结果会被模型误读成「这东西不存在」。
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
        except Exception:  # noqa: BLE001 - 掉下去走免费后端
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
        # DDG 会把目标包在一个跳转链接里，真实 URL 放在 uddg= 参数中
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
