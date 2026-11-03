[English](README.md) · **简体中文**

# agentloop

**一个能读懂控制流的 Agent 运行时：审批门控、工具调用追踪，以及检查真实状态变化的评测。**

<p align="center">
  <img src="assets/readme/hero.svg" width="100%" alt="agentloop 控制台示意：查订单、算退款、请求审批、检查结果。">
</p>

手写 ReAct 循环，不依赖 LangChain 或 LlamaIndex。从模型响应、参数校验到工具执行和结果记录，每一步都有可读的实现。示例领域是**电商退款模拟**：使用预置订单和本地账本，不连接支付网关，也不转移真实资金。CLI 和服务端零售夹具使用固定演示时钟（`2026-08-31T12:00:00Z`），使退货政策案例可复现，不代表当前日期的业务判断。

**项目边界：** 单进程开发运行时和本地控制台，不是托管的多租户服务。离线示例不需要 API key。真实模型适配器是可选能力；离线测试不能证明真实端点兼容性或模型效果。

## 发布包

有仓库访问权限的用户可在发布工作流完成后从 [v0.1.0](https://github.com/tsumon/agentloop/releases/tag/v0.1.0) 下载 wheel、源码归档和 SHA-256 校验清单。先运行 `sha256sum -c SHA256SUMS`，再使用 `python -m pip install './agentloop-0.1.0-py3-none-any.whl[server]'` 安装。发布保留在此私有仓库中，不上传 PyPI，也不部署服务。

## 本地启动

需要 Python 3.10 或更高版本。在已有访问权限的仓库副本中执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[server,dev]'
export AGENTLOOP_PROVIDER=mock
agentloop run 'What is 12.5% of 3,200?' --provider mock --no-files --no-network --no-python
agentloop serve --host 127.0.0.1 --no-files --no-network --no-python
```

打开 **http://127.0.0.1:8000**。Windows PowerShell 用户可用 `.venv\Scripts\Activate.ps1` 激活环境，并用 `$env:AGENTLOOP_PROVIDER = "mock"` 设置变量。上述命令主动关闭文件、HTTP/搜索和 Python 工具，但保留零售模拟工具。

在控制台询问订单 `SO-1002` 的键盘退款报价。想演示模拟退款时，选择危险工具审批模式，先检查工具参数，再批准执行。不要向演示环境输入真实客户资料。

## 为什么选退款场景

订单 `SO-1002` 包含 ¥450 的键盘、¥150 的鼠标，以及整单 ¥100 优惠券。退键盘时，要先分摊优惠券，再计算退货手续费：

<p align="center">
  <img src="assets/readme/ledger.svg" width="100%" alt="键盘退款：标价 ¥450，减去 ¥75 优惠分摊得到实付 ¥375，再减去 ¥37.50 手续费，最终退 ¥337.50。">
</p>

正确模拟退款是 **¥337.50**，不是 ¥405.00。只看最终回答是否像那么回事，会漏掉真正的错误：

- 金额使用整数分；最大余数法保证优惠券分摊后总额一致。
- `issue_refund` 在执行前重新计算权威报价，不直接信任模型给出的金额。
- 幂等键和账本约束保护本地模拟交易，避免重复退款。
- 评测检查账本、必须调用的工具和禁止调用的工具，不只检查文字。

这些是防护机制的演示，不代表外部支付系统已经具备跨系统的 exactly-once 保证。

## 架构

```mermaid
flowchart LR
    Entry[CLI 或本地控制台] --> Loop[Agent 循环]
    Loop <--> Provider[Mock 或模型适配器]
    Loop --> Registry[Schema 校验和工具注册表]
    Registry --> Approval[受控调用的审批决策]
    Approval --> Tools[通用工具和退款模拟]
    Tools --> Loop
    Loop --> Events[事件流]
    Events --> UI[SSE 控制台]
    Events --> Audit[追踪和审计检查]
    Events --> Evals[轨迹与状态评测]
```

| 职责 | 实现 |
| --- | --- |
| 生命周期、预算、重复调用检测和上下文压缩 | [`loop.py`](src/agentloop/loop.py) |
| 与供应商无关的消息、工具调用和结果 | [`types.py`](src/agentloop/types.py) |
| 模型协议适配与确定性测试夹具 | [`providers/`](src/agentloop/providers/) |
| Schema、参数校验和应用层工具限制 | [`tools/`](src/agentloop/tools/) |
| 退款政策和模拟账本 | [`domains/retail/`](src/agentloop/domains/retail/) |
| SSE 传输与审批接口 | [`server.py`](src/agentloop/server.py) |
| JSONL 记录与回放 | [`tracer.py`](src/agentloop/tracer.py) |
| 状态变化和调用轨迹评测 | [`evals/`](src/agentloop/evals/) |

正常循环结果包含具名终止原因：`final_answer`、`max_steps`、`token_budget`、`timeout`、`loop_detected` 或 `error`。进程被终止或任务被取消仍需生命周期处理，不能因为定义了终止原因，就保证被杀死的进程写完了追踪。

## CLI 与 Python 调用

```bash
agentloop doctor --provider mock
agentloop run 'Quote the keyboard refund for SO-1002' --provider mock --approval dangerous --no-files --no-network --no-python
agentloop eval smoke --provider mock --min-pass 1
agentloop eval all --provider mock --min-pass 1 --out eval-report.json
agentloop traces --trace-dir traces
agentloop --help
```

`--min-pass` 检查**有效通过率**。在全是禁止条件的安全任务中，什么都不做得到的空洞通过不会计入有效成绩。完整 mock 套件用于诊断，不是通用模型能力评测，不应把它的分数当作真实模型基准。

不启用文件、网络和代码执行工具的最小调用：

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

### 追踪是证据，回放是执行

CLI 默认把 JSONL 追踪写到 `traces/`。追踪可能包含提示词、工具参数、输出和个人资料，应保密保存并自行制定保留周期。

`agentloop replay PATH` 将录制的模型轮次交给**当前工具**重新执行。它不是只读查看器，不是自动故障恢复，也不是安全重试外部支付的方法。仅在隔离、可丢弃的工作目录中回放可信测试夹具。只需检查时，阅读追踪文件或使用 `agentloop traces`。

### 持久化审计与中断恢复

HTTP 服务可通过 `AGENTLOOP_DATABASE=/private/path/runs.db` 启用 SQLite 审计；默认使用 `:memory:`，重启后不保留。`GET /api/runs` 和 `GET /api/runs/{id}` 提供运行状态、事件和审批记录。重启时，未完成运行会标记为 `interrupted`，待处理审批会过期；**不会自动恢复执行、重放工具或继续批准旧调用**。

文件持久化目前要求 POSIX（Linux/macOS）；Windows 仅支持内存演示。文件数据库采用单进程所有权锁，不能作为多 worker 或多副本共享协调器。零售数据与退款账本仍是独立的内存模拟，重启会重置；审计留存不等于真实业务交易持久化。发现中断时，先检查已记录的事件和业务状态，再决定是否启动新运行。

## 可选真实模型

工厂支持 OpenAI 兼容协议、Anthropic，以及显式选择的本地或自部署适配器。完整注册表见 [`factory.py`](src/agentloop/providers/factory.py)，配置名称见 [`.env.example`](.env.example)。

解析顺序为：显式 `--provider`、`AGENTLOOP_PROVIDER`、首个已配置供应商凭据，最后是离线 mock。即使 shell 中已有 key，显式指定 `mock` 也能避免演示意外产生模型费用。`.env` 只是配置参考，不会被自动加载；请在 shell 或部署环境中导出所需变量。

真实运行需通过环境安全提供凭据，选择供应商和模型，并使用 `--require-key` 避免静默回退。请求可能产生费用，并将任务及工具内容发送给对应供应商。`doctor` 成功构造云端客户端不代表凭据有效、端点可用或工具调用兼容；自部署诊断可以探测已配置端点。离线 CI 不执行付费模型冒烟测试。

## 安全与部署边界

- **保持本地访问。** 默认绑定 `127.0.0.1`。没有独立的身份认证、授权和隔离层时，不要暴露给公网或不可信用户。
- **审批是一项策略。** CLI 写入演示请使用 `--approval dangerous`。`never` 表示跳过审批，不是拒绝所有调用。审批机制本身不证明回答者身份。
- **文件限制不是 OS 沙箱。** 路径包含检查限制内置文件工具，不隔离任意 Python 或外部程序。
- **Python 需要额外隔离。** 子进程和资源限制不是容器、虚拟机、seccomp 或安全边界。不可信输入应保持 `--no-python`，启用前应配置 OS 级隔离。
- **网络防护有边界。** 地址检查和请求限额可以降低常见 SSRF 风险，但不能替代出口防火墙与主机隔离。不需要时使用 `--no-network`。
- **状态属于单机。** 持久化审计不会把进程内审批等待器或零售夹具变成分布式工作流引擎。重启不应默默重新授权或重放副作用。
- **生产集成仍需完成。** 租户隔离、持久化业务交易、外部支付对账、部署加固和真实模型验证不在本项目演示保证范围内。

`AGENTLOOP_API_TOKEN` 可为 API 启用共享 Bearer token 检查，但不是用户账户、角色权限或租户隔离。不要把 token 放在 URL、截图或提交到仓库。非本机部署还需要 TLS 与完整访问控制。

`agentloop serve` 拒绝非回环地址绑定，并默认关闭网络和 Python 工具。可信本地实验可通过 `--allow-network`、`--allow-python` 显式启用。ASGI 嵌入请使用工厂入口 `uvicorn agentloop.server:create_app --factory --host 127.0.0.1`，并保持相同的本地访问和隔离限制。

CLI 可使用 `--no-files`、`--no-write`、`--no-network`、`--no-python` 和 `--no-retail` 限制工具。直接构建服务端时也支持 `.env.example` 中的 `AGENTLOOP_WORKSPACE`、`AGENTLOOP_ALLOW_*` 等环境配置；请通过 `doctor` 和 `/api/tools` 检查实际配置，不要假定 CLI 参数与环境变量优先级完全相同。

## 发布前验证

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

[CI 工作流](.github/workflows/ci.yml) 定义了 Python 3.10–3.12 的离线测试、类型检查、崩溃重启验证和完整 mock 评测门槛，以及构建和独立安装 wheel 的检查。存在工作流文件不代表托管 CI 已经运行成功。验证范围和发布边界见[发布清单](docs/release.md)。

**2026-11-03 本地验证（Python 3.12）：289 项测试、14/14 项 mock 评测、所列 Ruff 检查和 mypy（29 个源码文件）通过。** 真实 localhost HTTP/SSE 崩溃重启测试、构建、包元数据检查和独立 wheel 的 CLI/网页/API 检查也已通过。[托管 CI](https://github.com/tsumon/agentloop/actions/runs/41566854308) 已在候选提交 `8567b034ca4adb548948ea4a4b16d9856f32f84c` 上通过全部四个作业，包含 Python 3.10、3.11 和 3.12；这些结果不代表真实模型或生产安全验证。

## 延伸阅读

- [发布与验证清单](docs/release.md)
- [技术选型](docs/技术选型.md)（设计背景）
- [详细图解](docs/脑图.md)（设计背景）

采用 [MIT 许可证](LICENSE)。本地构建的 wheel 已确认包含许可证正文。
