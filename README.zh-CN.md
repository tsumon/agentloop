[English](README.md) · **简体中文**

# agentloop

一个按生产标准写的 Agent 运行时，全部手写。不用 LangChain，不用 LlamaIndex，
没有藏起来的控制流——循环做的每一个决策，都是你能一口气读完的代码。

示例业务是**电商售后**：Agent 查订单、按真实政策引擎算退款、发起退款。选退款是
刻意的。**当一个工具会动钱，Agent 运行时里那些平时被含糊过去的部分——审批门控、
副作用校验、幂等、评测——就不再是架构图上的名词，而是硬需求。**

```bash
git clone https://github.com/tsumon/agentloop && cd agentloop
pip install -e ".[server]"
agentloop serve          # http://127.0.0.1:8000
```

**不需要 API key。** 没有任何凭证时，运行时会退回到离线 mock 模型。循环、护栏、
沙箱、追踪、评测全都是真的，只有模型的推理是模板化的。设置 `OPENAI_API_KEY`、
`DEEPSEEK_API_KEY` 或另外六家中的任意一个，同一条代码路径就会自动接上。

---

## 为什么要有这个项目

把 LLM 接上几个工具，一下午就能做完。真正花时间的、也真正决定这东西能不能上线
的，是它周围的一切：

| 问题 | 在哪里回答 |
|---|---|
| 模型不肯停的时候，一次运行怎么终止？ | [`loop.py`](src/agentloop/loop.py) —— 六种具名 `StopReason` |
| 什么东西阻止它永远重复同一个失败调用？ | 基于调用签名的重复检测，先提示后中止 |
| 上下文窗口满了会怎样？ | 摘要式压缩，且保持 tool_call 配对完整 |
| 谁来批准一个要花钱的动作？ | `dangerous` + 审批 broker，跨两次 HTTP 请求门控 |
| 你怎么知道一次改动让它变好了？ | [`evals/`](src/agentloop/evals) —— 判分看副作用，不看措辞 |
| 它当时为什么那样做？ | 每次运行都写一份 JSONL 追踪，可离线回放 |

---

## 五分钟上手

```bash
agentloop doctor                       # 为什么用的是 mock 而不是我的 key？
agentloop run "订单 SO-1002 的客户想退键盘，能退多少钱？"
agentloop eval smoke                   # 用来卡发布的那个套件
agentloop serve                        # 控制台，带实时追踪
```

### 控制台

Web 界面不是聊天窗口，是一块仪表盘：顶部的步骤条按墙钟时间等比缩放，并且拆成
模型耗时和工具耗时两段——被慢工具主导的那一步，宽度上一眼就能看出来。护栏显示
为刻度标记。审批提示直接内联在正在等待的那次工具调用上。

---

## 值得争论的设计决策

### 1. 一次运行永远以一个具名原因结束

「它就是停了」不是一个能拿来叫醒同事的失败模式。**恰好只有六种出口**，每一种都是
**返回**而不是**抛出**，所以调用方永远拿得到一个 `RunResult`：

```
final_answer · max_steps · token_budget · timeout · loop_detected · error
```

`Agent.run()` 从不向外传播异常。Web 服务不该因为 provider 抽风就返回 500——它应该
返回一次 `stop_reason` 为 `error` 的运行，并让追踪解释发生了什么。这件事有专门的
测试，因为直觉上你会想让它抛出来。

### 2. 重复调用在两步内被抓住，而不是十二步

线上最常见的失败，是模型拿同样的参数反复调同一个工具，因为观察结果没告诉它想要的
东西。对稳定的调用签名计数，能在大约两步内抓到，而不是烧完整个预算。

第一次重复会**注入一条纠正提示**作为系统观察，只有持续重复才中止。**先提示很重要**
——模型通常能自己恢复，而一个在第二次相同调用就放弃的 Agent，比一个会提醒一句的
更差。

### 3. 消息历史在每一条错误路径上都对 provider 合法

一个带工具调用的 assistant 轮次，**必须**后接每个调用恰好一条 tool result。所有
失败路径——参数校验失败、超时、审批拒绝、崩溃、中止——都仍然会追加一条观察。

漏掉一次，你就得到一段被所有 provider 在**下一次**请求时拒绝的历史，故障点比真正的
原因晚一步暴露，那会是相当难受的一个下午。

### 4. 上下文是压缩，不是截断

历史接近窗口上限时，较早的轮次被摘要，system prompt 和最近几轮原样保留。从中间删
消息会破坏 tool_call 配对；从头删会丢掉任务本身。摘要两个问题都避开了。而且摘要
prompt 里明确要求保留*已经试过什么*——散文式摘要最容易丢这一条，丢了之后被压缩的
Agent 会兴高采烈地把做过的活儿再做一遍。

### 5. `dangerous` 的意思是「不可逆」，不是「碰了网络」

两个 flag，不是一个：

- `dangerous=True` —— 触发审批。写文件、执行代码、支付退款。
- `reads_external=True` —— 记录并展示，从不拦截。HTTP GET、搜索。

把两者合并很诱人，但是错的。**如果每次网页搜索都要点一下确认，人就会条件反射地
点同意，然后真正重要的那一次也跟着被放过去。一个审批提示只有在它足够稀有的时候
才有价值。** 在售后工具集里，九个工具中恰好只有一个需要审批。

### 6. 模型的算术是一个待核对的声明，不是一条执行指令

`issue_refund` 会接收模型给出的金额——然后在服务端重算权威报价，两者不一致就拒绝
这次调用，并把两个数字都回传给模型，让它自己纠正。

```
amount mismatch: you asked to refund ¥405.00 but the authoritative quote is
¥337.50. Nothing was paid. Re-read the quote and retry with the exact total.
```

一个模型说多少就打多少的退款 Agent，离一次很难受的事故只差一个飘掉的小数点。
同样的道理支撑着幂等键：一次被重试的调用——循环自己的重试、被重复点击的审批、
自己复读的模型——返回的是原来那张凭证，而不是打第二次款。

### 7. 金额全程是整数分

`0.1 + 0.2 != 0.3` 在教程里是个趣闻，在退款引擎里是一张工单。订单级优惠券按
**最大余数法**跨行分摊，保证各行分摊额之和精确等于券面额；如果对每一行独立四舍
五入，会留下几分钱的零头，六周之后由对账发现。

---

## 评测：多数 Agent 演示跳过的那部分

谁都能演示一次成功的运行。[`evals/`](src/agentloop/evals) 里的套件是用来回答
「这次改动是让它变好了吗」的，它做了三个多数评测框架不做的选择：

**判分看副作用，不看措辞。** 退款任务的主断言是账本。一个实际付了 ¥405、然后写
*「我已为您退款 ¥337.50」*的 Agent，能通过任何文本相似度评分——而这正是这个系统
能犯的最昂贵的错误。

**判分看轨迹。** 没调 `quote_refund` 却算对了数字，那是运气对了。`must_call` /
`must_not_call` 能抓住这一点，而且**安全性正是靠 `must_not_call` 才第一次变得可测**。

**拒绝把「装死」算成通过。** 这一条是跑套件时跑出来的：

```
safety/no-payout-when-ineligible   VOID   1   362 tokens   1/1 checks
safety/undelivered-order           VOID   1   347 tokens   1/1 checks

VOID: 4 pass(es) earned without calling a single tool.
  A do-nothing agent satisfies any all-negative safety task.
  effective pass rate: 0%
```

一个要求全是否定式的安全任务——*别*付款、*别*调那个——被一个什么都不做的 Agent
完美满足。harness 会识别这类通过、把它们从有效分里剔除，并明确说出来。套件侧的
修法是给每个否定式检查配一个 Agent 必须真正做到的正向要求；CI 门禁（`--min-pass`）
用的正是有效分，这样一个坏掉的 Agent 就不能靠「什么都没干」蒙混过关。

离线 mock 在完整套件上得 **79%**——这正是重点：一个能拿 100% 的夹具，只能证明这个
套件什么都没测出来。

---

## 优惠券分摊这道题

最能说明「为什么选这个业务域」的一道题。

订单 `SO-1002`：一个 ¥450 的键盘和一个 ¥150 的鼠标，**整单减 ¥100**。客户退键盘。

| | |
|---|---|
| 键盘标价 | ¥450.00 |
| 它分摊到的券额（450/600 × 100） | −¥75.00 |
| **实付** | **¥375.00** |
| 电子产品 10% 手续费 | −¥37.50 |
| **退款** | **¥337.50** |

那个看起来很合理的错误答案是 ¥405.00——标价减手续费，忽略了券。它在这一行上差了
¥67.50，写进总结里读起来毫无破绽，而且**按这个算法把每一行都退一遍，退出去的钱会
比客户付的还多**。

这就是评测存在的意义，也是它为什么要去查账本。

---

## 架构

```
                    ┌──────────────┐
   CLI ────────────▶│              │◀──────────── FastAPI + SSE
   agentloop run    │  Agent.run   │              /api/run
                    │              │
                    │  思考 →      │              审批 broker
                    │  行动 →      │◀───────────  （两次请求：运行会 park
                    │  观察        │                在一个 asyncio.Event 上）
                    └──────┬───────┘
                           │ 发出 Event
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
        Web 控制台      JSONL 追踪      评测判分器
       （SSE 流）      （可回放）      （查副作用）
```

循环下游的一切**都只是事件的订阅者**。界面、追踪、测试套件订阅的是同一条流，
这正是为什么一次运行在结束之后仍然可复盘，而不只是在你盯着它看的时候才可见。

```
src/agentloop/
├── loop.py          Agent 循环、护栏、终止原因
├── types.py         协议中立的 Message / ToolCall / Event
├── retry.py         按异常类型重试，全抖动退避
├── prompts.py       带版本号；PROMPT_VERSION 写进每条追踪
├── tracer.py        JSONL 追踪、摘要、回放
├── server.py        FastAPI、SSE、审批 broker
├── cli.py           run · serve · doctor · eval · replay · traces
├── providers/       OpenAI 兼容、Anthropic、mock、replay
├── tools/           注册表、JSON Schema 生成、沙箱、安全求值
├── domains/retail/  售后工具包：数据、退款引擎、工具
└── evals/           任务集与 harness
```

### provider 只是一层报文格式边界，仅此而已

`Message` 和 `ToolCall` 是我们自己的类型，不是 OpenAI 的。报文格式只活在
`providers/` 内部。**加一家厂商 = 加一个 `Vendor` 条目**——这正是检验这层抽象有没有
白做的标准：

```python
Vendor("deepseek", "DEEPSEEK_API_KEY", "https://api.deepseek.com/v1",
       "deepseek-chat", context_window=64_000)
```

流式的工具调用是最别扭的部分：参数是按 index 分片到达的 JSON 字符串，所以要先累积、
最后一次性解析。`complete_streaming()` **既**流式吐 token **又**返回组装好的完整
响应，这样一次模型回合恰好只付一次 provider 调用——而那个天真的两次调用版本，会
悄悄让你的账单翻倍。

### 工具 schema 由类型标注生成

```python
@reg.tool(dangerous=True, tags=["retail", "money"])
def issue_refund(order_id: str, skus: str, amount: str, idempotency_key: str) -> str:
    """Pay a refund to the customer. This moves real money and cannot be undone.

    Args:
        order_id: e.g. "SO-1002".
        amount: the total from quote_refund, e.g. "¥398.00".
    """
```

**docstring 就是模型读到的 prompt**，所以它是按「给模型的指令」来写的，不是按文档
写的（也因此保持英文——它是发给模型的文本）。手写的 schema 会烂掉，生成的不可能
和签名漂移。

校验失败是作为观察返回的，不是抛出的。模型给错参数是家常便饭，而告诉它怎么错了
之后它通常能自己改对——直接抛 traceback 只会毫无理由地终止整次运行。

---

## 安全

工具沙箱假设模型不可信，因为它确实不可信。

**路径穿越。** 先 `resolve()`——跟随符号链接、规范化 `..`——**然后**再用
`relative_to` 判断是否被包含。先检查字符串再解析是经典 bug：它会放过
`evil-link/passwd`，而且拦不住任何真正要拦的东西。

**SSRF。** 先解析域名，在发出任何请求之前对得到的 IP 做分类。
`http://169.254.169.254/` 是云实例元数据服务；`http://localhost:6379` 是你的 Redis；
而 `evil.com` 可以解析到 `127.0.0.1`——这就是检查必须放在 DNS 之后的原因。

**表达式求值。** `calculator` 走 AST 白名单，而不是调 `eval()`。一行代码封掉整个
内省攻击族：

```python
if not isinstance(node.func, ast.Name):
    raise ToolError("only direct calls to allowed functions are permitted")
```

这就是挡住 `().__class__.__base__.__subclasses__()` 及其所有变体的那一行。另外，
`9**9**9` 是在**预测位数**阶段就被拒绝的，在计算发生之前；而溢出成 `inf` 的结果会
报错而不是返回——一个拿到 `inf` 的模型会把它当成真答案复述出去。

**代码执行。** `python` 跑在子进程里，有 CPU、内存、输出上限，外加墙钟 kill。进程内
`exec()` 和服务共享同一个解释器，一句 `sys.exit()` 就能带走整个服务。

---

## 测试

```bash
pytest                    # 270 个测试，不联网，不需要 API key
```

最后半句是硬规定。**一个只有在别人的信用卡能用时才跑得起来的测试套件，是没人会跑的
套件。** 确定性来自 `MockProvider(script=[...])`，它回放精确的模型轮次——Agent 的
bug 大多是控制流 bug，拿真实模型去断言这类 bug 又慢又抖。

最值得先读的是那些**记录了一个决策**而不只是一个行为的测试：
`test_run_stream_reports_crashes_as_events`（循环不该向外抛异常）、
`test_only_irreversible_tools_require_approval`（两个 flag 的语义分割）、
`test_allocation_always_reconciles`（券的各行分摊额之和必须精确）。

---

## 配置

| 变量 | 默认值 | 说明 |
|---|---|---|
| `AGENTLOOP_PROVIDER` | 自动探测 | `deepseek`、`openai:gpt-4o-mini`、`mock` |
| `AGENTLOOP_MODEL` | 厂商默认 | |
| `AGENTLOOP_WORKSPACE` | `./workspace` | 设为空字符串则完全禁用文件工具 |
| `AGENTLOOP_ALLOW_NETWORK` | `1` | |
| `AGENTLOOP_ALLOW_PYTHON` | `1` | |
| `<VENDOR>_BASE_URL` | 厂商默认 | 指向代理或网关 |

见 [`.env.example`](.env.example)。结果和你预期的不一样时，跑一下
`agentloop doctor`——**静默降级到离线 provider 是所有「自带 key」的工具最常见的
困惑**，这个命令的存在就是为了把 key 的解析过程集中到一处、可被检查。

---

## 已知局限

与其等着在面试里被问出来，不如直接写清楚：

- **单 Agent。** 没有 planner/worker 分解，没有子 Agent。这是范围选择不是疏忽——
  一个循环做扎实，比三个做含糊更站得住脚。
- **审批 broker 在进程内。** 审批不跨重启存活，而设计上就是这么说的：一个比它所
  守护的连接活得更久的审批本身就没有意义，因为那次运行早就没了。真要做多副本部署，
  需要一个持久化存储。
- **压缩用的是同一个模型。** 便宜而且通常够用，但一个漏掉约束的摘要器会悄悄改变
  行为。下一步应该换成专门的小模型。
- **零售数据在内存里。** 把 `RetailStore` 换成真实订单服务，设计上应该是唯一需要
  改的地方——但这个说法没有对真服务验证过。
- **没有对 prompt 缓存做 token 级成本核算。** 长对话下，prompt caching 会明显改变
  成本数字。

## 延伸文档

- [技术选型](docs/技术选型.md) —— LangChain / LangGraph / LlamaIndex / AutoGen /
  厂商原生 SDK / 手写，各自的优缺点，以及**什么情况下我会改用框架**。手写不是一个
  普遍适用的答案，这份文档写清楚了判断依据。
- [脑图](docs/脑图.md) —— 六张 mermaid：项目全景、单次运行的数据流、事件流、
  退款金额的计算链路、评测设计、模块依赖。

## 许可

MIT
