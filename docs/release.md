# Release preparation / 发布准备

This checklist records local and hosted verification. The authorized private GitHub v0.1.0 release is handled by `.github/workflows/release.yml`: all matrix checks must pass before building and verifying distributions, creating a draft, uploading assets, downloading and checking their hashes, then publishing. The commands below remain local-only; no PyPI upload or service deployment is included.

本清单记录本地与托管验证。获授权的私有 GitHub v0.1.0 发布由独立 release 工作流执行：矩阵检查、构建与校验、草稿及附件、下载校验完成后才正式发布；不上传 PyPI，不部署服务。

## Candidate scope / 候选范围

- Single-process local console and library; seeded retail simulation, no real payment integration.
- Optional SQLite HTTP run audit, approval history and interrupted-run classification. Recovery does not resume execution or replay side effects. The retail ledger remains in memory.
- Optional API Bearer token, tool restrictions and bounded requests; no multi-tenant security or hostile-code sandbox guarantee.
- Offline tests and deterministic smoke evaluation. Real-provider compatibility, paid calls, production deployment and cross-replica operation remain unverified.

## Local checks / 本地检查

From a clean authorized checkout, with Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[server,dev]' build twine
export AGENTLOOP_PROVIDER=mock
python -m pytest -q
python -m ruff check src tests --select E9,F63,F7,F82
python -m mypy src/agentloop
python scripts/verify_restart.py
agentloop eval smoke --provider mock --min-pass 1
agentloop eval all --provider mock --min-pass 1 --out eval-report.json
python -m build
python -m twine check dist/*
```

The fatal-error Ruff selection is intentional; it is not a claim that the entire project's broader style configuration passes. Mypy is a separate passing check. Both smoke and the full mock suite use a 100% effective-pass gate; this checks fixture/runtime regressions, not real-model quality. Package downloads require network access; the application test/evaluation phase does not need model credentials.

Ruff 只检查所列严重错误，不代表完整风格检查通过；mypy 单独检查并已通过。smoke 与完整 mock 套件均要求有效通过率 100%，用于夹具和运行时回归，不是模型能力评测。安装依赖需要网络，但应用测试和评测不需要模型凭据。

Before accepting the candidate:

- [ ] Unit and integration tests pass after the final edit, including restart/approval and cancellation regressions.
- [ ] Offline smoke passes with explicit `--provider mock`.
- [ ] Source distribution and wheel build; `twine check` passes.
- [ ] Wheel installed in a fresh environment **outside the source checkout** imports, serves its packaged console asset and runs the mock CLI.
- [ ] Version matches package metadata and `agentloop.__version__`; distribution contains license text.
- [ ] README examples and relative links work; English and Chinese describe the same guarantees.
- [ ] No credentials, private traces, real customer records or local databases enter the distribution or Git diff.
- [ ] Hosted CI results, if run, are checked against the exact candidate commit. Local success does not prove hosted CI success or other Python versions pass.

## Local verification record / 本地验证记录

Verified on **2026-11-03 with Python 3.12**, against the local release candidate:

- 289 pytest tests passed; all 14 deterministic mock evaluations passed.
- Fatal-error Ruff checks passed; mypy passed for all 29 source files.
- `python scripts/verify_restart.py` passed using real localhost HTTP/SSE and Bearer authentication: SIGKILL during pending approval, restart classification as interrupted/expired, stale approval HTTP 404, and no file side effect or automatic replay.
- Source distribution and wheel built; `twine check` passed.
- Clean wheel installation outside the checkout passed CLI, packaged web asset and API factory checks. The wheel contains the MIT license text.
- [Hosted GitHub Actions](https://github.com/tsumon/agentloop/actions/runs/41566854308) passed all four jobs on `8567b034ca4adb548948ea4a4b16d9856f32f84c`, including the Python 3.10–3.12 matrix and package check. No paid/live-provider call or production security validation is implied.

上述结果仅证明本地 Python 3.12 候选版本的所列检查通过，不代表托管 CI、其他 Python 版本、真实模型或生产安全已经验证。修改候选代码后应重新运行受影响检查。

## Restart check / 重启检查

For the automated POSIX regression, run `python scripts/verify_restart.py`; it starts a temporary localhost service, kills it during a pending approval and checks recovery without replay.

For manual inspection, use a disposable, private database and one server process. Configure `AGENTLOOP_DATABASE` to that file. Run a mock task and inspect `/api/runs` and `/api/runs/{id}`. Stop the server, restart it with the same file, and confirm completed history remains. Interrupted runs should be reported as interrupted; unresolved approvals should expire. No prior side effect should be automatically replayed.

Use the test suite for deterministic interruption cases rather than claiming that a successful graceful shutdown proves crash safety. Back up the database only with a consistent SQLite backup procedure; keep its directory private. File-backed persistence currently requires POSIX (Linux/macOS); Windows supports the in-memory demo only. Do not share one database among workers or replicas. Audit records do not preserve the separate in-memory retail ledger.

使用私有临时数据库与单进程服务验证重启留存。中断运行应被标记为中断，未决审批应过期，不应自动重放工具。正常退出成功不等于崩溃恢复已被验证；使用自动化测试覆盖确定性中断场景。审计数据库不会保存独立的内存退款账本。

## CI policy / CI 策略

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) uses read-only repository permissions, disables persisted checkout credentials, requests no model secrets, and performs no publishing or artifact upload. Jobs run on pushes, pull requests and manual dispatch after the workflow is committed to an authorized remote. It does not use `pull_request_target`.

Official actions are pinned to verified full commit IDs:

- [actions/checkout v4.2.2](https://github.com/actions/checkout/releases/tag/v4.2.2): `11bd71901bbe5b1630ceea73d27597364c9af683`.
- [actions/setup-python v5.6.0](https://github.com/actions/setup-python/releases/tag/v5.6.0): `a26af69be951a213d495a4c3e4e4022e16d87065`.

The permission and pinning choices follow [GitHub's secure-use guidance](https://docs.github.com/en/actions/reference/security/secure-use). Dependency version ranges are not a fully locked reproducible build. Review dependency and action updates before adopting them.

## Publication boundary / 发布边界

A green local run is a candidate, not authorization to publish. Obtain separate approval for the exact remote branch, tag/release, package registry or deployment target. Before public distribution, review licensing and source visibility, complete the checks above, and state the limits of live-provider and security validation. Do not include private run data in release artifacts.

本地验证通过不代表获准发布。推送、创建 release、上传包或部署前，需要明确目标和单独授权；公开分发前还需检查许可证、源码可见性以及真实模型和安全验证的限制。
