# 第二十八轮：把"可复现"从承诺变成事实，给孤儿一个交代

> 分支 `feat/sgc-revival`，基线 `origin/main @ e79cc39`。
> 承接 [REVIVAL_DEV_ROUND5.md](REVIVAL_DEV_ROUND5.md)。
> 本轮仍**不修改、删除或重命名 main 的任何既有文件**，只新增/更新
> 本分支自己新增的文件。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、还剩两个没闭环的口子

前二十七轮产出了 **50 个 evidence JSON**，我们反复说"读数能重跑"，
但从未验证过两件事：

1. **落盘证据是否与当前代码一致**，以及哪些证据**根本不该重生成**。
2. 第二十七轮报出的**孤儿模块**，是死代码还是本来就不走 import。

这两件事若含糊过去，前面所有"可复现""可核验"的说法都缺最后一块。

## 二、可复现性契约与冷启动重演（`easycore/reproduce.py`）

`GENERATION_CONTRACTS` 显式登记每个证据的生成命令、读取依赖、类别，
按依赖拓扑给出冷启动顺序，并支持在**内存中重生成 + 结构化 diff**
（忽略 `head` / 耗时 / `slowest` 等易变字段），报 `MATCH` / `STALE`。

### 三类证据必须分开

| 类别 | 数量 | 含义 |
|---|---:|---|
| `REPRODUCIBLE` | **11** | 本分支只读审计的当前读数，重生成应逐位一致 |
| `ARCHIVE` | **4** | `revival_dev_round2/3/4/5.json`，历史轮次验收 |
| `EXTERNAL` | **35** | main 继承的实验证据 / 会话数据底座，本仓库无法重演 |

**归档证据一律没有生成命令**，由 `ARCHIVE_HAS_NO_COMMAND` 守护，
并写进 disclaimer：`REPRODUCIBLE != ARCHIVE` —— 重生成历史轮次验收会
**静默改写历史**，这不是复现，是篡改。这是本轮最重要的结论。

另有两类特殊标记：`REPRODUCIBLE_WRITES_SELF`
（`harness/revive_audit.py` 直接写 `evidence/`，不冒充无副作用重演）
与 `REPRODUCIBLE_SELF`（`reproducibility.json` 是本契约自身的读数，
标 `SIDE_EFFECTING_SKIPPED` 而非假装比对通过）。

冷启动拓扑 **11 步 / 0 环**，关键依赖链：
`dependency_audit → contract_verifiability`、
`reverse_deps → orphan_ledger`、
`6 项证据 → revival_dev_round5 → claim_audit`、
`evidence_map` 须最后跑（扫描全库存）。

### 一个真实抓到的时点差

落盘的 `reverse_deps.json` 记录 **39 个孤儿**，而第二十七轮报告写的是
**34** —— 证据生成时机早于若干模块登记，属于**时点快照差**，
不是谁算错。本轮把它统一重生成并对齐，正是 reproduce 要防的那类
"数字还在、来源已漂"。

## 三、孤儿模块分类账本（`easycore/orphan_ledger.py`）

"没有 import 消费者" ≠ "没用"。本模块给 **39 个孤儿**各一个可核验理由：

| 理由 | 数量 | 说明 |
|---|---:|---|
| `CLI_ENTRY` | 20 | 导航入口子进程直接调用（含 `--verify-icsp` 这类 flag 分派映射） |
| `SELF_CONTAINED_SCRIPT` | 6 | harness 下自包含独立脚本 |
| `EXTERNAL_SUBSTRATE` | 5 | 会话底座 / `call_deps` 惰性外部依赖 |
| `BURIED_EXECUTABLE` | 5 | evidence 下 50M/交叉核验脚本 |
| `AUDIT_MODULE` | 1 | extended 审计模块 |
| `BUILD_TOOL` | 1 | tools 构建工具 |
| **`NEEDS_REVIEW`** | **1** | **`easycore/core_forever7.py`** |

**38/39 有可核验理由**，唯一剩下的 `core_forever7.py`
（`spectral_core`, `scope=core`, main 遗留、无 CLI、无外部依赖、无消费者）
如实留 `NEEDS_REVIEW`：不洗白、不删除、不编造用途。
`NEEDS_REVIEW_BOUNDED_AND_HONEST` 守护"有界且被登记"。

读的是 `reverse_deps.json` 落盘证据，不重跑 ~15s 的跨分支图，
与现役 `registry` / `overview` 交叉核对，属于**证据对账**层。

### 冷启动重演抓到的三类真边界

第一次全量 `--replay` 报 `4 MATCH / 3 STALE / 2 RUN_FAILED`，
逐项查清后**不是靠放宽判据掩盖**，而是分类登记：

1. **库存敏感**：`dependency_audit` / `contract_verifiability` /
   `evidence_map` 都会数 `evidence/` 目录，而收敛过程本身不断产生新证据，
   `files` / `n_bytes` / `summary` 等字段自然变化 → 标
   `STOCK_SENSITIVE`，允许字段白名单之外的差异仍算 `STALE`。
2. **重型自举**：`entry_health` 要逐个跑 32 个入口（~230 s），
   `verify_revival` 又读含本 replay 结果的全部证据 → 在 replay 内
   直接跳过并标 `HEAVY_BOOTSTRAP_SKIPPED`，由独立生成链产出，
   **不算通过**。
3. **冷启动缺口（真 bug）**：子进程继承的 `safe.directory` 是**本机
   全局 git 配置**，干净环境下 `git ls-tree` 直接报 dubious ownership，
   4 个入口 Traceback。修法是所有审计模块的 git 调用统一显式带
   `-c safe.directory=<ROOT>`，replay 另注入 `GIT_CONFIG_*`，
   重演不再依赖任何本机全局配置。

最终重演：**11 步 / 5 MATCH / 2 库存敏感 / 2 重型跳过 /
2 副作用跳过 / 0 STALE / 0 失败**，
由 `REPLAY_NO_UNEXPECTED_STALE`、`REPLAY_SCOPE_DISCLOSED` 等守护。

## 四、统一验收与边界

`verify_revival` 继续采用**证据对账**读两项新审计的 checks 展开，
另加 `REPRODUCIBILITY_SUBSTANCE` / `ORPHAN_LEDGER_SUBSTANCE` 两条，
避免把 ~216 s 的入口实测与冷启动重演塞进每次验收。

登记层 **79 项（63 py + 16 契约）**，导航 **32 个 CLI 入口**；
`verify_registry` 14/14、`revive_audit` ALL_PASS、
`python -m easycore --verify` 9/9 全过，
`origin/main` 既有文件 **0 修改/删除**。

口径红线不变：只读文本/AST/元数据审计 + 只读自检入口，
不训练、不重算实验、不判定契约、不产能力数字；
`--replay` 只写内存/临时目录，**不覆盖任何落盘证据**。

## 五、当前状态

**79 项登记（63/63 分支 py + 16/16 契约）**、统一验收 `ALL_PASS = True`（127 项断言）、
**32 个 CLI 入口**、16 份契约 / 646 行、
`doctor 6/20`、原始导入 `14/20` → compat `20/20`、
20 个仓库内缺失模块名、8 个沉睡模块机制真复活、
**39 个孤儿（38 个有理由 / 1 个待复核）**、
**11 个可重生成证据契约 / 4 个归档 / 35 个仓库外**、
两分支 `MERGE_COMPATIBLE=True`、`9/9 core checks`。

## 六、本轮新增/更新文件

新增：`easycore/reproduce.py`、`easycore/orphan_ledger.py`、
`docs/REVIVAL_DEV_ROUND6.md`、`evidence/reproducibility.json`、
`evidence/orphan_ledger.json`、`evidence/revival_dev_round6.json`。

更新（均为本分支自己新增的文件）：`easycore/registry.py`（79 项）、
`easycore/verify_revival.py`、`easycore/overview.py`（32 入口）、
`easycore/claim_audit.py`（最新轮文档）、`easycore/evidence_map.py`、
`easycore/entry_health.py`、`harness/revive_audit.py`、
`docs/REVIVED_MODULES.md` 及若干重生成证据。

与 `feat/easy-reservoir` 互不覆盖；本轮不向 `main` 推送。
后续开发继续在 `feat/sgc-revival` 上进行。
