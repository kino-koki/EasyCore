# 第二十五轮：让登记可验证、把"可核验"与"能判定"分开

> 分支 `feat/sgc-revival`，基线 `origin/main @ e79cc39`。
> 承接 [REVIVED_MODULES.md](REVIVED_MODULES.md) 与
> [REVIVAL_DEV_ROUND2.md](REVIVAL_DEV_ROUND2.md)。
> 本轮仍**不修改、删除或重命名 main 的任何既有文件**，只新增/更新
> 本分支自己新增的文件。
> 全部读数可由 `python -m easycore.verify_revival` 复现（46 项断言）。

---

## 一、这轮要解决什么

前两轮分别做了"登记 + 可导入"与"机制真复活 + 契约索引"，但留下两个
结构性隐患：

1. **登记是手写的**。`registry.py` 里 69 项的 `external_deps` /
   `compat_required` / `runnable` 全靠人工填，源码一改就会漂移，
   清单慢慢失去可信度。
2. **索引让契约太好找，反而危险**。CI95、bootstrap、6-seed 配对、
   Holm 是**统计判据**；本分支的 SYNTHETIC 替身只证明机制恒等式，
   根本不具备判定资格。需要一个明确的边界，防止顺手拿合成读数去"判赢"。

再加一个实际问题：三轮下来新增了 9 个模块、4 份文档、18 个 CLI 入口，
**入口本身又开始变多**。

## 二、登记依赖 AST 自动审计（`easycore/dep_audit.py`）

不导入、不执行任何被审计模块，纯 AST 解析 53 个登记 py：

- 收集 import 并区分**顶层**与**函数内惰性**；
- 解析 `sys.path.insert` 字符串常量与源码里的绝对路径常量；
- 把每个被导入名分类为 stdlib / 仓库内模块 / 第三方 / **仓库内缺失**；
- 与 registry 的手写字段对账，报出**登记漂移**和**未核实依赖**。

### 关键读数

| 项 | 实测 |
|---|---|
| 仓库内缺失模块名 | **20 个** |
| 高频缺失 | `simplcore50m`(6)、`train80`(5)、`live_test`(4)、`sgc30m`(4)、`summarize_iso`(4) |
| 会话内才有 | `core_forever14..22`(9 个)、`core_sgc_lm4/5`、`easy_borrow`、`iso_scale`、`lm_lab`、`placebo_lab` |
| 绝对路径注入 | 3 条 `/data/workspace/...` |
| 含绝对路径常量的文件 | 12 个 |
| 含惰性 import 的文件 | 28 个 |
| 登记漂移 / 未核实依赖 | **0 / 0** |

这把第二十三轮"9 个 50M 脚本依赖仓库外会话工作区"从**手写说明**
变成了可复现的机器证据：不是路径没配好，是 import 了一批仓库里
根本不存在的模块。

### 审计抓到的三个真实现象

1. **导入成功 ≠ 调用成功**：`easycore/sgc_real_cost.py` 顶层可导入
   （在 `doctor_all` 的 14/20 里），但 `make()` 内部惰性 import
   `run_psi2` / `live_test` / `sgc_fft_dual` / `sgc_stream_dual`。
   新增 **`call_deps`** 登记字段，与导入期的 `compat_required` 明确分开；
   `sgcv6_real_cost.py` 同样登记。
2. **`compat_required` 的原因不唯一**：`sgcv6_real_cost.py` 需要兼容层
   是因为漏 `import os`（NameError），不是顶层 `run_psi2`。审计按
   "顶层 import + 原始 import_error" 精确匹配，不再用单一条件误判。
3. **动态外部依赖**：`p25_backend_evidence.py` 没有任何静态缺失 import，
   但用 `importlib` 动态加载 `/data/workspace/simplcore_cloud_latest/`；
   `run_p22.py` 靠 `sys.path.insert('/data/workspace/cpu50m')` +
   subprocess 调用外部脚本。所以外部性判据扩展为
   **缺失 import ∨ 绝对路径注入 ∨ 绝对路径常量**，9 个脚本全部有据。

11 项断言 `ALL_PASS`，独立读数在 `evidence/dependency_audit.json`。

## 三、契约可核验性地图（`easycore/contract_audit.py`）

把 16 份契约的判据要素分成三类，并**明确分开"可查"与"可判"**：

| 类别 | 命中契约数 | 本分支资格 |
|---|---:|---|
| 结构型（state_bytes / O(1) / gradcheck / 零参数 / 对偶 / 因果） | 15 | 第二十四轮 `revive.py` 已在 SYNTHETIC 口径给出读数 |
| 统计型（CI95 / bootstrap / 配对 / seeds / Holm / 显著） | 15 | `NOT_VERIFIABLE_HERE` |
| 统一口径型（V=65 / L=128 / 800 步 / min_gap / 50000 / 词表） | 14 | `NOT_VERIFIABLE_HERE` |

**没有任何一份契约能在本分支完整判定**（`n_checkable_here = 0`），
因为 16 份里 15 份同时含统计判据。这是本轮最重要的结论，由
`NO_SYNTHETIC_VERDICT_CLAIM` 断言守护：`disclaimer` 明确写
"criteria are indexed but NOT judged here"。

### 判定重跑门槛（8 项，3 项仓库内缺失）

| 门槛 | 契约数 | 仓库状态 |
|---|---:|---|
| seeds 配对 | 15 | 口径要求，非文件 |
| 统一口径型对照架构 | 7 | 口径要求 |
| corpus 语料 | 6 | 口径要求 |
| 判定 JSON | 2 | 已存在 |
| **`corpus.txt`** | 2 | **MISSING** |
| 800 步 / L=128 | 2 | 口径要求 |
| **`vocab.json`** | 1 | **MISSING** |
| **`live_test.py`** | 1 | **MISSING**（对应 dep_audit 的 20 个缺失名） |

证据库存只读盘点：**151 个文件 / 1,353,438 B**
（`simplcore_sgc_crosscheck` 113、根 38），只统计清单与大小，
**不解析结论、不判赢平输**。8 项断言 `ALL_PASS`，读数在
`evidence/contract_verifiability.json`。

## 四、统一导航（`easycore/overview.py`）

一张卡收齐所有入口，避免"入口本身又变成新的埋没项"：

```
EasyCore 仓库统一导航  [feat/sgc-revival @ 4bb5b8f]  base main e79cc39
  登记 72 项 / 44 critical / 11 分类 / compat 6
  埋没信号: doctor 6/20, 原始导入 14/20 → compat 20/20,
            evidence 下 9 个可执行脚本, 契约导航引用 0
  依赖审计: 56 py, 缺失名 20 个, 路径注入 3 条, 漂移 0
  契约: 16 份 / 646 行; 可在此核对 0 份; 重跑门槛缺失 3 项
  机制复活: 8 模块 / 8 断言 / SYNTHETIC=True
  入口 18 个；ALL_PASS = True
```

```bash
python -m easycore.overview             # 导航卡
python -m easycore.overview --entries   # 18 个 CLI 入口
python -m easycore.overview --json      # 机器可读
```

## 五、统一验收与边界

`easycore/verify_revival.py` 从 18 项扩到 **46 项断言 `ALL_PASS`**：
复活相关 10 项、契约索引 3 项、登记层 3 项、依赖审计 12 项、
契约可核验性 9 项、导航 7 项、`main` 零改动 1 项、核心 9 项 `--verify` 1 项。

`verify_registry` 14/14、`revive_audit` ALL_PASS、
`python -m easycore --verify` 9/9 全部复跑通过；
`origin/main` 既有文件 **0 修改/删除**。

⚠️ **口径红线不变**：本轮全部是**只读文本/AST 审计**，
不执行训练、不重算实验、不判定契约、不产能力数字。
`evidence/revival_dev_round3.json` 显式 `synthetic: true`，
并携带 `revive.DISCLAIMER`。

## 六、本轮新增/更新文件

新增：`easycore/dep_audit.py`、`easycore/contract_audit.py`、
`easycore/overview.py`、`docs/REVIVAL_DEV_ROUND3.md`、
`evidence/dependency_audit.json`、
`evidence/contract_verifiability.json`、
`evidence/revival_dev_round3.json`。

更新（均为本分支自己新增的文件）：`easycore/registry.py`（72 项，
新增 `call_deps` 字段）、`easycore/verify_revival.py`（46 项）、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md`、
`evidence/revival_inventory.json`。

与 `feat/easy-reservoir` 的 22 轮能力迭代互不覆盖；本轮不向
`main` 推送。后续开发继续在 `feat/sgc-revival` 上进行。
