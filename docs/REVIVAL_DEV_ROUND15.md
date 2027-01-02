# 第三十七轮：合入 arch8，并让「真复活」声明本身可核验

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND14.md](REVIVAL_DEV_ROUND14.md)。
> 本轮仍不向 `main` 推送、不回改历史提交、不改署名口径。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、main 的 arch8：又一次诚实的更正

`origin/main: 63f79809 → 4f46331c`，零冲突合并。

`arch8(easy)` 明写是**本系列第三次更正**：上一轮把「适配越久迁移越差」
归因于 `cap_policy=decay` 滑窗遗忘，cap 探针否证了它——12k 与 60k 步下
默认配置的 `SparseCnt` 表 `decays=0`、`n << C`。真因是 A 的
上下文→后继计数填满哈希回退表、污染了 B 的低阶回退分布
（**累积污染，不是近期遗忘**）。修法只用既有 opt-in 解析组件
（`kn_backoff=on` 等），**不改模型主体**，held-out 达 4/4。
新增 `harness/arch_round8.py` / `evidence/arch_round8.json` /
`docs/EASY_ARCH_ROUND8.md`；本分支只登记与对账，一行未改。

## 二、分支主题：真复活声明以前没法自证

`revive.py` 用 `modules_verified` 手写清单声明复活了 9 个模块，
`orphan_ledger` 又拿这份清单当分类理由。前几轮已让清单来自**真跑**，
但清单与**源码 import**、与**反向引用图的真实代码边**是否一致，
一直没有机器核验：手写 `append` 多报一个、漏 import 一个都不会被发现。

新增 `easycore/revive_edge_audit.py`，只读地把四份独立证据对账：

| 来源 | 口径 | 实测 |
|---|---|---:|
| `_declared()` | AST 抽 `revive.py` 里 `.append('...')` / `.extend([...])` 字符串 | 9 |
| `_imported()` | AST 抽全部 `import X`（含函数内），按登记 basename 映射（与反向图同口径） | 12 |
| `_runtime()` | 干净子进程真跑 `revive.run()` 的 `modules_verified` | 9 |
| `_edges()` | 现役 `reverse_deps.graph()` 重算，取以 `revive.py` 为 consumer 的模块 | 12 |

**口径关键**：12 个真实 import 里 9 个是声明复活的沉睡模块，另 3 个是
支撑依赖（`core_sgc_lm3` / `core_sgc_lm6` 构造合成臂、`harness/run_psi2.py`
是合成替身底座，也是 `SYNTHETIC` 口径的来源），不该被冒充复活成果。
所以断言是 `声明 == 运行时`、`声明 ⊆ AST import`、
`AST import == 真实代码边`、`支撑依赖均已登记且含替身底座`，
**绝不强求四者相等**。6 项断言全过，`ALL_PASS=True`。

过程中纠了两处自身口径错误，都留了注释：`revive.py` 的 import 全在
`run()` 函数体内，反向图记为 `lazy_consumers`，只看 `consumers` 会漏掉
全部真实边；`import run_psi2` 映射到 `harness/run_psi2.py` 而非
`easycore/*.py`，映射必须与反向图一致。

**顺带补正上一轮表述**：`core_forever7` 脱离孤儿集合靠的是
**惰性 import 边**（`n_consumers=0` / `n_lazy_consumers=1`，
consumer 为 `easycore/revive.py`），不是顶层边。结论不变，
但边类型现在可核验。

## 三、合入后的实时读数

| 项 | 值 |
|---|---:|
| 登记层 | **94 项（78 py + 16 契约）** |
| 导航入口 | **43** |
| 复活模块 / 机制断言 | 9 / 12 |
| 复活声明 / AST import / 真实边 | 9 / 12 / 12 |
| 孤儿 / 待复核 | 50 / 0 |
| 跨文档引用 | 141 md / 465 条 / 9 个已登记断点 |
| 可复现契约 | 19（14 可重生成 / 5 归档 / 42 仓库外） |
| 统一验收 | **174 项断言 ALL_PASS** |

`verify_registry` 15/15、核心 9/9、`MERGE_COMPATIBLE=True`、
`MAIN_DIFF_SIGNATURE_ONLY` 验过 47 个纯署名改写 / **0 未解释**，
合入文件旧署名 token **0**。

## 四、口径红线

`revive_edge_audit` 只证明**标签一致性**：不证明机制能力、不是实验复现、
不判定契约、不落盘实验证据、不产 bpc 或规模化数字。
其余仍为只读 git/文本/AST 审计 + 只读自检，不执行
speak / arch / experiment 脚本，不训练，不向 `main` 推送。

## 五、本轮新增/更新文件

新增：`easycore/revive_edge_audit.py`、`docs/REVIVAL_DEV_ROUND15.md`。

更新（均为本分支自有文件）：`easycore/registry.py`、
`easycore/overview.py`、`easycore/entry_health.py`、
`easycore/verify_revival.py`、`easycore/claim_audit.py`、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md`
及若干重生成证据。
