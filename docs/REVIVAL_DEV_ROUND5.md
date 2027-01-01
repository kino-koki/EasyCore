# 第二十七轮：把视线抬到仓库级 —— 反向引用、分支谱系、入口真能跑

> 分支 `feat/sgc-revival`，基线 `origin/main @ e79cc39`。
> 承接 [REVIVAL_DEV_ROUND4.md](REVIVAL_DEV_ROUND4.md)。
> 本轮仍**不修改、删除或重命名 main 的任何既有文件**，只新增/更新
> 本分支自己新增的文件。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、为什么这轮换方向

前四轮都在单分支内部做梳理：登记、复活、依赖、可核验性、文档、证据
归属，闭环已经很密。但从没回答过三个仓库级问题：

1. **74→77 项登记里，谁真的被别人用？哪些是孤儿？**
2. **两条长分支与 main 是什么关系？能不能无冲突合并？**
3. **22→28 个 CLI 入口，是"存在"还是"真能跑"？**

`overview.ENTRIES_EXIST` 只查文件在不在，不查能不能执行。

## 二、登记模块反向引用图（`easycore/reverse_deps.py`）

`dep_audit` 是正向的（某文件依赖谁），本模块反过来建
`module -> consumers`，并跨分支只读核对（`git cat-file --batch`）。

| 项 | 实测 |
|---|---|
| 工作树 py / 登记模块 | 59 / 58 |
| 有顶层消费者 | **20** |
| 有惰性消费者 | 12 |
| **孤儿（无消费者）** | **34** |
| 跨分支可见 | 24 |
| 枢纽 top3 | `core_forever12`(10)、`core_sgc_lm`(9)、`core_sgc_lm3`(7) |

### 最重要的结论：复活机制真的被能力主线用了

`feat/easy-reservoir` 的 `easycore/easy_adapt.py` 与 `icsp_free.py`
直接 import 了本分支登记的
**`core_forever12`、`core_sgc_lm`、`core_sgc_lm6`**（另有
`easy_adapt`、`icsp_free` 两个能力层模块自身互引）。
5 条"复活机制 → 能力主线"直接血缘由 `CAPABILITY_LINEAGE_FOUND` 守护。

也就是说，前几轮"复活"的不是孤立标本：谱 mixer 主干、
IIR 递推、直达读出这些被埋没的实现，正是免预训练能力迭代的地基。
另有 34 个孤儿，多为审计/契约/一次性脚本，如实列出而非隐藏。

### 一次必要的工程修复

初版对 3 个分支 × ~50 个 py 逐个 `git show`，跑 **>180 s** 未完成。
改成一次 `git cat-file --batch` 后 **10 s**。但第一版只解出 1 个文件：
`cat-file` 的 size 是**字节数**，用 `text=True` 会让字符偏移与字节
偏移在中文源码上错位。改按字节解析并 `decode('utf-8')` 后 3 分支
全部读完（每分支 ≥40 py）。

## 三、分支谱系与可合并性（`easycore/branch_lineage.py`）

纯只读 git，不做 merge / rebase / checkout / push。

```
共同祖先 e79cc39 (main 52 提交 / 234 文件)
├── feat/easy-reservoir   +6 提交 -0 / 7 变更文件 (新增 0) / 2 合并提交
└── feat/sgc-revival      +6 提交 -0 / 24 变更文件 (新增 24) / 1 合并提交
```

**两分支同源于同一 main tip，且都是 ahead、零 behind。**
足迹完全互补：能力分支 **7 个文件全是修改（M）**，复兴分支
**24 个全是新增（A）**；新增路径重叠 0、修改重叠 0、交叉 0 →
`MERGE_COMPATIBLE = True`。目录分布也印证：cap 分散在
root/docs/easycore/evidence/harness，rev 集中在
`easycore`(11) / `evidence`(8) / `docs`(4) / `harness`(1)。

⚠️ 判定是**路径级冲突面**，不等价于语义兼容（disclaimer 明写）。

## 四、CLI 入口健康度实测（`easycore/entry_health.py`）

隔离子进程逐条执行 `overview.ENTRIES`，记录 rc / 耗时 / 输出 /
`ALL_PASS` / `FAIL` / `Traceback`。

**28 个入口 / 25 个实测 / 约 268 s**，一次抓出 6 类问题：

| 问题 | 处理 |
|---|---|
| `--verify-icsp` 输出 `ALL_PASS=True (10/10)` 无空格 | `has_all_pass` 改正则 `\s*=\s*True` |
| `registry --doctor` 本就该 rc=1 报原始导入缺口 | 新增 `DIAGNOSTIC` 类，要求 rc=1 且含 FAIL |
| `--verify-cap` 实测 >300 s 未完成（训练/评测） | 标 `SLOW_EXCLUDED`，**不算通过** |
| `entry_health --all` 会让 probe 嵌套 probe（指数级） | 所有 entry_health 变体 `SELF_EXCLUDED` |
| `verify_revival` 消费本模块证据 → 自指环 | `CIRCULAR_EXCLUDED` |
| `claim_audit` / `verify_revival` / `revive_audit` 中间态漂移 | 文档与计数更新后复跑全过 |

最终分四类：**验收型**（须 ALL_PASS）、**信息型**（须 rc=0 无 Traceback）、
**诊断型**（须暴露缺口）、**显式排除**（SELF/CIRCULAR/SLOW，
healthy=None，不计入通过）。11 项断言 `ALL_PASS`。

## 五、统一验收改为证据对账

三项新审计里，分支谱系 ~40 s、入口实测 ~268 s，
若在 `verify_revival` 里实时重跑会把验收拖成重作业。
因此统一验收**读其落盘证据的 checks 展开**，并加 3 条 substance
断言；实时层（dep/contract/claim/evidence_map/revive/registry/核心
9 项）仍照旧实时核对。

`verify_revival` 从 66 项扩到 **101 项断言 `ALL_PASS`**：
复活 10、契约索引 3、登记层 3、依赖审计 12、契约可核验性 9、
文档对账 11、证据归属 10、反向引用 10、分支谱系 9、入口健康 12、
导航 6、`main` 零改动 1、核心 9 项 1（分组有重叠，以 JSON 为准）。

`verify_registry` 14/14、`revive_audit` ALL_PASS、
`python -m easycore --verify` 9/9 全过；
`origin/main` 既有文件 **0 修改/删除**。

## 六、当前状态

**77 项登记（61/61 分支 py + 16/16 契约）**、
**101 项断言、统一验收 `ALL_PASS = True`**、
**28 个 CLI 入口**（25 实测、3 显式排除）、
16 份契约 / 646 行、`doctor 6/20`、原始导入 `14/20` → compat `20/20`、
20 个仓库内缺失模块名、8 个沉睡模块机制真复活、
34 个孤儿模块、24 个跨分支可见模块、两分支 `MERGE_COMPATIBLE=True`、
`9/9 core checks`。

口径红线不变：只读文本/AST/元数据审计 + 只读自检入口，
不训练、不重算实验、不判定契约、不产能力数字；
本轮证据均显式标注 synthetic / read-only。

## 七、本轮新增/更新文件

新增：`easycore/reverse_deps.py`、`easycore/branch_lineage.py`、
`easycore/entry_health.py`、`docs/REVIVAL_DEV_ROUND5.md`、
`evidence/reverse_deps.json`、`evidence/branch_lineage.json`、
`evidence/entry_health.json`、`evidence/revival_dev_round5.json`。

更新（均为本分支自己新增的文件）：`easycore/registry.py`（77 项）、
`easycore/verify_revival.py`（101 项）、`easycore/overview.py`（28 入口）、
`easycore/claim_audit.py`、`easycore/evidence_map.py`、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md`、
`evidence/revival_inventory.json` 及若干重生成证据。

与 `feat/easy-reservoir` 互不覆盖；本轮不向 `main` 推送。
后续开发继续在 `feat/sgc-revival` 上进行。
