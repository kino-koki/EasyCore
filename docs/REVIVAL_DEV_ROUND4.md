# 第二十六轮：把文档与证据也纳入可验证闭环

> 分支 `feat/sgc-revival`，基线 `origin/main @ e79cc39`。
> 承接 [REVIVED_MODULES.md](REVIVED_MODULES.md)、
> [REVIVAL_DEV_ROUND2.md](REVIVAL_DEV_ROUND2.md)、
> [REVIVAL_DEV_ROUND3.md](REVIVAL_DEV_ROUND3.md)。
> 本轮仍**不修改、删除或重命名 main 的任何既有文件**，只新增/更新
> 本分支自己新增的文件。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、还剩两处没被验证的东西

前几轮依次把 git 历史、代码登记、机制、契约、依赖、可核验性做成了
机器读数，但闭环还差最后两环：

1. **文档里的数字仍是手写的**：`72 项登记`、`46 项断言 ALL_PASS`、
   `20 个缺失模块名`……写的时候对，下一轮改了代码就悄悄过期。
2. **证据库存只被数过，没被归过属**：第二十五轮报告
   `151 文件 / 1,353,438 B`，但没回答"154 个文件各属于哪个机制层级、
   对应哪份契约"。

本轮就补这两环，顺带抓到两个有意思的真实现象。

## 二、文档声明自动对账（`easycore/claim_audit.py`）

定义 12 条**可机器核对的声明规格**（提取正则 + 实时真值来源），
只在文档中被标为「当前状态 / 当前轮」的章节里对账，
报出 `stale_current_claims`。

关键设计：**文档是分轮次档案，不是全局真值**。

- 当前段落声明分三类：`CURRENT_EXACT`（与实时读数一致）、
  `STRUCTURAL_CONSTANT`（结构性分母如 20 包内模块 / 16 契约 / 9 核心断言）、
  `CURRENT_STALE`（真漂移，唯一会 FAIL 的类别）；
- 历史轮次段落一律标 `HISTORICAL_SNAPSHOT`，**不改写、不报漂移**；
- 时点快照单独识别。

实测：`10 条当前段落声明（精确 8 / 结构常量 2 / 覆盖 6 类）/ 过期 0`
、`21 条历史快照`、`1 条时点快照`。
那条时点快照就是第二十五轮写的"证据库存 151 文件"——三份新证据
生成**之前**的读数，本轮实际已更多。审计正确把它标为
`POINT_IN_TIME` 而不是误报漂移。

### 顺带抓到的进程状态污染

`compat.install()` 是**进程级**的：任何模块先装过 `run_psi2` 替身，
之后再调 `registry.doctor_all()` 就会得到 `20/20`，原始导入缺口
`14/20` 凭空消失。所以 `claim_audit.truth()` 改在**干净子进程**里测
原始导入，与 `verify_registry` 的口径一致。这是"手写数字会漂移"
之外更隐蔽的一类漂移来源。

10 项断言 `ALL_PASS`，读数在 `evidence/claim_audit.json`。

## 三、证据归属图（`easycore.evidence_map.py`）

纯文件名/路径规则，把 **154 个 evidence 文件 / 1,447,878 B** 归入
**18 个机制层级**，0 未归类；每组给数量、字节、扩展名、样本，
并关联契约与 registry 分类。

| 组 | 文件数 | 血缘 |
|---|---:|---|
| `p25_series` | 29 | `SGC_P25预注册.md` / buried_executable |
| `p22_series` | 18 | `SGC_P23预注册.md` / buried_executable |
| `crosscheck_data` | 16 | buried_executable |
| `p23_series` | 15 | `SGC_P23预注册.md` |
| `cloud_evidence` | 13 | — |
| `p24_series` | 11 | `SGC_P24预注册.md` |
| `spectral_dual` | 10 | `CONTRACT.md` / `CONTRACT_Q/R` |
| 其余 11 组 | 42 | … |

扩展名分布 `md 18 / json 127 / py 9`，**16 条契约血缘有效**、
19 条登记分类血缘、字节数与总量逐项对齐。

### 第二个发现：预注册判据跨目录

最初按 `contracts/` 的 16 份契约做血缘校验，有 4 个链接被判
"无效"：`SGC_P23预注册.md`、`SGC_P24预注册.md`、
`SGC_P25预注册.md`、`SGC_最新口径总纲.md`。
它们不是无效，而是**在 `docs/` 下**——预注册判据分散在两个目录。
把有效集合扩到 `contracts/*.md` + `docs/` 下的 P 系列预注册与口径总纲后，
16 条血缘全部有效，其中 **8 条为跨目录链接**，由
`CROSSDIR_PREREG_RECOGNIZED` 守护。

⚠️ **只读且只看元数据**：不 `json.load` 任何证据文件、不解析结论字段、
不读 bpc / 判定 / ALL_PASS。分组与关联是**命名血缘，不是证明关系**，
由 `NO_FILE_CONTENT_READ` 与 disclaimer 明确标注。

9 项断言 `ALL_PASS`，读数在 `evidence/evidence_map.json`。

## 四、统一验收与边界

`easycore/verify_revival.py` 从 46 项扩到 **66 项断言 `ALL_PASS`**：
复活 10 项、契约索引 3 项、登记层 3 项、依赖审计 12 项、
契约可核验性 9 项、文档对账 11 项、证据归属 10 项、
导航 6 项、`main` 零改动 1 项、核心 9 项 `--verify` 1 项。

`verify_registry` 14/14、`revive_audit` ALL_PASS、
`python -m easycore --verify` 9/9 全部复跑通过；
`origin/main` 既有文件 **0 修改/删除**。
`overview.py` 入口从 18 扩到 **22 个**。

口径红线不变：本轮全为**只读文本/元数据审计**，不训练、不重算实验、
不判定契约、不产能力数字；`evidence/revival_dev_round4.json` 显式
`synthetic: true` 并携带 `revive.DISCLAIMER`。

## 五、本轮新增/更新文件

新增：`easycore/claim_audit.py`、`easycore/evidence_map.py`、
`docs/REVIVAL_DEV_ROUND4.md`、`evidence/claim_audit.json`、
`evidence/evidence_map.json`、`evidence/revival_dev_round4.json`。

更新（均为本分支自己新增的文件）：`easycore/registry.py`（74 项）、
`easycore/verify_revival.py`（66 项）、`easycore/overview.py`（22 入口）、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md`、
`evidence/revival_inventory.json`。

## 六、当前状态

**74 项登记（58/58 分支 py + 16/16 契约）**、
**66 项统一验收 `ALL_PASS = True (66/66)`**、
`verify_registry` → `ALL_PASS = True (14/14)`、
**22 个 CLI 入口**、16 份契约 / 646 行、
`doctor 6/20`、原始导入 `14/20` → compat `20/20`、
**20 个仓库内缺失模块名**、**8 个沉睡模块机制真复活**、
`9/9 core checks`。证据库存本轮末为 157 文件。

与 `feat/easy-reservoir` 的 22 轮能力迭代互不覆盖；本轮不向
`main` 推送。后续开发继续在 `feat/sgc-revival` 上进行。
