# 第三十八轮：合入 arch9 的能力复查线（纯登记收口）

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND15.md](REVIVAL_DEV_ROUND15.md)。
> 本轮仍不向 `main` 推送、不回改历史提交、不改署名口径。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、main 的 arch9：一正一负，零架构改动

`origin/main: 4f46331c → 697f6b40`，零冲突合并。

`arch9(easy)` 明写**零架构改动**，做两件事：

- **正面**：把 arch8 的组合配置（KN 接续计数回退 + 折扣 +
  `share=0.1`）放回**原封不动的 18-seed 泛化判据**
  （`L_EVAL=4000`、同语料/同阶段/三臂、配对 bootstrap CI + Holm）。
  `evidence/nl_generalization_combo.json` 显示
  `held_out_4of4_gain = True`（原基线 False），四域 delta 全部改善，
  均值绝对增益 `0.158 → 0.223`（+41%），held-out 位置增益也为正。
- **负面**：等长多域探针给出另一面的结论，照实登记，不藏。

新落盘 `harness/arch_round9.py`、`evidence/arch_round9.json`、
`evidence/nl_generalization_combo.json`、`docs/EASY_ARCH_ROUND9.md`，
并小幅更新 `harness/arch_round8.py` / `nl_generalization.py` /
`.github/workflows/ci.yml`。本分支**只登记与对账，一行未改**；
不重跑实验、不判定该正负结论、不产能力数字。

## 二、唯一漂移点

`harness/arch_round9.py` 未登记 → 登记为 `arch_series`，
登记层 **94 → 95 项（79 py + 16 契约）**。
`evidence_map` 无新增未归类文件（两个新 json 均命中既有 arch 系列规则），
`crossref` 的 9 个已登记断点、`unknown_dangling=[]` 不变，
合入文件旧署名 token **0**。

数量硬编码同步到 95 / 79 / 43 / 174；
`revive_edge_audit` 的 9 声明 / 12 import / 12 真实边不受主线新增影响。

## 三、合入后的实时读数

| 项 | 值 |
|---|---:|
| 登记层 | **95 项（79 py + 16 契约）** |
| 导航入口 | 43 |
| 复活模块 / 机制断言 | 9 / 12 |
| 复活声明 / AST import / 真实边 | 9 / 12 / 12 |
| 孤儿 / 待复核 | 50 / 0 |
| 可复现契约 | 19（14 可重生成 / 5 归档 / 42 仓库外） |
| 统一验收 | **174 项断言 ALL_PASS** |

`verify_registry` 15/15、核心 9/9、`MERGE_COMPATIBLE=True`、
`MAIN_DIFF_SIGNATURE_ONLY` 验过 47 个纯署名改写 / **0 未解释**。

## 四、口径红线

仍是只读 git/文本/AST 审计 + 只读自检，不执行
speak / arch / experiment 脚本、不训练、不重算实验、
不判定契约、不产能力数字；本轮不向 `main` 推送。

## 五、本轮新增/更新文件

新增：`docs/REVIVAL_DEV_ROUND16.md`。

更新（均为本分支自有文件）：`easycore/registry.py`、
`easycore/verify_revival.py`、`easycore/overview.py`、
`easycore/claim_audit.py`、`harness/revive_audit.py`、
`docs/REVIVED_MODULES.md` 及若干重生成证据。
