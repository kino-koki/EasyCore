# 第三十九轮：合入 arch10 能力边界收口（纯登记收口）

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND16.md](REVIVAL_DEV_ROUND16.md)。
> 本轮仍不向 `main` 推送、不回改历史提交、不改署名口径。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、main 的 arch10：第四次更正，零架构改动

`origin/main: 3d69bad0 → 80df825c`，零冲突合并；另接上
`3d69bad0` 的 CI 15/15 绿灯文档记账提交。

`arch10(easy)` 用 **3 组 18-seed 正式判据（1619 s）**把 arch9 的
"只剩架构改动"从猜测变成有证据的结论。固定组合配置 + `single=A`
语料 + `L_EVAL=4000` + 配对 bootstrap CI(10000) + Holm：

- **第四次更正**：arch8 的 `--curve`（9-seed 趋势、明确非正式判据）
  说 KN「把 48k debian 负迁移推回噪声」，18-seed 正式结果的准确读法是
  **伤害回到噪声、增益也衰减到噪声**：debian
  `-0.1224 (L=12k) → -0.0117 (L=48k, CI [-0.0357, +0.0119])`，
  `PRIMARY_long48k_anchor_4of4 = False (3/4)`；短锚 4/4 为真且
  四个 delta 与 arch9 `combo__single` **逐位复现**。
  `long_drift_significant_worse = 4`。
- 异构体裁边界（python_code stdlib .py，10.7% 8-gram 重叠）等结论照实
  登记，不藏负面读数。

新落盘 `harness/arch_round10.py`、`evidence/arch_round10.json`、
`evidence/machine_bench_arch10.json`、`docs/EASY_ARCH_ROUND10.md`，
以及 CI 与文档的记账更新。本分支**只登记与对账，一行未改**；
不重跑实验、不判定正负结论、不产能力数字。

## 二、两处漂移点，照例精确化

1. `harness/arch_round10.py` 未登记 → 登记为 `arch_series`，
   登记层 **95 → 96 项（80 py + 16 契约）**。
2. `evidence/machine_bench_arch10.json` 未归类 →
   `evidence_map` 加 `machine_bench_arch10` 组并连到 `arch_series`
   登记血缘，未归类 **1 → 0**。

`crossref` 的 9 个已登记断点、`unknown_dangling=[]` 不变；
合入文件旧署名 token **0**。数量硬编码同步到 96 / 80 / 43 / 174；
`revive_edge_audit` 的 9 声明 / 12 import / 12 真实边不受主线新增影响。

## 三、合入后的实时读数

| 项 | 值 |
|---|---:|
| 登记层 | **96 项（80 py + 16 契约）** |
| 导航入口 | 43 |
| 复活模块 / 机制断言 | 9 / 12 |
| 复活声明 / AST import / 真实边 | 9 / 12 / 12 |
| 孤儿 / 待复核 | 51 / 0 |
| 可复现契约 | 19（14 可重生成 / 5 归档 / 42 仓库外） |
| 统一验收 | **174 项断言 ALL_PASS** |

`verify_registry` 15/15、核心 9/9、`MERGE_COMPATIBLE=True`、
`MAIN_DIFF_SIGNATURE_ONLY` 验过 47 个纯署名改写 / **0 未解释**。

## 四、口径红线

仍是只读 git/文本/AST 审计 + 只读自检，不执行
speak / arch / experiment 脚本、不训练、不重算实验、
不判定契约、不产能力数字；本轮不向 `main` 推送。

## 五、本轮新增/更新文件

新增：`docs/REVIVAL_DEV_ROUND17.md`。

更新（均为本分支自有文件）：`easycore/registry.py`、
`easycore/evidence_map.py`、`easycore/verify_revival.py`、
`easycore/overview.py`、`easycore/claim_audit.py`、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md`
及若干重生成证据。
