# 第三十五轮：合入 CI 全绿收口与自然语言泛化实验，登记其证据线

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND12.md](REVIVAL_DEV_ROUND12.md)。
> 本轮仍**不向 `main` 推送任何改动**、不回改历史提交、不改署名口径。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、main 这两轮的性质

`origin/main: 45b8c52c → 63f79809`（2 提交），零冲突合并：

- `f5de2eb7`：CI 三层（fast / full / evidence）**全绿收口**，
  `ci_bootstrap.json` 记录 5 次运行链：失败 → 成功 → … → evidence 12/12
  全过；纯文档与证据记账，无代码改动。
- `63f79809`：**新的实跑实验线**，不是计划稿。18-seed 预注册跨语料
  prequential 迁移（471 s / 3 workers），用 pydoc 3.10 英文散文作 A，
  B 含 4 份独立许可证文本 + 1 份近重复（pydoc 3.12，8-gram 重叠
  88.9%，只作 verbatim 记忆上限，排除出泛化判据）；三臂
  cold / warm_realA / warm_shufA 同段 B、严格 predict→observe。

结论照实登记为**负结果**：学会了可迁移的字节级语言结构、不是
verbatim 记忆，但「只学到一点」，预注册 4/4 泛化判据 **3/4 通过、
1/4 显著变差**，多喂反而更专化。本分支只登记证据线，
**不判定该实验、不重算、不产能力数字**。

## 二、合入后两处登记漂移，照例精确化

1. 新增 `harness/nl_generalization.py` → 登记为 `arch_series`
   （注明约 8 分钟、**不在只读自检里执行**），
   登记层 **91 → 92 项（76 py + 16 契约）**。
2. 新增 `evidence/nl_generalization.json` 未被归类 →
   `evidence_map` 加 `nl_generalization` 组并连到 `arch_series`
   登记血缘，未归类 **1 → 0**。

数量硬编码同步（92 / 76 / 42 / 162）；`crossref` 的 9 个已登记
断点与 `unknown_dangling = []` 不受影响（新文档没有引入新断点）。
合入文件旧署名 token **0**，署名统一口径未被破坏。

## 三、合入后的实时读数

| 项 | 值 |
|---|---:|
| 登记层 | **92 项（76 py + 16 契约）** |
| 导航入口 | 42 |
| 跨文档引用 | 140 md / 460 条 / 9 个已登记断点 |
| 可复现契约 | 19（14 可重生成 / 5 归档 / 42 仓库外） |
| 孤儿 | 50（1 待复核） |
| `speak/` | 263 文件 / 41 提交 / 27 FREEZE |
| 合并后仓库 | 602 文件 / 134 提交 |
| 统一验收 | **162 项断言 ALL_PASS** |

`verify_registry` 15/15、核心 9/9、`MERGE_COMPATIBLE=True`、
`MAIN_DIFF_SIGNATURE_ONLY` 仍验过 47 个纯署名改写文件、**0 未解释**。

## 四、口径红线

仍是只读 git/文本/AST 审计 + 只读自检，不执行任何 speak / arch /
experiment 脚本、不训练、不重算实验、不判定契约、不产能力数字；
本轮不向 `main` 推送。

## 五、本轮新增/更新文件

新增：`docs/REVIVAL_DEV_ROUND13.md`。

更新（均为本分支自有文件）：`easycore/registry.py`、
`easycore/evidence_map.py`、`easycore/verify_revival.py`、
`easycore/overview.py`、`easycore/claim_audit.py`、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md`
及若干重生成证据。
