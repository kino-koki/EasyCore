# 第三十四轮：合入 arch6/7 CI 线，并修完 LINE_PASS 分类

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND11.md](REVIVAL_DEV_ROUND11.md)。
> 本轮仍**不向 `main` 推送任何改动**、不回改历史提交、不改署名口径。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、先收尾上一轮的 LINE_PASS

上一轮加了 `LINE_PASS` 类型，却漏把
`python -m easycore --verify-regret` 从 `ACCEPTANCE` 集合里删掉，
`probe()` 仍按 `ACCEPTANCE` 判定 → 该入口被报 `UNHEALTHY`。
本轮删掉残留项，实测 `in ACCEPTANCE=False / in LINE_PASS=True`，
单入口判定 `LINE_PASS ok=True`。不是放宽验收：
`ACCEPTANCE` 仍要求 `ALL_PASS = True`，`LINE_PASS` 单独要求
rc=0、无 FAIL/Traceback、≥2 行且带 PASS 标记，另有
`ALL_LINE_PASS_OK` 断言守着。

## 二、main 又推进两轮：CI 与语料可移植性

`origin/main: 4cc96516 → a7625a83`（`arch6` / `arch7`），零冲突合并。

| 轮 | 内容 |
|---|---|
| arch6 | 把前五轮全部守护接进 `.github/workflows/ci.yml`（fast / full / evidence 三层）；`harness/machine_bench.py` 把「1e9 到底几天」的 0.4~4 天外推交给目标实机跑 |
| arch7 | CI 首次红灯根因：`harness/real_text_eval.py` 写死沙盒系统绝对路径，GitHub runner 上不存在；改为可移植语料，产出 `evidence/ci_bootstrap.json`，回归 `--verify-easy` 38/38 |

两轮都明写**零架构改动、零新能力声明**，属工程收口。
`EASY_ARCH_ROUND6.md` 的 CI fast job 里 `verify-regret` 是 7 条断言，
与上一轮新登记的入口对得上。

## 三、合入后的四处漂移，仍一律精确化

1. **新增 `harness/machine_bench.py`** → 登记为 `arch_series`，
   登记层 **90 → 91 项（75 py + 16 契约）**。
2. **`evidence/ci_bootstrap.json` 未归类** → `evidence_map` 加
   `ci_series` 组并连到 `arch_series` 登记血缘，未归类 **1 → 0**。
3. **两个新的仓库外证据引用**：`EASY_ARCH_ROUND6.md` 引用
   `evidence/machine_bench.json`（实机校准产出）与
   `evidence/run1e9.json`。把前者加入 `crossref.KNOWN_DANGLING`
   （现 9 个已登记断点），并把 `EXTERNAL_RUN_EVIDENCE_REGISTERED`
   扩成同时核验两条仓库外证据，`unknown_dangling = []`。
4. **数量类硬编码**同步：91 登记 / 75 py / 42 入口 / 162 项验收。

合入后旧署名 token **0**，署名统一口径未被新主线破坏；
`main` 新增/修改的 7 个文件仅被登记与对账，一行未改。

## 四、合入后的实时读数

| 项 | 值 |
|---|---:|
| 登记层 | **91 项（75 py + 16 契约）** |
| 导航入口 | 42 |
| 跨文档引用 | 138 md / 436 条 / **9 个已登记断点** |
| 可复现契约 | 19（14 可重生成 / 5 归档 / 41 仓库外） |
| 孤儿 | 49（1 待复核） |
| `speak/` | 263 文件 / 37 提交 / 27 FREEZE |
| 合并后仓库 | 598 文件 / 122 提交 |
| 统一验收 | **162 项断言 ALL_PASS** |

`verify_registry` 15/15、核心 9/9、`MERGE_COMPATIBLE=True`、
`MAIN_DIFF_SIGNATURE_ONLY` 仍验过 47 个纯署名改写文件、**0 未解释**。

## 五、口径红线

仍是只读 git/文本/AST 审计 + 只读自检，不执行任何 speak / arch
实验脚本、不训练、不重算实验、不判定契约、不产能力数字；
本轮不向 `main` 推送。

## 六、本轮新增/更新文件

新增：`docs/REVIVAL_DEV_ROUND12.md`。

更新（均为本分支自有文件）：`easycore/registry.py`、
`easycore/evidence_map.py`、`easycore/crossref.py`、
`easycore/entry_health.py`、`easycore/verify_revival.py`、
`easycore/overview.py`、`easycore/claim_audit.py`、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md`
及若干重生成证据。
