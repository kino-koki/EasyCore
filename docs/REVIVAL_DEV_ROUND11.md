# 第三十三轮：合入 main 的 arch1..5 架构线，并把审计口径同步精确化

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND10.md](REVIVAL_DEV_ROUND10.md)。
> 本轮仍**不向 `main` 推送任何改动**、不回改历史提交、不改署名口径。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、这次合入的不是文档，是实质架构线

上一轮收口时提示 `main` 已推进到 `d3ae3881`；再同步时远端又多了
`arch4` / `arch5`，最终 `c1abb949 → 4cc96516`，**5 个提交 / 20 文件 /
+7078 行**，零冲突合并。

`speak` 主线在 power27 后转入 **`arch1..5(easy)` 架构线**，改的是
`easycore/` 核心实现，不是文档追加：

| 轮 | 内容 |
|---|---|
| arch1 | 词表与定容槽解耦：状态不再随 \|V\|² 爆、`V>256` 解禁、地址空间不塌缩 |
| arch2 | 让 **1B-token prequential adaptation** 在纯 CPU 上跑得动 |
| arch3 | 预算化寻址把长流平台期后推 |
| arch4 | slot-conditional AA 复用死状态，**1e9 规模 18 流分片 / 14 核** |
| arch5 | 验证收口：遗憾界从一句话变成 `L_mix ≤ min_k L_k + log K + 2B` 的 7 条可运行断言 |

`docs/EASY_ARCH_ROUND5.md` 明写末窗 **bpc 1.833 且仍在改善**，
并**更正两处**旧口径。这是本分支此前各轮审计从未覆盖的新区域，
所以合入后 4 套断言诚实地报了漂移——修法一律是**精确化，不放宽**。

## 二、四处漂移与处理

1. **登记表缺 8 个 py**：新增 `easycore/{prequential,regret,shards}.py`
   与 `harness/arch_probe.py`、`arch_round2..5.py` 全部登记为
   `arch_series` 分类，登记层 **82 → 90 项（74 py + 16 契约）**。
2. **导入断言写死 20**：`doctor_all()` 变成 23 个模块后
   `RAW_IMPORT_GAP_REAL` / `COMPAT_FULL_IMPORT` 报假失败。现在要求
   **失败集合恰好等于登记表中 `compat_required` 的 6 个**，
   任何新失败都会被抓到；历史结论「基线 20 个里 14 可导入、
   6 个埋没」并列保留，不被新模块稀释。
3. **证据分组缺一类**：`evidence_map` 新增 `arch_series` 组，
   5 个 `arch_round*.json` 归入并连到 `arch_series` 登记血缘，
   **未归类 5 → 0**。
4. **悬空引用多 2 条**：`EASY_ARCH_ROUND4/5.md` 引用
   `evidence/run1e9.json`（仓库外大运行证据）。把
   `DANGLING_BOUNDED_AND_HONEST` 从「文档数 ≤8」改成
   **「悬空目标必须全部落在 8 个已登记历史断点集合内」**，
   新出现的任何未登记断点立刻 FAIL；另加
   `EXTERNAL_RUN_EVIDENCE_REGISTERED` 单独登记这 2 条仓库外引用。
   只读登记，不补文件、不改引用。

### 两个新孤儿的可核验理由

`regret.py` / `shards.py` 被 `orphan_ledger` 判为 `NEEDS_REVIEW`，
不是放宽阈值，而是查出 `__main__.py` 的真实分派：
`--verify-regret`（2.0 s，7 条遗憾界断言）与 `--adapt-shards`
（1B-token 分片，重型）。据此在 `overview.ENTRIES` 登记这两个真实
入口、`orphan_ledger` 加 `FLAG_MODULE_MAP` 精确映射、
`entry_health` 把前者纳入验收、后者标 `SLOW_EXCLUDED`。
`NEEDS_REVIEW` 回到 **1**（仍是 `core_forever7.py`），
导航入口 40→**42**。

## 三、合入后的实时读数

| 项 | 值 |
|---|---:|
| 登记层 | **90 项（74 py + 16 契约）** |
| 导航入口 | 42 |
| 跨文档引用 | 135 md / 410 条 / 277 跨区 / 8 个已登记断点 |
| 可复现契约 | 19（14 可重生成 / 5 归档 / 40 仓库外） |
| 孤儿 | 42（1 待复核） |
| `speak/` | 263 文件 / 35 提交 / 27 FREEZE / 26 共享边 |
| 合并后仓库 | 592 文件 / 115 提交 |
| 统一验收 | **160 项断言 ALL_PASS** |

`verify_registry` 15/15、`verify_revival` 160/160、核心 9/9；
`MERGE_COMPATIBLE=True`、`MAIN_DIFF_SIGNATURE_ONLY` 仍验过
47 个纯署名改写文件、**0 未解释**；合入文件里旧署名 token **0**，
署名统一口径没有被新主线破坏。

## 四、口径红线

仍是只读 git/文本/AST 审计 + 只读自检，不执行任何 speak / arch
实验脚本、不训练、不重算实验、不判定契约、不产能力数字；
本轮不向 `main` 推送。

## 五、本轮新增/更新文件

新增：`docs/REVIVAL_DEV_ROUND11.md`。

更新（均为本分支自有文件）：`easycore/registry.py`、
`easycore/verify_registry.py`、`easycore/verify_revival.py`、
`easycore/evidence_map.py`、`easycore/crossref.py`、
`easycore/overview.py`、`harness/revive_audit.py`、
`docs/REVIVED_MODULES.md` 及若干重生成证据。

`main` 新增的 20 个文件仅被**登记与对账**，一行未改。
