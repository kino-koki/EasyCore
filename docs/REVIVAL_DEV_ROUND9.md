# 第三十一轮：跨文档引用图——揪出 49 份「隐身」的中文报告

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND8.md](REVIVAL_DEV_ROUND8.md)。
> 本轮仍**不修改、删除或重命名 main 的任何既有文件**，只新增/更新
> 本分支自己新增的文件；向 `origin/main` 的推送始终为零。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、还剩一个没查过的口径

前三十轮把模块 import 边（`reverse_deps`）、证据归属（`evidence_map`）、
文档声明数字（`claim_audit`）、结论链（`speak_lineage`）都做成了可核验读数，
但**文档里写的路径到底指向哪个文件**从没被查过。

新增 `easycore/crossref.py`：只读扫描 HEAD 下全部 `.md`，提取
`<仓库内目录>/xxx.(py|json|md|txt|npz)` 形式的引用，做两种口径解析，
给出 来源区 → 目标区 矩阵与真悬空清单。

## 二、本轮最重要的发现：中文路径让 49 份报告隐身

第一次跑只扫到 **75 份 md / 272 条引用**，且 31 条被判「悬空」——
其中 26 条是 `README.md` 引用的 `speak/power_upN/第N轮报告*.md`，
这些文件明明在仓库里。

根因是 **git 默认 `core.quotePath=true`**：含中文的路径被整体八进制
转义并加引号，`ls-tree --name-only` 返回的不是原路径，
按字符串比对必然落空。显式加 `-c core.quotePath=false` 后：

| | 修正前 | 修正后 |
|---|---:|---:|
| 扫描 md | 75 | **124** |
| 路径引用 | 272 | **370** |
| 根解析 | 238 | **272** |
| 相对解析 | 3 | **86** |
| 真悬空 | 31 | **12** |

**49 份中文报告此前完全不在任何引用审计视野里**。修的是审计口径，
不是数据、也不是文档。

## 三、双口径解析：不这么做就会说谎

speak 各轮报告大量写 `evidence/xxx.json`，指的是**本轮目录下**的
evidence，不是仓库根 `evidence/`。只按仓库根解析会把 86 条合法引用
误报为悬空。所以先按仓库根、再按文档所在目录，两者都失败才算
`DANGLING`，由 `RELATIVE_RESOLUTION_MATTERS` 守护。

## 四、12 条真悬空：如实登记，不修文档

7 份文档、7 个唯一目标（含重复引用共 12 条），全是历史遗留：
`docs/SGC_CORE.md`（2 处）、`docs/cloud_train/CLOUD_FAST_REPORT.md`（3 处）、
`docs/MULTISCALE_MEMORY.md`、`docs/SGC_FAMILY.md`、
`evidence/long_bitexact.json`、`evidence/word_count.json`、
`免预训练攻坚_深度研究与决策路线图.md`。

这些恰好与第二十五轮 `dep_audit` 报出的「20 个仓库内缺失模块名」、
`contract_audit` 的「重跑门槛缺失 3 项」是同一类**历史断点**。
本轮只读登记，**不补文件、不改引用、不包装成已修复**。

## 五、跨区矩阵与「文本边 ≠ 代码边」

370 条引用中 **250 条跨区**，主干：

| 来源 → 目标 | 条数 |
|---|---:|
| docs → easycore | 99 |
| speak → speak | 89 |
| docs → evidence | 58 |
| (root) → speak | 33 |
| docs → docs | 19 |

另统计文档里提及的登记模块名：**60 个模块被文本提及，其中 16 个
同时有 `reverse_deps` 的代码 import 边**。两者并列登记，
`TEXT_VS_CODE_SEPARATED` 守护「不互相冒充」——文本提及不能证明被 import，
import 边也不能证明文档讲过它。

## 六、验收与口径

`verify_revival` 经证据对账纳入 `crossref.json`，新增
`CROSSREF_SUBSTANCE`（124 md / 370 refs / 86 相对 / 250 跨区 /
悬空 ≤10）；登记层 **81 项（65 py + 16 契约）**、导航 **38 个入口**、
可复现契约 **18 个（13 可重生成 / 5 归档 / 35 仓库外）**、13 步拓扑。

13 套自检全过，`origin/main` 既有文件 **0 修改/删除**，
两分支 `MERGE_COMPATIBLE=True`、路径重叠 0，核心 9 项 `--verify` 未动。

⚠️ 纯只读文本扫描：不导入/执行任何模块，不训练、不重算实验、
不判定契约、不产能力数字；悬空引用只登记不修复。

### 口径备注：引用图是库存敏感的

本模块自身扫「HEAD 下全部 md」，而每轮新增的开发报告本身就是 md、
且会引用证据与模块路径，所以 `n_md` / `n_refs` / 悬空计数会随文档
库存自然增长（与 `reproduce` 的 `STOCK_SENSITIVE` 同类）。上表是
落盘时点读数，后续增长属预期，不回改历史、不算陈旧。

### 收口时并入 r26

`origin/main` 再推进 `58e8942`（`power26(speak)`），零冲突合并：
**换特征/记忆机制被证伪，天花板是求解范式而非特征工程**。
`speak_lineage` 结论链增为 9 个关键转折，speak 链 ceiling 并列追加，
`divergent_reading` 记录 r23→r24→r25→r26 的瓶颈精化链、不覆盖前者。
合并后 `speak/` 256 文件 / 29 提交 / 26 FREEZE / 96 py。

## 七、本轮新增/更新文件

新增：`easycore/crossref.py`、`docs/REVIVAL_DEV_ROUND9.md`、
`evidence/crossref.json`。

更新（均为本分支自己新增的文件）：`easycore/registry.py`（81 项）、
`easycore/verify_revival.py`、`easycore/overview.py`（38 入口）、
`easycore/reproduce.py`、`easycore/entry_health.py`、
`easycore/claim_audit.py`、`easycore/evidence_map.py`、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md` 及若干重生成证据。

与 `feat/easy-reservoir` 互不覆盖；本轮不向 `main` 推送。
