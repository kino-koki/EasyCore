# main git 历史翻查报告：被埋没的重要模块与整合方案

> 分支：`feat/sgc-revival`。历史翻查基线 `9bbd002`；执行期间远端 main
> 被并行推进到 `e79cc39`，本分支已**干净合并**（零冲突），
> 6 个新增文件与 main 新内容无任何路径重叠。
> 本轮**没有修改、删除或重命名 main 的任何既有文件**，只新增文件；
> `main` 的推进来自并行上游，本分支未向 main 推送任何提交。
> 全部结论可由 `python harness/revive_audit.py` 与
> `python -m easycore.verify_registry` 复现。

---

## 一、怎么翻的

对 `9bbd002`（翻查时的 main HEAD）做了三层遍历：

1. `git log origin/main --reverse --stat` —— 16 个提交逐个看说明与改动；
2. `git ls-tree -r --name-only origin/main` —— 当前树 195 个文件；
3. `git log origin/main --name-only --diff-filter=A` —— 历史新增文件集合，
   与当前树取差集：**结果为 0**，即 main 从未删除过文件。

第三条是关键。历史里没有"被删掉的重要文件"，所谓"被埋没"不是丢失，
而是**一次性落盘后再没被整理、导航、导入守护过**：

| 提交 | 日期 | 说明 | 改动文件数 |
|---|---|---|---:|
| `1aefd73` | 初始 | LICENSE | 1 |
| `d5479e0` | 首个大提交 | EasyCore 0.1.0 全量骨架 | **76** |
| `e2eac24` | 许可 | MITNC-1.0 | 1 |
| `3049d35` | 许可 | 元数据对齐 | 2 |
| `32e6ef0` | 文档 | README 许可声明 | 1 |
| `6e388a4` | 文档 | P15–P20 跨仓实测证据 | 15 |
| `316f839` | 文档 | P21 叠加原型 | 4 |
| `cea6d7b` | 文档 | 口径对齐 + P22 预注册 | 10 |
| `89bef41` | 文档 | P22 50M 端到端 | 20 |
| `e7a95e4` | 文档 | P23 预注册 | 2 |
| `341166b` | 文档 | P23 选型 | 17 |
| `b09166c` | 文档 | P24 预注册 | 3 |
| `e773ecd` | 文档 | P24 统计强度 | ~30 |
| `44ebb3e` | 文档 | P25 预注册 | ~2 |
| `315bc9f` | 文档 | P25 实测 | ~20 |
| `9bbd002` | 文档 | 修嵌套粗体 | 1 |

**76 个文件在 `d5479e0` 一次性落盘，之后 15 个提交几乎全是 docs /
evidence 追加**（仅许可证与 README 有 4 行级修改）。当时的树分布：
`evidence/` 135、`easycore/` 20、`contracts/` 16、`docs/` 13、
`harness/` 6、根 4、`tools/` 1。

**执行期间的并行变化**：推送前重新 fetch，远端 `main` 已从 `9bbd002`
前进到 `e79cc39`（52 提交 / 234 文件 / 46 个 .py），即 P0–P5 系列
（`easy_adapt.py`、`verify_easy.py`、`real_text_eval.py` 等）被合入主线。
`git diff --name-status 9bbd002..origin/main` 显示 2 个修改 + 38 个新增，
与本分支 6 个新增文件**无路径重叠**；`git merge origin/main` 干净完成，
无冲突、无覆盖、我的 6 个文件全部完好。

## 二、"被埋没"的四个量化证据

| 现象 | 实测 |
|---|---|
| `__init__.doctor()` 只探 6 个模块 | **6/20** 包内模块被覆盖 |
| clone 环境直接导入包内模块 | **14/20** 成功，6 个失败 |
| 可执行脚本藏在 `evidence/` 下 | **9 个**（35 个 .py 的四分之一） |
| 16 个预注册契约在 README + docs/INDEX 中的引用数 | **0** |

6 个导入失败的模块与原因（`doctor_all()` 原始读数）：

| 模块 | 原始异常 |
|---|---|
| `sgc_fft_dual.py` | `ModuleNotFoundError: run_psi2` |
| `sgc_stream_dual.py` | `NameError: name 'os' is not defined`（漏 `import os`） |
| `sgcv6_verify.py` | `ModuleNotFoundError: run_psi2` |
| `sgc_property_audit.py` | `ModuleNotFoundError: run_psi2` |
| `sgcv6_property_audit.py` | `ModuleNotFoundError: run_psi2` |
| `sgcv6_real_cost.py` | `NameError: name 'os' is not defined`（漏 `import os`） |

`run_psi2` 是会话数据底座：仓库里虽有 `harness/run_psi2.py`，但它又依赖
`live_test`、`core_forever14..22`、`core_sgc_lm4/5`、`vocab.json`、
`corpus.txt` 等**仓库内根本不存在的模块与语料**。所以这 6 个模块不是
"路径没配"，而是长期无人运行、连漏 import 的 bug 都没被发现。

## 三、找出的极其重要的文件与模块

### A. 架构核心，却不在 doctor 覆盖内

| 文件 | 为什么极其重要 |
|---|---|
| `easycore/core_forever13.py` | `DirectReadBlock`：**零额外参数/零额外状态**的门控直达 logits 检索通路 `HF@O + dbeta·u_t·(orr_t@E[:,:8]^T)`，复用输出码本前 8 行，解决 V 从 65 涨到 1024 时检索 EM 从 0.9062 掉到 0.2031 的词表稀释问题。README 未提、doctor 未探。 |
| `easycore/sgc_stream_dual.py` | **O(1) 常驻状态真流式递推**：`y1/y2 (M,D)` 二阶 IIR 状态 + `Z(J,H)` 按地址硬覆盖 + `(K-1,D)` 局部卷积缓冲 + `prev_j`，覆盖 L=128..1024 与整段 forward 逐位比对。这是整个架构"状态与 L 无关"的源头实现。 |
| `easycore/sgc_fft_dual.py` | FFT 训练形式 `O(L log L)` 与二阶 IIR 递推的等价性实测，含 `impulse_response`、`fft_yn`、`fft_forward`，产出 `sgc_FFT双形式等价.json`。 |
| `easycore/sgc_numpy_test.py` | `SGCLayerNumpy`：阻尼振荡基字典 / `psi_matrix` / `build_kernel` / `fft_causal_conv` 的唯一完整实现，字典满秩与因果断言依赖它。 |
| `easycore/core_sgc_lm3.py` / `core_sgc_lm6.py` | 分别是双形式脚本的 `S3` 主干与 `verify.py` 的 `S6` 主干，9 项断言、gradcheck、FFT/流式对偶全基于它们。均不在 doctor 的 6 项里。 |
| `easycore/sgcv6_verify.py` | v6 最终便宜配置的 FFT / 流式对偶独立复核入口。 |

### B. 真正跑过 50M 的实现，被埋在 evidence/ 目录

`evidence/simplcore_sgc_crosscheck/` 下 **9 个可执行脚本**，全都依赖
`/data/workspace/cpu50m`、`/data/workspace/lm_lab` 等仓库外会话工作区，
clone 后既找不到也跑不了，`evidence/INDEX.md` 只把它们笼统称作
"叠加原型 + 口径总纲 + 工程档案"：

| 脚本 | 内容 |
|---|---|
| `sgc_superpose.py` | **最关键**：P21 三路叠加原型。路 A 谱主干 `SGC50M`、路 B `J=64` 定容表 sidecar、路 C 0 参数/0 状态闭式触发门，融合 `logits = lg_A + gate⊙direct_B`；严格 LTI、无 Q/K/V、无 `(L,L)` 分数矩阵、无 softmax 路由。 |
| `p22_official_50m.py` | P22 正式 50M 端到端训练，三臂 × 3 seeds，G1–G6 预注册判据 |
| `p23_official.py` | P23 定义内 kwarg 选型 + 独立 seeds 确认 |
| `p24_official.py` | P24 补统计强度（seeds 7/8/9，6-seed 配对） |
| `p25_official.py` | P25-A4 补到 12-seed 配对 |
| `p25_cheap_guards.py` | P25-A5 把"主干本身便宜仍是开放工程项"做成 50M 真跑守护 |
| `p25_backend_evidence.py` | P25-A1/A2：16-op 契约 + `gcc` 真编译 C 参考后端 + ctypes 冒烟，**把 README 的 NOT_VERIFIED 项变成真读数**；装 torch 失败也如实登记 |
| `p25_placebo.py` | P25-A3 真安慰剂臂（主臂换 TF/rope），6-seed + Holm |
| `run_p22.py` | P22 串行调度（4.4GB 下避免双 50M 进程 OOM，断点自动跳过） |

### C. 判定口径的法定来源，导航零引用

`contracts/` 16 个文件（`INDEX.md` + `CONTRACT.md` + `CONTRACT_OMEGA`
+ `CONTRACT_PSI/PSI2/PSI3` + `CONTRACT_Q..Z`）是历轮实验**前**预注册的
判据，README 与 `docs/INDEX.md` 中引用数为 **0**。它们才是判断某轮
结果是"赢"还是"平"的依据，却比 `docs/` 里的报告更难被发现。

### D. 会话内判定 harness（外部依赖，如实标注）

`harness/` 5 个脚本：`judge_cheap.py`（72 实质轴 + Holm/Bonferroni）、
`sgcv6_final_judge.py`（18 seeds 84 配对终判 + 安慰剂）、
`analyze_sgc18.py`、`run_psi2.py`、`run_sgc_neg.py`（3072 样本泄漏负控）。
`harness/README.md` 已诚实声明依赖原始数据底座、不承诺 clone 即跑。

## 四、整合方案（本分支新增，零改动 main）

| 新增文件 | 作用 |
|---|---|
| `easycore/registry.py` | **66 项统一登记表**（50 个 .py + 16 契约），11 个机制分类、`importance`、`symbols`、`external_deps`、`compat_required`、`import_error`；提供 `categories()` / `list_modules()` / `describe()` / `load()` / `doctor_all()` / `external_dependencies()` / `inventory()` |
| `easycore/compat.py` | 可移植兼容层：注册**合成替身** `run_psi2`（接口与 `harness/run_psi2.py` 一致）、向 `builtins` 注入漏掉的 `os`，使 **14/20 → 20/20** 可导入 |
| `easycore/verify_registry.py` | 14 项可运行断言（清单覆盖、路径存在、导入缺口、compat 全通、关键符号、doctor 覆盖缺口、外部依赖如实标注、核心 9 项 --verify 未受影响、**main 既有文件零改动**） |
| `harness/revive_audit.py` | 从 git 历史复现审计（52 提交 / 234 文件），产出 `evidence/revival_inventory.json` |
| `evidence/revival_inventory.json` | 机器可读清单：52 提交、234 文件、目录分布、埋没证据、66 项登记、原始/兼容层导入实测 |

**入口**（不改动 `__main__.py`，全部是新增模块）：

```bash
python -m easycore.registry                 # 分类清单
python -m easycore.registry --doctor        # 逐模块导入诊断
python -m easycore.registry --json          # 机器可读清单
python -m easycore.verify_registry          # 14 项断言
python harness/revive_audit.py             # git 历史审计 + 证据生成
```

整合后 `from easycore import registry as R; R.load('easycore/sgc_stream_dual.py')`
即可拿到那个 O(1) 流式对偶模块；`R.describe(path)` 给出它的机制定位与外部
依赖；`R.list_modules(category='buried_executable')` 一次列出 9 个 50M 脚本。

## 五、必须说清的边界

1. **`compat.py` 不是实验复现**。替身语料来自 `numpy.default_rng` 合成
   token 流，与 Tiny Shakespeare / bigram 真词表无关；用它跑出的任何
   bpc、判定或账本数字**一律不得**写进 evidence 或当作结论。它只保证
   "模块结构可加载、符号可查询、机制代码可被检视"，并显式标记
   `SYNTHETIC = True`。
2. 9 个 50M 脚本与 5 个会话 harness 统一登记为 `runnable=False`，
   `load()` 会**明确抛 RuntimeError** 并列出缺失依赖，不制造可跑假象。
3. 6 个 `compat_required` 模块的两个漏 `import os` 属于既有文件里的
   真实缺陷；本分支**不修改**这些文件（避免与 main 冲突），只在兼容层
   补齐，并在登记表 `import_error` 里如实记录原始异常。
4. 本分支不改任何核心实现、不动 `verify.py` 的 9 项断言、不产出新的
   能力数字，也不宣称任何 SOTA 或规模化结论。`CORE_VERIFY_UNCHANGED`
   与 `MAIN_FILES_UNTOUCHED` 两条断言守护这一点。
5. 与 `feat/easy-reservoir`（22 轮免预训练能力迭代）**互不覆盖**：
   本分支从 `9bbd002` 独立开出，只新增 6 个文件；main 后来合入
   P0–P5 系列后，本分支干净合并且零冲突。两条线各管各的：
   对方改能力实现，本轮只做历史整合与导航，后续开发在本分支进行。

## 六·补、后续开发（第二十四轮，同分支）

整合收尾后在本分支继续开发，补上"只登记、未真跑"与"契约导航零引用"
两个缺口，详见 [REVIVAL_DEV_ROUND2.md](REVIVAL_DEV_ROUND2.md)：

- `easycore/revive.py`：用合成替身**真调用** 6 个沉睡模块 +
  `core_forever13` + `sgc_numpy_test`，8 项断言全过
  （流式对偶 `logitsΔ ≤ 1.28e-15`、状态恒 6529 B、FFT/IIR `3.21e-13`、
  直达通路 `extra_params=0`）；
- `easycore/contract_index.py`：16 份契约 → 可查询判定口径索引
  （646 行 / 37972 B，`--find` / `--axis`）；
- `easycore/verify_revival.py`：18 项统一验收 `ALL_PASS`，
  登记层扩到 **69 项（53 py + 16 契约）**；
- `evidence/revival_dev_round2.json` 显式标 `synthetic: true`，
  只证明机制恒等式与结构属性，不冒领实验数字或契约判定。

`main` 既有文件依旧 **0 修改/删除**，核心 9 项 `--verify` 未受影响。

## 六·补二、可验证化（第二十五轮，同分支）

详见 [REVIVAL_DEV_ROUND3.md](REVIVAL_DEV_ROUND3.md)。把手写登记变成
**AST 可验证**，并把"契约可查"与"契约可判"明确分开：

- `easycore/dep_audit.py`：53→56 py 的 import 自动审计，抓出
  **20 个仓库内缺失模块名**（`simplcore50m` 6 次、`train80` 5 次、
  `core_forever14..22` 等）、3 条绝对路径注入、0 登记漂移；
  新增 `call_deps` 字段区分"导入期"与"调用期"依赖；
- `easycore/contract_audit.py`：16 份契约的可核验性地图，
  结构型 15 / 统计型 15 / 统一口径型 14，**可在此核对 0 份**，
  8 项重跑门槛中 `corpus.txt` / `vocab.json` / `live_test.py` 缺失；
- `easycore/overview.py`：18 个 CLI 入口的统一导航卡；
- `easycore/verify_revival.py` 扩到 **46 项断言 ALL_PASS**，
  登记层 **72 项（56 py + 16 契约）**。

`main` 既有文件依旧 **0 修改/删除**，口径红线不变：只读审计、
不判定契约、不产能力数字。

## 六·补三、文档与证据入闭环（第二十六轮，同分支）

详见 [REVIVAL_DEV_ROUND4.md](REVIVAL_DEV_ROUND4.md)。最后两处手写物
也被纳入可验证闭环：

- `easycore/claim_audit.py`：12 条声明规格，只对账「当前状态」章节，
  历史轮次标 `HISTORICAL_SNAPSHOT` 不改写、时点快照单独识别；
  抓到 `compat.install()` 的**进程状态污染**（原始导入缺口须在干净
  子进程里测）；
- `easycore/evidence_map.py`：154→157 个 evidence 文件归入 18 个机制
  层级，0 未归类，16 条契约血缘有效；发现预注册判据跨
  `contracts/` 与 `docs/`（8 条跨目录链接）；只读元数据、不解析结论；
- `easycore/overview.py` 入口扩到 **22 个**；
- `easycore/verify_revival.py` 扩到 **66 项断言 ALL_PASS**，登记层
  **74 项（58 py + 16 契约）**。

`main` 既有文件依旧 **0 修改/删除**，口径红线不变。

## 六·补四、仓库级视角（第二十七轮，同分支）

详见 [REVIVAL_DEV_ROUND5.md](REVIVAL_DEV_ROUND5.md)。把视线从分支内部
抬到整个仓库，回答三个从没被验证过的问题：

- `easycore/reverse_deps.py`：反向引用图，59 py / 58 登记模块、
  **20 个有消费者 / 34 个孤儿**；证明能力主线 `easy_adapt.py`、
  `icsp_free.py` 直接复用 `core_forever12`、`core_sgc_lm`、
  `core_sgc_lm6` 三个复活机制；
- `easycore/branch_lineage.py`：两分支同源 `e79cc39`、
  **能力支 7 文件纯修改 / 复兴支 24 文件纯新增**、路径重叠 0 →
  `MERGE_COMPATIBLE=True`（只读审计，不执行 merge）；
- `easycore/entry_health.py`：28 个 CLI 入口**实测** 25 个，
  抓出 6 类问题并分类为验收型/信息型/诊断型/显式排除；
- `verify_revival.py` 扩到 **101 项断言**，新增三项采用**证据对账**
  避免重跑重型审计；登记层 **77 项（61 py + 16 契约）**、
  导航 **28 个入口**。

`main` 既有文件依旧 **0 修改/删除**，口径红线不变。

## 六·补五、可复现性与孤儿处置（第二十八轮，同分支）

详见 [REVIVAL_DEV_ROUND6.md](REVIVAL_DEV_ROUND6.md)。把最后两个口子
闭环：

- `easycore/reproduce.py`：15 个证据生成契约、11 步冷启动拓扑、0 环；
  明确区分 **11 个可重生成 / 4 个归档 / 35 个仓库外证据**，
  归档证据一律无生成命令（重生成会静默改写历史）；
  内存重演 + 结构化 diff，不覆盖任何落盘证据；
- `easycore/orphan_ledger.py`：39 个孤儿里 **38 个有可核验理由**
  （CLI 入口、自包含脚本、外部底座、埋没脚本等），
  唯一 `core_forever7.py` 如实留 `NEEDS_REVIEW`，不洗白不删除；
- `verify_revival.py` 继续采用证据对账；登记层 **79 项
  （63 py + 16 契约）**、导航 **32 个入口**、统一验收 ALL_PASS。

`main` 既有文件依旧 **0 修改/删除**，口径红线不变。

## 六·补六、合并平行主线（第二十九轮，同分支）

详见 [REVIVAL_DEV_ROUND7.md](REVIVAL_DEV_ROUND7.md)。上一轮遗留的
`git fetch` pack 损坏，定位为沙盒对新建 pack 的读取限制，改用
`fetch.unpackLimit=1000000` 强制 loose objects 后同步成功：
`origin/main` 从 `e79cc39` 推进到 `b6f03de`（+26 提交 / +252 文件），
`git merge origin/main` 零冲突（路径重叠 0），合并后 524 文件 / 88 提交。

新 main 带来一整条平行主线 **`speak/`（power_up1..23，227 文件）**，
由 `feat/easy-speaks` fast-forward 进 main。本轮新增
`easycore/speak_lineage.py` 只读审计其谱系、23 轮结论链与共享底座：
23 FREEZE / 24 配置哈希 / 88 evidence json / 89 py；
**89 个 speak py 全部可解析，26 条 import 边全指向
`easycore/easy_adapt.py` 的 Easy 类** —— 与 `reverse_deps` 里
`easy_adapt` 跃居第一枢纽互相印证。

三条独立证据链（easy-reservoir 的 bpc、speak 的 G1–G6、本分支的
只读审计）做了**并列对账而非交叉证明**：两条能力线在「小规模训练流上
免预训练解析/计数机制有明确天花板」方向一致，但尺子、语料、冻结判据
不同，disclaimer 明写 `Independent chains do NOT prove each other`。

合并让三项旧断言露出真实变化，均按口径修正而非放宽：登记层改覆盖
**核心区 64 py**（`speak/` 89 py 由新模块单独审计），
`revive_audit` 拆成两条；`branch_lineage` 的落后项在推送合并后恢复。

登记层 **80 项（64 py + 16 契约）**、导航 **35 个入口**、
可复现契约 **17 个**、统一验收 ALL_PASS。
`main` 既有文件依旧 **0 修改/删除**，口径红线不变。

## 六·补七、r24 转折与跨主线边界连接点（第三十轮，同分支）

详见 [REVIVAL_DEV_ROUND8.md](REVIVAL_DEV_ROUND8.md)。同步
`origin/main: b6f03de → 2bee433c`（`power24(speak)`），零冲突合并。

r24 **撤销了 r23 的放宽红线**（回到不预训练），允许付费：
花 1,148,000 B 买到 3 个 shielded 结构能力，**H1 首次成立**；
查明杠杆是**读出容量而非可寻址性**；G3 长屏障 108 个 aborted 里
**54 个被归因于上游 `Easy` 架构 `SparseCnt` 固有触顶**——
这正是本分支第十三轮状态优化对能力主线的可观测连接点。

据此更新 `speak_lineage.py`：结论链增加第 7 个关键转折、
speak 链 ceiling 并列登记 r21/r23/r24（不以后者覆盖前者）、
新增 `cross_line_link = OBSERVED_BOUNDARY_LINK` 并纳入
`CROSS_CHAIN_HONEST` 守护。合并后 `speak/` **249 文件 / 28 提交 /
25 FREEZE / 26 配置哈希 / 101 evidence json / 94 py / 26 条共享边**；
r25「付费买结构深度而非通用能力」、r26「换特征机制被证伪，
天花板是求解范式而非特征工程」并列登记为第 8、9 个关键转折。

⚠️ 只读登记已落盘结论与连接点，不证明能力突破、不判定因果、
不重算实验；`main` 既有文件依旧 **0 修改/删除**。

## 六·补八、跨文档引用图（第三十一轮，同分支）

详见 [REVIVAL_DEV_ROUND9.md](REVIVAL_DEV_ROUND9.md)。新增
`easycore/crossref.py`：只读扫 HEAD 全部 124 份 md 的 370 条路径引用，
双口径解析（仓库根 / 文档相对，86 条靠相对解析救回），
给出 250 条跨区矩阵与 12 条真悬空（7 文档 / 7 唯一目标，如实登记不修）。

**本轮真发现**：git 默认 `core.quotePath=true` 会把中文路径整体八进制
转义，导致 49 份 `speak/power_upN/第N轮报告*.md` 在按字符串比对的
审计里完全隐身；显式 `core.quotePath=false` 后 md 75→124、引用 272→370、
误报悬空 31→12。修的是审计口径，不是数据。
另把「文档提及登记模块名」（60 个）与 `reverse_deps` 的代码 import 边
（其中 16 个重合）**并列登记、不互相冒充**。

登记层 **81 项（65 py + 16 契约）**、导航 **38 个入口**、
可复现契约 **18 个**、13 步拓扑，统一验收 ALL_PASS。
`main` 既有文件依旧 **0 修改/删除**，口径红线不变。

## 六·补九、r26 求解范式边界（收口时并入）

`origin/main` 再推进 `58e8942`（`power26(speak)`），零冲突合并。
r26 只换特征 z 家族、保留闭式求解语义，结论是**换特征/记忆机制
被证伪，天花板是求解范式而非特征工程**。
`speak_lineage` 增为 **9 个关键转折**，speak 链 ceiling 并列
r21/r23/r24/r25/r26，evidence 指向 `FREEZE26.md`；
`divergent_reading` 记录瓶颈结论被逐轮精化的链条，不以后者覆盖前者。
合并后 `speak/` **256 文件 / 29 提交 / 26 FREEZE / 27 配置哈希 /
104 evidence json / 96 py / 26 条共享边**。

## 六·补十、按用户指令统一署名（第三十二轮，同分支）

详见 [REVIVAL_DEV_ROUND10.md](REVIVAL_DEV_ROUND10.md)。用户显式指令
「所有文件署名全部改为 `kino-kino`（不是虚构的名字青奈科技），
做你那个分支就行」。收尾完成后执行：**45 文件 / 79 行 / 79 处**
署名 token 统一为 `kino-kino`，残留 0；
`kino-koki/xxx` 这类**真实 GitHub 仓库路径/URL** 共 32 条原样保留
（改掉会把地址写错）；历史提交不回改、不向 main 推送；
「青奈科技」全树检索为 0，从未出现。

新增 `easycore/signature_audit.py` 做只读守护，其中
`MAIN_DIFF_SIGNATURE_ONLY` 精确核验相对 `origin/main` 的 45 个 `M`
文件**只**含署名 token 改写（新署名还原成旧署名后逐位一致），
实测 `未解释=0`。原有「main 既有文件 0 修改/删除」断言随之
**精确化而非放宽**：授权例外逐文件登记核验，任何实质改动仍算未授权。
`verify_registry` 首次跑出 23 个「未解释」的根因是中文路径转义，
已统一 `core.quotePath=false` 修正。

登记层 **82 项（66 py + 16 契约）**、导航 **42 个入口**，
统一验收 ALL_PASS；核心 9 项 `--verify` 未动，口径红线不变。

## 六·补十一、合入 arch1..5 架构线（第三十三轮，同分支）

详见 [REVIVAL_DEV_ROUND11.md](REVIVAL_DEV_ROUND11.md)。同步
`origin/main: c1abb949 → 4cc96516`（5 提交 / 20 文件 / +7078 行），
零冲突合并。`speak` 主线在 power27 后转入 **`arch1..5(easy)` 架构线**：
词表与定容槽解耦、1B-token CPU 可运行化、预算化寻址、
slot-conditional AA + 1e9 分片、遗憾界 `log K + 2B` 验证收口；
`EASY_ARCH_ROUND5.md` 报末窗 bpc 1.833 且仍在改善。

合入后 4 套断言诚实报漂移，处理一律**精确化而非放宽**：8 个新 py
登记为 `arch_series`（登记层 82→90）；导入断言改为「失败集合恰好等于
6 个 `compat_required`」；`evidence_map` 加 arch 分组（未归类 5→0）；
`crossref` 悬空口径改为「必须全落在 8 个已登记历史断点内」，
另单独登记 `evidence/run1e9.json` 这 2 条仓库外引用。
合入文件旧署名 token 0，署名统一口径未破坏。

## 六·补十二、合入 arch6/7 CI 线（第三十四轮，同分支）

详见 [REVIVAL_DEV_ROUND12.md](REVIVAL_DEV_ROUND12.md)。同步
`origin/main: 4cc96516 → a7625a83`（arch6 / arch7），零冲突合并：
把前五轮守护接进 `.github/workflows/ci.yml`、`machine_bench.py`
把 1e9 实机基准交到目标机器；arch7 修 CI 首次红灯
（`real_text_eval.py` 写死沙盒绝对路径），改语料可移植，
产出 `evidence/ci_bootstrap.json`。两轮均明写零架构改动、
零新能力声明。

本轮先收尾上一轮遗留：把 `--verify-regret` 从 `ACCEPTANCE`
残留项删掉，真正走 `LINE_PASS`（逐行 PASS 而非 ALL_PASS 汇总）。
合入后四处漂移仍精确化处理：`machine_bench.py` 登记为
`arch_series`（90→91 项）；`evidence_map` 加 `ci_series` 组
（未归类 1→0）；`crossref` 把 `evidence/machine_bench.json`
加入 9 个已登记断点并同时核验两条仓库外证据；数量硬编码同步。
合入文件旧署名 token 0，署名统一口径未破坏。

## 六·补十三、合入 CI 全绿与自然语言泛化实验（第三十五轮，同分支）

详见 [REVIVAL_DEV_ROUND13.md](REVIVAL_DEV_ROUND13.md)。同步
`origin/main: 45b8c52c → 63f79809`（CI 三层全绿收口 +
18-seed 预注册跨语料迁移实跑实验），零冲突合并。实验结论照实登记为
**负结果**：学会部分可迁移字节级结构、非 verbatim 记忆，但预注册
4/4 泛化判据 3/4 通过、1/4 显著变差；本分支只登记证据线，
不判定实验、不重算、不产能力数字。

两处漂移精确化处理：`harness/nl_generalization.py` 登记为
`arch_series`（91→92 项）、`evidence_map` 加 `nl_generalization`
组（未归类 1→0）；9 个已登记断点不变、署名旧名残留 0。

## 六·补十四、最后一个待复核孤儿真复活（第三十六轮，同分支）

详见 [REVIVAL_DEV_ROUND14.md](REVIVAL_DEV_ROUND14.md)。`origin/main`
静止在 `63f79809`，无新提交可合，本轮回到分支主题做机制开发：
给 `core_forever7.SplitWriteBlock` 的**双区写入**做真复活验证
（精确区硬覆盖 / 统计区 λ 衰减软散射，解耦 v6 的写入规则冲突）。
`revive.py` 新增 4 条断言：`step↔forward` 逐位一致、
改 lam / qctx 的精确区反事实解耦、`_shift` 转置与 `_rms_bw`
有限差分梯度、4096 B 状态常量；复活模块 8→**9**、机制断言
8→**12**。`orphan_ledger` 新增 `REVIVED_MECHANISM` 类别，
理由来自干净子进程真跑 `revive.run()` 的 `modules_verified`
集合（非手写白名单），`NEEDS_REVIEW` 1→**0**；真 import 产生代码边后
`core_forever7` 直接脱离孤儿集合，
并加 `REVIVED_MECHANISM_VERIFIED` 防洗白。

## 六·补十五、合入 arch8 与真复活声明可核验（第三十七轮，同分支）

详见 [REVIVAL_DEV_ROUND15.md](REVIVAL_DEV_ROUND15.md)。同步
`origin/main: 63f79809 → 4f46331c`（arch8：第三次更正，真因是
哈希回退表的累积污染而非滑窗遗忘，用既有 opt-in 组件修到
held-out 4/4，不改模型主体），零冲突合并，登记 `arch_round8.py`。

分支主题上新增 `easycore/revive_edge_audit.py`：把 `revive.py` 的
`modules_verified` 手写声明、AST 真实 import、干净子进程真跑结果与
`reverse_deps` 重算的代码边四者对账，实测 **9 声明 / 12 import /
12 真实边**，另 3 个 import 如实登记为支撑依赖（含合成替身底座
`harness/run_psi2.py`），杜绝手写白名单膨胀。顺带补正上轮表述：
`core_forever7` 脱离孤儿集合靠的是**惰性 import 边**。

## 六·补十六、合入 arch9 能力复查线（第三十八轮，同分支）

详见 [REVIVAL_DEV_ROUND16.md](REVIVAL_DEV_ROUND16.md)。同步
`origin/main: 4f46331c → 697f6b40`（arch9：零架构改动，把 arch8
组合配置放回原 18-seed 泛化判据复测，held-out 4/4 转正、均值绝对
增益 +41%；等长多域探针的负面结论照实登记），零冲突合并。
唯一漂移是登记 `harness/arch_round9.py`（94→95 项）；本分支只登记
与对账，不重跑、不判定、不产能力数字。

## 六·补十七、合入 arch10 能力边界收口（第三十九轮，同分支）

详见 [REVIVAL_DEV_ROUND17.md](REVIVAL_DEV_ROUND17.md)。同步
`origin/main: 3d69bad0 → 80df825c`（arch10：零架构改动，3 组
18-seed 正式长适配判据；第四次更正——长适配下 debian 伤害与增益
**同时**衰减到噪声，短锚 4/4 仍逐位复现；异构体裁边界结论照实登记），
零冲突合并；另接上 CI 15/15 绿灯文档记账。两处漂移精确化：
登记 `harness/arch_round10.py`（95→96 项）、`evidence_map` 加
`machine_bench_arch10` 组（未归类 1→0）。本分支只登记与对账，
不重跑、不判定、不产能力数字。

## 八、当前状态

`python -m easycore.verify_registry` → `ALL_PASS = True (14/14)`；
`python -m easycore.verify_revival` → `ALL_PASS = True`。

整合轮口径（历史快照，不改写）：
`50/50` 分支 py 文件（含 `46/46` 最新 main py）与 `16/16` 契约登记齐全、
66 项路径真实存在、
原始导入 `14/20` → compat `20/20`、`__init__.doctor()` 覆盖缺口 `6/20`
被量化、核心 9 项断言仍全过、`origin/main` 既有文件 **0 改动**。

当前轮（第三十九轮）口径：**核心区 `80/80` py + `16/16` 契约 =
96 项**登记（`speak/` 由 `speak_lineage` 单独审计）；
16 份契约 / 646 行、**43 个 CLI 入口**、
**20 个仓库内缺失模块名**、**9 个沉睡模块机制真复活**、
复活声明 / AST import / 真实代码边 **9 / 12 / 12**、
**51 个孤儿（0 个待复核）**、**174 项统一验收** `ALL_PASS = True`、
14 个可重生成证据契约 / 5 个归档 / 42 个仓库外、
141 md / 465 条跨文档引用 / 9 个已登记历史断点、
两分支 `MERGE_COMPATIBLE=True`、`9/9 core checks`；
文档声明过期 0 条，依赖登记漂移 0 条，署名旧名残留 0 条。
