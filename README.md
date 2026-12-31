# EasyCore — 无注意力序列 mixer 的 O(1) 状态谱卷积 + 选择性寻址

> 包名 `easycore`，项目/仓库名 `EasyCore`。
> 机制源头：`kino-koki/SimplCore` 中描述的 SGC 谱卷积 mixer（其 GitHub 侧栏历史标签曾为 Apache-2.0，当前许可以该仓库内 `LICENSE` 为准，即 MITNC-1.0）；
> 本仓库是其**公式级 NumPy 复刻**与本项目自研「选择性寻址器」组合的
> 独立实现与实测记录，已按 EasyCore / easycore 全面重新命名。

## ⚠️ 实验阶段定位

这是一个 **toy 统一口径下的机制层实测仓库**，不是可用模型，也不是 SOTA 声明。

- 全部实现是 **NumPy fp64/fp32 公式级复刻**，不是 PyTorch 真机实现；
- 未做 1B+ 规模训练、未做真实 BPE 32k+ 词表、未做多层堆叠、未做 GPU 吞吐/显存/FLOPs；
- 所有"优于 attention"的数字都成立于 **V=65/256/1024 的合成 bigram 语料、
  800 步训练、18 seeds、同一 harness 的配对判定**内，不外推；
- 源仓库 README 明写「优于 Transformer 的主张都是机制层结构性质（可运行断言），
  不是实测的质量结论」「建议还是去用 Mamba」——本仓库同样保持这个定位。

## 它是什么 / 不是什么

| 是 | 不是 |
|---|---|
| 严格因果的谱全局卷积 + 二阶 IIR 递推 | softmax(QKᵀ) 注意力 / Transformer 变体 |
| FFT 训练形式 O(L log L) + O(1) 流式状态 | 依赖 KV 缓存或位置嵌入表的架构 |
| 无位置表、无 max_len 截断、无 (L,L) 分数 | 混合注意力架构 |
| 可选「选择性寻址器」处理精确引用 | 已证明 SOTA 的模型 |
| 可运行断言（doctor / verify）与 18-seed 判定数据 | 在 1B+ 规模训练过的系统 |

精确检索由 README 自己写的「O(1) 状态作为选择性寻址器 + sidecar 精确引用」提供；
纯 LTI 谱卷积单独做不到精确检索，本仓库的实测复现了这一点。

## 快速开始

只依赖 NumPy，不需要 torch、不需要 GPU。

```bash
python -m easycore --version     # EasyCore 0.1.0
python -m easycore --doctor      # 环境诊断 + 核心模块可导入性
python -m easycore --verify      # 独立机制验证（约 1 分钟）
python -m easycore --verify-json # 输出完整 JSON 结果
```

`--verify` 生成合成 token 流，不依赖仓库外任何路径、语料或历史判定文件，
逐条验证 9 条可运行断言：

```
[PASS] iir_identity          二阶 IIR 系数恒等式 Δ=0
[PASS] dictionary_full_rank  Psi cond=3.697e+02, rank 16/16
[PASS] causal               前缀 Δ=0
[PASS] gradcheck             方向导数最大相对误差 ~1e-7
[PASS] fft_dual_1e4          20/20 过 1e-4
[PASS] fft_dual_4e5          20/20 过 4e-5（最差 8.85e-06）
[PASS] stream_dual           10 组，最差 logits Δ=1.61e-15，状态恒 6,529 B
[PASS] cheaper_static        79,360 B < TF 参照 82,440 B
[PASS] state_constant        与 L、|V| 无关
```

## 免预训练强能力模式：Easy（Reservoir + 在线闭式快权重）

> 增量模式，不改既有架构与判定。详见 `docs/EASY_RESERVOIR.md`，
> 判定数据 `evidence/easy_reservoir.json`，复现 `python -m easycore --verify-easy`；
> 真实文本评测 `evidence/real_text_eval.json`，复现 `python -m easycore --real-eval`。

在冻结 SGC 谱态之上补上最成熟的免预训练范式：**Reservoir Computing 的闭式
ridge 读出**（这里是精确递归岭回归 / fast weights）+ **NG-RC 二阶延迟多项式
特征** + **一阶/二阶定容联想记忆**，再用 **1-mixable 预测专家聚合 +
sleeping contextual expert** 融合七条常醒读出臂与一条条件化读出臂。SGC 的
阻尼振荡基字典、二阶 IIR、`Z(J,H)` 选择性寻址器原样复用；调用层只做两处
调整：改成严格因果的 prequential（先读后写），并给读出与联想键补前驱 token
的冻结词表方向。二阶表沿用同一定容表形态，槽号是 `(prev2, prev)` 的双射
（**V² 槽，由词表规模解析给出**，避免真实字符表大于 J=64 时串槽）。
另新增一条**分层回退插值专家**：同一组计数表、不同读出口径
（trigram → bigram → unigram → uniform，浓度 V/V/1 全由 |V| 解析给出），
交给聚合器按真实表现选。无离线预训练、无梯度、无优化器、无 checkpoint、
无验证集调参；唯一的「学习」是推理流上的闭式最小二乘、计数累积与预测专家
聚合。详见 `docs/EASY_RESERVOIR.md`。

```python
from easycore import Easy
m = Easy()                    # 零配置
for tok in seq: m.observe(tok)
logits = m.predict()          # 下一 token 预测
r = m.score(seq)              # prequential bpc / 准确率 / 状态账本
```

合成 token 流上（V=65，均匀基线 6.0224）：结构化 bigram **2.29~2.36 bpc**
（既有零参解码 5.62~5.70，理论熵下界 1.356~1.376）、in-context 精确联想
绑定 **24/24**、重复语料 verbatim 复现 **0.8487 bpc / top-1 0.9045**、
二阶语料 16384 长流分窗单调收敛 **5.3199 → 2.6068**（理论熵 1.3525）、
2048-token 最佳 256 窗 **1.5077 bpc**。常驻状态恒 **305,698 B** 与 L 无关。
38 条断言 `ALL_PASS=True`，含 `no_capability_loss`、`real_text_learning`、
`deep_backoff_option`、`deep_compact_frontier`、`deep_concentration_families`、`deep_wide_frontier`、`state_bitexact_frontier`、`sparse_cap_guard`、`no_dead_key_state`、`mem2_count_dtype`、`assoc_count_dtype`、`max_capability_frontier`、`ultra_capability_frontier`、
`apex_capability_frontier`，以及扩展评测的 `LONG_STREAM_GAIN` 与
`DRIFT_RECOVERY`；纯 AA 组件满足常数遗憾界 `log7=1.945910`
（实测取等）；既有 9 项 `--verify` 与 10 项 `--verify-icsp` 仍全过。

### 真实文本评测：到底有没有学到东西

`harness/real_text_eval.py` 用**系统里真实存在的文本**（英文 pydoc 文档、
真实 Python 源码）做字符级 prequential 评测，数据 `evidence/real_text_eval.json`，
复现 `python -m easycore --real-eval`。基线同样免预训练、同样在线计数，
且**对平滑系数 α 逐一扫描取最优**以排除伪优势。L=16384 结果：

| 语料 | 均匀 | 最优 trigram（公平基线） | **Easy** | 增益 |
|---|---:|---:|---:|---:|
| 英文散文 (V=85) | 6.4094 | 3.2391 | **2.9875** | **−0.2516** |
| Python 源码 (V=84) | 6.3923 | 3.0519 | **2.8244** | **−0.2274** |

学习曲线从首窗 `3.47/3.74` 降到最佳窗 `2.80/2.93`（L=8192 分四窗）。
`--real-eval --full` 另跑 65536 长流（**2.8315/2.2081** vs 公平基线
2.9496/2.3073，增益 −0.118/−0.099）与英文→Python 语料切换（切换瞬间
2.94→3.86，随后**无需重置或训练**回落到 2.96，恢复 0.9008 bit）。
**结论是确实学到了东西**，且优于把平滑调到最优的同类在线计数模型，
还能持续适应新分布；增益来自精确 V² 定容表 + 分层回退插值读出，
回退浓度取架构常数 `KLOCAL=4`（36 个解析候选扫描后确定，全登记）。
长流增益随样本增多收窄是诚实登记的天花板效应，不宣称线性增长。**如实登记**：真实文本上末步聚合权重
全给 `back` 专家（单臂 `2.9859/2.8228`），RLS 快权重、SGC 零参解码等
其余臂都不贡献正增益（D=32 < V 的低维线性读出容量不足），不冒领
"reservoir 在真实文本上学到东西"；补 3V 维独热特征、自适应浓度、双哈希、K=5 等
修复尝试均被否决并登记在 `docs/EASY_RESERVOIR.md` 第九节。SGC 递推算子与
定容表形态仍完整保留。仅报 α=0.5 基线会夸大优势约 2~3 倍，所有 α 读数
已登记。

### 能力最优档：第十八轮（只看能力，不看生态）

`Easy(deep='apex')` 是**本评测口径下免预训练架构的能力最优档**：
把变长分层回退阶数提到 **7**，5/6/7 阶上下文取长跨度延迟
`[8,5,3,1,0]` / `[10,7,5,3,1,0]` / `[16,12,9,6,4,2,0]`，
槽 `[524288, 1048576, 2097152, 4194304, 8388608]`，低阶浓度
`2·KLOCAL·log V`；同时默认采用 `cap_mult=1`（稀疏节点池压到 C=S）
与 `kn_backoff='on'`（KN 接续计数回退）、`kn_w='on'`（每阶 N1+
解析回退权重）、`narrow_idx='on'`（窄指针逐位等价状态压缩）——
这四项是并行的上游提交 `ce6034c` / `501682c` / `f06c1b3` /
`a784fee` 的成果，均为零新增常驻状态、逐位等价或白得；
本轮只做**联合配置、7 阶 ctx 扫描与能力推进**，不冒领其归属。

第 7 阶延迟来自 8 个解析候选 × 2 个 16k 设定共 16 项可复现扫描：
`c7_161296420` 跨设定均值 `2.4204` 最优，contiguous `2.4275`、
`c7_2015107531` `2.4279` 最差——**长跨度再次优于连续窗口**，
`--deep-arch-scan` 可逐位复现（16/16 `max|diff| = 0.0`）。
`kn_w` 是零状态增益（16k 两设定约 −0.003 bit），`narrow_idx`
让 apex 的 mem2 指针降为 uint16、V=85 状态再省 72 KB 且逐位等价。

| 设置 | ultra | **apex** | 最优 trigram 基线 | apex 增益 | 相对 ultra |
|---|---:|---:|---:|---:|---:|
| 英文 16k | 2.5175 | **2.4767** | 3.2391 | **−0.7624** | −0.0408 |
| Python 16k | 2.3823 | **2.3518** | 3.0519 | **−0.7001** | −0.0305 |
| 英文 65536 | 2.2135 | **2.1720** | 2.9496 | **−0.7776** | −0.0415 |
| Python 65536 | 1.6819 | **1.6490** | 2.3073 | **−0.6583** | −0.0329 |

四设定平均相对把 α 调到最优的免预训练 trigram 基线低 **0.7246 bit**
（ultra 为 0.6882）、相对 ultra 再低 **0.0364 bit**；末步权重仍
几乎全给 `deep` 族（三个设定采信 `deep_steep`）。
**本轮唯一微幅退化**：语料切换恢复 `0.8753`，低于 ultra `0.9728`
与默认 `0.9008`；但切换后末段绝对 bpc `2.5323` 是全档最低——
起点也更低（`3.4076`），"首窗→末窗幅度"口径被压缩，
按绝对末段 + 有界幅度守护并登记 `apex_drift_gap=0.0975`。
既有六档与默认 7 专家路径**逐步逐位不变**
（相对 a55c206 在 8192 流上独立复核 `max|Δlogp| = 0.0`），
合成 bigram 差 `≤0.0003`、联想绑定 `24/24` 不退化。

**复核并修正上一轮结论**：第十七轮判定"槽数放大已饱和"用的是
非最优 `c6_1086420` ctx，与 ctx 选择 confounded。在最优 ctx +
`cap_mult=1` + KN 口径下重扫四设定，均值依次为
ultra `2.1802` (43.71 MB) → 槽 ×2 `2.1768` (86.96 MB) →
槽 ×4 `2.1751` (173.47 MB) → order7 `2.1711` (89.85 MB) →
**apex `2.1671` (179.24 MB)** → order8 `2.1684` (182.12 MB，否决)。
槽数仍有有界增益但边际递减；**order=7 是甜点，8 阶在相近状态下更差**。
`deep.apex_frontier_scan` 与 `rejected_order8` 登记全部读数
（该前沿扫描为 kn_w=off 口径，apex 默认开 kn_w 后四设定
均值 `2.1624`，口径差异如实标注，不混用）。

**代价如实登记**：V=85 时常驻 **179.14 MB**（ultra `126.26 MB`、
`ultra+cap1` 仅 `43.71 MB`、默认 `0.426 MB`），仍是与 L 无关的
定容链表、槽数由架构常数解析给出；`max nnz/C < 0.024`，远未触顶。
更好的**能力-状态前沿**是 `ultra+cap1+KN`：43.71 MB 达 `2.1802`，
比原 ultra (126.26 MB, 2.1988) 状态更小且能力更强；以及
order7 同 ctx 不放大槽数的 89.85 MB 档 (`2.1711`)。
apex 是"只聚焦能力"的显式付费档，默认不开，便宜档全部保留。

**口径红线**：所谓"能力最佳"仅指本仓库登记的**字符级 prequential
bpc、两类真实文本、四个设定**内相对已登记的免预训练对照（最优平滑
trigram、默认档与各 deep 档、110+20+24+16 个架构扫描候选）最优；
不宣称全局 SOTA、不宣称超越任何预训练模型、不外推规模化质量。

### 可选 deep 档：变长上下文（第十八轮前的迭代链）

`Easy(deep='on')` 追加第 8 个专家 `deep`——1..4 阶上下文的**变长分层回退**。
第九轮让它**复用默认档已有的精确 V / V² 表**（低两阶零新增存储），
只给 3/4 阶留固定哈希槽（`J²·KLOCAL` 与 2 倍）。第十三轮起
所有稀疏表统一为**精确链表** `SparseCnt`（节点池 `C=KLOCAL·S`，
uint16 计数 + 饱和加法，实测最大计数 10151 ≪ 65535）；
按阶浓度 `KLOCAL·log V / 2^max(k−2,0)` 由 80 个解析组合扫描确定。
第十轮再用同一组表派生 `steep` 浓度族（最高阶浓度减半）作第 9 个专家，
**零新增计数存储**，聚合器按真实表现选族。第十一轮扫描总槽数缩放后
新增 `deep='wide'`（槽数翻倍，长流上槽数才是瓶颈），另有
`deep='compact'` 便宜档。默认关闭，开启后聚合器自动采信：

| 设置 | 默认 | compact | deep | **wide** | 最优 trigram 基线 | wide 增益 |
|---|---:|---:|---:|---:|---:|---:|
| 英文 16k | 2.9875 | 2.6582 | 2.6190 | **2.5943** | 3.2391 | **−0.6448** |
| Python 16k | 2.8244 | 2.5268 | 2.4825 | **2.4611** | 3.0519 | **−0.5908** |
| 英文 65536 | 2.8315 | 2.4433 | 2.3597 | **2.3162** | 2.9496 | **−0.6334** |
| Python 65536 | 2.2081 | 1.8906 | 1.8323 | **1.7990** | 2.3073 | **−0.5083** |

长流天花板进一步打破（增益 0.51~0.64，不再收窄到 0.10），
合成 bigram 与 `24/24` 绑定不退化（最大差 `0.0004`）。第十轮相对单族
在 16k 再白得 `0.0044/0.0117 bit`、65k 逐位不变，状态一字节未增
（`deep_concentration_families` 断言逐字节核对解析账本）。
语料切换恢复 `0.9676 bit`（默认 `0.9008`），但比第八轮 `1.0565`
低 `0.0889 bit`——本轮唯一微幅能力退化，如实登记。
**第十二轮又白得两笔状态**：3/4 阶计数 float32→uint16，且二阶
`ContextMemory.Zkey`（J²·2D·8 字节）不再常驻——槽号是 `(prev2, prev)`
的双射，键由冻结词表方向解析给出，只在软读出对照时按需生成。
相对 0435bdb，12 个真实文本设定 + 2 个语料切换设定**逐步逐位等价**
（`max|Δloss| = 0.0`，`BITEXACT_STATE_FRONTIER` 断言逐项核对），
状态却减少 41%~48%：deep 档 V=85 时总 `13.53 MB`（第八轮 `53.44 MB`、
第十一轮 `25.58 MB`）、compact `9.35 MB`、wide `21.89 MB`、默认 `5.17 MB`。
**第十三轮把密集表换成精确链表稀疏表，再降约 6 倍且仍逐步逐位等价**：
链表只存实际出现过的 (槽, token) 对、不丢任何计数，节点池 `C=KLOCAL·S`
解析给出、**与 |V| 无关**（col 为 uint8，V ≤ 256）。相对 8fe3789，
12 个真实文本设定 + 3 个语料切换设定独立复核 `max|Δloss| = 0.0`，
V=85 时 deep 档总 `2.00 MB`、compact `1.21 MB`、wide `3.57 MB`、
默认 `0.426 MB`；V=96 时 wide 也仅 `3.65 MB`。同时清除了一阶
`AssocMemory.Zkey` 的死状态（旧版从未写入、主路径也不读），软读出
对照键改由冻结词表解析给出；这 2.2~2.5 万字节属纯浪费，去掉后仍
逐步逐位等价（`no_dead_key_state` 断言）。定容余量实测
短流断言 `max nnz/C = 0.1103`、完整 65k 评测最高 `0.3730`，
由 `SPARSE_CAP_GUARD` / `SPARSE_V_FREE` 守护（< 0.5）。
**第十四轮再白得一笔**：默认 `surprise='off'`（门控权重恒 1.0）时，
二阶表计数从 float64 改 uint16，与旧口径逐步逐位等价但节点值数组
从 8C 降到 2C；`surprise='on'` 的加权对照口径仍保留 float64。
默认档 V=65 `432,448→331,048 B`、V=85 `642,848→469,448 B`（−23%~27%），
15 个设定（含 3 个语料切换）相对 9571c40 独立复核 `max|Δloss| = 0.0`；
墙钟均值比 `0.981`，**无实质变化、不宣称提速**（`mem2_count_dtype` /
`MEM2_COUNT_DTYPE` 守护位宽、账本与最大计数（短流 309、65k 评测 11612，均 ≪ 65535））。
**第十五轮把同一招用到一阶表**：`surprise='off'` 时 `AssocMemory.Zval`
也是整数计数，改 uint16 后从 8V² 降到 2V²，仍逐步逐位等价。
默认档 V=65 `331,048→305,698 B`、V=85 `469,448→426,098 B`（−7.6%~9.2%），
所有 deep 档同降；15 个设定相对 c8d4e26 独立复核 `max|Δloss| = 0.0`
（墙钟均值比 `0.954`，略慢约 5%，不宣称提速；`assoc_count_dtype` /
`ASSOC_COUNT_DTYPE` 守护，最大计数短流 427、65k 评测 13142）。
同轮探测了最后一大块状态 `ridge`（默认档 V=65 占 46.7%）：`Pinv` 数学上
对称，但 float64 下不严格对称（`max asym 2.2e-16`），上三角压缩重建
必然破坏逐位等价 → **否决登记**，这部分是真实快权重、不可白得。
双哈希 count-min、K=5 阶、稀疏表、跳过式上下文、换哈希底数、
多于两个浓度族、默认档浓度族、回退深度专家、自适应浓度、
行局部开放寻址定容表、ridge 上三角压缩、252 MB 槽数档、order=8 等被否决的改法与全部扫描读数登记在
`docs/EASY_RESERVOIR.md` 第九节与评测证据里（`--deep-arch-scan` 可逐位复现）。

权衡同样如实登记：默认档 V² 双射二阶槽让状态随 |V| 变化（V=65 时 0.306 MB，
V=85 时 0.426 MB），`fast` 档约 0.179 MB、`order2='off'` 约 0.170 MB 可按需
降本，代价是二阶能力下降；状态与 L 无关但**随 |V| 与槽数变化，不宣称与 |V|
无关**，字节级 V=256 时稀疏链表约 2.57 MB（`col` 为 uint8，V>256 直接报错）。随机语料 6.0473（与均匀差
0.025，属 sleeping expert 在噪声上下文的有界试错学费，16384 长流首窗之后
全等于 6.0224）；相对上一版有 3 个合成轴 <0.025 bit 的微幅波动与 −1.04 个
百分点准确率（解析容差 `4logK/256=0.0304`），换来真实文本的实质增益，
逐轴差值全部登记。常数遗憾界只在
`share=0, evidence='off'` 的纯 AA 组件上成立；文献 surprise 伤害 delta rule
的效应在本语料未复现。本模式仍是 **toy 机制层对照**，不是可用模型、不是
SOTA 声明，不外推到规模化。

## 便宜性：两个账本都便宜

| 账本 | EasyCore | 完整 Transformer (V=65) |
|---|---:|---:|
| 独立静态权重（fp64） | **79,360 B** | 82,440 B |
| 动态递推状态 | **6,529 B** | 随 L 增长 |
| 只读常量 | 1,312 B | — |
| 常驻合计 | **7,841 B** | 随 L |

- 真流式（逐 token、不缓存 logits）到 L=8192 净内存增量恒 0 KB，
  wall 严格线性；L=4096 实测 **222.64 ms vs TF 3497.13 ms（15.71×）**；
- FFT 训练形式 L=4096 为 168.54 ms（**20.75×**），净内存比旧配置省 20.2%；
- TF 净 RSS 二次拟合 R²=0.999989，实测坐实 O(L²)；墙钟交叉点 L≈512。

## 全轴判定（18 seeds，84 配对）

| 项 | 结果 |
|---|---|
| 72 实质轴 | **71 赢 1 平 0 输** |
| 12 负控轴 | **12 平(负控)**，0 输 |
| Holm / Bonferroni | 71/72 / 70/72 |
| 质量轴 36 | 35 赢 1 平 0 输 |
| 检索轴 36 | 36 赢 0 平 0 输 |
| 安慰剂（主臂换成 TF） | 22 赢 / 47 平 / 3 输 ⇒ 不是框架偏爱 |
| `FULL_WIN` | **False**（仍差 1 轴） |
| **0 输（用户原定口径）** | **True** |

唯一剩下的平是 `V256_vs_tf/纯 bpc`（Δ −0.00966 CI[−0.02720,+0.01027]）；
6 组零参数杠杆 × 6 seeds 扫描全部失败（三组还翻正），
归因于缩 FFN 到 d64 的容量定价与该轴的 seed 方差，非调参可消。
`V1024_vs_tf/纯 bpc` 在 6→18 seeds 后从「平」坐实为「赢」
（Δ −0.04485 CI[−0.07981,−0.00843]）。

## 原本 SGC 特性核验（在最终便宜配置上）

12/12 PASS：阻尼振荡基字典、analytic_l2、二阶 IIR 系数恒等式、
FFT 谱卷积训练形式与双形式等价、O(1) 状态与 L/|V| 无关、
无位置表/无 max_len、严格因果、purity 等价、
content_gate/local/out_proj/残差齐全、
时不变字典读出（无外层 qgate，更贴近 `sgc.py` 本体）、
实际便宜双账本、gradcheck。

**明确 NOT_VERIFIED**（沙盒无 torch/GPU、未跑源仓库代码级断言）：

- 16-op 契约 `backend_contract.py`
- `csrc/sc_ref_backend.c` fp32 CPU 参考后端
- PyTorch 实现充当冻结数值 oracle
- torch.compile / CUDA Graph / bf16 / TF32 / Adafactor
- 源仓库的 `purity.py` / `SimplCoreConfig.validate()`（源仓库类名，仅作引用；本仓库做了等价源码静态扫描）
- campaign 硬停闸门 / 显存账本 / 1B×24h

## 免预训练模式（opt-in，ICSP-FREE）

**新增的独立开关，不改动上述任何既有实现、判定或结论。** 把「无需预训练即可工作」
落在 EasyCore 自身已有的三件原生东西上：冻结的阻尼振荡基谱态（与 `verify.stream`
同式 IIR）、自研选择性寻址器 `Z(J,H)` 的 O(1) 定容表、以及冻结词表转置的零参数
解码 `√D·(F/‖F‖)@Eᵀ`；再叠加解析互补门 `c = α(1−α)`
（`α = 1−exp(−KL(p‖U))`），得到 `logits = c·spec + Jeffreys 因果计数先验`。

零梯度、零权重优化、零下游拟合、零上游训练、不加载 checkpoint；权重由架构内
确定性 PRNG 展开，种子固定为架构常数（每任务预付 0 bit）。**能力来自上下文自带的
统计，不是权重学会的**：结构化 bigram 合成语料上 3/3 seed 优于均匀基线
（bpc 5.6862~5.7947 vs 6.0224），in-context 示例注入后 5.8771 → 5.6688；
随机语料上则退化到 6.1821（负结果已登记，不删不藏），与「信息源擦除则回到
chance」一致。

```bash
python -m easycore --verify          # 既有 9 项，不受影响
python -m easycore --verify-icsp     # 新增 10 项 + 负结果登记，ALL_PASS=True
```

新增文件：`easycore/icsp_free.py`、`easycore/verify_icsp.py`、
`docs/ICSP_FREE_PRETRAIN.md`、`evidence/icsp_free_pretrain.json`；
`easycore/__main__.py` 只增加 `--verify-icsp` 分支。
实测读数：流式 ↔ 整窗矩阵对偶 max|logits|=8.88e−16、状态恒 13,312 B
（L=64..1024、V=65/96）、门恒等式误差 0、纯度扫描 0 命中、严格因果前缀差 0。

口径与本仓库「实验阶段定位」完全一致：toy 机制层对照，不是可用模型、不是
SOTA 声明；不宣称规模化质量、不宣称超过官方 Mamba；与 18-seed 全轴判定是
两台各自成立的口径，不互相冲抵、不挑一张报。详见 `docs/ICSP_FREE_PRETRAIN.md`。

## 目录结构

```
easycore/        自包含实现与验证入口（只依赖 NumPy）
  core_sgc_lm*.py      谱卷积 mixer / 时不变读出 / 选择性寻址器各版
  core_forever*.py     基础算子（RMSNorm / CE / shift / 绑定梯度）
  verify.py            独立机制验证
  __main__.py          CLI
harness/         会话内实验 harness 存档（依赖外部数据底座，见 harness/README.md）
docs/            历轮实测报告（含负结果链）
evidence/        判定 JSON、校正、便宜性账本、流式对偶数据
contracts/       契约文档（CONTRACT*.md）
```

`docs/` 与 `evidence/` 中的数字是**会话内实测记录**，不是动态生成的产物；
`harness/` 脚本用于复现这些记录，依赖原始会话的数据底座，
不承诺在任意 clone 环境中开箱即跑。`easycore/` 包本身完全自包含。

## 引用与许可

MITNC-1.0 (MIT + NO CLAUDE License, `LicenseRef-MITNC-1.0`), 见 LICENSE; 源码可用、非 OSI 开源。机制描述来源：

```
kino-koki/SimplCore（历史标签 Apache-2.0；当前许可见其仓库内 LICENSE）
  simplcore/core/arch/sgc.py + docs/SGC_CORE.md
```

源仓库 README 引文、源仓库类名与源仓库文件路径中的原名**保留不改**，
以保证引用不失真（仅出现于引用块、NOT_VERIFIED 说明与本节来源标注）；
本仓库自身的品牌、包名、模块注释自称、类名、文档标题一律为
EasyCore / easycore。替换规则与保护列表记录于 `tools/build_easycore.py`（依赖会话工作区，clone 环境无需运行）。

## 接续计数攻坚（opt-in，KN-CONT）

> 增量模式，不改既有架构、判定与任何档的缺省行为。详见
> `docs/KN_CONTINUATION.md` 与 `docs/KN_CONTINUATION_FRONTIER.md`，
> 判定数据 `evidence/kn_continuation.json`。

把分层回退的最低阶 unigram 分布从 token 频次换成 **Kneser-Ney 式接续计数**
`N1+(•,t) = |{prev : Zval[prev,t] > 0}|`（Jeffreys 0.5 平滑），直接从架构既有
精确一阶表即时扫列非零数得到：**零新增常驻状态、零梯度、零 checkpoint、
零拟合超参、K 与 log K 遗憾界不变、槽数/阶数/浓度不动**，严格 prequential 不变。
唯一代价是每步多一次 `(V,V)` 列非零统计，墙钟约 +8%。

```python
Easy(kn_back='on')                                  # 最便宜档
Easy(deep='wide', kn_back='on', kn_backoff='on')    # 状态-能力前沿甜点
```

真实文本（2 档 × 4 设定）**8/8 全赢**，bpc 降 `0.0100~0.0304`；
全档前沿（5 档 × 2 语料）**20/20 全赢**，状态逐点相同。
开启态强制注入后 `--verify-easy` **36/36 PASS**（含 `aa_regret_bound`、
`no_gradient`、`prequential_causal`、`max_capability_frontier`），理论能力轴不退化。
**前沿收获**：`wide`+接续以约 3.6MB 逼近原 `max` 档 15.1MB 的质量
（16k 差 `0.0059/0.0104` bit、65k 差 `0.0267/0.0292` bit），状态省 76%。

对照开关 `kn_discount` / `kn_cache` 为已否决方案，仅保留作负结果登记，默认关闭。
口径红线与本仓库「实验阶段定位」一致：toy 机制层对照，不宣称规模化质量、
不宣称超越任何预训练模型；与 18-seed 全轴判定、ICSP-FREE 10 断言、
36 条 `--verify-easy` 断言是各自成立的口径，不互相冲抵、不挑一张报。

## 稀疏节点池解析压缩（opt-in，CAP-MULT）

> 增量模式，默认 `cap_mult=KLOCAL=4` 与既有档逐位不变。详见
> `docs/KN_CAP_MULT.md`，判定数据 `evidence/kn_cap_mult.json`，
> 复现 `python -m easycore --verify-cap`。

`SparseCnt` 节点池原为 `C = KLOCAL·S = 4S`，实测 65k 长流最大仅用到
`nnz/C = 0.0478~0.1893`，严重过分配；而精确链表只要 `C ≥ nnz` 就与更大池
**逐步逐位等价**，触顶即 `OverflowError`（fail-loud，不静默劣化）。
把 deep 哈希表的池压到 `C = S`（`cap_mult=1`）：

| 档 | cap=4 | cap=1 | 省 |
|---|---:|---:|---:|
| `on` | 2.000 MB | **0.968 MB** | 52% |
| `wide` | 3.573 MB | **1.509 MB** | 58% |
| `max` | 15.108 MB | **5.474 MB** | 64% |

合成 12 对 + 真实文本 6 对 + 16k/65k 长流 `max|Δloss| = 0.00e+00`；
K、遗憾界、槽数/阶数/浓度、因果性、零训练纯度全不动；65k 最大
`nnz/C = 0.7570` 未触顶。

**与接续计数叠加后的联合前沿**：

| 配置 | 状态 | 英文 16k | Python 16k | 英文 65k | Python 65k |
|---|---:|---:|---:|---:|---:|
| 原 `max` | 15.11MB | 2.5547 | 2.4321 | 2.2699 | 1.7583 |
| `max`+KN+cap1 | **5.47MB** | **2.5243** | **2.4163** | **2.2515** | **1.7482** |
| `wide`+KN+cap1 | **1.36MB** | 2.5606 | 2.4425 | 2.2966 | 1.7875 |
| `on`+KN+cap1 | **0.82MB** | 2.5851 | 2.4638 | 2.3401 | 1.8208 |

即 `max`+KN+cap1 **全面优于原 `max` 且省 64% 状态**；`wide`+KN+cap1
以 **1.36MB（省 91%）** 逼近原 15.11MB 档质量（16k 差 `0.0059/0.0104` bit）。

```python
Easy(deep='max',  cap_mult=1, kn_back='on', kn_backoff='on')  # 能力最优
Easy(deep='wide', cap_mult=1, kn_back='on', kn_backoff='on')  # 前沿甜点
```

`--verify-cap` **6/6 PASS**（逐位等价、未触顶、解析账本、纯度、KN 联合增益）；
`--verify-easy` 默认 off **36/36 PASS**。**如实登记**：`cap_mult_mem2=1`
在饱和合成语料触顶（`n=4225 C=4225`）故否决、mem2 保持 `KLOCAL=4`；
开启态 36 断言中 5 条写死基线解析状态值的历史账本守护不适用，
核心能力/理论 31 条全过，故另设 `--verify-cap` 专验 opt-in 口径。
口径红线同前：toy 机制层对照，不宣称规模化质量、不宣称超越任何预训练模型。

**与同期 `ultra` 档（order=6）合并后复验**：`cap_mult` 与新阶数/`ctx` 正交，
`--verify-cap` 6/6、`--verify-easy` 37/37（含 `ultra_capability_frontier`）全过；
`ultra` 档 126.26MB → **43.68MB（省 65%）** 且 `max|Δloss| = 0.00e+00`，
`ultra`+KN+cap1 在 16k 两语料达 `2.4873/2.3668`。

## 窄索引位宽白得（opt-in，NARROW-IDX）

> 增量模式，默认 `narrow_idx='off'` 与既有档逐位不变。详见
> `docs/KN_NARROW_IDX.md`，判定数据 `evidence/kn_narrow_idx.json`，
> 复现 `python -m easycore --verify-cap`（8 条断言）。

`SparseCnt` 的 `nxt`/`head` 原为 `int32`（4B）指针，在 `on`+cap1 档占状态
**40.6%**。节点编号只需覆盖 `0..C−1`，`C < 65535` 时可放 `uint16`，
链尾哨兵取 `65535`（不占合法编号）；`narrow_idx='on'` 时每张表
**per-table auto** 选位宽，大表自动退回 int32，触顶仍 fail-loud。

| 档（cap1, V=85） | int32 | narrow | 省 |
|---|---:|---:|---:|
| `default` | 426,098 | **353,848** | **17.0%** |
| `on` | 968,210 | **699,352** | **27.8%** |
| `wide` | 1,508,882 | **1,305,560** | 13.5% |
| `max` | 5,473,826 | **5,401,576** | 1.3% |
| `ultra` | 43,681,370 | **43,609,120** | 0.2% |

合成 40 对 + 真实文本 16k 10 对 + 65k 长流 `max|Δloss| = 0.00e+00`；
`--verify-cap` **8/8**（新增 `narrow_idx_bitexact` / `narrow_idx_ledger`），
`--verify-easy` 默认 off **37/37**。与 KN、cap_mult、ultra 的 order=6/`ctx` 全正交。

**四轮叠加**：`max`+KN+cap1+narrow 以 **5.46MB** 四设定全面优于原 15.11MB `max`；
`on`+KN+cap1+narrow 仅 **0.76MB（省 95%）**，65k 长流仍 `2.3401/1.8208`。

```python
Easy(deep='max', cap_mult=1, narrow_idx='on',
     kn_back='on', kn_backoff='on')
Easy(deep='on',  cap_mult=1, narrow_idx='on',
     kn_back='on', kn_backoff='on')
```

**否决登记**：攻坚 G 把 `back` 的 `a0=V` 换成按槽 `N1+(slot)` 的解析回退浓度，
quick 扫描跨设定不一致（Python 单独 +0.0323，但与 KN 联合英文退化 0.0084 bit），
否决、不落地。口径红线同前。

## 每阶 N1+ 解析回退权重（opt-in，KN-W）

> 增量模式，默认 `kn_w='off'` 与既有档逐位不变。详见 `docs/KN_W.md`，
> 判定数据 `evidence/kn_w.json`，复现 `python -m easycore --verify-cap`（9 条断言）。

第十一轮曾否决 26 个「按槽**总计数** `n_k=z.sum()` 自适应浓度」候选；
本轮换用经典 KN 的自变量——**不同后继种类数** `N1+(slot)=count_nonzero(z)`，
从既有 O(V) 读出缓冲即时统计、零新增常驻状态。7 个纯解析候选中只有
恒正因子 `a <- a·(1+N1+(slot)/V)`（仅 k>=3 阶）跨设定一致为正：

- **12/12 全赢**（3 档 × 4 设定），Δ = `+0.0041 ~ +0.0076` bit，状态逐点相同
- 不依赖 KN（关掉 KN 仍 +0.0042/+0.0034）；合成轴 bigram/trigram/random 逐位相同，
  `repeat` 微幅 +0.0032 bit 在容差内
- `--verify-cap` **9/9**（新增 `kn_w_zero_state_gain`）；`--verify-easy` 默认 off **37/37**

**五轮叠加**：`max` 全开以 **5.40MB** 四设定全面优于原 15.11MB `max`；
`on` 全开仅 **0.70MB（省 95%）**，65k 长流仍 `2.3341/1.8167`。

```python
Easy(deep='max', cap_mult=1, narrow_idx='on',
     kn_back='on', kn_backoff='on', kn_w='on')
```

**否决登记**：`sat`/`sat2`/`sqrt`/`ratio`/`inv` 五式全部退化
（任何压低解析浓度的方向都退化，与第十一轮、`kn_discount` 结论一致）；
首轮"零地板"候选在空槽出 `0/0` NaN，定位为分母退化、改恒正因子后否决，
读数未写进任何结论。口径红线同前。

## P0：18-seed 全轴配对与 TOST 统计验证

> 复现 `python -m easycore --verify-stat`（3 seed 自检）/
> `python -m harness.stat_validation`（18 seed 全量，约 10 分钟/3 核）；
> 报告 `docs/STAT_VALIDATION.md`，判定数据 `evidence/stat_validation.json`。

预登记 18 个分块重排 seed × 4 类真实文本流（english_prose / python_code /
switch / interleave）× 2 档（on / max），**144 个配对**：A = cap1+narrow 基线，
B = A + `kn_back` + `kn_backoff` + `kn_w`，同步单循环、Δ = bpc_A − bpc_B。
配对 bootstrap 10000 次、符号检验、8 组 Holm 校正、TOST 等效界 0.001 bit。

**8/8 组全过**：平均 Δ `+0.03083 ~ +0.04576` bit，CI 下界全部 > 0.001 bit，
`18/0/0` 正/负/零无 seed 反转，Holm 后最大 p = `6.10e-05`，
TOST 全部拒绝"差异可忽略"，144 配对状态逐点相同。

**口径限制**：seed 波动来自语料分块构成（本架构无随机初始化）；分块重排
是新口径，Δ 明显大于原始连续四设定读数，两者**不可连线比较**，本轮只验证
增益在语料构成波动下稳健，不更新原四设定 bpc。开启态历史账本 31/37 缺口属 P4，
本轮未处理。toy 机制层对照，不宣称规模化质量、不宣称超越任何预训练模型。

## P1：接续计数每步复用（零状态逐位等价优化）

> 报告 `docs/P1_REUSE.md`，判定数据 `evidence/p1_reuse.json`，
> 复现 `python -m easycore --verify-cap`（10 条断言）。

同一 `predict` 内 `Zval` 不变（严格 prequential），但 `back` / `deep.base` /
`deep.steep` 各自重复扫一次 `(V,V)` 列非零；基线剖面测得每步
**18 次 `count_nonzero`**，其中全表扫描 6 次/步。改为在 `_components` 内
算一次 `_nc` 与 Jeffreys 低阶分布 `_p_low`，作为局部变量三处复用：
**零新增常驻状态、零近似、零拟合、K 与遗憾界不变**，质量 opt-in 全关时路径逐位不变。

- **逐位等价 16/16 组**（16k 三档×两语料×开/关 + 65k 长流四组），
  `max|Δloss| = 0.00e+00`，状态与 K 逐点相同
- `--verify-cap` **10/10**（新增 `p1_reuse_bitexact`，强制独立扫描对照 6 对逐位等价）、
  `--verify-easy` **37/37**、`--verify-stat` quick 自检全过
- 性能（`max` 档 8192 英文、3 次重复、双 predict 口径）：
  KN 墙钟代价 **+13.13% → +3.43%（降 74%）**，字符/秒 2354.0→2574.9，
  p50 0.410→0.381 ms、p99 0.608→0.476 ms，峰值 RSS 无实质变化

**如实登记**：未达路线图 +2% 目标；剩余代价是双 predict 下每步仍有 2 次
`(V,V)` 全表扫描。再压需跨 predict 派生缓存与失效逻辑，本质等价于已否决的
`kn_cache` 增量维护路径（写路径维护开销 > 扫描节省），按路线图停止、不重做旧路。
本轮 +13.13% 与历史报告"约 +8%"是不同档位/流长口径，不可连线比较。

## P5：N1+ 回退权重的低阶作用域（能力轴，零状态）

> 报告 `docs/P5_LOW_ORDER.md`，判定数据 `evidence/p5_low_order.json`，
> 复现 `python -m easycore --verify-cap`（11 条断言）。

第五轮的 `kn_w` 只对 k≥3 哈希阶生效（保守切分）；k=1 精确 V 槽与
k=2 精确 V² 槽本就用同一个 `N1+(slot)` 统计量，只是未启用。
`kn_w_low='on'` 把**同一条解析式**扩展到这两个低阶槽：
**无新公式、无新系数、零新增常驻状态、K 与遗憾界不变**，
沿用 P1 每步复用口径（不新增全表扫描）。

- **18-seed 预登记判据全过**（与 P0 同分块重排口径，144 配对）：
  8/8 组平均 Δ `+0.00229~+0.00848` bit，CI 下界均 > 0.001 bit 预注册界，
  `18/0/0` 无 seed 反转，Holm 最大 p = `6.10e-05`，TOST 全部拒绝可忽略，
  状态逐点相同
- **原始连续四设定 12/12 全赢**（2 语料 × 16k/65k × 3 档），
  Δ `+0.0035~+0.0095` bit，状态逐点相同；8192 分窗不差于基线
- 不依赖 KN 接续（关掉仍 +0.0120/+0.0110）；合成轴 bigram/trigram/random
  逐位相同，`repeat` 微幅 +0.0013 在容差内
- `--verify-cap` **11/11**（新增 `kn_w_low_zero_state_gain`）、
  `--verify-easy` 默认 off **37/37**、`--verify-stat` quick 全过

**六轮叠加**：`max` 全开仍 **5.40MB**，四设定 `2.5143/2.4063/2.2393/1.7392`
（相对原 15.11MB 档各低 `0.0191~0.0404` bit）；`on` 全开 **0.70MB**，
65k 长流 `2.3281/1.8114`。

```python
Easy(deep='max', cap_mult=1, narrow_idx='on',
     kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')
```

**否决登记（P5 两周期用满，停止）**：二阶接续分布 `low2` 全部退化
−0.0020~−0.0164；两阶等权混合 `mix` 无增益；`prior`/`prior2` 恰好 0
（该臂聚合权重为 0）；`w1`/`w2` 单独档只作诊断。否决方案未落地，
不再扫浓度公式或二阶接续变体。口径红线同前。

**与同期 `apex` 档（order=7）合并后复验**：rebase 无冲突，
`--verify-cap` 11/11、`--verify-easy` 38/38（含 `apex_capability_frontier`）、
`--verify-stat` quick 全过；实验版与落地版四组逐位一致。

## P2：最小结构能力探针（能力轴的失败边界）

> 报告 `docs/P2_CAPABILITY_PROBE.md`，判定数据 `evidence/capability_probe.json`；
> 复现 `python -m harness.capability_probe` / `--shielded`，
> 自检 `python -m easycore --verify-probe`。

固定格式 `<payload> # <query> ? <ANSWER>`，8 个可精确判定任务
（长距回忆、反转、奇偶、计数、回文、重排、嵌套括号、加法），
每任务 320 样本 = 160 短 payload + 160 长 payload，一条连续流
**严格 prequential 在线适应**（无任务训练/监督微调/提示工程），
只测答案位置的 `acc_full` / `acc_choices` / `nll_choices`，
Wilson CI + 单侧二项检验 + 8 任务 Holm 校正；
对照 uniform、在线 trigram 回退、`easy_base`、`easy_full`。

**先抓假象**：未屏障时 `count`/`palindrome`/`bracket`/`add` 四任务显著高于随机，
但**全是格式捷径**——只看 `?` 前 c 字符的查表护栏给出
`bracket` c3=**0.997**（easy 0.988）、`add` c4=**0.775**（easy_full 0.381）、
`palindrome` c4=0.731（easy 0.588）。`bracket` 0.988 不是括号栈推理。

**抗泄漏变体**（`?` 前插 3~6 随机符号）后局部上限全部回到随机地板，
`easy_full` 也回到地板：

| 任务 | 未屏障 | 屏障后 | 随机地板 |
|---|---:|---:|---:|
| bracket | 0.988 | **0.519** | 0.500 |
| palindrome | 0.588 | 0.500 | 0.500 |
| add | 0.381 | 0.100 | 0.100 |
| anagram | 0.444 | 0.500 | 0.500 |
| parity | 0.516 | 0.450 | 0.500 |

Holm 校正后仅 `count` 仍显著（0.309），但 **ngram 基线同样显著**、
局部 c1=0.388 高于它 → 弱统计线索，非计数能力。
`copy_last` Holm 后不显著且 nll 5.156 ≈ 解析地板 5.170；
`reverse_last`/`copy_last`/`add` 的 nll 均不低于均匀地板。

**能力轴直接回答**：屏障版 `easy_full` vs `easy_base` 的 Δacc 在 **±0.019** 内，
六轮质量 opt-in **没有转化为结构能力**。命中路线图两条预设失败信号
（记忆表高分、指标受提示格式主导），属声明校准而非路线失败。

如实登记：`leak_audit(shielded=True)` 首版未透传 shielded 导致局部上限显示
未屏障值，已定位修正并重跑，前后读数都在证据里，未用错误值下结论。
未做在线 SGD 小 LSTM/SSM 对照（违反无梯度红线）；与 from-scratch 监督训练
口径不可直接比较。**能力轴在"解析白得"路径上已触顶**；若需结构推理能力，
应转向预训练表示、可学习层次结构、外部记忆/检索或任务监督。口径红线同前。

## P3：V≤256 生产边界审计（只审计，不扩规模）

> 报告 `docs/P3_BOUNDARY_AUDIT.md`，判定数据 `evidence/boundary_audit.json`；
> 复现 `python -m harness.boundary_audit`，自检 `python -m easycore --verify-boundary`。

**发现一条判据与实现不符**：路线图 P3 期待「V=257 与 65536 计数均 fail-loud」，
实测 65536 计数是 **`SILENT_SATURATION`**（`min(val+w,65535)`，不抛错、不回绕）。
代码里的 `UINT16_NO_SATURATION` 断言守护的是「已测流长上最大观测未触 cap」，
**不是**「触达时报错」——两者分开记账，不包装成 fail-loud。

- **V=257**：`default`/`on`/`max` 三档均 `ValueError` fail-loud ✓
- **饱和可达性**：65k 长流最大计数 1588（英文）/ **13142**（Python，占 cap 20.05%），
  线性外推约 **32.7 万 token** 触达 65535 → **可达的静默风险，非纯理论**
- **哨兵**：`C<65535` 才用 uint16（`END=65535`），合法编号 ≤65534 无冲突；
  大表自动退回 int32
- **状态分解**：V=256 总 2,914,232 B，其中 mem2 的 V² 槽 2,099,208 B（**72%**）
- **时延**：V=256 吞吐 2074.3 字符/秒（相对 V=65 降 25.6%），p99 0.650 ms
- **hash 冲突**：冲突率 **6.86%~8.18%**，最大每槽 3~4 个不同上下文，无自适应
  （既有红线的首份定量读数）
- **32k BPE** 只给解析外推口径（V² 槽上界 1.07e9），**不启动全量实验**

**fail-loud 仅覆盖两处**：V>256 的 `ValueError`、节点池 `OverflowError`。
uint16 计数饱和、AssocMemory.Zval 的隐式 V 约束、hash 冲突均不 fail-loud。
本轮**不改主实现**（避免破坏逐位等价），建议部署侧加饱和余量监测；
若要改成触达即抛错，属新研究项目。5 条自动判据全过，
`--verify-cap` 11/11、`--verify-easy` 38/38 不变。口径红线同前。

## P4：开启态账本缺口 —— 38×2 参数化断言矩阵

> 报告 `docs/P4_LEDGER_MATRIX.md`，判定数据 `evidence/ledger_matrix.json`；
> 复现 `python -m harness.ledger_matrix`（全量约 5 分钟），
> 自检 `python -m easycore --verify-matrix`（只跑替代表达）。

**先纠偏**：历史登记的「开启态 31/37、5 条 FAIL」已过期。实测
`default` **38/38**、`optin` **29/38**，共 **9 条 FAIL**
（后续并入 `ultra`/`apex` 断言使总数增至 38）。

| 分类 | 条数 | 说明 |
|---|---:|---|
| `INVARIANT` | **29** | 配置无关不变量，开启态逐条全过，**无真回归** |
| `HARDCODED_LEDGER` | 8 | 写死 cap=4/int32 解析账本常数或状态区间 → 不适用 |
| `THRESHOLD_BASELINE` | 1 | `apex` 的 `min(gains)>=0.015` 因 ultra 对照被注入而缩到 0.0066/0.0069 |

**参数化替代表达**：不改 `verify_easy.py` 主实现（默认轴 38/38 逐位不变），
给出从架构常数 + 轴参数正向解析的 `SparseCnt` / `DeepBackoff` / `Easy`
状态账本公式，并复制 apex 档 `setdefault` 联合默认规则。
对 9 条断言各建替代表达，两轴 deep/总状态/mem2 账本 **9/9 × 2 全过**；
apex 档两轴 `state_bytes` 同为 179137624 B、四项配置完全相同，
证明阈值失效来自对照组口径而非能力退化。

**如实登记**：不恢复 `min(gains)>=0.015` 原声明（开启态不适用）；
若要让开启态直接报 38/38，属改主实现的独立工作。
六条自动判据全过，`--verify-easy` 38/38、`--verify-cap` 11/11 不变。
**路线图 P0–P5 至此全部执行完毕。** 口径红线同前。

## 收口：总账与全入口复核

> 总账 `docs/攻坚总账.md`，收口证据 `evidence/final_check.json`，
> 一键复现 `python -m harness.final_check`（约 10 分钟）。

`python -m harness.final_check` 把全部验证入口与已落盘全量证据汇总为一份
可复核账本，**10/10 判据全过**：`--verify-easy` 38/38、`--verify-cap` 11/11、
`--verify-stat` quick、能力探针全量 + shielded、边界审计、参数化替代表达，
以及 P0/P5 的 144 配对 18-seed 证据、P4 矩阵、P1 逐位等价与提速的一致性核对。

18-seed 全量 stat / p5 与 38×2 全量 matrix 沿用本会话已提交证据、未重复消耗；
P4 之后未改动 `easycore/easy_adapt.py` 数值路径。

总账结论：真正的质量增益只有 KN 接续、`kn_w`、`kn_w_low` 三处，其余均为
解析压缩的逐位等价白得；能力轴在解析白得路径上触顶，`uint16` 静默饱和是
可达风险。口径红线不变：toy 机制层对照，不宣称规模化质量、
不宣称超越任何预训练模型。

## 它开口了：免预训练模型的第一次说话（feat/easy-speaks）

> 成品与完整报告见 `speak/README.md`；复现 `cd speak && python talk.py`。

给上文 `the namespace for a`，模型从自己的 `predict()` 分布自回归说出：

> **function or class definition within that**

此前所有轮次只测打分（bpc）与结构任务准确率，**从没有 decode 路径**；
本分支接上词级 V=256 的 prequential 学习 + 只经 `predict()` 的解码
（屏蔽 unk、标点限流、n-gram 禁重复、句末偏好、best-of-N 重排），
状态 7.62MB、CPU 启动约 14 秒，无梯度/无优化器/无 checkpoint/无预训练语料。

**32 组判据矩阵 PASS**：G1 成句 1.000、G2 可辨认 1.000、G3 非复读 0.875、
G4 连贯 0.656、ALL 0.562；生成串 held-out 3-gram 命中 0.3628 vs
unigram 基线 0.1741（2.08×），bootstrap CI 下界 0.2583 > 基线。
重排集与评估集完全隔离，零外部 LLM、零硬编码输出句。

口径红线：证明的是「能稳定说出连贯英文短句」，**不推翻** P2
「结构推理能力在解析白得路径上触顶」；toy 机制层系统，
不宣称规模化质量、不宣称超越任何预训练模型。

## 颠覆性证据：为什么无需预训练也能学会说话（speak/disruptive/）

> 完整报告 `speak/disruptive/颠覆性证据_免预训练学会说话.md`；
> 复现 `cd speak/disruptive && python evidence_pack.py --all`。

**E1 学习即推理**：流式闭式更新 == 整窗批量闭式解，
`max|ΔW|=7.83e-14`、`max|Δpredict|=8.88e-16`，逐位等价。
预训练要做的事被折叠进推理流的 O(1) 充分统计量递归，阶段冗余。

**E2 因果消融**：在线 0.4556 / 冻结 0.0556 / 空白 0.1480 held-out 3-gram 命中，
在线 = 冻结的 8.19×、unigram 的 3.16×；能力来自流上在线写入，非架构预藏。

**E3 从 0 到说话**：单一状态无切换点，bpc 5.1861→4.4794 单调下降、
命中率 0.1692→0.4005 单调上升。

**E4 正面较量**：公平在线口径 3.4251 bpc vs 离线全量拟合 oracle 4.5284，
好 1.1033 bit 且状态小 19.4×（7.62MB vs 147.5MB）。冻结口径 A 明确登记并
排除（该架构无冻结部署模态，是 E1 的行为学佐证，非有效对照）。

**E5 颠覆性能力**：分布切换零样本适应，不重置/不重训/不调参/无梯度，
在线 bpc 改善 +0.8251 bit，离线 oracle 反而恶化 −1.8619 bit。

口径红线：离线 oracle 是同词表 5 阶插值回退 n-gram，不是 Transformer/Mamba
级预训练模型；不推翻 P2 结构推理结论；不宣称规模化质量或超越预训练模型。

## 更强大：零 unk 字节表示 + 同尺子 72% 跃升（speak/power_up/）

> 报告 `speak/power_up/变强报告.md`；复现
> `cd speak/power_up && python power_judge.py --compare && python axes.py`。
> 验收口径开工前冻结于 `FREEZE.md`，**全程未改判据一字**。

诊断：before 有 18.37% 训练词是 `<unk>`，靠"屏蔽 unk 采样"回避。
方案：token 换成 UTF-8 字节（V=104 << uint8 硬边界），零 unk、100% 可表达，
`Easy` 架构一行未改（E1 闭式等价性与全部理论断言原样成立）。
按词切分出 train/held 原始文本后再编码，**源头上切断训练/评估泄漏**，
隔离检查通过；所有数字为隔离后重跑。

同一把尺子（原 32 组 G1–G6、同 `talk.judge_one` 函数、同阈值、同基线）：

| 指标 | before | after |
|---|---:|---:|
| ALL | 0.562 | **0.969** |
| G3 非复读 | 0.875 | **1.000** |
| G4 连贯 | 0.656 | **1.000** |
| mean hit3 | 0.3628 | **0.6221** |
| mean_words | 7.8 | **13.1** |
| 状态 | 7.62MB | **5.51MB** (−27.7%) |

hit3 / unigram 基线 = 4.32×（before 2.08×），bootstrap CI [0.5704, 0.6781]，
32/32 高于基线，符号检验 p=2.33e-10。
附加强度轴：英文 held-out 1.8601 bpc、Python 新语料 2.3046（均匀 6.7004）；
长生成 382~397 词。

如实登记：长生成轴按冻结口径（要求 unk=0）**未过 0.0**，因词表尺子与
字节表示不匹配，未改口径、未包装；boot 由 14s 增至 62.5s（流更长）。
trie 约束方案（ALL 0.594 / hit3 0.2589）**否决**。
字节级会造新词，可读性不如 before 干净，但局部统计结构显著更贴近真实英文。

不推翻 E4/E5 颠覆性证据与 P2 结构推理结论；toy 机制层系统，
不宣称规模化质量或超越预训练模型。

## 第二轮变强：长生成打通 + 质量 15% + boot 4.3× 加速（speak/power_up2/）

> 报告 `speak/power_up2/第二轮变强报告.md`；复现
> `cd speak/power_up2 && python final_tune.py`。
> 口径冻结于 `FREEZE2.md`，**主判据一字未改**（同 32 组、同函数、同阈值、
> 同基线、同 eval3），训练/评估文本级隔离不变。

| 目标 | 上一轮 | 本轮 |
|---|---:|---:|
| 长生成轴（冻结形态口径） | 0.0 | **0.833**（最长 199 词） |
| ALL / mean hit3 | 0.969 / 0.6221 | **0.969 / 0.7166**（+15.2%） |
| boot | 62.5s | **14.2s 便宜档**（4.3×） |

**T1**：定位到 `decode_trie` 缺 `stop_on_eos` 分离的实现 bug（5 词遇句号
就 break，长生成只跑到 11~29 词）；修后 6 trials 中 5 组 ≥100 词、unk=0、
标点连串≤2、无周期。如实登记：长串 held-out 3-gram 命中仅 0.0911，
**形态不崩坏达标但长程连贯仍不成立**，不宣称长文能力。

**T2**：候选池 6→12 使 hit3 0.6224→0.7162；加通用句末项 `w_end=0.08`
（不引用任何评估集）把 G1 推到 1.000、hit3 **0.7166**，
/unigram 基线 = **4.98×**，CI [0.6606, 0.7697]，32/32 高于基线，p=2.33e-10。

**T3**：50k 字节流 boot 14.2s，同尺子 32 组确认 ALL 0.969、
hit3 **0.6905**、G1=1.000、32/32 高于基线 —— 4.3× 加速只换 −0.0261 hit3
（相对质量档），且仍远高于上一轮。状态恒 5,505,544 B。
bpc 随流长 2.279→2.2263→2.0379 单调下降。

否决：训练流 4/5-gram 重排增强（ALL 反降）、内部重复罚（无变化）、
trie 作默认解码（ALL 0.594）。曾出现 ALL=1.000 的 n=6 配置因 hit3 仅
0.6159 未选为默认，读数仍保留。`Easy` 架构未动，E1/E4/E5 与 P2 结论不变；
toy 机制层系统，不宣称规模化质量或超越预训练模型。

## 第三轮：证据硬化 + ALL 1.000 + 长程连贯 5.8×（speak/power_up3/）

> 报告 `speak/power_up3/第三轮变强报告.md`；复现
> `cd speak/power_up3 && python round3b.py && python chain_scan.py`。
> 口径冻结于 `FREEZE3.md`，**主判据一字未改**。

**口径硬化**：发现上轮 `say()`/`scheme_B()` 重排直接用了 `eval3`
（held-out 3-gram），与判据 G4 同源 → 循环论证风险。本轮改为
`rank_on_train()` 只重排训练流 `rank3`，评估仍用 `eval3`/`held4`，
物理隔离。**硬化口径后主判据反而更好**，说明前几轮增益是真的。

| 轴 | 上轮 | 本轮 |
|---|---:|---:|
| ALL（同尺子 32 组） | 0.969 | **1.000** |
| mean hit3 | 0.7166 | **0.7325** |
| 长串 held-out 3-gram | 0.0911 | **0.5292**（5.8×） |
| 长串 held-out 4-gram | ~0.02~0.05 | **0.2624** |
| 状态 | 5.51MB | **5.51MB**（不变） |

**T2''**：一次 32×24 候选池，扫 `nc∈{12,16,24}` ×
`w_copy∈{0,0.1,0.3,0.6}`。最优 `nc=24/w_end=0.08/w_copy=0`
使 G1–G4 全部 1.000、ALL **1.000**、hit3 **0.7325**，
/unigram = 5.09×，CI [0.6677, 0.7950]，32/32 高于基线，p=2.33e-10。
`w_copy`（训练流 6-gram 复读罚）能把 G3 拉回 1.000 → 机制性发现。

**T1''**：分句续写（成句模式逐句生成、best-of-8 在训练流重排、
选中句 token 回放主状态、状态连续），把"长程连贯"这个上轮未解问题
从 0.0911 推到 **0.5292**（阈值 0.288），coherent 6/6，
hit4 0.2624，逐句 hit3 稳定 0.497~0.653，无周期循环。

**如实登记未过项**：T1 冻结形态口径 `unk=0` 仍 0.0（字节表示必然造词，
`w_unk` 四档读数逐位相同 → 类别错配，未放宽口径）；
T3' 便宜档 13.8s 可达 ALL=1.000 但 hit3 0.6123 < 上轮 0.6905，
是口径修正的诚实代价。trie 分句续写（0.0847）否决。

`Easy` 架构未动，E1/E4/E5 与 P2 结论不变；toy 机制层系统，
不宣称规模化质量或超越预训练模型。

## 第四轮：便宜档补齐、质量轴饱和定位、形态项取舍前沿（speak/power_up4/）

> 报告 `speak/power_up4/第四轮变强报告.md`；复现
> `cd speak/power_up4 && python round4.py && python fine_sweep.py && python s_fix.py`。
> 口径冻结于 `FREEZE4.md`，**主判据一字未改**。

| 目标 | 上轮 | 本轮 |
|---|---:|---:|
| 便宜档 ALL / hit3 | 1.000 / 0.6123 | **1.000 / 0.6916**（boot 13.7s，3 组配置达标） |
| 质量档 ALL / hit3 | 1.000 / 0.7325 | 1.000 / 0.7325（**饱和于 nc=24**） |
| T1 形态项 | shape 0.0（原因未量化） | 0.0 + **量化取舍前沿** |
| 状态不变性 | 未测 | 5,505,544 B 恒定，漂移 0.0005 bit |

**T3''**：50k 流 boot 13.7s 不变，候选池开到 64，扫 16 组配置。
`nc=56` 配 `w_copy>=0.5` 的 3 组满足 ALL=1.000 ∧ hit3 0.6916 ≥ 0.6905
∧ boot ≤15s；G1–G4 全 1.000、32/32 高于基线、CI [0.6233, 0.7573]。
另 `nc=48/wc=0` 得 hit3 **0.7145**（ALL 0.969），也超过 FREEZE3 便宜档口径。
口径硬化后的"诚实代价"完全补回，未改判据、未放回 eval3、未延长 boot。

**T2''' 饱和证据**：质量档 nc 24→32→48→64 时 hit3
0.7325→0.6794→0.6806→0.6607、ALL 1.000→0.969 单调退化；
与上轮 12→16→24 上升段拼成完整曲线。**再堆解码算力不会更强**。

**T1''' 取舍前沿**：`sentence_chain_hard` 逐句硬过滤词表内候选
（模型/判据/阈值未动）。合格句比例 0.250→0.729、mean unk 17.7→4.0，
但长串 hit3 0.2704→0.2030 全低于阈值 0.288；软重排基线是 0.5292。
即 `unk=0` 与长程连贯在字节表示下**不可兼得**，是结构性冲突而非未调好。
形态口径仍 0.0（6 trials 确认），**明说没过、未放宽口径**。

**S**：生成 16 句/158 词后状态恒 5,505,544 B，prequential held-out
bpc 2.1743→2.1748（漂移 0.0005），长串 hit3/hit4 0.4058/0.1982。
首版 `held_bpc_after=17.73` 定位为 E4-A 同类冻结打分类别错误，
已明确排除并留在证据里作反面登记。

否决：硬过滤作默认长生成路径、质量档 nc>24。`Easy` 架构未动，
E1/E4/E5 与 P2 结论不变；toy 机制层系统，不宣称规模化质量或超越预训练模型。

## 第五轮：机制轴、证据校准与长程延伸（speak/power_up5/）

> 报告 `speak/power_up5/第五轮变强报告.md`；复现
> `cd speak/power_up5 && python data_axis.py && python purity_axis.py`。
> 口径冻结于 `FREEZE5.md`，**主判据一字未改**，架构未动。

本轮**没有把数字推更高，而是把"强"的含义钉死**。

**核心发现（纯净轴，补充轴不替代主判据）**：严格审计后把旧"零泄漏"
声明精确化——无整体文本泄漏，但 held 1247 行中 295 行（23.66%）是语料
自身重复行，`eval3` 的 **53.56%**（2630/4910）在训练流词级 3-gram 中
出现过（旧检查器空行重合 bug 已修）。构造
`pure_eval3 = eval3 ∖ train3`（2280 个训练流从未见过的 held-out 3-gram），
在**完全相同的 32 组选中候选**上重算：

| 集合 | 基线 unigram | 模型 hit3 | 高于基线 |
|---|---:|---:|---:|
| 完整 eval3 | 0.1440 | **0.7325** | 32/32 |
| pure（未见 3-gram） | 0.0459 | **0.0000** | **0/32** |

即 `hit3` 全部来自训练流已见 3-gram，**衡量的是与真实文本局部统计的
吻合度，不是组合泛化**；与 P2 结构推理触顶结论互相印证，
不推翻 E1/E4/E5（闭式等价、在线优于离线 oracle、无训练终点适应仍成立）。

**数据轴负结果**：固定 nc=24 饱和点，只把独立 Python 源码比例
1/3→1→2→4，hit3 0.7325→0.6257→0.6290→**0.5181** 单调退化，
boot 60.5s→**216.2s**，bpc 2.0379→2.1243，0 组破饱和。
状态仅 5.505→5.523MB，共享 3-gram 恒为 2630（新数据不贡献命中），
故"加数据"= 稀释目标分布统计，与纯净轴、E5 完全自洽。

**长程延伸（正向）**：同一分句续写机制延到 24 句 / **186.7 词**，
hit3 0.4734 / hit4 0.2446，尾段逐句命中 0.6355 > 首段 0.5966，
连贯 6/6、无周期、状态恒定；证明上轮 0.5292 不是 10 句窗口偶然。

**便宜档构成未达目标**（target_met=0）：bpc 随英文占比下降
2.2743→2.7425 单调变差；上轮 0.6916 仍是最佳实践，不切换默认。
`unk=0` 形态项仍不可达（已量化为结构性冲突），本轮未重做、未放宽。

`Easy` 架构未动，E1/E4/E5 与 P2 结论不变；toy 机制层系统，
不宣称规模化质量或超越预训练模型。

## 第六轮：组合泛化的决定性判决（speak/power_up6/）

> 报告 `speak/power_up6/第六轮报告_组合泛化的决定性判决.md`；复现
> `cd speak/power_up6 && python generalize.py && python upper_bound.py`。
> 口径冻结于 `FREEZE6.md`，**主判据一字未改**，架构未动。

第五轮 `pure_hit3=0.0000` 可能是"重排用 rank3 把含未见组合的候选压掉"。
本轮把"生成不出来"与"生成了没被选中"拆开，构造**只引用训练流**的
`novelty = 1 - |grams3(c) ∩ train3| / |grams3(c)|` 做重排加分项
（不碰任何评估集信息），再用 held-out 的 `pure_eval3` 判定新组合是否真实。

**成因分解（32×24=768 候选）**：84 个（10.94%）含 pure 3-gram，
union 仅 58/2280（2.54%）；池子造出 3000 个训练流未见 3-gram，
其中只有 **58 个（1.93%）** 是真实英文结构。
另审计出 pure 集合自身 **36.49% 含 `<unk>`**（词表伪影），
给出 pure_clean=1448 对照，不把伪影当真实短语。

**组合泛化测试**：w_novel 0→2.0 使 novelty 0.0492→**0.9120**（18.5×）、
每句未见 3-gram 0.5→6.3，但 pure 命中**始终 ≤0.0107**，
新组合真实率 ≤3.12%，主判据 ALL 1.000→**0.188**、full 0.7325→0.0663 单调崩坏。
随机从池子挑（2000 次）得 0.0093，CI [0.0014, **0.0207**]
——**wn=1.0 的 0.0107 落在随机区间内**；所有配置都低于
unigram 基线 0.0459；oracle 上界（须偷看评估集，仅诊断）也仅 0.1014。

**结论**：重排不是瓶颈，瓶颈是候选池本身几乎不含真实未见结构。
`精确计数表 + 分层回退 + 专家聚合` 的支撑集天然 ⊆ 训练流 n-gram，
没有把已见片段组合成未见但语言合法片段的机制。
四条轴（扩池/加数据/换构成/新颖度重排）全部实测否定 → 要跨过去必须
换范式（层次化分布式表示、外部语义/检索结构或预训练表示），
与 P2 完全一致。`hit3` 只应读作"与训练流局部统计的吻合度"。

E1/E4/E5 仍成立但边界更精确（证明的是拟合当前分布）；
toy 机制层系统，不宣称组合泛化、规模化质量或超越预训练模型。
