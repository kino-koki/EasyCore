# EasyCore / Easy：免预训练强能力架构融合说明与实测

> 2026-12-28，纯 NumPy / 无 torch / 无 GPU，零离线预训练、零 checkpoint。
> 判定数据：`evidence/easy_reservoir.json`；复现：`python -m easycore --verify-easy`。
> 实现：`easycore/easy_adapt.py`；验证：`easycore/verify_easy.py`（22 条断言）。
> 本文件为第三轮迭代后的最终形态；前两轮的对照读数在「负结果与权衡」节如实登记。

## 一、为什么选这套架构

「无需预训练即可达到能力」这条路上，最成熟、理论最干净的范式是 **Reservoir Computing /
Echo State Network**：内部动力学给定后**冻结不训练**，只把状态做一次 Tikhonov
正则最小二乘（ridge）的**闭式读出**；echo state property 由谱半径/阻尼保证，并有
fading-memory 与逼近理论支撑（Jaeger 2001 / Maass 的 LSM 同期）。它把 RNN 的训练
问题换成一个凸的最小二乘，没有局部极小、没有 BPTT。

2026 年的统一视角进一步把线性时间序列层的循环状态解释为**一组 fast weights，在
测试时在线拟合「键→值」的上下文内回归**（MIRAS / MesaNet 精确解最小二乘 /
DeltaNet 与 Gated DeltaNet 的在线 SGD / softmax attention 的非参数解）。
同时，"梯度无关的两条测试时学习路线"——固定大小 Hebbian 联想记忆捕获 verbatim
复现、低秩 fast weights 重调读出做泛化——被证明**收益相加**；同篇还报告 surprise
门控让联想记忆生效、却会因误差项重复计数而伤害 delta rule。

EasyCore 恰好已经具备这套栈的骨架：SGC 的阻尼振荡基字典 + 二阶 IIR 就是
**解析构造、谱受控的 reservoir**，选择性寻址器 `Z(J,H)` 就是**固定 J 槽的定容
联想表**，冻结词表 `E` 就是零参解码头。Easy 补上「把状态读出来并在线学会」、
「把各读出臂聚合」与「表达高阶上下文」三件事，不改架构、不新增 mixer 名。

| 免预训练栈的支柱 | EasyCore 自身的对应物 | 融合方式 |
|---|---|---|
| 冻结 reservoir + echo state property | `core_sgc_lm6` 的 `init_grid` / `psi_constants` / `coef` + 二阶 IIR | 原算子逐行复用，权重由架构内确定性 PRNG 展开后冻结；阻尼系数天然满足 fading memory |
| 闭式 ridge 读出 / 精确最小二乘快权重 | `OnlineRidge`（矩阵求逆引理的 RLS） | 推理流上的**精确递归岭回归**，与整窗闭式解逐位等价；无梯度、无优化器 |
| NG-RC 时间延迟 + 多项式特征 | `E[prev] ⊙ E[prev2]` 二阶延迟交互 | 拼进读出向量，使**线性**闭式读出能表达高阶交互，无需堆叠/训练非线性层 |
| 固定大小联想记忆 | 自研选择性寻址器 `Z(J,H)`（定容表 + 确定性地址映射） | 一阶 `Zkey(J,D)` / `Zval(J,V)`；二阶同形态扩到 **J² 槽**，槽号为 `(addr(prev2),addr(prev))` 的确定性双射 |
| 梯度无关两条腿叠加 | 六专家预测聚合 + 双证据上下文门 | 见下节 |
| SGC 原生零参解码 + 计数先验 + 均匀兜底 | `sqrt(D)·(F/‖F‖)@Eᵀ`、Jeffreys 平滑计数、`−log V` | 作为专家与上下文无关的安全兜底 |

## 二、预测层：1-mixable 专家聚合 + 双证据上下文门

第一轮用解析可学度门（`c=α(1−α)`，α 由条件 KL 幅度给出），有两个结构性缺陷：
随机语料上有限样本噪声把 KL 撑大 → 门误开（`6.58` 比均匀 `6.02` 还差）；
全局累积损失无法表达「局部该信谁」→ 短演示里联想记忆整体吃亏、查询位置
却可信时权重已被锁死。最终形态是三层：

1. **基础聚合（有理论保证）**：六条读出臂（闭式快权重 / 一阶联想记忆 /
   二阶联想记忆 / SGC 零参解码 / 计数先验 / 均匀兜底）作为专家，按对数损失的
   **1-mixability** 取 `η=1` 做概率混合（Vovk AA / Hedge）。`share=0,
   evidence='off'` 时严格满足**常数遗憾界** `L_mix − L_best ≤ log K`（K=6），
   实测两条 2048-token 流都是 `1.791759 = log 6`，恰好取等。
2. **上下文条件化**：`1/K` 的 **Fixed Share** 地板保证任何专家不被指数权重压到
   0；**specialist 槽级账本** `(J,K)` 按 Hopfield 槽归属分摊各专家的 prequential
   损失，让「每个记忆槽有自己的局部聚合器」。
3. **双证据上下文门**：结构证据（槽内后验相对均匀基线的精度提升，按 Hopfield
   归属加权）× 局部预测证据（局部聚合器给记忆专家的份额显著超过 `1/K`），
   后者按槽有效样本数做**经验贝叶斯收缩**——样本少时不否决结构证据（短演示），
   样本充足后噪声槽的否决权才生效。证据量 `ev` 完全由 `|V|`、槽内计数后验、
   架构锐度与专家数解析推出，**无自由常数、无标签、无验证集**。最后
   `w_mem = ev + (1−ev)·w_agg[mem]`，`ev=0` 时严格退化为纯聚合器。

三者组合是明确的工程权衡（实测见「负结果与权衡」）：把短演示的精确联想召回
从纯 AA 的 `9/24` 提到 `24/24`，代价是随机语料 `6.0246 → 6.0597`、bigram
`2.41 → 2.42` 量级的有界份额开销。三个解析组件都做成显式可关
（`share=0.0, evidence='off'`、`evidence='off'`、`gate='analytic'`），
便于组件级守护与复现，不藏在代码里。

## 三、高阶上下文：二阶表与 NG-RC 特征

第二轮在一阶 bigram 与联想绑定上已经不错，但**二阶马尔可夫语料退化到
`5.97 bpc`（均匀 `6.02`）**，而该语料的二阶条件熵仅 `1.35`；
重复语料的 verbatim 复现也只有 `1.40 bpc`。根因清楚：一阶表只做
`(prev → next)`，快权重的线性读出又无法表达 `(prev2, prev)` 的交互。

补法沿用同一架构形态，不引入梯度与新 mixer：

* **NG-RC 多项式特征**：读出向量拼入 `E[prev]/‖E‖ ⊙ E[prev2]/‖E‖`
  （D 维二阶延迟交互），`P = 3D + H + 1 = 105`。这是 Next-Generation
  Reservoir Computing 的标准"时间延迟 + 多项式 + ridge 读出"路线。
* **二阶定容表** `ContextMemory`：槽数 `J² = 4096`（由架构常数 `J=64`
  解析推出），槽号 `(addr(prev2) mod J)·J + (addr(prev) mod J)` 是双射；
  键为两个 token 方向的拼接（2D 维），值为下一 token 的计数。双射槽下
  Hopfield 权重 `exp(β·sim)` 在命中槽 `sim=1`、其余为 0，β→∞ 时退化为
  命中槽 one-hot，故用**单槽读出**作同一算子的确定性极限，复杂度 O(V)
  而非 O(J²·V)。仍严格因果、与 L 无关。
* 二阶表作为**第六个专家**接入聚合器，采信与否由 prequential 对数损失决定。

效果：重复语料 `1.4002 → 0.9636 bpc`，top-1 准确率 **0.9149**；二阶语料
1024 步 `5.9702 → 5.6621`。1024 步只能覆盖 4225 个二阶上下文的一小部分，
绝对数字仍高是**样本量**限制；16384 步长流实测分窗
`5.3429 → 4.5738 → 4.0587 → 3.5991 → 3.3973 → 3.0343 → 2.9121 → 2.7379`
单调收敛（理论熵 `1.3525`），证实能力随样本积累而非架构天花板。

## 四、与 SGC 的关系：保留机制，只改调用层

阻尼振荡基字典、二阶 IIR、content_gate、KLOCAL 短程因果卷积、feed 直连、
时不变字典读出、选择性寻址器 `Z(J,H)` 的定容表与确定性地址映射、冻结词表 `E`
—— **全部复用 `core_sgc_lm6` / `core_sgc_lm` / `core_forever12` 的原算子与
冻结权重**，幅值常数不改。`sgc_operator` 断言逐位比对 `Easy.res.absorb` 的谱特征
与既有 `icsp_free.step` 的 `F`，差值 `0.00e+00`，冻结参数字典完全相同。

结构性调整均在调用层，**递推算子一行未动**：

* **prequential 次序**：先用截至 `t−1` 的状态读出 `logits_t` 预测 `tok_t`，再把
  `tok_t` 吸收进谱态与在线读出头；消除当前 token 自信息泄漏。
* **token 可辨识特征**：读出补 `E[tok_{t−1}]/‖E‖`，并把它用作联想记忆的键
  （原先是 `u[:H]` 的 8 维片段）。随机高斯的 D 维单位向量两两近正交，
  键不再串槽。定容表形态、`_addr` 地址与 Hopfield 归一化读出原样保留。

## 五、极简用法（"使其 easy"）

```python
from easycore import Easy

m = Easy()                        # 零配置，preset='balanced'
for tok in seq:
    m.observe(tok)                # 吸收 + 在线闭式自适应（严格因果）
logits = m.predict()              # 下一 token 预测（log-概率）
r = m.score(seq)                  # prequential bpc / 准确率 / 状态账本
```

`preset` 三档只改解析常数与槽根数：`fast`（`j2_root=16`，0.475 MB）、
`balanced`（默认，`j2_root=64`，4.438 MB）、`strong`（更强岭正则）。
`Easy(V=..., forget=..., ridge=..., beta_hop=..., surprise=..., gate=...,
share=..., evidence=..., j2_root=..., order2=...)` 可逐项覆盖；
`order2='off'` 回到纯一阶（0.211 MB）。`reset()` / `diagnostics()` 提供
状态重置与架构诊断。

```bash
python -m easycore --verify-easy          # 22 条断言 + 负结果登记
python -m easycore --verify-easy --json   # 纯 JSON
python -m easycore --easy-demo            # 一行看 bpc / acc / 状态
```

## 六、它真正强在哪（实测，不是宣称）

全部为合成 token 流、零离线训练、纯 NumPy。V=65，均匀基线 `log2(65)=6.0224`。

| 指标 | Easy（最终） | 对照 |
|---|---:|---|
| 结构化 bigram `bpc`（3 seeds） | **2.4180 / 2.3605 / 2.5047** | 均匀 6.0224；既有零参解码 5.62~5.70；理论熵 1.356~1.376 |
| in-context 精确联想绑定 | **24/24** | 全词表 chance 0.015；目标 `mean log p = −1.463` vs `−4.174` |
| verbatim 复现（重复语料） | **0.9636 bpc / top-1 0.9149** | 一阶表 1.4002；chance 0.0154 |
| 二阶语料 16384 长流 | **5.3429 → 2.7379**（单调） | 二阶理论熵 1.3525；1024 步时 5.6621 |
| 长窗统计累积 | `4.2058 → 3.3867 → 2.0089 → 1.6760` | 状态恒 4,437,600 B 不变 |
| 2048-token 最佳 256 窗 | **1.6102 bpc** | 理论下界 1.3567，差 0.2535 |
| 上下文示例注入 | `3.3302 → 2.0304` | 权重不变，纯上下文增益 |
| 分布漂移下完整融合 | `3.4837` | 最佳单臂 `3.5368` |
| 纯 AA 组件遗憾 | `1.791759 = log 6` | 常数遗憾界取等（两类语料、T=2048） |

## 七、22 条可运行断言

| 断言 | 读数 |
|---|---|
| `sgc_operator` | 谱态与既有冻结 SGC 逐位同式 `0.00e+00`，冻结参数字典相同 |
| `rls_identity` | 流式 RLS ≡ 整窗闭式岭回归，`max|ΔW|=1.11e−15` |
| `no_gradient` | purity 0 命中，trainable=0，pretraining=False，frozen=12,000，online_state=277,673，K=6 |
| `deterministic` | 同序列两次 bpc 逐位相同 |
| `gate_identities` | `c` 单峰上界 `0.249988@KL=0.700`，6 专家权重和 `1.000000000000` |
| `prequential_causal` | 扰动未来，前 64 位 logits `0.00e+00` |
| `o1_state` | 4,437,600 B，L=64..1024 不变 |
| `in_context_gain` | 3 seeds 全部优于均匀与零参解码超 0.5 bit |
| `induction_recall` | 24/24 |
| `mixture_additivity` | 漂移 `3.4837 < 3.5368`；份额代价另见负结果 |
| `length_extrap` | 末窗 1.6760 < 首窗 4.2058，状态不变 |
| `prompt_icl` | 3.3302 → 2.0304 |
| `surprise_control` | 对照开关生效，读数见负结果 |
| `sgc_native_intact` | 既有 `--verify` 9 项与 `--verify-icsp` 10 项仍全过 |
| `aa_regret_bound` | 纯 AA `1.791759 ≤ log6=1.791759`（bigram/random，T=2048） |
| `evidence_gate` | 召回 `24/24` vs 纯 AA `9/24`、无证据门 `10/24`；随机语料代价 `0.0351 < 0.1` |
| `analytic_vs_experts` | bigram `2.4181 ≤ 2.4985`；random `6.0597 ≤ 6.7555` |
| `window_convergence` | 最佳 256 窗 `1.6102`，距理论下界 `0.2535 < 0.4` |
| `order2_gain` | 二阶开启/关闭：trigram `5.6621/5.9702`、repeat `0.9636/1.4002`、bigram 与 random 不退化 |
| `verbatim_recall` | repeat top-1 `0.9149 ≥ 0.9` |
| `higher_order_convergence` | 16384 长流分窗单调 `7/7`，`5.3429 → 2.7379` |
| `state_tradeoff` | fast `474,720` < balanced `4,437,600`，order2_off `210,528`，便宜档能力下降有界 |

`ALL_PASS = True (22/22)`，全程约 23 秒。

## 八、负结果与权衡（如实登记，不删不藏）

1. **状态权衡（本轮最大代价）**：默认 `balanced` 的 `J²=4096` 双射二阶槽把
   常驻状态抬到 **4.438 MB**（上一轮 147,528 B）。`fast` 档 `j2_root=16`
   降到 0.475 MB、`order2='off'` 降到 0.211 MB，代价是二阶能力下降
   （fast trigram `5.9408` vs `5.6621`）。状态**与 L 无关**，但含
   `(槽数 × |V|)` 的计数表，**随 |V| 与槽数变化，不宣称与 |V| 无关**。
2. **份额代价**：Fixed Share 地板（`1/K`）与证据门保留非最优专家份额。
   随机语料 `6.0597` vs 均匀 `6.0224`，差 `0.0373` bit；短/饱和场景完整融合
   分别比最佳单臂差 `0.0972` / `0.0514` bit；叠加净收益出现在分布漂移场景。
3. **理论保证的边界**：常数遗憾界 `log K` 只在 `share=0, evidence='off'`
   的纯 AA 组件上成立（已实测）；默认配置叠加地板与证据门后是有份额代价的
   实用聚合器，**不宣称整体仍满足该常数界**。
4. **二阶绝对数字受样本量限制**：1024 步二阶语料只覆盖 4225 个上下文的
   一小部分，`5.6621 bpc` 距理论 `1.3525` 尚远；长流单调收敛到 `2.7379`
   说明是估计误差而非架构天花板。三阶及以上上下文未实现（槽数按 J² 解析
   给出，继续升阶需显式扩表）。
5. **文献 surprise 负结果未复现**：记忆门控无益（`2.4780` vs `2.4250`），
   delta 门控亦未复现伤害（`2.4244` vs `2.4250`）；默认关闭，只登记对照读数。
6. **本轮没有做的**：端到端梯度真训对照、跨语料复现、TOST 统计等价检验、
   18-seed 全轴判定、规模化训练、GPU 吞吐/显存/FLOPs。

## 九、口径红线（与 README「实验阶段定位」一致）

- 本模式是 **toy 机制层对照**，不是可用模型、不是 SOTA 声明；
- **无离线预训练**、无梯度反传、无优化器、无 checkpoint、无验证集调参；
  唯一的「学习」是推理流上的闭式最小二乘、计数累积与预测专家聚合；
- 无 Q/K/V 三投影、无 (L,L) 成对打分矩阵、无 RoPE / 位置表、
  无随 L 增长的 KV cache；联想记忆是固定槽数的外部定容表；
- 常驻状态与 L 无关；整窗矩阵形式 ↔ 逐步流式递推是同一算子；
- 不宣称 1B+ 规模训练、真实 BPE 32k+ 词表、多层堆叠、GPU 吞吐/显存/FLOPs；
- 不宣称超过官方 Mamba / Transformer；README「建议还是去用 Mamba」不变；
- 与 README「全轴判定（18 seeds，84 配对）」、`ICSP-FREE` 10 项断言是
  **各自成立的多套口径**，不互相冲抵、不挑一张报。

## 十、增量清单

新增 `easycore/easy_adapt.py`、`easycore/verify_easy.py`、
`evidence/easy_reservoir.json`、本文档；`easycore/__main__.py` 只加
`--verify-easy` / `--easy-demo` 分支，`easycore/__init__.py` 只追加惰性
`Easy` 入口，README 只追加一节。既有的 9 项 `--verify`、10 项
`--verify-icsp`、`--doctor` 输出、README 既有段落、`evidence/` 既有判定
与账本**逐字不改**（`sgc_native_intact` 断言程序化复核）。

机制来源引用与「源仓库类名与路径原名保留不改」的规则一律见根目录 README
「引用与许可」节与 `tools/build_easycore.py` 的 `PROTECT` 列表；
本文件不新引入任何未受保护的源品牌路径。
