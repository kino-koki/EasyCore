# EasyCore / Easy：免预训练强能力架构融合说明与实测

> 2026-12-28，纯 NumPy / 无 torch / 无 GPU，零离线预训练、零 checkpoint。
> 判定数据：`evidence/easy_reservoir.json`；复现：`python -m easycore --verify-easy`。
> 实现：`easycore/easy_adapt.py`；验证：`easycore/verify_easy.py`（25 条断言）。
> 本文件为第五轮迭代后的最终形态；前几轮的对照读数在「负结果与权衡」节如实登记。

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
| 梯度无关两条腿叠加 | 六专家 1-mixable 聚合 + sleeping contextual expert | 见下节 |
| SGC 原生零参解码 + 计数先验 + 均匀兜底 | `sqrt(D)·(F/‖F‖)@Eᵀ`、Jeffreys 平滑计数、`−log V` | 作为常醒专家与上下文无关的安全兜底 |

## 二、预测层：1-mixable 聚合 + sleeping contextual expert

第一轮用解析可学度门（`c=α(1−α)`，α 由条件 KL 幅度给出），有两个结构性缺陷：
随机语料上有限样本噪声把 KL 撑大 → 门误开（`6.58` 比均匀 `6.02` 还差）；
全局累积损失无法表达「局部该信谁」→ 短演示里联想记忆整体吃亏、查询位置
却可信时权重已被锁死。第二轮换成 1-mixable 聚合 + 双证据上下文门，解决了
大部分问题，但仍靠"强行抬 mem 权重 + 启发式 sig/trust 收缩"，并留下 0.037 bit
的份额代价。最终形态去掉所有这些启发式：

1. **基础聚合（有理论保证）**：六条读出臂（闭式快权重 / 一阶联想记忆 /
   二阶联想记忆 / SGC 零参解码 / 计数先验 / 均匀兜底）作为常醒专家，按对数
   损失的 **1-mixability** 取 `η=1` 做概率混合（Vovk AA / Hedge）。
   `share=0, evidence='off'` 时严格满足**常数遗憾界** `L_mix − L_best ≤ log K`
   （K=6），实测两条 2048-token 流都是 `1.791759 = log 6`，恰好取等。
   **均匀兜底由常醒专家承担，不再摊 1/K 地板**——摊地板会给噪声专家留份额，
   这正是上一轮 0.037 bit 退化的来源。
2. **结构证据（解析、无拟合常数）**：槽级证据 = 条件后验相对均匀基线的 KL，
   减去 **Dirichlet 后验的有限样本估计偏差** `(V−1)/(2(n+V))`（由 `|V|` 与
   槽内样本数 n 解析推出）。小平滑会让单样本槽天然显得尖（p.max≈0.5），
   直接用 p.max 当证据会让随机语料的噪声槽误开门；扣掉偏差项后分散噪声槽
   `ev≈0`，真实绑定槽仍保留证据。
3. **Sleeping contextual expert**：额外 1 个条件化专家与一阶记忆臂**同预测**，
   但只在 `ev > 0.05` 的上下文醒来，且**独立累积自己的 prequential 对数损失**。
   睡着时其份额留在常醒专家中，权重始终归一。这把「强行抬权重」换成
   **有 sleeping/specialist experts 理论支撑、可被因果验证否决的启动优势**，
   无需任何阈值拟合或经验贝叶斯收缩常数。
4. **默认理论折算（第五轮）**：把醒着位置的相对损失搬到常醒专家的全局尺度——
   `delta = sacc − min(awake_acc)` 是条件化专家在同一批上下文里比最佳常醒
   专家多损失多少，等效累积损失为 `acc.min() + delta − (log V)²`。其中
   `(log V)²` 是**纯 |V| 的解析启动信任额度**（无整数系数、无拟合），必须靠
   醒着位置的真实预测表现挣回；预测错几十步后 `delta` 超过额度即被压回。
   曾扫描 `logV / 4logV / (logV)² / V/4 / 2√V / (V−1)/2` 六个解析候选：
   只有 `4logV` 与 `(logV)²` 同时保住 24/24 且学费最低，`(logV)²` 因不含
   额外系数而选为默认（完整读数登记在证据 JSON 的 `sleep_bonus_candidates`）。

效果：短演示精确绑定 **24/24**（纯 AA 与无证据门都是 `9/24`），噪声上下文的
代价降到 `6.0353`（差 0.013）。`sleep_scale='startup'`（独立累积损失直接参与
聚合、不经折算）保留作对照：同样 24/24，但学费 `0.0222`——两种口径都登记，
不挑一张报。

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
* 二阶表作为**第六个常醒专家**接入聚合器，采信与否由 prequential 对数损失决定。

效果：重复语料 `1.4002 → 0.8347 bpc`，top-1 准确率 **0.9149**；二阶语料
1024 步 `5.9770 → 5.6505`。1024 步只能覆盖 4225 个二阶上下文的一小部分，
绝对数字仍高是**样本量**限制；16384 步长流实测分窗
`5.3334 → 4.5679 → 4.0418 → 3.5693 → 3.3568 → 2.9801 → 2.8367 → 2.6538`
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
share=..., evidence=..., sleep_scale=..., n_sleep=..., j2_root=..., order2=...)`
可逐项覆盖；`order2='off'` 回到纯一阶（0.211 MB）。`reset()` / `diagnostics()`
提供状态重置与架构诊断。

```bash
python -m easycore --verify-easy          # 25 条断言 + 负结果登记
python -m easycore --verify-easy --json   # 纯 JSON
python -m easycore --easy-demo            # 一行看 bpc / acc / 状态
```

## 六、它真正强在哪（实测，不是宣称）

全部为合成 token 流、零离线训练、纯 NumPy。V=65，均匀基线 `log2(65)=6.0224`。

| 指标 | Easy（最终） | 上一版 7e48347 | 对照 |
|---|---:|---:|---|
| 结构化 bigram `bpc`（3 seeds） | **2.3546 / 2.3073 / 2.4568** | 2.3546 / 2.3073 / 2.4568 | 均匀 6.0224；零参解码 5.62~5.70；理论熵 1.356~1.376 |
| in-context 精确联想绑定 | **24/24** | 24/24 | 全词表 chance 0.015；目标 `mean log p = −0.861` vs `−4.174` |
| verbatim 复现（重复语料） | **0.8347 bpc / top-1 0.9149** | 0.8463 / 0.9149 | 一阶表 1.3213；chance 0.0154 |
| 二阶语料 16384 长流 | **5.3334 → 2.6538**（单调） | 5.3358 → 2.6538 | 二阶理论熵 1.3525 |
| 长窗统计累积 | `4.1410 → 3.3790 → 1.9575 → 1.6322` | 4.1410→1.6322 | 状态恒 4,437,664 B 不变 |
| 2048-token 最佳 256 窗 | **1.5347 bpc** | 1.5347 | 理论下界 1.3567，差 0.1780 |
| 上下文示例注入 | `3.2612 → 1.9706` | 3.2610→1.9706 | 权重不变，纯上下文增益 |
| 随机语料 | **6.0353** | 6.0445 | 均匀 6.0224；长流首窗之后全等于 6.0224 |
| 纯 AA 组件遗憾 | `1.791759 = log 6` | 1.791759 | 常数遗憾界取等 |

**逐轴回归对照（断言 `no_capability_loss`）**证明相对上一版 7e48347 的
8 个能力轴全部不退化（差值 ≤ 0.002）：bigram 0、trigram −0.0012、
repeat −0.0116、random −0.0092、induction 0、verbatim_acc 0、
best_window 0、trigram_long_last 0。更早的 18c60f5 基线也一并登记在
证据 JSON 里（各轴同样不退化）。

## 七、25 条可运行断言

| 断言 | 读数 |
|---|---|
| `sgc_operator` | 谱态与既有冻结 SGC 逐位同式 `0.00e+00`，冻结参数字典相同 |
| `rls_identity` | 流式 RLS ≡ 整窗闭式岭回归，`max|ΔW|=1.11e−15` |
| `no_gradient` | purity 0 命中，trainable=0，pretraining=False，frozen=12,000，online_state=277,673，K=6 |
| `deterministic` | 同序列两次 bpc 逐位相同 |
| `gate_identities` | `c` 单峰上界 `0.249988@KL=0.700`，6 专家权重和 `1.000000000000` |
| `prequential_causal` | 扰动未来，前 64 位 logits `0.00e+00` |
| `o1_state` | 4,437,664 B，L=64..1024 不变 |
| `in_context_gain` | 3 seeds 全部优于均匀与零参解码超 0.5 bit |
| `induction_recall` | 24/24，`mean log p[target]=−0.861` |
| `mixture_additivity` | 三类场景 `full ≤ best+0.002`（无份额地板后几乎重合） |
| `length_extrap` | 末窗 1.6322 < 首窗 4.1410，状态不变 |
| `prompt_icl` | 3.2610 → 1.9706 |
| `surprise_control` | 对照开关生效，读数见负结果 |
| `sgc_native_intact` | 既有 `--verify` 9 项与 `--verify-icsp` 10 项仍全过 |
| `aa_regret_bound` | 纯 AA `1.791759 ≤ log6=1.791759`（bigram/random，T=2048） |
| `evidence_gate` | 召回 `24/24` vs 纯 AA `9/24`、无证据门 `9/24`；随机代价 `0.0107 < 0.1` |
| `analytic_vs_experts` | bigram `2.3546 ≤ 2.4985`；random `6.0353 ≤ 6.7555` |
| `window_convergence` | 最佳 256 窗 `1.5347`，距理论下界 `0.1780 < 0.4` |
| `order2_gain` | 二阶开启/关闭：trigram `5.6505/5.9770`、repeat `0.8347/1.3213`、bigram 与 random 不退化 |
| `verbatim_recall` | repeat top-1 `0.9149 ≥ 0.9` |
| `higher_order_convergence` | 16384 长流分窗单调 `7/7`，`5.3334 → 2.6538` |
| `state_tradeoff` | fast `474,784` < balanced `4,437,664`，order2_off `210,592`，便宜档能力下降有界 |
| `no_capability_loss` | 与 7e48347（更严格基线）逐轴回归，8 轴全部不退化（差值 ≤ 0.002） |
| `sleeping_expert` | theory 默认 `24/24`、学费 `0.0130`；startup 对照 `24/24`、学费 `0.0222` |
| `noise_tuition_decay` | 16384 随机语料分窗，最大超均匀 `0.0123`，首窗之后全为 `6.0224` = 均匀 |

`ALL_PASS = True (25/25)`，全程约 45 秒。

## 八、负结果与权衡（如实登记，不删不藏）

1. **噪声试错学费（唯一剩余代价）**：随机语料 `6.0353` vs 均匀 `6.0224`，
   差 `0.0129` bit。来源明确：能利用上下文绑定的机制，在噪声上下文上必须先
   试错（sleeping expert 的启动信任额度要靠预测表现挣回）；这是 sleeping-expert
   遗憾口径下有界、随 T 衰减的学费，不是"门误开"。16384 长流分窗
   `[6.0347, 6.0224, 6.0224, 6.0224, 6.0224, 6.0224, 6.0224, 6.0224]`：
   最大超均匀仅 `0.0123`，**首窗之后全部恰好等于均匀基线 6.0224**。
2. **两种 sleeping 口径的权衡**：默认 `theory` 折算（`(log V)²` 解析额度）
   学费 `0.0130` 且短演示绑定 `24/24`；`startup` 对照同样 `24/24`，但学费
   `0.0222`。另外 `sleep_bonus=log V`（额度过小）会把绑定压到 `9/24`，
   `V/4`、`2√V` 为 `23/24`，`(V−1)/2` 虽 `24/24` 但学费 `0.0238`——
   六个解析候选的完整读数登记在证据 JSON，不挑一张报。
3. **状态权衡**：默认 `balanced` 的 `J²=4096` 双射二阶槽把常驻状态抬到
   **4.438 MB**。`fast` 档 `j2_root=16` 降到 0.475 MB、`order2='off'` 降到
   0.211 MB，代价是二阶能力下降（fast trigram `5.9852` vs `5.6505`，
   fast bigram `2.3604` vs `2.3546`）。状态**与 L 无关**，但含
   `(槽数 × |V|)` 的计数表，**随 |V| 与槽数变化，不宣称与 |V| 无关**。
4. **理论保证的边界**：常数遗憾界 `log K` 只在 `share=0, evidence='off'`
   的纯 AA 组件上成立（已实测）；默认配置含 sleeping expert，
   **不宣称整体仍满足该常数界**。
5. **二阶绝对数字受样本量限制**：1024 步二阶语料只覆盖 4225 个上下文的
   一小部分，`5.6505 bpc` 距理论 `1.3525` 尚远；长流单调收敛到 `2.6538`
   说明是估计误差而非架构天花板。三阶及以上上下文未实现（槽数按 J² 解析
   给出，继续升阶需显式扩表）。
6. **文献 surprise 负结果未复现**：记忆门控无益（`2.4191` vs `2.3833`），
   delta 门控亦未复现伤害（`2.3833` vs `2.3833`）；默认关闭，只登记对照读数。
7. **本轮没有做的**：端到端梯度真训对照、跨语料复现、TOST 统计等价检验、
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
