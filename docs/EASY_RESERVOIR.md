# EasyCore / Easy：免预训练强能力架构融合说明与实测

> 2026-12-28，纯 NumPy / 无 torch / 无 GPU，零离线预训练、零 checkpoint。
> 判定数据：`evidence/easy_reservoir.json`；复现：`python -m easycore --verify-easy`。
> 实现：`easycore/easy_adapt.py`；验证：`easycore/verify_easy.py`。

## 一、为什么选这套架构

「无需预训练即可达到能力」这条路上，最成熟、理论最干净的范式是 **Reservoir Computing /
Echo State Network**：内部动力学随机给定后**冻结不训练**，只把状态做一次 Tikhonov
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
联想表**，冻结词表 `E` 就是零参解码头。缺的只是「把状态读出来并在线学会」的
那一步。Easy 补上它，不改架构、不新增 mixer 名。

| 免预训练栈的支柱 | EasyCore 自身的对应物 | 融合方式 |
|---|---|---|
| 冻结 reservoir + echo state property | `core_sgc_lm6` 的 `init_grid` / `psi_constants` / `coef` + 二阶 IIR | 原算子逐行复用，权重由架构内确定性 PRNG 展开后冻结；阻尼系数天然满足 fading memory |
| 闭式 ridge 读出 / 精确最小二乘快权重 | 新增 `OnlineRidge`（矩阵求逆引理的 RLS） | 在推理流上做**精确递归岭回归**，与整窗闭式解逐位等价；无梯度、无优化器 |
| 固定大小联想记忆 | 自研选择性寻址器 `Z(J,H)`（定容表 + 确定性地址映射） | 扩成 `Zkey(J,H)` / `Zval(J,V)`，Modern Hopfield 式归一化读出 + surprise 门控写入 |
| 记忆 + 快权重收益相加 | 解析互补门 `c = α(1−α)` | 按各自解析确信度分配权重，四分量归一，和为 1 |
| SGC 原生零参解码 + 计数先验 | `sqrt(D)·(F/‖F‖)@Eᵀ` 与 Jeffreys 平滑计数 | 保留，作为两端退火的兜底分量 |

## 二、与 SGC 的关系：保留机制，只改调用次序

阻尼振荡基字典、二阶 IIR、content_gate、KLOCAL 短程因果卷积、feed 直连、
时不变字典读出、选择性寻址器 `Z(J,H)` 的定容表与确定性地址映射、冻结词表 `E`
—— **全部复用 `core_sgc_lm6` / `core_sgc_lm` / `core_forever12` 的原算子与
冻结权重**，幅值常数不改。`sgc_operator` 断言逐位比对 `Easy.res.absorb` 的谱特征
与既有 `icsp_free.step` 的 `F`，差值 `0.00e+00`，冻结参数字典完全相同。

唯一的结构性调整是把原先「消化 token 后才出 logits」改成标准的 **prequential
次序**：先用截至 `t−1` 的状态读出 `logits_t` 预测 `tok_t`，再把 `tok_t` 吸收进
谱态与在线读出头。递推算子一行未动，但消除了当前 token 的自信息泄漏，
能力可以用真正的下一 token 预测来度量。

## 三、极简用法（"使其 easy"）

```python
from easycore import Easy

m = Easy()                        # 零配置，preset='balanced'
for tok in seq:
    m.observe(tok)                # 吸收 + 在线闭式自适应（严格因果）
logits = m.predict()              # 下一 token 预测
r = m.score(seq)                  # prequential bpc / 准确率 / 状态账本
```

`preset` 有 `fast` / `balanced` / `strong` 三档（只改解析常数：遗忘因子、岭正则、
Hopfield 锐度）；`Easy(V=..., forget=..., ridge=..., beta_hop=..., surprise=...)`
可逐项覆盖。`reset()` / `diagnostics()` 提供状态重置与架构诊断。

```bash
python -m easycore --verify-easy          # 14 条断言 + 负结果登记
python -m easycore --verify-easy --json   # 纯 JSON
python -m easycore --easy-demo            # 一行看 bpc / acc / 状态
```

## 四、它真正强在哪（实测，不是宣称）

全部为合成 token 流、零离线训练、纯 NumPy。V=65，均匀基线 `log2(65)=6.0224`。

| 指标 | Easy | 对照 |
|---|---:|---|
| 结构化 bigram `bpc`（3 seeds） | **2.4660 / 2.4224 / 2.6075** | 均匀 6.0224；既有零参解码 5.7036 / 5.6156 / 5.6878；理论熵下界 1.3567 |
| top-1 准确率 | **≈0.44** | 均匀 0.015 |
| in-context 精确联想绑定 | **24/24** | 值空间 chance 0.05，全词表 chance 0.015；目标 `mean log p = −1.657` vs chance `−4.174` |
| 长窗统计累积 | 分窗 `4.4193 → 3.5180 → 2.0802 → 1.7247` | 状态恒 86,048 B 不变 |
| 上下文示例注入 | `3.4246 → 2.0892` | 权重不变，纯上下文增益 |
| 常驻状态 | **86,048 B** | 与 L 无关（L=64..1024 实测） |

相比既有 `ICSP-FREE` 零参模式停在 5.6~5.7 bpc，Easy 把同一口径下的实测压到
2.4~2.6 bpc，相对均匀基线省下约 **3.5 bit/char**，且能在一轮演示里完成精确
联想绑定。这不是"零参数硬编码能碰巧赢一点"，而是**测试时闭式学习 + 非参数
联想记忆**带来的量级差。

## 五、14 条可运行断言

| 断言 | 读数 |
|---|---|
| `sgc_operator` | 谱态与既有冻结 SGC 逐位同式 `0.00e+00`，冻结参数字典相同 |
| `rls_identity` | 流式 RLS ≡ 整窗闭式岭回归，`max|ΔW|=1.05e−15` |
| `no_gradient` | purity 扫描 0 命中，trainable=0，pretraining=False，frozen=12,000，online_state=6,825 |
| `deterministic` | 同序列两次 bpc 逐位相同 |
| `gate_identities` | `c` 单峰、上界 `0.249988@KL=0.700`，权重和 `1.000000000000`，`|α+e^{−KL}−1|=0` |
| `prequential_causal` | 扰动未来，前 64 位 logits `0.00e+00` |
| `o1_state` | 86,048 B，L=64..1024 不变 |
| `in_context_gain` | 3 seeds 全部优于均匀与零参解码超 0.5 bit |
| `induction_recall` | 24/24 |
| `mixture_additivity` | 短上下文 `4.6601 < 4.6832`；分布漂移 `3.5774 < 3.6560` |
| `length_extrap` | 末窗 1.7247 < 首窗 4.4193，状态不变 |
| `prompt_icl` | 3.4246 → 2.0892 |
| `surprise_control` | 对照开关生效，读数见负结果 |
| `sgc_native_intact` | 既有 `--verify` 9 项与 `--verify-icsp` 10 项仍全过 |

`ALL_PASS = True (14/14)`。

## 六、负结果（如实登记，不删不藏）

1. **随机语料退化**：`6.5808` vs 均匀 `6.0224`。无结构上下文时条件统计只是采样
   噪声，可学度门会因有限样本波动误开而**过拟合噪声**，比均匀基线更差。这与
   No-Free-Lunch / Landauer 口径一致：能力来自上下文自带统计，不是无中生有。
2. **记忆饱和后叠加轻微拖累**：长上下文里完整融合 `2.4744`、纯记忆臂 `2.4245`
   （差 `0.0499` bit）。非参数表已覆盖全部转移后，参数化快权重只剩轻微拖累；
   叠加收益出现在**记忆不饱和**（短上下文）与**分布漂移**场景，已分别登记消融读数。
3. **文献 surprise 负结果未复现**：文献报告 surprise 门控让联想记忆生效却伤害
   delta rule；本结构化 bigram 语料上记忆门控无益（`2.6376` vs `2.5150`），
   delta 门控亦未复现伤害（`2.5114` vs `2.5150`）。**只登记对照读数，不继承
   那套云端实证结论**，也不包装成已验证结论。
4. **本轮没有做的**：端到端梯度真训对照、跨语料复现、TOST 统计等价检验、
   18-seed 全轴判定、规模化训练、GPU 吞吐/显存/FLOPs。都在别的会话口径里，
   不搬进本仓库冒充已完成。

## 七、口径红线（与 README「实验阶段定位」一致）

- 本模式是 **toy 机制层对照**，不是可用模型、不是 SOTA 声明；
- **无离线预训练**、无梯度反传、无优化器、无 checkpoint、无验证集调参；
  唯一的「学习」是推理流上的闭式最小二乘与计数累积（test-time / in-context）；
- 无 Q/K/V 三投影、无 (L,L) 成对打分矩阵、无 RoPE / 位置表、
  无随 L 增长的 KV cache；联想记忆是固定 J 槽的外部定容表；
- 常驻状态与 L 无关；整窗矩阵形式 ↔ 逐步流式递推是同一算子；
- 不宣称 1B+ 规模训练、真实 BPE 32k+ 词表、多层堆叠、GPU 吞吐/显存/FLOPs；
- 不宣称超过官方 Mamba / Transformer；README「建议还是去用 Mamba」不变；
- 与 README「全轴判定（18 seeds，84 配对）」、`ICSP-FREE` 10 项断言是
  **各自成立的多套口径**，不互相冲抵、不挑一张报。

## 八、增量清单

新增 `easycore/easy_adapt.py`、`easycore/verify_easy.py`、
`evidence/easy_reservoir.json`、本文档；`easycore/__main__.py` 只加
`--verify-easy` / `--easy-demo` 分支，`easycore/__init__.py` 只追加惰性
`Easy` 入口，README 只追加一节。既有的 9 项 `--verify`、10 项
`--verify-icsp`、`--doctor` 输出、README 既有段落、`evidence/` 既有判定
与账本**逐字不改**（`sgc_native_intact` 断言程序化复核）。

机制来源引用与「源仓库类名与路径原名保留不改」的规则一律见根目录 README
「引用与许可」节与 `tools/build_easycore.py` 的 `PROTECT` 列表；
本文件不新引入任何未受保护的源品牌路径。
