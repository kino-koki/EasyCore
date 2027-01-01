# 第二十六轮：换特征/记忆机制——解析累加器 × 固定槽内容寻址统计

## 决策来源
第二十五轮结论：**读出容量买到的是 bracket 类结构的深度
（0.7445→0.8641→0.9246，18/18）**，但能力覆盖、长距回忆与长屏障 cap
**不在同一条购买曲线上**；显式写出「要扩张需另一种特征/记忆机制或架构改动，
而不是继续加 lag 桶」。本轮「继续」= 沿该结论执行**换机制**分支，
不改架构（`Easy` 代码不动）、不改判据、不预训练、仍便宜且允许付费。

## 继承的硬约束（一字不动）
- **不预训练**：无离线训练、无梯度、无优化器、无 checkpoint、无外部语料；
  一切学习都在 `observe()` 的流式在线闭式 RLS 中完成，严格 prequential
  （`z` 只读已消费 token，`(z,y)` 在 predict 之后才并入）。
- **便宜**：新增常驻状态 ≤ **4,000,000 B**（沿用 r24/r25 硬闸）；
  CPU 单线程 BLAS。**允许付费**，不要求 0 B 白得。
- **能力强**：正面攻 `harness.capability_probe` shielded 结构能力轴；
  探针口径（8 任务 × 18 seeds × 320 样本、`acc_choices`、
  局部查表护栏 `c=1,2,3,4,8`、Holm、配对 bootstrap 10000）**一字不改**。
- `Easy` 架构代码不动；V/字母表/隔离不变；署名恒 `kino-kino`；
  第五~二十五轮结论不推翻；不回改任何上轮文件；
  `ready_final3.py` 默认不变、不加新入口。

## 唯一变量：读出特征族（不是容量）
`MixReadout` 复刻 `PP.T2` / r25 `CapReadout` 的求解语义
（`A=λI+Σzzᵀ, b=Σzyᵀ, W=solve(A,b)` 每步闭式、λ=1.0、
`base=EA.Easy(V, **CFG_FULL)`、predict 之后才并入 (z,y)），
**只改 `z` 的构造族**：

| 族 | 产出 (V,) 特征 | 说明 |
|---|---|---|
| `logp` | `base.predict()` | 保留 |
| `lag(L)` | `Σ_{j<L} exp(−j/L)·onehot(recent[−1−j])` | r24/r25 原有 |
| `sum` | `Σ onehot(recent)` | 不衰减计数累加器 |
| `alt` | `Σ (−1)^j onehot(recent[−1−j])` | 交替符号累加器（parity 类） |
| `decay16/48` | `Σ exp(−j/16)` / `exp(−j/48)` | 两种额外衰减尺度 |
| `addr2/addr3` | `log1p(固定槽后继计数)` | **固定槽内容寻址统计**（新记忆机制） |
| `addr3s` | `log((cnt+0.5)/(Σcnt+0.5V))` | 同槽的 Jeffreys 平滑 logp |
| `diff` | `logp − logp_prev` | 一阶差分 |

**固定槽内容寻址**（与 r24 被否决的 A1 独立缓冲不同）：
`H=256` 槽、`float32 (H,V)` 后继计数矩阵（K=2 与 K=3 各一张，
**共 94,208 B 常驻**），`h(key) = (c·key) mod H`，系数由固定 PRNG
`default_rng(0x82BA929)` 生成（架构常数，不拟合）。
`observe(ti)` 时以 `key=tuple(recent[-K:])` 更新槽行 `[h, ti] += 1`
后才 append `ti`；`predict()` 只读该行。
→ 是**读出特征**，不是独立预测分布、不是在线混合门；
r24 否决的是「A1 分布 + 门」（`mix_g≈0.0044`），本轮机制不同。

| 档 | 特征 z | d | 新增状态（账本上界） |
|---|---|---:|---|
| `C0` | easy_base 对照 | — | — |
| `B599` | logp + 12 lag + 常数（r25 最优点） | 599 | 3,852,640 B |
| `F415` | logp + 4 lag + `[sum,alt,addr2,addr3]` + 常数 | 415 | ≈2.32 MB |
| `F599` | logp + 4 lag + `[sum,alt,decay16,decay48,addr2,addr3,addr3s,diff]` + 常数 | 599 | ≈3.95 MB |

`recent` 窗长沿用 r25 的 `max(96, max(lags))`；
`λ=1.0`、CFG_FULL、SEEDS、shield='short' 全部一致。

## 预登记判据（评估集单向，不按结果挑参）
- **P0 对齐闸**：`B599` 复现 r25 `edge1825` 的 B599 三任务读数，
  最差 |Δacc| ≤ 0.02 → go。
- **覆盖闸（主判）**：18-seed 下
  `Holm 显著 ∧ 配对 Δ CI 下界 > 0 ∧ 均值超局部查表上限` 的任务数 **≥ 4**
  （r24/r25 均为 3/2 个；阈值沿用 r25 FREEZE，**不放宽**）。
- **H1 强度闸**：`copy_last` 绝对 `acc_choices` > **0.10**
  （r24 0.0503、r25 B599 0.0679；随机≈0.0278），且配对 Δ CI 下界 > 0。
- **便宜/不预训练闸**：状态 ≤ 4 MB、纯度全项；逐档记账状态字节与墙钟。
- **换机制对照**：`F415/F599 − B599` 同 seed 配对差 + CI，
  报告是否出现「覆盖扩张」或「bracket 深度回吐」。
- 全通过 → `MECHANISM-EXPANDS-COVERAGE`；
  部分通过 → `PARTIAL-MECHANISM-GAIN`；否则 `MECHANISM-ALSO-BOUNDED`。

## 诚实登记规则
- 特征族与槽系数**开工前固定**，不按评估集挑；
  6-seed 不用作正式判据（r25 已证 Holm 功效不足），直接 18-seed 全量。
- 付费账本（状态、墙钟、aborted）逐项进证据；4 MB 是硬闸，
  触顶 fail-loud 登记 aborted、不包装。
- `acc_choices` 显著不等于结构推理能力（仍需超局部查表上限）；
  CI 跨 0 的微升不包装成增益；copy_last 未过 0.10 就明说没过。
- 不宣称规模化质量、不宣称超越任何预训练模型；
  toy 机制层系统口径保留。
