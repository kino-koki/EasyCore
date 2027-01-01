# 架构第五轮：验证收口（不改架构，清三笔欠账）

> 定位：验证与更正轮，不是新能力轮、不是 SOTA 声明、不外推规模化质量。
> 复现：`python harness/arch_round5.py` → `evidence/arch_round5.json`；
> `python -m easycore --verify-regret`；回归 `--verify-easy` 38/38。

前四轮把 1e9-token Prequential Adaptation 从跑不动推到「末窗 bpc 1.833、
仍在改善、可 18 流分片」。但有三句话此前只写在文档里，从未被运行验证过：
`(a) 遗憾界 log K`、`(b) 长流下降不是背下循环 README`、
`(c) 14 核约 0.4 天`。本轮把它们逐条变成可运行证据，并**更正两处**。

## 一、遗憾界：从一句话变成 7 条可运行断言

`_gates()` 一直返回 `regret_bound=log K`。第四轮启用 `gate_mode='slot'` 后，
η=1 聚合用的 loss 向量不再是真实累积损失 `acc`，而是收缩估计 `L_hat`，
旧界不再直接覆盖真实聚合损失 —— 此前从未被验证。

新增 `easycore/regret.py`，用纯账本量给出严密且可逐步重算的界。
记 `Z_t = Σ_k exp(−Lhat_t,k)`、`w_t = exp(−Lhat_{t−1})/Z_{t−1}`、
真实专家损失 `l_t`、代理差分 `lhat_t = Lhat_t − Lhat_{t−1}`、
`B = Σ_t ||lhat_t − l_t||_∞`（全部实测可得）：

1. 望远镜恒等式 `Σ Lhat_mix_t = log K − log Z_T` ⇒ `Σ Lhat_mix ≤ min_k Lhat_k + log K`
2. log-sum-exp 对 ∞-范数 1-Lipschitz，配合 `|min Lhat − min L| ≤ B` ⇒
   **`L_mix ≤ min_k L_k + log K + 2B`**

守护强制 `share=0, evidence='off'`，逐步验证 7 条断言：
`W_IS_SOFTMAX`（w 确实由账本决定）、`TELESCOPE_EXACT`、`HEDGE_PROXY`、
`LIPSCHITZ`、`MIX_BOUND`、`GLOBAL_IS_EXACT`、`MIX_LE_WL`。

**读数（K=9, 2500 步真实文本）**

| 档 | B | 界 | 代理遗憾 | 真实遗憾 | 结论 |
|---|---|---|---|---|---|
| global | 0 | 2.1972 | 2.1972 | 2.1972 | **标准 Hedge 界取等**，紧 |
| slot | 2,620,099.8 | 5,240,201.9 | 2.1972 | −42.34 | 界平凡 |
| slot / deep=off | 2,805,009.3 | 5,610,020.6 | 1.9459 | −114.78 | 界平凡 |

### 更正 1（涉及第四轮报告）

第四轮写过「局部遗憾界与全局同阶」。**该说法没有依据，现更正**：
slot 档 `B ≈ 2.6×10⁶`，`logK + 2B ≈ 5.2×10⁶` 是平凡上界，
即**局部聚合以失去紧遗憾保证换取了经验能力增益**。代理序列上的
Hedge 界仍精确成立（望远镜恒等式逐位通过），但真实聚合损失只有
平凡保证。这是本轮最重要的负结果，不隐藏、不包装。

## 二、跨文档迁移：长流下降不是 verbatim 记忆

质疑一直存在：前四轮长流用 `np.resize` 循环同一份 README，
bpc 降到 1.83 会不会只是把这份文本背了下来？

新增预注册判定（18 seeds，开工前冻结）：3 组**互不相同的仓库内真实
文档** `(A 适配, B 评估)`；在 A 上跑 2500 步后**不重置状态**继续在 B 上
跑 1500 步（warm），对照从零开始只跑同一段 B（cold）。
两臂全程都是 `predict → observe` 的严格 prequential，无离线 train/test
切分、无标签泄漏；同 seed 配对 + bootstrap CI(10000) + Holm。

| A → B | warm | cold | Δ (warm−cold) | 95% CI | Holm |
|---|---|---|---|---|---|
| EASY_RESERVOIR → SGC_CROSSCHECK | 4.6673 | 5.2016 | **−0.5343** | [−0.6058, −0.4601] | ✅ |
| SGC总纲 → P2_CAPABILITY_PROBE | 4.6731 | 5.0503 | **−0.3772** | [−0.5201, −0.2324] | ✅ |
| 攻坚总账 → README | 4.6593 | 5.2034 | **−0.5441** | [−0.6542, −0.4305] | ✅ |

**3/3 CI 全负、Holm 全过**：适配状态确实迁移到了未见文档上，
冷启动平均贵 0.38~0.54 bit。所以长流改善不是单纯的 verbatim 记忆
（但也不证明是通用语言能力 —— 见边界）。

## 三、缩放曲线：更正上一轮的 0.4 天

第四轮用「单流 2090 tok/s × 14 ≈ 29k」直接乘出 1e9 ≈ 0.4 天，
**没有实测缩放曲线**。本轮在沙盒（3 逻辑核）用同一配置跑
`workers = 1/2/3`，6 片 × 3000 步：

| workers | 聚合 tok/s | speedup | 每核吞吐 |
|---|---|---|---|
| 1 | 2139.5 | 0.99× | 2139.5 |
| 2 | 2595.0 | 1.97× | 1297.5 |
| 3 | 2557.4 | 2.65× | 852.5 |

3 核几乎不再增长（每核吞吐掉到 852），线性拟合斜率仅 **209 tok/s/核**、
`r² = 0.683`；按该斜率外推 14 核 ≈ 2925 tok/s → **1e9 ≈ 3.96 天**，
比上一轮的 0.4 天差一个数量级。

### 更正 2

**0.4 天是理想线性上界，不是预测值**；实测缩放曲线外推约 4 天。
沙盒是 EPYC 9754 上 3 个逻辑核配额，与 E5-2690 v4 的 14 个物理核
不可直接类比（争用来源不同，目标机是 76.8 GB/s 四通道 + NUMA），
所以 4 天同样不是实机结论。**真值只能在实机上跑 18 流复核**。

分片正确性本身没有问题：三档 `bpc_mean` 全为 4.7417（逐位一致），
说明并行只影响吞吐、不影响判定口径。

## 四、五轮总账

| 轮 | 关键动作 | 末窗 / mean bpc | 状态 |
|---|---|---|---|
| arch1 | 词表与定容槽解耦 | — | V=4096: 641 MB → 4.28 MB |
| arch2 | 长流触顶衰减 + checkpoint/resume | hash64 长流 3.293 | 0.49 MB |
| arch3 | budget 地址 + 双杠杆负结果 | budget256 长流 2.434 | 2.57 MB |
| arch4 | slot 条件聚合（启用死状态） | slot_on 长流 **1.833** | 4.14 MB |
| **arch5** | **验证收口，不改架构** | 跨文档迁移 −0.38~−0.54 | 不变 |

## 五、推荐配置（仍是第四轮那套，本轮未改）

```bash
OPENBLAS_NUM_THREADS=1 numactl --cpunodebind=0 --membind=0 \
 python -m easycore --adapt-shards --input corpus.txt --V 256 \
 --vocab-mode budget --slot-budget 256 --gate-mode slot --deep on \
 --cap-policy decay --shards 18 --workers 14 \
 --shard-tokens 55555556 --window 1000000 \
 --out-dir shards/ --out evidence/run1e9.json
```

新增守护：`python -m easycore --verify-regret --steps 2500`。

## 六、边界

- **本轮零架构改动**：`easy_adapt.py` 未改，`P0` 默认档 bpc/state 逐位等价，
  `--verify-easy` **38/38**，27 轮 speak 结论不推翻。
- 遗憾界守护强制 `share=0, evidence='off'`；开启 sleeping experts 或兜底
  份额时 `w_t` 不再是纯 `softmax(-Lhat)`，本界不覆盖，登记为已知局限。
- 迁移判定的文档都来自同一仓库、同类技术中文/英文混合文本，
  **不能**外推为跨领域语言建模能力；循环补足仍存在局部 verbatim 成分。
- 缩放外推是沙盒 3 核拟合，不是实机测量；`r²=0.683` 偏低，需实机复核。
- V=256 字节级、状态 4.14 MB，**不是 1B 参数模型**；全程无梯度、
  无优化器、无离线预训练；无任何规模质量或 SOTA 声明。
