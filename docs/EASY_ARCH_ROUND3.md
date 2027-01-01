# 架构第三轮：把长流平台推后，并定位真正的闸门

> 定位：机制层能力判定，不是 SOTA 声明、不外推规模化质量。
> 复现：`python harness/arch_round3.py` → `evidence/arch_round3.json`；
> 回归：`python -m easycore --verify-easy`（38/38，默认档逐位不变）。

## 一、第二轮留下的真问题

上一轮的结论是「1e9 token 工程上跑得完，架构上不新增能力」：
hash 档 200k 真实文本长流在 100k 附近进平台（窗口 bpc 3.29~3.40），
`back` 专家独占。但 p24–p27 的 3-task coverage ceiling 是**8 任务探针**
上的结论，不能直接解释「真实文本长流为什么平台」。

直接做对照（`V=256`，120k README 字节流，同 runner）：

| 档 | bpc | acc | 状态 |
|---|---|---|---|
| hash64（tok % 64，4:1 串槽） | 3.5467 | 0.3748 | 489,320 B |
| id256（256 槽精确表） | **3.1379** | **0.4291** | 2,565,992 B |

**差 0.41 bit**。所以上一轮的平台主要是我们为省状态选了 64 槽造成的
串槽，而不是能力天花板。在 E5-2690 v4 这级内存机器上，2.57 MB 根本
不是成本 —— 为省 2 MB 丢 0.41 bit 是坏交易。

## 二、本轮改动（全部 opt-in，默认档逐位不变）

1. **`vocab_mode='budget'`**：槽数由 `slot_budget` 解析给出
   （`min(slot_budget, V)`），确定性双哈希
   `(t·DEEP_P + (t>>8)·(DEEP_P//2+1)) % slots`；`DEEP_P=131` 是
   DeepBackoff 既有的、与槽数互质的解析质数底数，不是拟合超参。
   `slots=64` 时该哈希退化为 `tok%64` 的双射置换，读数与 hash 档一致。
   `ContextMemory.key_ids` 补 `%V` 取模，避免小词表软读出对照越界。
2. **`feature_mode='addr_onehot'`**：给读出特征追加前驱地址的 one-hot
   块，`P_eff = 105 + slots`，快权重维度随之扩展；属于 p27 指出的
   **feature 层**变更，不是 solver 变更。
3. **`supervise='surprise'`**：只在聚合预测器对数损失超过解析基线
   `log|V|` 的位置更新快权重；属于 **supervision-criterion 层**变更，
   严格因果、无标签泄漏、无拟合阈值。
4. CLI `--vocab-mode budget --slot-budget N --feature-mode ... --supervise ...`；
   checkpoint/resume 在新档下逐位等价（三档实测）。

## 三、预注册判定（18 seeds，开工前冻结）

`SEEDS 18 × SETTINGS 3（合成 bigram / 真实 README 字节 / 重复片段） ×
ARMS 3`，L=4000，V=256，唯一变量为地址槽预算。
统计口径：同 seed 配对差 + bootstrap CI（10000, seed=1234）+ 双侧 p +
Holm-Bonferroni；**CI 全负才算增益**。

**状态—能力 Pareto 前沿**（三设定平均 bpc）

| 档 | 槽 | 状态 | mean bpc |
|---|---|---|---|
| hash64 | 64 | 489,320 B | 2.9750 |
| budget128 | 128 | 919,400 B | 2.7754 |
| budget256 | 256 | 2,565,992 B | **2.5495** |

**配对差（arm − hash64，越低越好）**

| 对照 | mean | 95% CI | Holm |
|---|---|---|---|
| budget128 / bigram | −0.4985 | [−0.5131, −0.4834] | ✅ |
| budget128 / text | −0.0943 | [−0.1006, −0.0885] | ✅ |
| budget128 / repeat | −0.0060 | [−0.0149, −0.0000] | ✅ |
| budget256 / bigram | **−1.1363** | [−1.1529, −1.1186] | ✅ |
| budget256 / text | **−0.1283** | [−0.1362, −0.1210] | ✅ |
| budget256 / repeat | −0.0120 | [−0.0238, −0.0030] | ✅ |

6/6 CI 全负、Holm 全过。这是**可统计判定的真实能力增量**，不是调参读数。

## 四、把平台推后（本轮最关键的结论）

`budget256 + cap_policy='decay'` 跑 200k 真实文本长流，与上一轮 hash64
同口径（`evidence/arch_round2.json`）对照：

| 档 | 前 20k 窗 | 末 20k 窗 | 末 6 窗 spread | 衰减次数 | tok/s |
|---|---|---|---|---|---|
| hash64 | 4.2401 | 3.2932 | 0.281（平台） | 2 | 2452 |
| budget256 | 3.9411 | **2.4338** | **0.5074（仍改善）** | 0 | 2648–2717 |

窗口 bpc 全程 3.94 → 2.43 单调带噪声下行，`saturation_guard` 判
`still_improving`，状态恒 2,565,992 B，uint16 未饱和，触顶衰减 0 次。
也就是说：**换地址预算不只是短流降 0.13 bit，而是把 1e9-token PA
的能力平台整体推后了**，长流才重新有「继续学」的空间。

诚实限定：仍是 `back` 独占（`expert_locked=True`）；语料是循环 README
（会抬高 verbatim 记忆读数）；不外推到真实 1e9 token 独立语料。

## 五、两个能力杠杆的负结果与因果解释

在 budget256 上单开/合开两个 opt-in 杠杆（真实文本 4000 步）：

| 配置 | bpc | 状态 | fast 权重 |
|---|---|---|---|
| base | 4.9250 | 2,565,992 | 0.0 |
| feature_addr_onehot | 4.9250 | 4,046,696 | 0.0 |
| supervise_surprise | 4.9249 | 2,565,992 | 0.0 |
| both | 4.9249 | 4,046,696 | 0.0 |

**端到端无增益，且状态多付 1.48 MB。** 但用 `_gate_override` 强制给
fast 臂份额的消融显示特征确实编码了可用信息：

| fast_override | off | addr_onehot | Δ |
|---|---|---|---|
| 0.0 | 4.9139 | 4.9139 | 0 |
| 0.3 | 5.1333 | 5.0773 | −0.0560 |
| 0.5 | 5.3729 | 5.2801 | −0.0928 |

因果解释：**η=1 的 AA 聚合把 fast 臂权重压到 0（back 独占）**，因此任何
只改善 fast 臂的 feature / supervision-criterion 变更都进不了最终预测；
一旦强制采信，特征增益立刻显现，但绝对 bpc 反而更差。

这比 p27 的「天花板在 FEATURE / SUPERVISION-CRITERION 层」更精确一层：
**真正的闸门是专家之间的相对质量，而非特征或求解器本身**。要动它，
得让某个臂在真实任务上系统性超过回退计数臂 —— 不是再换 solver。

登记为负结果：两个 opt-in 保留作对照，不进入推荐配置。

## 六、在这颗 U 上的推荐配置

```bash
OPENBLAS_NUM_THREADS=1 numactl --cpunodebind=0 --membind=0 \
 python -m easycore --adapt-run --input corpus.txt \
 --V 256 --vocab-mode budget --slot-budget 256 \
 --readout rls --cap-policy decay \
 --tokens 1000000 --window 100000 --save ck.npz
```

budget256 实测约 2650–2720 tok/s → **1e9 token 单流约 4.3–4.4 天**（沙盒线性外推，
折算 E5-2690 v4 单线程约 6–7 天）；14 核按 18-seed 独立流并行，总吞吐近 14×。

## 七、边界

- P0 默认档 bpc/state 与改动前逐位等价；`--verify-easy` **38/38**；
  既有 9 项 `--verify`、10 项 `--verify-icsp`、27 轮 speak 结论均不推翻。
- 新档 resume 逐位等价（budget256 / +feat / +sup 三档实测）。
- V=256 字节级、状态 2.57 MB，**不是 1B 参数模型**；仍无任何规模质量结论。
- 面板/消融为机制层读数，不作 18-seed 正式能力判据；
  `repeat` 档 −0.006/−0.012 属于已饱和语料上的微量差，不包装成能力突破。
