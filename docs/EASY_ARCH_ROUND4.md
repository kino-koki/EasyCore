# 架构第四轮：启用死状态做局部聚合，并把 1e9 真正铺到多核上

> 定位：机制层能力判定，不是 SOTA 声明、不外推规模化质量。
> 复现：`python harness/arch_round4.py` → `evidence/arch_round4.json`；
> `--long` 追加长流、`--shards` 追加分片；回归 `--verify-easy` 38/38。

## 一、这次找到的是「聚合层」的真实缺陷

上一轮的结论是「闸门是专家间的相对质量，不是特征或求解器」，于是回去查
`_weights` 的账本使用，发现一个此前没人注意的事实：

```
slot_acc (J,K) 与 slot_n (J) 自 reset 起分配、observe 每步累加，
但 _weights 从头到尾只读 self.acc —— 注释里宣称的
「上下文条件化专家聚合 / 每个记忆槽有自己的局部聚合器」从未实现。
```

这是**死状态**：占着 `O(J·K)` 常驻字节、每步做一次 `np.outer`，却对
预测零影响。也解释了为什么第三轮强行给 `feature_mode` 加 one-hot 却看不到
端到端增益 —— 聚合器根本没有「按上下文采信不同专家」这个自由度。

## 二、改动（全部 opt-in，默认档逐位不变）

1. **`gate_mode='slot'`**：新增 `_loss_ledger()`，把参与 η=1 聚合的损失向量
   换成当前地址槽的条件累积损失，经验贝叶斯收缩到全局均值后搬回累积尺度：

   `eff = (slot_acc[s] + K·(acc/t)) / (slot_n[s] + K)`，再乘 `t`。

   收缩强度 `K` 由专家数解析给出（`slot_shrink` 可覆盖作对照），
   `slot_n=0` 时退回全局均值。仍是 AA/Hedge 形式，只是换了 loss 向量；
   **零新增常驻状态**，不动 `observe` 的任何账本，因此 checkpoint/resume
   天然兼容。`'global'`（默认）= 既有全局 AA，逐位不变。
2. **专家供给组合**：`deep='on'` 是仓库既有档（K=9，加 `deep`/`deep_steep`
   两臂，`DeepBackoff` 分层回退）；本轮不改它，只把它与局部聚合联合判定。
   这是符合框架的能力路径：**给聚合器更多可能更优的臂，让 AA 自己选**，
   而不是破坏 1-mixable 保证去强行抬某个臂。
3. **`easycore/shards.py` + CLI `--adapt-shards`**：18-seed 独立流分片。
   prequential 状态有因果依赖，一条 1e9 流切不开；但 18 条独立流正是
   仓库既有统计判定口径，天然可并行，每片独立 checkpoint/resume。
4. CLI 新增 `--gate-mode / --deep / --shards / --shard-tokens / --workers /
   --out-dir / --out`。

## 三、预注册判定（18 seeds，开工前冻结）

`18 seeds × 3 语料（bigram / text / repeat） × 4 档
[gate_mode(global,slot) × deep(off,on)]`，L=4000，V=256，
budget256 地址档，BASE = `global_off`（第三轮推荐配置）。
同 seed 配对差 + bootstrap CI(10000, seed=1234) + 双侧 p + Holm；
**CI 全负才算增益**。

**前沿（三设定平均 bpc）**

| 档 | K | 状态 | mean bpc |
|---|---|---|---|
| global_off（BASE） | 7 | 2,565,992 B | 2.5495 |
| slot_off | 7 | 2,565,992 B | 2.5211 |
| global_on | 9 | 4,143,032 B | 2.4424 |
| **slot_on** | 9 | 4,143,032 B | **2.4262** |

局部聚合单独就给 −0.0284 平均 bpc 且**状态零增加**（启用死状态，白得）。

**配对差（arm − BASE，越低越好）**

| 对照 | mean | 95% CI | Holm |
|---|---|---|---|
| slot_off / text | −0.0851 | [−0.0903, −0.0803] | ✅ |
| global_on / text | −0.2437 | [−0.2527, −0.2361] | ✅ |
| global_on / repeat | −0.0777 | [−0.1024, −0.0552] | ✅ |
| **slot_on / text** | **−0.2885** | [−0.2956, −0.2820] | ✅ |
| **slot_on / repeat** | **−0.0813** | [−0.1058, −0.0585] | ✅ |
| slot_off / bigram | 0.0000 | [0.0000, 0.0001] | — |
| global_on / bigram | +0.0001 | [0.0000, 0.0001] | — |
| slot_on / bigram | +0.0001 | [0.0000, 0.0001] | — |

诚实登记：bigram 上三档都有 **+0.0001 bit 量级**的统计显著退化
（Holm 过但 `gain=False`）。这是合成 bigram 已饱和、`back` 臂本就最优时，
多开专家付的微小聚合税；不包装成增益，也不隐藏。

**零新增状态 / resume**：四档 `state_bytes` 与 K 对应表完全一致，
`slot_shrink = K`，四档 checkpoint/resume 与整段一次跑
bpc/acc/state **逐位等价**。

## 四、长流：平台第三次被推后

200k 真实文本长流，与第三轮同口径对照：

| 档 | 首窗 | 末窗 | 末 6 窗 spread | 总 bpc | tok/s |
|---|---|---|---|---|---|
| global_off（arch3） | 3.9411 | 2.4338 | 0.5074 | 2.9282 | 2794 |
| **slot_on** | 3.6853 | **1.8330** | **0.9494** | **2.6427** | 2090 |

窗口尾部 `[2.8214, 2.1059, 1.8689, 1.8330]` 仍在明显下行，
`saturation_guard` = `still_improving`，状态恒 4,143,032 B，触顶衰减 0 次。

累计三轮：hash64 平台 3.29~3.40 → budget256 末窗 2.4338 →
**slot_on 末窗 1.8330**（均匀基线 8.0）。**1e9-token PA 现在确实还有
继续学的空间**，不再是「跑得完但学不到」。

代价如实登记：`deep` 的两条额外读出口 + 局部账本查询把单流吞吐从
2794 降到 2090 tok/s（−25%）。

## 五、把 1e9 铺到这颗 U 的 14 核上

`easycore/shards.py` 用 `ProcessPoolExecutor` 跑独立 seed 流。沙盒只有
3 逻辑核，实测 6 片 × 6000 步：**2.93× 加速**、aggregate 4000 tok/s，
分片 bpc 4.1956 ± 0.1373，每片 checkpoint 落盘且 shard0 与单流**逐位等价**。

线性外推到 E5-2690 v4 的 14 物理核（约 2090×14 ≈ 29k tok/s 聚合吞吐）：
**1e9 token 约 0.4 天（9~10 小时）**。这是线性外推的上界，不是实测承诺；
实际受内存带宽（76.8 GB/s 四通道）与 NUMA 绑定影响。

## 六、推荐配置（这颗 U 上跑 1e9）

```bash
# 18 条独立流铺满 14 核，每片可断点续
OPENBLAS_NUM_THREADS=1 numactl --cpunodebind=0 --membind=0 \
 python -m easycore --adapt-shards \
   --input corpus.txt --V 256 \
   --vocab-mode budget --slot-budget 256 \
   --gate-mode slot --deep on --readout rls --cap-policy decay \
   --shards 18 --workers 14 --shard-tokens 55555556 \
   --window 1000000 --out-dir shards/ --out evidence/run1e9.json
# 续跑：加 --resume（逐片从各自 npz 恢复）
```

若只想单流复现判定口径：

```bash
OPENBLAS_NUM_THREADS=1 numactl --cpunodebind=0 --membind=0 \
 python -m easycore --adapt-run --input corpus.txt \
 --V 256 --vocab-mode budget --slot-budget 256 \
 --gate-mode slot --deep on --cap-policy decay \
 --tokens 1000000 --window 100000 --save ck.npz
```

## 七、边界

- P0 默认档 bpc/state 与改动前逐位等价；`--verify-easy` **38/38**；
  9 项 `--verify`、10 项 `--verify-icsp`、27 轮 speak 结论均不推翻。
- 局部聚合仍是 AA/Hedge 形式，未采用第三轮否决过的「强行抬权重」。
  ⚠️ **本行「局部遗憾界与全局同阶」的说法已在第五轮被更正**：见
  `docs/EASY_ARCH_ROUND5.md` 与 `easycore/regret.py` —— slot 档的真实
  聚合损失只有平凡上界 `logK + 2B`（实测 B≈2.6×10⁶），即局部聚合
  以失去紧遗憾保证换取经验增益。
- 长流用循环 README 语料，会抬高 verbatim 记忆读数，不外推到真实
  1e9 独立语料；分片外推是线性上界，需实机复核。
- V=256 字节级、状态 4.14 MB，**不是 1B 参数模型**；全程无梯度、
  无优化器、无离线预训练；无任何规模质量或 SOTA 声明。
