# 第三轮攻坚：稀疏节点池解析压缩（质量逐位不变，状态砍 65%）

> 2026-12-30，承接 `docs/KN_CONTINUATION.md` 与 `docs/KN_CONTINUATION_FRONTIER.md`。
> 目标仍是「免预训练模型的能力/质量轴同时保持便宜」；本轮攻的是**便宜轴**，
> 且收获是**逐位等价的白得**，不是能力换状态。证据 `evidence/kn_cap_mult.json`。

## 一、发现：节点池严重过分配

`SparseCnt` 的节点池 `C = KLOCAL·S = 4S`（KLOCAL=4 为架构常数），
每节点 7 字节（col uint8 + val uint16 + nxt int32）+ head 4 字节/槽。
但实测 65k 长流真实文本上：

| 档 | deep 表最大 nnz/C | mem2 最大 nnz/C |
|---|---:|---:|
| `on` | 0.1893 | 0.1676 |
| `wide` | 0.0953 | 0.1676 |
| `max` | 0.0478 | 0.1676 |

即**节点池 5%~19% 都没用到**，而它正是 deep 档状态的大头（`wide` 3.14MB/3.57MB、
`max` 14.34MB/15.11MB）。

关键性质：`SparseCnt` 是**精确链表、不丢任何计数**，只要 `C ≥ nnz` 就与更大节点池
**逐步逐位等价**；触顶则抛 `OverflowError`（fail-loud，不会静默劣化）。
因此把 `C` 压到 `S`（`cap_mult=1`）是安全的解析改动，不是近似。

## 二、结果：状态砍 65%，loss 逐位不变

| 档 | cap=4 | cap=1 | 省 | 逐位等价 |
|---|---:|---:|---:|---|
| `on` | 2.000 MB | **0.968 MB** | 52% | `max\|Δloss\|=0` |
| `wide` | 3.573 MB | **1.509 MB** | 58% | `max\|Δloss\|=0` |
| `max` | 15.108 MB | **5.474 MB** | 64% | `max\|Δloss\|=0` |

核验覆盖：合成 bigram/trigram/random/repeat 12 对、真实文本 8192 两语料 6 对、
16k 与 65k 长流全部逐位相同；`--verify-cap` 的 `analytic_ledger` 逐项核对
`Σ(C·7+S·4+8)+hist` 与 `state_bytes` 完全一致；K、遗憾界、槽数、阶数、浓度、
因果性、零训练纯度全部不动。

65k 长流上 `cap_mult=1` 的**最大实测 nnz/C = 0.7570**（`on` 档英文），
所有设定 `nnz < C`、`ok=True`，无一次触顶。

## 三、联合前沿：能力/质量与便宜同时到手

把第二轮 KN 接续计数与本轮节点池压缩叠加（`cap_mult=1` + `kn_back/kn_backoff`）：

| 配置 | 状态 | 英文 16k | Python 16k | 英文 65k | Python 65k |
|---|---:|---:|---:|---:|---:|
| 原 `max`（基线） | 15.11MB | 2.5547 | 2.4321 | 2.2699 | 1.7583 |
| `max` + KN + cap1 | **5.47MB** | **2.5243** | **2.4163** | **2.2515** | **1.7482** |
| `wide` + KN + cap1 | **1.36MB** | 2.5606 | 2.4425 | 2.2966 | 1.7875 |
| `on` + KN + cap1 | **0.82MB** | 2.5851 | 2.4638 | 2.3401 | 1.8208 |
| `default` + KN + cap1 | **0.27MB** | 2.9582 | 2.8101 | 2.8131 | 2.1981 |

- **`max`+KN+cap1 全面优于原 `max`**：四设定 bpc 各低 `0.0101~0.0304`，状态省 **64%**
- **`wide`+KN+cap1 以 1.36MB 逼近原 15.11MB 的质量**：16k 差 `0.0059/0.0104 bit`、
  65k 差 `0.0267/0.0292 bit`，状态省 **91%**
- `on`+KN+cap1 仅 0.82MB（省 95%），65k 仍达 `2.3401/1.8208`

相对把平滑系数扫到最优的同类免预训练在线计数模型，`max`+KN+cap1 四设定
低 `0.5490~0.7148 bit`。

## 四、落地开关

```python
Easy(deep='max', cap_mult=1, kn_back='on', kn_backoff='on')  # 能力最优，5.47MB
Easy(deep='wide', cap_mult=1, kn_back='on', kn_backoff='on') # 前沿甜点，1.36MB
Easy(cap_mult=1, kn_back='on')                                # 最便宜，0.27MB
```

`cap_mult` 默认 `KLOCAL=4`，**所有既有档逐位不变**；只作用于 `DeepBackoff` 的
哈希稀疏表。`cap_mult_mem2` 单独保留为对照开关（见下）。

```bash
python3 -m easycore --verify-cap     # 6/6 PASS，专验 opt-in 口径
python3 -m easycore --verify-easy    # 36/36 PASS，基线守护不动
```

## 五、负结果与边界（不删不藏）

1. **`cap_mult_mem2=1` 触顶、否决**：`mem2` 是 V² 双射槽（V=65 时 4225 槽），
   饱和合成语料上 `nnz` 可达槽数以上，实测 `OverflowError: SparseCnt cap reached:
   n=4225 C=4225`。`SparseCnt` fail-loud 而非静默丢计数，正是设计意图；
   故 mem2 节点池保持 `KLOCAL=4`，`cap_mult` 只压 deep 表。
2. **开启态 36 断言为 31/36，5 条 FAIL 全是历史解析账本守护**：
   `deep_concentration_families` / `deep_wide_frontier` / `state_bitexact_frontier` /
   `sparse_cap_guard` / `max_capability_frontier` 里写死了 `cap=4` 的
   `analytic_state_bytes` 与 ledger 数值；开启 opt-in 后状态本就应更小，
   属守护口径不适用，**不是能力退化**。核心能力/理论 31 条
   （`no_gradient`、`aa_regret_bound`、`prequential_causal`、`induction_recall`、
   `mixture_additivity`、`no_capability_loss`、`real_text_learning` 等）全过；
   新增 `--verify-cap` 六条专验 opt-in 自己的等价性、未触顶、账本、纯度与 KN 联合增益。
3. **墙钟**：`cap=1` 无额外每步计算（只改分配容量），KN 的约 +8% 代价仍在。
4. **fail-loud 边界**：`C ≥ nnz` 是逐位等价的成立条件；更长流或更高多样性语料
   触顶会明确抛错，不会静默降质。65k 实测余量最大 0.7570，如实登记。
5. 既有 `V>256`（uint8 col）、uint16 计数 65535 饱和、`ridge` 快权重状态
   （约 156KB，真实文本上 `fast` 臂不贡献但属架构组成）等边界不变。

## 六、口径红线（与前两轮一致）

toy 机制层对照，不是可用模型、不是 SOTA 声明；无离线预训练、无梯度反传、
无优化器、无 checkpoint、无验证集调参；结论仅在字符级 prequential bpc、
两类真实文本、四个设定内成立，对照组是仓库已登记的免预训练在线计数模型与本架构各档；
不宣称超越任何预训练模型、不外推规模化质量；与 18-seed 全轴判定、
ICSP-FREE 10 断言、`--verify-easy` 36 断言是各自成立的口径，不互相冲抵、不挑一张报。

## 七、与同期 `ultra` 档合并后的复验

本分支同期并入第十七轮 `ultra` 档（order=6、长跨度 `ctx`、槽饱和缩放）。
在合并后的代码上复验，`cap_mult` 与新阶数/上下文完全正交：

- `--verify-cap` **6/6 PASS**；`--verify-easy` **37/37 PASS**
  （含新增的 `ultra_capability_frontier`）
- `ultra` 档 `cap=4 → cap=1`：16k 两语料 `max|Δloss| = 0.00e+00`，
  状态 **126.26MB → 43.68MB（省 82.6MB / 65%）**
- `ultra` + KN + cap1：英文 16k `2.4873`、Python 16k `2.3668`

`ctx` 只改槽号的上下文延迟、`cap_mult` 只改节点池容量，两者不互相干扰；
`DeepBackoff.__init__` 同时接受 `ctx` 与 `cap_mult`，默认均为原口径。
