# 第十三轮：排印规范化（最后一层"可用"）+ replay 口径正式裁决

> 2027-01-01 本地迭代收口。承接 `feat/easy-speaks`（`c28b1fc`）。
> 口径冻结于 `FREEZE13.md`；**主判据一字未改**（同 `talk.judge_one`、
> 同 32 组 = 8 prompt × 4 seed、同阈值、同基线、同 eval3/held4）；
> 生成/重排/修复/排印只引用训练流；`Easy` 架构代码不动；署名恒 `kino-koki`。
> 复现：`cd power_up13 && python detok13.py && python replay13.py
> && python final13.py`。

## 一句话结果

**最后一层"可用"缺口补上了，而且是零成本白得**：从训练流原文多数投票得
标点附着规则，把 `punct_space_error_rate` **1.0000 → 0.0000**、
`attach_consistency` **0.0000 → 1.0000**，同时
**32 组冻结主判据逐位一致**（`bitexact=True`）、`unk=0` 保持。
第一句话现在是正常英文排印：
`actions are pressing. However, it is executable.`

同时把悬了一轮的 replay 决策用 **4 seed × 8 轮 = 32 组**正式裁决：
`repaired` 质量优势**不显著**（Δhit3 +0.0099，CI 跨 0），
只有时延稳健更快（−51.0ms，CI 全负）→ **go=False，维持 `original` 默认**。

交付 **`ready_final2.py`**：`unk=0`、`attach=1.0`、
连续 8 轮 chat ALL=1.000、24 句长文，入口只读附加 **369 B** 规则表。

---

## 一、T1：排印规则只由训练流统计给出

从 `byte_corpus5.train_text` 逐标点统计前驱/后继是否空格，多数投票得解析规则
（**规则表 369 B**，不硬编码文案、不引用评估集）：

| 标点 | 前驱非空格 / 有空格 | 规则 | 训练流一致率 |
|---|---:|---|---:|
| `,` | 1171 / 1 | 前不加空格 | 0.9991 |
| `.` | 1718 / 51 | 前不加空格 | 0.9712 |
| `:` | 512 / 122 | 前不加空格 | 0.8076 |
| `)` | 804 / 3 | 前不加空格 | 0.9963 |
| `(` | 805 / 2 | 后不加空格 | 0.9975 |
| `!` | 18 / 8 | 前不加空格 | 0.6923 |

`, . ! ? ; : ) ] }` 与 `([{` 全部判为"不加空格"，
`? ; {` 一致率 1.0000。规则表状态 **369 B**。

### 三档对照（同 32 组，只换排印方式）

| 模式 | ALL | full | pure | unk | **err** | **attach** | 空格数 | retok 还原 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw`（第十二轮） | 1.000 | 0.5958 | 0.0144 | 0.0000 | **1.0000** | **0.0000** | 10.9 | 1.000 |
| `random_del` 随机删同量空格 | 1.000 | 0.6622 | 0.0083 | **0.1148** | 0.9193 | 0.0807 | 9.1 | **0.219** |
| **`detok_train` 训练流规则** | **1.000** | **0.5958** | **0.0144** | **0.0000** | **0.0000** | **1.0000** | 9.1 | **1.000** |

**对照把"少空格本身"排除掉了**：随机删掉**同样数量**的空格，
`attach` 只有 0.0807、`unk` 崩到 0.1148、`W.tokenize` 还原率仅 0.219
（把词粘起来导致分词变化）。所以改善**完全来自训练流标点结构**，
不是"空格少了看着顺眼"。

**逐位一致性校验**：`detok_train` 与 `raw` 的 ALL/G1–G4/full/pure/unk
**32 组逐项全同**（`bitexact=True`），因为 `W.tokenize` 用
`[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z\d]` 能还原同一 token 序列。
**这是展示层白得，不是能力突破**，按 FREEZE13 明确不包装。

样例：
```
raw  : actions are pressing . However , it is executable .
train: actions are pressing. However, it is executable.
```

**未处理项**：引号 `"` 的配对排印本轮**不做**（样例里仍是
`and " not " nor " cls.`），如实登记；`*` `-` `_` 等符号也保持独立 token。

---

## 二、T2：replay 口径正式裁决（32 组配对）

第十二轮单轮 8 连 chat 显示 `replay=repaired` 更优
（hit3 0.5342 vs 0.5085），但"输出即下一轮输入"会改变状态回放串、
与第九轮不再逐位等价，故未设默认。本轮扩成
**4 seed × 8 轮 = 32 组**（每 seed 从同一初始状态 `deepcopy` 出发，
只 boot 两次，干净独立），配对 bootstrap 10000 次 + 符号检验：

| | `original` | `repaired` |
|---|---:|---:|
| ALL / unk0 | 1.000 / 1.000 | **1.000 / 1.000** |
| mean hit3 | 0.5721 | **0.5821** |
| 每轮时延 | 1101.6ms | **1050.6ms** |
| 状态恒定 | ✓ | ✓ |

**Δhit3 = +0.0099，CI95 [−0.0112, 0.0331] 跨 0**；
符号检验 3 正 / 1 负 / **28 平**（多数轮次两种 replay 生成串本就相同），
p≈0.157 → **质量优势不显著**。
**Δlatency = −51.0ms，CI95 [−72.9, −27.7] 全负** → 更快是稳健的。

逐 seed 也印证不稳定：seed0/1 repaired 更优（+0.0257/+0.0365），
seed2 完全相同，seed3 反而 −0.0223。

**按 FREEZE13 判定 `go_repaired_optional = False`**：
维持 `original` 默认；`repaired` 只登记为「时延略优、质量无显著差异」
的可选开关，**不推荐为默认会话口径、不改冻结主入口默认**。
它确实违反"与第九轮逐位等价"的口径，收益又不够硬，归档即可。

---

## 三、最终入口 `ready_final2.py`

链路：`原始字节生成 → ngram8 造词修复（训练流 3-gram 选词）
→ 训练流标点规则 detok → 展示`；状态回放仍用**原始字节串**。

```bash
python ready_final2.py --mode first     # 冷启动到第一句话
python ready_final2.py --mode sentence --prompt "the namespace for a "
python ready_final2.py --mode chat      # 连续 8 轮，状态不重置
python ready_final2.py --mode long --sentences 24
# 可选：--detok off / --replay repaired
```

| 项 | 实测 |
|---|---|
| 三次冷启动 | `unk=0.0000` ×3、**`attach=1.0000` ×3** |
| 第一句话 | `actions are pressing. However, it is executable.` |
| 连续 8 轮 chat | **ALL=1.000**、hit3 0.5085、**unk0=1.000**、**attach1=1.000** |
| 长文 24 句 | **unk=0**、**attach=1.0**、hit3 0.5178、hit4 0.2305 |
| 峰值 RSS | 65,704 KB |
| 状态 | 5,505,544 B **+16,600 B 词表 +369 B 规则表**（只读） |

chat 明细里能直接看到正常排印：
`equivalent in the target, then hence.`、
`extend of assignment asked. If any of end to the same normal latter cls definitions parameters.`

### 两条口径差异必须说清，不连线比较

1. **环境波动**：本轮 boot 约 23.7s、首句约 1.1s、chat 约 1.06s/轮，
   明显慢于第十二轮的 14.5s / 0.76s / 0.66s；同一轮里 `detok13.py`
   的 boot 23.4s、pool 63.2s（历史 38.6s）同步变慢 →
   **是机器负载波动，不是排印带来的开销**（detok 只是字符串拼接）。
   不同轮次时延**不可连线比较**。
2. **长文起点不同**：`final13.py` 的 long 复用了跑过 8 轮 chat 的实例，
   hit3 0.5178 与第十二轮 0.5352 状态起点不同。
   补测 `evidence/long_bitexact.json`：两个**全新实例**、
   同 `seed_base`，仅切 `detok off/on`，得
   **hit3/hit4 逐位一致（0.5352 / 0.2454，与第十二轮完全相同）**、
   `attach` 0.0→1.0、`unk` 全 0、`n_words` 329→279（纯空格减少）。
   这才钉死"排印对质量零影响"。

---

## 四、便宜账与诚实登记

| 项 | 值 |
|---|---|
| 新增常驻状态 | **369 B** 规则表（词表 16,600 B 为第十二轮已有） |
| 排印耗时 | 纯字符串拼接，无新增模型计算 |
| `rank3` / ngram8 / 重排配置 | 一字不改、0 新增状态 |
| 无梯度/优化器/checkpoint/预训练语料/外部 LLM | ✓ |

**否决与登记**：
- `random_del` 排印否决（unk 崩到 0.1148、分词还原率 0.219）。
- `replay=repaired` 不设默认（质量不显著、口径变更不划算），仅时延更优如实记。
- 引号配对排印、`* - _` 符号贴附**未做**；`unk=0 + attach=1.0`
  是**词表形态 + 标点附着达标**，仍**不等于**文案级/语义级质量——
  句子仍不通顺（`modulo). 5. 5. If the identifier " or " _ _ rand object.`），
  会造出的都是真词但组合不自然。这条不包装。
- 「干净」与「排印」都是**展示层折中**，模型内部生成仍会造词；
  修复/排印串不回写状态（默认 `original`）。
- 词表与标点规则只来自 `byte_corpus5.train_text`（训练流原文），
  **入口不构造、不持有任何评估集**；评估单向用于判定。
- 上轮文件未回改，before 可复现；配置哈希见 `evidence/config_sha256.txt`。

---

## 五、口径红线

- **主判据一字未改**；pure 仍是记录轴，不替代 eval3/held4/阈值/基线。
- 生成/重排/修复/排印只引用训练流；评估集信息单向用于判定，无循环。
- 训练/评估整体文本隔离不变；沿用第五轮精确表述。
- `Easy` 架构未动 → E1 闭式等价性、全部理论断言、E4/E5 证据原样成立；
  **不推翻 P2 与第五~十二轮全部结论**（本轮是训练流统计的又一次正向应用）。
- 仍是 toy 机制层系统：V=104 字节级、5.5MB、CPU。
  **不宣称组合泛化、语义/文案级质量、规模化质量或超越任何预训练模型**；
  README「建议还是去用 Mamba」口径保留。

---

## 六、产物与复现

| 文件 | 内容 |
|---|---|
| `FREEZE13.md` | 两缺口、排印规则、三对照、replay 32 组判定规则 |
| `detok13.py` | 训练流标点规则、三档对照、逐位一致性校验 |
| `replay13.py` | 4 seed × 8 轮配对裁决、bootstrap/符号检验 |
| **`ready_final2.py`** | **最终排印版入口（不内嵌评估集）** |
| `final13.py` | 冷启动、连续 8 轮、长文、RSS 实测 |
| `evidence/detok13.json` / `replay13.json` / `final13.json` / `long_bitexact.json` | 全部读数 |

```bash
cd power_up13
python detok13.py
python replay13.py
python final13.py
python ready_final2.py --mode first
```
建议 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ...` 单线程 BLAS。
