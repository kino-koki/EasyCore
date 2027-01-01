# 架构第二轮：把「让它变得可用」做成 1B-token 级可运行过程

> 定位：机制层架构迭代，不是能力突破、不是 SOTA 声明、不外推规模化质量。
> 复现：`python harness/arch_round2.py` → `evidence/arch_round2.json`；
> 回归：`python -m easycore --verify-easy`（38/38，默认档逐位不变）。

## 零、先回答「这步该叫什么」

你叫它「预训练」不算错得离谱，但在本架构的红线下**严格说是另一个东西**：

| 名称 | 简称 | 含义 |
|---|---|---|
| Pre-training | — | 离线、静态数据集、梯度 + 优化器、产出 checkpoint。Easy 明确禁止 |
| **Prequential Adaptation / Prequential Learning** | **PA**（或 prequential） | **最贴切**：Dawid 1984 的 *prequential*（predictive sequential 合成词）与 prequential principle：一步超前预测 → 观测兑现 → 再更新，正是 `predict → observe` |
| Test-Time Adaptation / Training | **TTA / TTT** | 宽泛伞名：在推理/测试流上动态调整。Easy 属于无梯度、只改在线状态的子类 |
| Test-Time Regression / In-Context Regression | **TTR / ICR** | 2026 统一视角（Wang-Shi-Fox *test-time regression*、MIRAS、MesaNet、DeltaNet）：循环状态 = 在线拟合键→值的 **fast weights**，读出是解一个上下文内回归 |
| Readout Training | — | Reservoir / ESN 文献里的叫法：储备池冻结，只有线性读出 `Wout` 被训练，且是**一次闭式 ridge 解**，没有反传 |
| In-Context Learning | ICL | **不是**：ICL 不更新权重，Easy 更新在线快权重/计数账本 |

**建议本项目里就叫「预序适配（Prequential Adaptation, PA）」**，对外解释时说
「TTA / TTT 家族里的 test-time regression，机制上是 reservoir readout training」。
本轮新增的 `ChunkedRidge` 与 MesaNet 的 *locally optimal test-time training*
（累积充分统计量 + 分块并行）同构，但不是同一个东西：我们没有端到端 meta-training。

## 一、「1B」在本架构上唯一能成立的含义

- **1B 参数模型训练**：与 Easy 红线冲突。Easy 的全部静态权重由架构常数
  确定性展开（D=32, M=16, J=64, P=105），`trainable_params=0`；fp32+Adam
  的 1B 参数训练需 16–20 GB 优化器状态、约 `6·N·T` FLOPs，在
  E5-2690 v4（14c/28t, AVX2, 76.8 GB/s）上是月到年量级。
- **1B token 级预序适配（PA）**：本轮目标 —— 让一条真实的 10⁹ token
  字节流能在这颗 U 上**跑完、能断点续、状态有界、可观测**。

## 二、动手前发现的真正硬墙

用仓库 README 作真实语料跑到 ~90k token 时直接崩：

```
OverflowError: SparseCnt cap reached: n=16384 C=16384
```

`mem2` 的稀疏链表节点池 `C = 4·J² = 16384` 是**定容**的，长流下
(槽,token) 对必然填满。这是比吞吐更致命的问题：`--verify-easy` 的
短流断言永远碰不到，1e9 步却必然撞上。此前 `boundary_audit` 登记的
uint16 **SILENT saturation** 也在同一条长流路径上。

## 三、本轮改动（全部 opt-in，默认档逐位不变）

1. **热路径解析展开**（逐位等价）：`SpectralReservoir.addr` 缓存 `_addr`
   的 ks 判定，把每步 `np.clip/astype` 换成 `min(max(t,0),J-1)`；
   `absorb` 里选择性寻址器的 `np.eye(J)[prev_addr]` 广播乘换成单行赋值。
2. **`cap_policy='decay'`**：定容表触顶时按解析因子 1/2 衰减全部计数并
   压缩链表、丢弃归零节点，零新增分配、状态仍与 L 无关。默认 `'raise'`
   保留既有 fail-loud 语义。诚实登记：这引入**滑动窗口式遗忘**，
   非逐位等价；好处是把 SILENT saturation 显式化为受控衰减。
3. **`readout='chunk'`**：新增 `ChunkedRidge`，累积 Mesa 式充分统计量
   `G=Σγφφᵀ`、`B=Σγφyᵀ`，每 `chunk` 步解一次 `W=(G+ridge·I)⁻¹B` 后
   按 `decay` 衰减。与 MesaNet 分块并行同构；**块内 W 冻结（chunk-lag）**，
   不宣称与严格 prequential RLS 逐位等价，默认 `'rls'` 不变。
4. **`easycore/prequential.py`**：`ByteTokenizer`（UTF-8 字节级，零训练）、
   `PrequentialRunner`（窗口日志、npz checkpoint/resume、饱和守护）。
5. CLI `--adapt-run`：真实文本 → token 流 → 分次跑完 → 保存/恢复。

## 四、证据（evidence/arch_round2.json）

| 项 | 读数 |
|---|---|
| P0 默认档 | bpc / state 与改动前逐位等价；`--verify-easy` **38/38** |
| 热路径 | V=256 hash / rls **3018.6 tok/s**（改前 1854.6，1.63×），状态 489,320 B |
| chunk 读出 | 2297.3 tok/s，23 次 flush，bpc 与 rls 几乎相同（专家权重早锁定 `back`） |
| 200k 长流 | 不再崩溃；触顶衰减 **2 次**；bpc 4.2401 → 3.29~3.40 平台；acc 0.374 |
| 状态 | 全程恒 **489,320 B**，与 L 无关 |
| resume | 3000 步 checkpoint 后继续，与一次跑完 **bpc/acc/state 逐位等价**（rls 与 chunk 双档） |
| 饱和守护 | `expert_locked=True`（`back` 独占）；末 6 窗 bpc spread 0.281；uint16 未饱和 |

**关键诚实结论**：200k 步后 bpc 已进入平台，`back`（分层回退计数）独占
专家权重 —— 与 speak/p24–p27 的「能力天花板在特征/监督准则层，不在
solver 层」一致。**跑 1e9 token 在工程上可行，但在架构上不会新增能力**；
要让它有意义得翻 coverage ceiling，不是本轮的承诺。

## 五、在这颗 U 上直接开跑

```bash
# 单流 100 万 token（CPU 亲和 + 避免 BLAS 线程争用内存带宽）
OPENBLAS_NUM_THREADS=1 numactl --cpunodebind=0 --membind=0 \
  python -m easycore --adapt-run \
    --input corpus.txt --V 256 --vocab-mode hash \
    --readout rls --cap-policy decay \
    --tokens 1000000 --window 100000 --save ck.npz

# 断点续跑（同一配置）
OPENBLAS_NUM_THREADS=1 numactl --cpunodebind=0 --membind=0 \
  python -m easycore --adapt-run \
    --input corpus.txt --V 256 --vocab-mode hash \
    --readout rls --cap-policy decay \
    --tokens 1000000 --window 100000 --resume ck.npz --save ck.npz
```

**时间外推**（单流，沙盒实测 3018.6 tok/s 线性折算到 E5-2690 v4 的
单线程性能约 0.6–0.8×）：**约 4–6 天 / 10⁹ token**。14 核不能切分同一条
prequential 流（状态因果依赖），但可以按 18-seed 口径并行独立流做统计判定，
总吞吐近 14×。`--cap-policy` 默认在 `--tokens > 100000` 时自动为 `decay`。

## 六、边界

- 既有 38 项断言、9 项 `--verify`、10 项 `--verify-icsp`、27 轮 speak
  结论**均不推翻**；默认档任何数值/状态不变。
- 长流用 `np.resize` 循环复用语料，会抬高 verbatim 记忆读数，登记在案；
  真实 10⁹ token 语料需自行提供 `--input`。
- 无任何「规模质量」结论：V=256 字节级、状态 0.49 MB，不是 1B 参数模型，
  也不宣称可替代训练模型。
