# 架构第十一轮：动一次状态机制 —— 接续计数的有效窗口口径

> 定位：**自 arch4 以来第一次真正的状态机制改动**。
> 复现 `python harness/arch_round11.py`（18 seeds）→ `evidence/arch_round11.json`；
> 子档 `--quick` / `--ledger` / `--selftest`。回归 `--verify-easy` 38/38。
> 术语仍是 **预序适配（PA）**。

## 一、为什么这次算"换架构"

前十轮反复把结论推到「不改状态/特征机制的前提下所有旋钮已穷尽，
再进一步是换架构」。arch10 用 18-seed 正式判定把这件事钉死了：
增益是有领域边界的上下文结构，`random_bytes` 无结构流强有害，
长适配后 debian 增益衰减到噪声。

本轮按 **arch8 更正后的微观机制** 动刀：`combo` 档的低阶回退分布
`p_low` 来自接续计数 `ncont[tk]`（tk 作为**不同上文**的后继出现过
多少种），它作为 `back` / `deep.base` / `deep.steep` 三处的回退基座。
原实现是**全历史累计**（`ncont` 增量缓存或 `count_nonzero(Zval, axis=0)`
即时扫描），适配语料 A 跑完即被 A 的分布锁死；评估流 B 只新增极少量
fresh 事件，4000 步内几乎改不动它 —— 这正是「A 的计数污染 B 的低阶
回退分布」的微观对应物。

## 二、改动（`ncont_mode='window'`，opt-in，默认逐位不变）

```
每步（observe 的 write 阶段）： ncont_win *= λ
fresh（新增 (slot, tok) 对）时： ncont_win[tk] += 1
p_low = (ncont_win + 0.5) / (ncont_win.sum() + 0.5·V)   # Jeffreys 不变
λ = 1 − 1/(KLOCAL·V) = 1 − 1/1024                     # 有效窗口 W=1024
```

- `KLOCAL=4` 是既有架构解析常数（SGC 短程因果卷积窗口长度），
  `W = KLOCAL·V` 解析给出，**不是拟合超参**
- 衰减只在 `observe` 的 `write` 阶段发生，严格 prequential，
  只影响下一步 `predict`，无未来信息
- 零梯度、零优化器、零离线预训练；K 与遗憾界不变
- `ncont_win` 进 checkpoint（`mem_ncont_win`），四档 resume 逐位等价
- **代价如实登记**：新增 `8V` 字节 fp64 常驻状态（V=256 时 **2048 B**），
  `state_bytes` 从 4,143,032 → 4,145,080 B

默认 `ncont_mode='cumulative'` 时 `ncont_win=None`，`_components`
走原两档路径，**P0 默认档 bpc 逐位等价**、`--verify-easy` 38/38。
CLI 加 `--ncont-mode`（`--adapt-run` / `--adapt-shards` 同步）。

## 三、预注册判定（开工前冻结）

完全复用 arch10 的口径，**不挑候选、不换相位**：

| 项 | 值 |
|---|---|
| ARMS | `cumulative`（arch10 的 combo，对照）/ `window` |
| 适配语料 | single=A，L_ADAPT = 12000 / 48000 |
| B | 4 锚文本 + `python_code` + `boost_copyright` + `random_bytes` |
| SEEDS | 18 (0..17)，同 seed 同一段 B，L_EVAL=4000 |
| STAT | 配对 bootstrap CI(10000, seed=1234) + Holm；CI 全负才算增益 |
| **PRIMARY 1** | `window` 在 L=48000 的**锚文本 4/4 增益**（arch10 为 3/4） |
| **PRIMARY 2** | `random_bytes` 在两档两 L 下**仍无显著增益**（不得靠低阶作弊换增益） |

### 判定结果：**两个 PRIMARY 全过，但不是"全面变强"**

`18 seeds × 2 档 × 2 L × 7 B = 72` 个作业，3072 秒，全部完成。

| `warm − cold` (bit) | cumulative 12k | **window 12k** | cumulative 48k | **window 48k** |
|---|---|---|---|---|
| GPL-3 | −0.2341 | −0.2567 | −0.2272 | **−0.2672** |
| Apache-2.0 | −0.2690 | −0.2808 | −0.2664 | **−0.2921** |
| GFDL-1.3 | −0.2648 | −0.2781 | −0.2992 | **−0.3328** |
| debian copyright | −0.1224 | −0.1410 | **−0.0117（CI 跨 0）** | **−0.0380 ✅** |
| `python_code` | −0.1441 | −0.1464 | −0.0600 | −0.0814 |
| `boost_copyright` | +0.0288 | +0.0288 | +0.1888 | +0.1741 |
| `random_bytes` | +0.6481 | +0.5350 | +0.9701 | +0.8775 |

- **`PRIMARY_window_48k_anchor_4of4 = True`**：arch10 的 3/4 缺口被补上。
  debian 在 48k 从 `−0.0117, CI[−0.0357,+0.0119]`（噪声）
  变成 `−0.0380, CI[−0.0637,−0.0124]`（Holm 显著增益）。
- **`PRIMARY_random_bytes_no_gain = True`**：四个格子全部显著受害。
  窗口档没有靠低阶作弊换增益；更妙的是它把无结构流上的**伤害**
  从 +0.9701 降到 +0.8775（−0.0920，唯一一个配对显著改善）。
- **`cumulative_48k_anchor_4of4 = False`** 与 arch10 逐位一致，
  `cumulative__12000` 四个 Δ 也与 arch9/arch10 完全对得上，口径无误。

### 必须说清的代价：配对差不支持"全面变强"

`window − cumulative` 同 seed 同 B 配对（负 = 新架构更好）在 L=48000：

| B | 配对差 | CI | 结论 |
|---|---|---|---|
| GPL-3 | −0.0029 | [−0.0102, +0.0032] | 噪声 |
| Apache-2.0 | **+0.0104** | [+0.0077, +0.0128] | 显著略差 |
| GFDL-1.3 | **+0.0122** | [+0.0106, +0.0139] | 显著略差 |
| debian copyright | +0.0053 | [−0.0010, +0.0118] | 噪声 |
| `python_code` | **+0.0168** | [+0.0136, +0.0199] | 显著略差 |
| `boost_copyright` | **+0.0163** | [+0.0132, +0.0195] | 显著略差 |
| `random_bytes` | **−0.0920** | [−0.0955, −0.0884] | 显著更好 |

`window_48k_beats_cumulative_anchors = 0`、
`window_48k_all_pairs_gain = 1`（唯一是 `random_bytes`）。

**准确读法**：窗口口径把"累计低阶分布被 A 锁死"松绑后，
**分布的方差降了**——最坏的尾巴（debian 长适配、无结构流）被拉回来，
代价是已经学得不错的主流语料上略付 0.01~0.017 bit 的聚合税。
净效果是 4/4 判据过、边界更稳，**不是**在每篇文本上全面超过旧档。
这个 0.01 bit 量级的退化不藏、不包装。

### 账本（`--ledger`）

| | cumulative | window |
|---|---|---|
| state_bytes | 4,143,032 | **4,145,080（+2048）** |
| `ncont_lam` | — | 0.9990234375 |
| resume 逐位等价 | ✅ | ✅（`mem_ncont_win` 入档） |
| P0 bpc | **1.818290541560713**（逐位等价） | 同 |

`--verify-easy` 38/38；K 与遗憾界不变；CLI 冒烟
`--ncont-mode window` 与 `--adapt-shards` 均通过。

## 四、工程

- CI `evidence` job 新增 `arch11 quick (repo-corpus selftest)`，
  沿用 `EASYCORE_FORCE_REPO_CORPUS=1` + `--selftest` 输出隔离到 `/tmp`。
- 账本子档 `--ledger` 登记状态增量、`ncont_lam`、resume 等价、
  checkpoint 是否含 `mem_ncont_win`、P0 逐位等价。
- `confirm()` 增加**作业级断点缓存**（`/data/workspace/arch_round11_jobs.json`，
  `quick`/`--selftest` 隔离到 `/tmp`）：72 个作业逐个落盘，
  会话中断后只补跑缺失作业。正式判定中途断过一次，
  靠缓存续跑完成，未重算任何已完成 seed；缓存文件在仓库外，不提交。

**已实机验证**：`workflow_dispatch` run `53272965764`（`b8ae497`）
`completed success`，`fast` / `full` / `evidence` 三 job 全绿，
`evidence` **17/17 步**（含新增的 `arch11 quick` 回退语料自检）。

## 五、边界

- 默认档逐位等价、`--verify-easy` 38/38；arch1~10 与 27 轮 speak
  结论不推翻。
- 仍是 PA：无梯度、无优化器、无离线预训练、`trainable_params=0`；
  V=256 字节级，不是 1B 参数模型。
- 语料全是本地英文技术文档 / 许可证 / Python 源码 / 版权清单，
  不外推到口语、中文、跨语言；不宣称语义理解、语言建模能力或 SOTA。
- 窗口档是 opt-in，不进默认配置；其增益/代价必须按预注册判据读，
  不按个别语料挑数。
