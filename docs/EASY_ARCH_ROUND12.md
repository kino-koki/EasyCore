# 架构第十二轮：漂移调制的衰减率（稳定流少忘、切换流快忘）

> 定位：**针对 arch11 代价的一次机制追问**，opt-in、默认逐位不变。
> 复现 `python harness/arch_round12.py`（18 seeds）→
> `evidence/arch_round12.json`；子档 `--quick` / `--ledger` / `--selftest`。
> 回归 `--verify-easy` 38/38。术语仍是 **预序适配（PA）**。

## 一、要解决的问题

arch11 的 `ncont_mode='window'` 用固定 `λ = 1−1/(KLOCAL·V)`
松绑被 A 锁死的累计低阶分布，48k 锚文本 4/4、`random_bytes`
伤害下降；但 `window − cumulative` 配对差显示主流语料
（Apache / GFDL / `python_code` / `boost_copyright`）显著略差
**0.010~0.017 bit**。准确读法是"降方差、把坏尾巴拉回来，付一点聚合税"。

本轮问：能否让衰减率**由状态自身解析调制** —— 稳定流少衰减（少付税）、
领域切换时快衰减（保住尾部修复）？

## 二、改动（`ncont_mode='adaptive'`，opt-in）

复用 arch11 的两份接续计数：累计口径 `ncont`（由既有
`enable_ncont()` 增量缓存给出，+2V 字节，已进 checkpoint）与
有效窗口口径 `ncont_win`（+8V 字节）。每步 `observe/write`：

```
cos = (ncont_win · ncont) / (‖ncont_win‖·‖ncont‖ + 1e-12)
g   = 1 + (1 − cos)                 ∈ [1, 2]
λ_t = 1 − (1 − λ0)·g ,  λ0 = 1 − 1/(KLOCAL·V)
```

- `cos→1`（累计与窗口一致，分布稳定）→ `g→1`，衰减率回到 λ0，
  有效窗口 1024
- `cos→0`（领域切换 / A 的计数在污染 B）→ `g→2`，衰减率加倍，
  有效窗口缩到 512
- **上下界由余弦结构本身给出，不是拟合超参**；零梯度、
  严格 prequential（只影响下一步 predict）；只用已 checkpoint 的状态，
  resume 逐位等价

**机制确实在动**（本地诊断）：在 A 上适配后切到 B，
`g` 从稳定流的 ≈1 升到 `GPL-3 1.316`、`boost_copyright 1.348`、
`random_bytes 1.275`（全域 >1.01 占比 100%）。代价登记：
新增 **2560 B** 常驻状态（4,143,032 → 4,145,592），
每步多一次 V 维点积与两次范数。

默认 `ncont_mode='cumulative'` 与 `window` 档逐位不变，
P0 bpc `1.818290541560713`，`--verify-easy` 38/38。

## 三、预注册判定（开工前冻结）

完全复用 arch10/11 口径，**不挑候选、不换相位**：

| 项 | 值 |
|---|---|
| ARMS | `cumulative` / `window` / `adaptive` |
| 适配语料 | single=A，L_ADAPT = 12000 / 48000 |
| B | 4 锚文本 + `python_code` + `boost_copyright` + `random_bytes` |
| SEEDS | 18 (0..17)，同 seed 同一段 B，L_EVAL=4000 |
| STAT | 配对 bootstrap CI(10000, seed=1234) + Holm |
| **PRIMARY 1** | `adaptive` 在 48k 的锚文本 4/4 增益 |
| **PRIMARY 2** | 三档两 L 下 `random_bytes` 仍无显著增益 |
| **KEY** | `adaptive − window` 配对在主流语料上**不显著变差**（把 arch11 的 0.01 bit 税压回去） |

### 判定结果：**两个 PRIMARY 全过，但 KEY 失败 —— 明确负结果**

`18 seeds × 3 档 × 2 L × 7 B = 108` 个作业，
`confirm.elapsed_s = 1075.6`（本次续跑进程口径；
作业级缓存跨了两次会话，不是总墙钟）。

48k 锚文本 `warm − cold`（负 = 增益）：

| B | cumulative | window | **adaptive** |
|---|---|---|---|
| GPL-3 | −0.2272 | **−0.2672** | −0.2662 |
| Apache-2.0 | −0.2664 | **−0.2921** | −0.2914 |
| GFDL-1.3 | −0.2992 | **−0.3328** | −0.3324 |
| debian copyright | −0.0117（噪声） | **−0.0380 ✅** | −0.0331 ✅ |

- `PRIMARY_adaptive_48k_anchor_4of4 = True`、`PRIMARY_random_bytes_no_gain = True`
- `window_48k_anchor_4of4 = True`、`cumulative_48k_anchor_4of4 = False`
  `window − cumulative` 两组配对读数与 arch11 **逐位一致**，
  口径复现无误；P0 bpc `1.818290541560713` 逐位等价，
  三档 resume 全部等价，`--verify-easy` 38/38。

### KEY 失败：漂移调制没有把税压回去

`adaptive − window` 在 48k 的 7 个 B 上**全部 CI 全正**（显著略差）：

| B | 配对差 (bit) | CI |
|---|---|---|
| GPL-3 | +0.00182 | [+0.00073, +0.00301] |
| Apache-2.0 | +0.00125 | [+0.00073, +0.00182] |
| GFDL-1.3 | +0.00100 | [+0.00069, +0.00133] |
| debian copyright | +0.00588 | [+0.00466, +0.00710] |
| `python_code` | +0.00134 | [+0.00096, +0.00176] |
| `boost_copyright` | +0.00150 | [+0.00100, +0.00198] |
| `random_bytes` | +0.00239 | [+0.00143, +0.00335] |

`KEY_adaptive_minus_window_mainstream_not_worse = False`、
`adaptive_beats_window_any = 0`、`adaptive_beats_window_holm = 0`。

**读法**：机制确实在动（切换到 B 时 `g` 升到 1.27~1.35），
但余弦偏离在这些语料上长期偏大，等于把固定窗口档又"稍微多衰减了一点"
（有效窗口从 1024 缩到 ~700），结果是**普遍再付 0.001~0.006 bit**。
比 arch11 相对 cumulative 的 0.010~0.017 bit 税小一个量级，
但方向是错的——稳态不需要额外衰减，只在真正切换的瞬间需要，
而余弦是全局统计量、区分不了这两者。

**结论：`window` 仍是三档里最稳的推荐档**，`adaptive` 保留为 opt-in
对照，不进推荐配置。这是本轮最值钱的负结果：**用状态自身调制衰减率
这条自由度试过了，没有收益**。

### 账本

| | cumulative | window | adaptive |
|---|---|---|---|
| state_bytes | 4,143,032 | 4,145,080 | **4,145,592（+2560）** |
| resume 逐位等价 | ✅ | ✅ | ✅ |
| 每步额外开销 | — | V 维乘 λ | +V 维点积/两次范数 |

CLI `--ncont-mode adaptive` 冒烟通过（state 2,568,552 B 于轻量档）。

## 四、工程

- CI `evidence` job 新增 `arch12 quick (repo-corpus selftest)`，
  沿用 `EASYCORE_FORCE_REPO_CORPUS=1` + `--selftest` 输出隔离。
- 沿用 arch11 的**作业级断点缓存**（108 个作业逐个落盘，
  `/data/workspace/arch_round12_jobs.json`，仓库外不提交）。
- 账本子档 `--ledger` 登记三档状态、resume 等价、P0 逐位等价。

**已实机验证**：`workflow_dispatch` run `53286689964`（`44650c6`）
`completed success`，`fast` / `full` / `evidence` 三 job 全绿，
`evidence` **18/18 步**（含新增的 `arch12 quick` 回退语料自检）。

## 五、边界

- 默认档逐位等价、`--verify-easy` 38/38；arch1~11 与 27 轮 speak
  结论不推翻。
- 仍是 PA：无梯度、无优化器、无离线预训练、`trainable_params=0`；
  V=256 字节级，不是 1B 参数模型。
- 语料全是本地英文技术文档 / 许可证 / Python 源码 / 版权清单，
  不外推到口语、中文、跨语言；不宣称语义理解、语言建模能力或 SOTA。
