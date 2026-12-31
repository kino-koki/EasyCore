# P4：opt-in 开启态账本缺口 —— 38×2 参数化断言矩阵

> 2026-12-31，执行深度研究路线图 P4（最后一项）。证据 `evidence/ledger_matrix.json`，
> 复现 `python -m harness.ledger_matrix`（全量，约 5 分钟）/ `--quick`、
> 自检 `python -m easycore --verify-matrix`。

## 一、先纠偏：历史"31/37"口径已过期

路线图与既有文档写的是「开启态 31/37，5 条历史解析账本守护不适用」。
**本轮实测不是这个数字**：

| 轴 | 实测 |
|---|---|
| `default`（全 off） | **38/38** |
| `optin`（全开注入） | **29/38** |

共 **9 条 FAIL**。原因是后续并入了 `ultra`（order=6）、`apex`（order=7）
等能力档断言，断言总数从 36/37 增至 38；旧数字未随分支更新。
本轮以实测矩阵为准，把 9 条逐条归类。

## 二、两轴与分类

`optin` 轴注入：`cap_mult=1` + `narrow_idx='on'` +
`kn_back`/`kn_backoff`/`kn_w`/`kn_w_low` 全开（六轮攻坚的完整开启态）。

| 分类 | 含义 | 条数 |
|---|---|---:|
| `INVARIANT` | 配置无关不变量，两轴必须全 PASS | **29** |
| `HARDCODED_LEDGER` | 写死 cap=4/int32 解析账本数值或状态区间的历史守护 → **不适用** | 8 |
| `THRESHOLD_BASELINE` | 能力增益阈值随对照组被注入而变化 → **未适配** | 1 |

**`NO_INVARIANT_REGRESSION` 通过**：29 条核心不变量
（`no_gradient`、`aa_regret_bound`、`prequential_causal`、`induction_recall`、
`mixture_additivity`、`no_capability_loss`、`real_text_learning` 等）
在开启态**逐条全过**，不存在真正的回归。

## 三、9 条逐条映射

| 断言 | 分类 | 不适用/未适配的具体原因 |
|---|---|---|
| `state_tradeoff` | HARDCODED_LEDGER | 0.65 比例阈值写死；窄指针压缩使 fast/balanced 变 0.669 |
| `deep_concentration_families` | HARDCODED_LEDGER | `analytic=1572912` 写死 cap=4；开启态 deep 344112 |
| `deep_wide_frontier` | HARDCODED_LEDGER | `analytic=3145776` 写死 cap=4；开启态 950320 |
| `state_bitexact_frontier` | HARDCODED_LEDGER | `ledger_ok` 里 `analytic=540720` 写死 cap=4+int32 |
| `sparse_cap_guard` | HARDCODED_LEDGER | `sizes[85]==an`（an=540720）写死 |
| `mem2_count_dtype` | HARDCODED_LEDGER | `ledger_ok` 的 analytic 写死默认 int32 指针的 mem2 账本 |
| `max_capability_frontier` | HARDCODED_LEDGER | ledger 写死；`14e6<state<16e6` 区间写死未压缩档 |
| `ultra_capability_frontier` | HARDCODED_LEDGER | ledger 写死；`120e6<state<130e6` 区间写死 |
| `apex_capability_frontier` | THRESHOLD_BASELINE | `min(gains)>=0.015` 因 ultra 对照被注入 opt-in 缩到 0.0066/0.0069 |

前 8 条是**同一类问题**：断言把"解析账本等于某个常数"当成正确性，
但逐位等价压缩（cap1 + narrow_idx）本就改变了状态字节数，常数自然失效。
第 9 条不同：apex 档自身已带 `cap1+KN+kn_w+narrow_idx` 联合默认，
注入不改变它；变的是**对照组 ultra** 被注入后变强，相对增益因此缩小。

## 四、参数化替代表达：两轴 9/9 全过

不改 `verify_easy.py` 主实现（保持默认轴 38/38 逐位不变），
改为给出**从架构常数 + 轴参数正向解析**的账本公式：

```
SparseCnt.state_bytes(S, cap_mult, idx_mode)
    = C·(1 + 2 + iw) + S·iw + 8               # col uint8 / val uint16 / nxt+head
    C = cap_mult·S,  iw = 2 if (idx_mode='auto' and C<65535) else 4

DeepBackoff.state_bytes(mode, cap_mult, idx_mode)
    = Σ_k SparseCnt(S_k, ...) + hist_len·8
    S_k 由 DEEP_S3/DEEP_S4、档位 scale、order 解析给出
    hist_len 由 ctx（contiguous 或 ultra/apex 长跨度）解析给出

Easy.state_bytes
    = res + ridge + mem + mem2 + P·8 + K·8 + mem.J·K·8
      + mem.J·8 + n_sleep·8·2 + K·8 + 2·8 + DeepBackoff
```

并**复制 Easy 构造的 `setdefault` 规则**：`apex` 档自带
`cap_mult=1` / `narrow_idx='on'` 联合默认，参数化必须按档覆盖轴参数，
否则会误判（这是实现过程中实际定位并修正的一个口径错误，已登记）。

对 9 条断言各建一条替代表达，核对 `analytic_deep == 实测 deep.state_bytes`、
`analytic_total == 实测 state_bytes`、`analytic_mem2_Zval == 实测 mem2.Zval.state_bytes`：

| 轴 | deep 账本 | 总状态 | mem2 账本 |
|---|---|---|---|
| `default` | 9/9 | 9/9 | 9/9 |
| `optin` | 9/9 | 9/9 | 9/9 |

**`SUBSTITUTES_BOTH_AXES` 通过**：解析账本在两轴都成立，
把"写死常数"升级为"按配置解析"，恢复"解析白得"的可信度。

### THRESHOLD_BASELINE 的补齐

`APEX_AXIS_INVARIANT` 通过：apex 档两轴 `state_bytes` 同为 **179137624 B**，
`cap_mult` / `kn_backoff` / `deep.kn_w` / `idx_mode` 四项配置完全相同。
这证明阈值失效来自对照组口径，**不是 apex 档能力退化**。

如实登记：本轮**不恢复** `min(gains)>=0.015` 这条原声明；
在开启态该阈值不适用，替代结论只到"apex 档两轴自身逐位等价"为止。

## 五、六条自动判据

| 判据 | 结果 |
|---|---|
| `MATRIX_COMPLETE` | 38 条 × 2 轴全覆盖 |
| `DEFAULT_AXIS_38_38` | ✓ |
| `NO_INVARIANT_REGRESSION` | ✓（29 条核心不变量全过） |
| `ALL_FAILS_CLASSIFIED` | ✓（9 条无一归类为 INVARIANT） |
| `SUBSTITUTES_BOTH_AXES` | ✓ |
| `APEX_AXIS_INVARIANT` | ✓ |

`--verify-easy` 默认轴 **38/38**、`--verify-cap` **11/11**、
`--verify-stat` / `--verify-probe` / `--verify-boundary` quick 全过；
本轮**新增矩阵与自检入口，不修改任何主实现数值路径**。

## 六、决策含义与口径红线

路线图 P4 的原目标是「恢复解析白得的可信度，避免未来优化破坏不变量」。
本轮以**参数化矩阵**达成：未来任何新增 opt-in 改动，都可跑
`--verify-matrix` 查看 38×2 矩阵与两轴解析账本，区分
"真回归"（INVARIANT 变红，必须修）与"账本口径不适用"（有替代表达，不是缺陷）。

若日后希望 `--verify-easy` 在开启态直接报 38/38，需要把 8 条写死常数
改成参数化解析式并给 THRESHOLD_BASELINE 一条新的相对判据——那是
**改主实现的独立工作**，会牵动既有断言措辞，本轮按"不破坏默认轴逐位不变"的
约束不做。

toy 机制层对照，不是可用模型、不是 SOTA 声明；无离线预训练、无梯度反传、
无优化器、无 checkpoint、无验证集调参；不宣称超越任何预训练模型、
不外推规模化质量。矩阵是两轴行为对照，不新增能力断言；
与 P0/P1/P2/P3/P5 的读数是各自成立的口径，不互相冲抵、不挑一张报。

**路线图至此 P0–P5 全部执行完毕。**
