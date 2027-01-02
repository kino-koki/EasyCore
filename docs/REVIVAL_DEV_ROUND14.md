# 第三十六轮：把最后一个待复核孤儿真复活（分支主题内的机制开发）

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND13.md](REVIVAL_DEV_ROUND13.md)。
> `origin/main` 本轮静止在 `63f79809`，**没有新提交可合**；因此不再追主线，
> 回到分支本身做一件此前一直挂着的事。
> 本轮仍不向 `main` 推送、不回改历史提交、不改署名口径。

---

## 一、这次不是审计维护，是补机制

前几轮把「登记层跟随 main 的漂移」做成了可精确化的闭环。但账本里
始终留着一个 `NEEDS_REVIEW`：`easycore/core_forever7.py`——谱主干历代
实现里唯一既无 import 消费者、又无 CLI / 外部底座 / 审计模块理由的
模块。前几轮如实写「不洗白不删除」，本轮给它**可核验的理由**：
真跑它的机制，而不是手写一条分类。

`core_forever7.SplitWriteBlock` 是 v6 负结果的正面回应：v6 软散射
让 bpc 变好却把检索 EM 打崩，根因是两条读出共用状态时**写入规则互斥**。
v7 把 4096 B 状态沿 `DV` 维切成两个独立 O(1) 递推：

| 区 | 写入规则 | 读出 |
|---|---|---|
| 精确区 `S[:,:,:8]` | 硬覆盖 `S[j,:8] ← v_t[:8]`，永不散射 | `o_r`（检索） |
| 统计区 `S[:,:,8:]` | `λS + (1−λ)·p_t⊗v_t[8:]` fast-weight 累积 | `o_q`（质量） |

## 二、四条新机制断言（合成口径，`revive.py` 真跑）

1. **`step()` ↔ `forward()` 逐位一致**：独立用 `step()` 逐步递推
   L=96 步，与 `forward(train=False)['S']` 比对，
   `max|Δ| = 0.00e+00`。两条实现路径同一恒等式。
2. **双区解耦的因果对照**：改统计区超参 `lam: 0.9→0.5` 与散射分布
   `qctx: 1.5→0`，精确区变化都是 **0.0e+00**，统计区随 lam 变化
   `9.78e−03`；精确区每个槽等于该槽最后一次硬覆盖写入的 `vt[:H]`
   （64 槽逐槽 `array_equal`）；`step` 层改 `vt[:H]` 不动统计区、
   改 `vt[H:]` 不动精确区。这是「写入规则解耦」的直接反事实证据。
3. **算子与梯度**：`_shift` / `_shift_bwd` 点积转置误差
   `2.22e−16`；`_rms_bw` 有限差分梯度相对误差 `5.53e−11`。
4. **状态常量**：`state_bytes == 4096`。如实登记口径差异——
   这是 fp32 声明，合成口径下 `S` 为 float64、实际 `8192 B`。

复活模块 **8 → 9**，机制断言 **8 → 12**，耗时 0.33 s；
`modules_verified` 增加 `easycore/core_forever7.py`。

## 三、孤儿账本：理由必须能复跑

`orphan_ledger` 新增 `REVIVED_MECHANISM` 类别，但**理由不是手写白名单**：
每次 `ledger()` 都在**干净子进程**里真跑 `revive.run()`，取其
`modules_verified` 作为允许集合，并要求 `ALL_PASS=True`。用子进程
是为了避开 `compat.install()` 的进程级污染（这正是第二十六轮
`claim_audit` 抓到过的坑）。

**但收敛时出现了一个更好的结果**：`reverse_deps` 重生成后，
`revive.py` 真的 import 了 `core_forever7`，反向图里出现真实代码边，
它**直接脱离孤儿集合**——所以 `REVIVED_MECHANISM` 类别当前计数为
0，9 个复活模块全部 `n_revived_with_real_edges=9`。
真复活的首选证据本来就该是真实代码边，账本类别只是「仍无消费者但
被真调用」的兜底；因此 `REVIVED_MECHANISM_VERIFIED` 精确化为：
任何落到该类别的路径必须在复活集合内、且复活集合至少有一个模块
凭真实代码边脱离孤儿集合，不硬要求类别计数 ≥1。

结果 **NEEDS_REVIEW 1 → 0**，50 个孤儿全部有可核验理由：
`CLI_ENTRY 25 / SELF_CONTAINED_SCRIPT 13 / EXTERNAL_SUBSTRATE 5 /
BURIED_EXECUTABLE 5 / AUDIT_MODULE 1 / BUILD_TOOL 1`。

## 四、实时读数

| 项 | 值 |
|---|---:|
| 登记层 | 92 项（76 py + 16 契约） |
| 导航入口 | 42 |
| 复活模块 / 机制断言 | **9 / 12** |
| 孤儿 / 待复核 | **50 / 0** |
| 跨文档引用 | 140 md / 460 条 / 9 个已登记断点 |
| 可复现契约 | 19（14 可重生成 / 5 归档 / 42 仓库外） |
| 统一验收 | **167 项统一验收 ALL_PASS** |

`verify_registry` 15/15、核心 9/9、`MERGE_COMPATIBLE=True`、
`MAIN_DIFF_SIGNATURE_ONLY` 验过 47 个纯署名改写 / **0 未解释**，
署名旧名残留 0。

## 五、口径红线

`revive.py` 的 `run_psi2` 仍是 `numpy.default_rng` 合成替身；
本轮新增读数**只证明机制恒等式与结构属性**，不是实验复现、
不是能力结论、不判定任何契约的赢/平/输，不宣称 bpc 或规模化质量。
其余仍为只读 git/文本/AST 审计 + 只读自检，不执行
speak / arch / experiment 脚本，不训练，不向 `main` 推送。

## 六、本轮新增/更新文件

新增：`docs/REVIVAL_DEV_ROUND14.md`。

更新（均为本分支自有文件）：`easycore/revive.py`、
`easycore/orphan_ledger.py`、`easycore/verify_revival.py`、
`easycore/claim_audit.py`、`docs/REVIVED_MODULES.md`
及若干重生成证据。
