# 云端真训负向结果排查报告：哪里不对劲，以及修正后是否正向

日期：2026-12-26。承接 `CLOUD_TRAIN_REPORT.md`（HEAD `6f30157`、tiny 夹具、
200 步 3-seed 配对 `main−base` val_loss **+0.5418**、CI [0.5339,0.5464]、
训练侧慢 12.29×）与用户质疑「应该会是正向结果啊？」。

**结论先给：确实有三处「不对劲」，而且其中一处是主因 —— `local_read_gain=4`
的常数增益项贡献了 +0.5115（占原差距 94%）。把 `sgc_blend=1.0`、关掉建模台
常数增益旋钮后，`enabled=true` 档 3-seed val_loss 2.6509/2.6547/2.6600，
与基础档配对 Δ −0.0041、CI [−0.0109, +0.0001] ⇒ **显著负向被消除、统计持平**。
但这是 tiny 夹具口径，且训练侧仍慢 11.3×，所以「正向」只能写成
「旋钮幅度失配被定位并修正后质量不再变差」，不能写成「§1.1 主干超越」。**

---

## 0. 三处不对劲（源码核验 + 消融量化）

### ① 主因：建模台常数增益旋钮直接搬到端到端真训，幅度失配

`sgc_h_long.py:213-228`：`LongContextHashMemory.step` 在
`o = self.out_proj(rd)` 之后，直接把
`pole_bank_gain * (npb*pole_w).sum(1)` 与 `local_read_gain * r_local`
**加到 dim 空间的读出向量**上；`pole_w` / `local_w` 都已归一化到和为 1
（`pole_w=[0.3591,0.2539,0.2073,0.1796]`、`local_w=[0.5333,0.2667,0.1333,0.0667]`），
`npb` 与 `x` 同阶 ⇒ `local_read_gain=4` 注入约 **4×x**、`pole_bank_gain=24`
注入约 **24×x** 的确定性统计项，且**没有** `read_scale` / `sigmoid(gate)`
之类的幅度抑制。README §1.1 旋钮表是在「**冻结混合器 + 闭式 ridge 读出头**」
口径下调出的，ridge 头能闭式吸收/重新标定这个幅度；端到端梯度真训没有这层标定。

分项实测（seed=1337，其余契约逐项一致）：

| 档 | override | val_loss | wall_s |
|---|---|---:|---:|
| D3 | `enabled=true sgc_blend=0.1`（其余表全 0） | **2.6842** | 194.6 |
| main | D3 + `local_read_k=4 local_read_gain=4` | 3.1956 | 206.7 |
| full | main + `pole_bank_gain=24` | 3.1486 | 221.4 |

⇒ **`local_read_gain=4` 单独贡献 +0.5114 的恶化**（main−D3），占原 +0.5418
差距的 **94%**；再加 `pole_bank_gain=24` 反而回落 0.0470。
这与 V7 继续·6 登记的「常数增益项与可训增益竞争」、继续·7 的
「增益解耦使 `h_g` 从 −0.31/0.23 恢复到 3.66/3.96」**同机理**，
但本轮是 **torch 主干实测**，不是 numpy 实验台外推。

### ② `sgc_blend` 不是「加 0.1 份谱态」，而是把谱态主输出乘 0.1

`sgc_h_long.py:288-293`：`base_scale.fill_(sgc_blend)`、`content_scale.fill_(1.0)`；
`sgc.py:724` `y = self._scale_base(y)` ⇒ `hsgc.py:416` `y * base_scale`。
`_content_residual` 再以 `content_scale=1` 把哈希读出全幅加进残差。

消融（关掉全部常数增益项，只动 `sgc_blend`）：

| 档 | `sgc_blend` | val_loss |
|---|---:|---:|
| **D1** | **1.0**（谱态满幅） | **2.6509** |
| D3 | 0.1（README 建模台表） | 2.6842 |
| D2 | 0.0（纯哈希主干） | 2.6941 |

单调变差但幅度很小（1.0→0.1 只付 +0.0333）；**不是主因**，
但确实与 README 文字「读出与哈希读出相加」给人的直觉不同。

### ③ 两臂不止差开关，还差初始化与核归一化

`registry.py:233 _build_sgc_h_long` 硬编码 `init_mode="linear"`、
`kernel_norm="analytic_l2"`；基础 `_build_sgc` 用 config 的
`sgc_init_mode=logfreq` / `sgc_kernel_norm=none`。

⇒ `CLOUD_TRAIN_REPORT.md` 里「**唯一变量是 §1.1 开关**」**须纠正为
「CLI 唯一变量；构建器另有两处固定差异」**。这是 NAMING_POLICY 的
「原地融入」实现选择，且 README §5 恰好推荐 linear+analytic_l2，
**不是代码 bug**，但影响归因。

量化：**D4**（基础档 + `sgc_init_mode=linear sgc_kernel_norm=analytic_l2`）
val_loss **2.6355**，比基础档 2.6618 还好 0.0263 ⇒ **开关档已经用了
更有利的初始化/核归一化，却仍显著更差**，所以初始化差异**不能解释**负向，
反而使负向结论更强。

### 附：warmup == max_steps

`warmup=200`、`max_steps=200` ⇒ 两臂全程在 warmup，lr 从 1.5e-6 线性升到
3e-4，从未进入稳态 lr；102,400 token 对 50 万参数极不充分。这是契约
（tiny 夹具的 YAML 默认），不是脚本写错，但**等步数比较对新通路不利**，
故补 D5 等算力对照（见 §2）。

### 链路复核（确认非误读）

`registry._build_sgc_h_long → LongContextHashSGC` 继承
`HashAddressedSGC._content_branch`（`hsgc.py:422` 调 `self.mem.forward`）；
`LongContextHashSGC.__init__` 把 `self.mem` 覆盖为 `LongContextHashMemory`，
其 `forward` 是 `for t in range(L): step()`（`sgc_h_long.py:237-247`）。
⇒ 12.3× 训练侧常数退化有源码依据；README §6 的「无 Python 逐步循环」
是历史 sgc-h 协议口径（§6 已自注），两套口径各自成立。

### 深层原因：`base_scale` 可训，但 200 步 warmup 内几乎没动

`hsgc.py:412` 把 `base_scale` 定为 `nn.Parameter(torch.tensor(0.1))`，
`LongContextHashSGC.__init__` 用 `fill_(sgc_blend)` 覆盖它 ⇒ 理论上优化器
**可以**自己把 0.1 学回 1.0。实测（重建同 seed 初始化，与 `best.pt` 逐参数比
最大绝对变化）：

| 档 | `base_scale` 末值(两层) | `content_scale` 末值 | mem 可训参数最大变化 |
|---|---|---|---|
| main | 0.1196 / 0.1204（初值 0.1） | 0.9763 / 0.9827（初值 1.0） | `out_proj` 0.068 / 0.063、`tag_proj` 0.079 / 0.089 |
| D1 | 1.0146 / 1.0163（初值 1.0） | 0.9772 / 0.9810 | `out_proj` 0.044 / 0.048、`tag_proj` 0.079 / 0.089 |

⇒ `probe` / `pw` / `val_proj` 是冻结 buffer（变化 0.0，符合预期），
`out_proj` / `tag_proj` 确实在学，**哈希通路不是死构造**；
但两个缩放标量 200 步内只挪了 0.02 量级 —— **全程 warmup、lr ≤ 3e-4
不足以让它们重新标定幅度**，所以 `sgc_blend=0.1` 的压制与
`local_read_gain=4` 的常数项幅度就被"冻"在整个训练里。
这正是「旋钮表在冻结+ridge 口径下调出」与「端到端真训」不可直接互搬的机制解释。

---

## 1. 修正后是否「正向」

| 对照 | Δ val_loss | 判定 |
|---|---:|---|
| main − base（原报告） | +0.5418 | 显著负向，CI 不含 0 |
| **D1 − base**（3-seed） | **−0.0041** | **统计持平**，CI [−0.0109, +0.0001] 含 0 |
| **D1 − D4**（同 `linear`+`analytic_l2` 初始化，单 seed） | **+0.0154** | 近似中性，不可分 |

⇒ **哈希定容表通路本身在端到端真训下近似中性**，**不是负向**；
原来的大幅负向几乎全部来自 `local_read_gain=4` 的常数增益幅度失配
（+0.5115），加上 `sgc_blend=0.1` 的小代价（+0.0333）。

**但「便宜」维度没有变正**：D1 三 seed wall 187.5/191.5/188.0s vs
base 16.9/16.1/17.5s ⇒ **11.3× 慢**，3/3 一致。这是
`LongContextHashMemory.forward` 逐步循环的训练侧常数，与质量旋钮无关，
**不能靠调旋钮解决**。3-seed CI 明细见 §3。

---

## 2. 等算力对照（D5）

**D5**（不开开关，`--max-steps 2460`、`--warmup 200` 不动）：
`best_val_loss=1.8642`、`val_ppl=6.4684`、末 train loss 1.7126、
`tokens=1,259,520`、`wall_s=722.7`。

步数 2460 是按无争抢时基础档实测 `16.9s/200步 = 0.0845s/step` 折算出的
**等计算量**档（0.0845×2460 ≈ 208s ≈ main 档 206.7s）。但 D5 前 680 步与
D1 seeds 复核并发，CPU 3 核超订，单步被拖到 0.43～0.74s；独占后回到
0.034s/step，最终 **wall 722.7s = main 档的 3.5×**。⇒ **等的是训练步数/
计算量，不是墙钟**；墙钟拉长属并发超订的工程噪声，如实登记，不作为结论。

| 对照 | val_loss |
|---|---:|
| base（200 步） | 2.6618 |
| **D5（2460 步，等计算量）** | **1.8642** |
| main（200 步，§1.1 表） | 3.1956 |
| D1（200 步，谱态满幅） | 2.6509 |

⇒ 判据 **C 不成立、D 成立**：训练充分度是巨大因素（base 从 2.66 降到 1.86），
**等计算量下 main 档仍远差**；负向结论不是「等步数不公平」造成的，
反而更强。D5 也印证 §0 的 warmup==max_steps 观察：200 步对 50 万参数
确实极不充分，但两臂同样不充分，**不是偏袒某一臂**。

---

## 3. D1 3-seed 统计强度复核

（统计强度扩展，非调参：D1 档位与契约一字不动，只补 seeds 1234/1235；
与继续·8 同口径。中途因 CPU 3 核超订做了一次调度重启，**档位/契约/seed
不变**，先让 D5 独占跑完再串行补完，如实登记。）

| seed | base | main（§1.1 表） | **D1**（谱态满幅） |
|---:|---:|---:|---:|
| 1337 | 2.6618 | 3.1956 | 2.6509 |
| 1234 | 2.6561 | 3.2024 | 2.6547 |
| 1235 | 2.6599 | 3.2051 | 2.6600 |

配对 bootstrap（2000 次，seed=20261226）：

| 对照 | Δ | CI95 | 可分 |
|---|---:|---|---|
| main − base | **+0.5418** | [+0.5339, +0.5464] | **是**（3/3 正） |
| **D1 − base** | **−0.0041** | **[−0.0109, +0.0001]** | **否**（2 负 1 微正） |

⇒ **D1 与基础档统计持平，不宣称「优于」**；但原来的显著负向
（+0.5418）**被完整消除**，3/3 seed 都回到基础档量级。
墙面时间 D1 187.5/191.5/188.0s vs base 16.9/16.1/17.5s ⇒ **11.3× 慢**，
3/3 seed 一致。

---

## 4. 直答「应该会是正向结果啊？」

**有道理，而且查出来确实不该是那个大幅负向** —— 但它不是「实验跑错」，
而是「**把冻结+ridge 口径下调出的旋钮表，直接套到端到端梯度真训上**」
的口径错配，再叠加 `sgc_blend` 的缩放语义与两处构建器固定差异。

修正后（D1：谱态满幅、关掉建模台常数增益）**质量不再显著负向**，
3-seed 与基础档统计持平（−0.0041，CI 含 0）；**训练侧 11.3× 慢是真实
工程常数**，不随旋钮消失。所以准确表述是：

> 在 tiny 夹具端到端真训口径下，§1.1 长上下文通路本身近似中性；
> README 建模台旋钮表（`sgc_blend=0.1` / `local_read_gain=4`）在该口径下
> 造成显著质量负向，主因是常数增益读出项的幅度失配；
> 谱态满幅后质量恢复到基础档水平（统计持平），但训练侧仍慢约 11×。

**不能**写成「§1.1 主干正向 / 超越 / 可用 LM」：tiny 夹具任何质量数字都不能
用它声称（README §4）；D1−base 的 CI 含 0，不构成优于；等计算量下
基础档继续大幅改善到 1.8642，而 main 档仍停在 3.1956。README 全文、两台旋钮表
（其 0.1 / 4,4 / 24 是冻结+ridge 建模台口径，各自成立、不互相冲抵）、
真训未执行与规模化空白一律不变。

## 5. 剩余待办（不按结果加档，登记为方向）

- 把建模台常数增益旋钮在端到端真训口径下重标定（更小的 gain 或
  V7 继续·7 的可训增益解耦），需另跑预注册 A/B，不属本轮
- `LongContextHashMemory.forward` 的事件展平化（恢复 README §6 的
  `scatter_+cummin+gather` 训练侧），需重验三形式对偶，属工程改动
- general-350m/1b/3b 真训、FLORES/XTREME/MMLU、连贯性盲评、CUDA/FFT
  —— 全在本环境外

## 6. 复现

```bash
cd /data/workspace/push_repo
C="--config configs/ci/tiny.yaml --data-dir data/processed/demo --seq-len 128 --max-steps 200 --micro-batch 4 --eval-every 20 --seed 1337"
python -m simplcore.core.train $C --out-dir runs/cloud_D4 --override sgc_init_mode=linear sgc_kernel_norm=analytic_l2
python -m simplcore.core.train $C --out-dir runs/cloud_D1 --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=1.0
python -m simplcore.core.train $C --out-dir runs/cloud_D3 --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=0.1
python -m simplcore.core.train $C --out-dir runs/cloud_D2 --override sgc_h_long_enabled=true
```

**仓库 `push_repo` 全程只读**（拉取之外不改任何文件）；本轮新增文件
全在 `/data/workspace/` 与 `.gitignore` 覆盖的 `runs/` 下。
