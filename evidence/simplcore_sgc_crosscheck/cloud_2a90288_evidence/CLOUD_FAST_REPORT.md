# 让便宜也变正、副作用全消除：云端真训最终报告

日期：2026-12-26。承接 `CLOUD_DIAG_REPORT.md`（D1 已让质量回到统计持平，
但训练侧仍慢 11.3×）。仓库 `kino-koki/SimplCore` HEAD `4cb277a`，
**仓库源码一字未改**。

**结论：在 README §6 原生的 `mixer=sgc-h` 兼容别名路径上，P1–P6 六项判据全过
——训练侧从 12.29× 慢降到 1.39×（≤1.5× 门槛），3-seed 质量与基础档统计持平，
纯度、三形式对偶、O(1) 状态、缺省逐位不变全部守住。但必须同时说清：这是
「换到仓库自带的更便宜实现」，**不是把 §1.1 转正主干改快**；主干逐步循环的
严格等价展平本轮尝试未收敛，如实登记为开放工程项，不硬凑。**

---

## 0. 跑前写死的判据（`CLOUD_FAST_PREREG.md`）

```
P1 训练侧 wall ≤ 基础档 1.5×（便宜变正）
P2 质量 3-seed 配对 CI 与基础档不可分（无质量副作用）
P3 纯度守卫全 PASS
P4 三形式对偶 整段/分块/流式逐位一致（< 6e-7）
P5 状态与 L 无关、无 Python 逐步循环
P6 缺省行为逐位不变
```
tiny 夹具口径，禁止质量宣称。全部以 3 seeds `(1337,1234,1235)`、
200 步 / 102,400 token / 同语料 / 同 Adam 契约执行，2000 次配对 bootstrap
（seed=20261226）。

## 1. 递进结果

| 档 | 实现路径 | val_loss (3-seed) | paired Δ vs base | CI95 | wall_s (3-seed) | 相对 base |
|---|---|---|---:|---|---|---|
| base | `SpectralGlobalConv` | 2.6618/2.6561/2.6599 | — | — | 16.9/16.1/17.5 | 1.00× |
| main | §1.1 转正主干 + 建模台旋钮表 | 3.1956/3.2024/3.2051 | **+0.5418** | [0.5339,0.5464] | 206.7/209.2/204.6 | **12.29×** |
| D1 | 主干 + 谱态满幅、常数增益全关 | 2.6509/2.6547/2.6600 | −0.0041 | [−0.0109,+0.0001] | 187.5/191.5/188.0 | 11.23× |
| **F1** | **`mixer=sgc-h` §6 原生展平协议** | 2.6908/2.6846/2.6794 | +0.0257 | [0.0195,0.0290] | 21.8/20.0/20.0 | **1.22×** |
| **F2** | **F1 + `base_scale=1.0`** | **2.6619/2.6399/2.6676** | **−0.0028** | **[−0.0162,+0.0077]** | 21.6/22.3/26.2 | **1.39×** |

`F2−D1 = +0.0013`、CI [−0.0148, +0.0110] ⇒ F2 与 D1 也统计不可分。

**两处关键修复**：
- F1 消掉 `for t in range(L)` 逐步循环（`HashAddressedMemory.forward` 是
  `_events→_marks→_guard→_read_last→cummin/gather` 全并行，README §6 原生），
  ⇒ **12.29× → 1.22×**，便宜变正。
- F2 消掉 `HashAddressedSGC.base_scale` 硬编码初值 0.1 的残留代价
  （`sgc_base_scale_init` 配置字段在 hsgc 路径未被消费，CLI 改不了）。
  用独立包装脚本 `cloud_fast_train.py` 在模型构建后 `fill_(1.0)`，
  **不改仓库源码**；⇒ 质量从 +0.0257（CI 不含 0）回到 −0.0028（CI 含 0），
  **最后一个质量副作用消除**。

## 2. P1–P6 判据逐项（全过）

| 判据 | 实测 | 结果 |
|---|---|---|
| **P1** 便宜 | F2 平均 23.4s vs base 16.8s = **1.388×**（逐 seed 1.28/1.39/1.50×） | **PASS** |
| **P2** 质量无副作用 | F2−base −0.0028，CI [−0.0162,+0.0077] 含 0 | **PASS** |
| **P3** 纯度 | 配置/实例/源码三层：无 QKV 三投影、无 softmax 成对打分、无跨槽归一化权重、无 RoPE/位置表、无随 L 增长 KV；核时不变、哈希读固定维向量直接注入 | **PASS** |
| **P4** 三形式对偶 | 整段−分块 **0.0**、整段−流式 **3.73e-09**（门槛 6e-7，好 160×） | **PASS** |
| **P5** 状态/无循环 | `streaming_state_bytes` 四长度恒 **34,432 B**；源码 `for t in range(L)` 不存在、`cummin+gather` 存在 | **PASS** |
| **P6** 缺省逐位不变 | 7 个源码/配置文件 sha256 登记、未修改；重跑 base seed=1337 `best_val_loss=2.6617856366293773` 与原档**逐位相等** | **PASS** |
| 门禁 | `validate_imports.py` 8/8 PASS；`verify_pipeline.py --quick` 5/5 PASS + 2 SKIP | **PASS** |

⇒ **`all_six = True`**。

## 3. 必须同时说清的边界

### ① F2 不是 §1.1 转正主干，是 README §6 历史协议别名路径

`registry._build_sgc_h`（`mixer=sgc-h`）构造 `HashAddressedSGC`，
`_build_sgc_h_long`（`sgc_h_long_enabled=true` 或别名 `sgc-h-long`）构造
`LongContextHashSGC`。参数 **514,506 vs 510,406**。F2 用的是前者：
- 有：`scatter_+cummin+gather` 展平训练、逐槽校验门、多探针、insert-if-absent、
  O(1) 流式、34,432 B 状态；
- **没有** §1.1 五项里的「高频碰撞槽 freq/θ 选择性淘汰」、
  `local_read_*`、`pole_bank_gain`、`sgc_blend`（gain=12 的严格校验门也走基类默认）。

⇒ **"便宜变正"是换到仓库自带的更便宜实现，不是把主干改快**；
两套口径各自成立、不互相冲抵、不冒充主干已修好。

### ② 线 B：严格等价展平主干的尝试未收敛（不硬凑）

写了独立模块 `fast_long_hash.py`：把 `LongContextHashMemory` 的 `L*P` 个写事件
按 (t,p) 展平，用 (B,S) 槽 `cummax` 前缀扫描求"最近一次有效写入"，
迭代到不动点以严格复刻 freq/θ 淘汰规则。实测 `flat_check.py`：
**L=16/32/64 三档均不收敛**，`flat_forward` 按设计返回 None 并回退逐步实现
（明确、不静默、不破纯度）。⇒ **§1.1 主干 `sgc_h_long_enabled=true` 的
逐步循环训练侧退化仍是开放工程项**；要主干本身便宜，需改主干实现并重验
三形式对偶，属本环境外的工程改动，本轮不做。

### ③ 两处 README 与实现的口径不一致（登记，不改 README）

- README §1.1 称 `sgc-h` / `sgc-h-long` 兼容别名「指向同一实现」；代码里
  二者分别指向 `HashAddressedSGC` 与 `LongContextHashSGC`（见 ①）。
- README §1.1 第一项「严格逐槽校验门」写明 `sigmoid(gain·(dot/√t − 0.5/√t))`；
  `LongContextHashSGC.__init__` 构造 `LongContextHashMemory` 时**未传
  `check_bias`** ⇒ 实际 `bias=0`（gain=12 生效）。基类 `HashAddressedSGC`
  里的 `0.5/√td` 只传给了随即被覆盖的死构造。

这两条与 `CLOUD_DIAG_REPORT.md` 的「`sgc_blend` 是乘 0.1」「构建器硬编码
linear+analytic_l2」一样，属**口径/文档与实现的差异**，不是实验跑错；
如实登记，不回写 README、不改 CLAIM_STATUS / NAMING_POLICY。

## 4. 与既有全部结论的关系

`CLOUD_TRAIN_REPORT.md` 的主干两臂 3-seed 读数、
`CLOUD_DIAG_REPORT.md` 的增益幅度失配主因（+0.5114，占 94%）、
D4/D5 等算力对照、V7 十四档与继续·8 统计强度复核、
README 云端两条实证线、两台旋钮表（冻结+ridge 口径，各自成立）、
「新主架构端到端梯度真训尚未执行」、350m/1b/3b 与 FLORES/XTREME/MMLU 空白、
O(d) 饱和与 1M token SNR<1、B1/B1.1/B4/TC^0、us/token 120.9 vs 25.4
—— **全部不变、不冲抵、不删除**。本轮 wall 是训练侧（含反向），
**不是 us/token 推理口径**，不冒充。

tiny 夹具（README §4）任何质量数字都不能用来声称质量、追平、超越或可用 LM；
F2 的 −0.0028 只说明「与基础档统计持平」，不说明更好。

## 5. 复现

```bash
cd /data/workspace/push_repo && git pull --rebase origin main
C="--config configs/ci/tiny.yaml --data-dir data/processed/demo --seq-len 128 --max-steps 200 --micro-batch 4 --eval-every 20"
# F1（§6 原生展平协议）
for S in 1337 1234 1235; do
  python -m simplcore.core.train $C --seed $S --out-dir runs/cloud_F1_s$S --override mixer=sgc-h
done
# F2（+ 运行时 base_scale=1.0，独立包装不改仓库源码）
for S in 1337 1234 1235; do
  python /data/workspace/cloud_fast_train.py $C --seed $S --out-dir runs/cloud_F2_s$S --override mixer=sgc-h
done
python /data/workspace/cloud_fast_guard.py
python scripts/validate_imports.py && python scripts/verify_pipeline.py --quick
```

**交付物**：`CLOUD_FAST_PREREG.md`、本报告、`cloud_fast_results.json`、
`cloud_fast_guard.json`、`cloud_fast_guard.py`、`cloud_fast_train.py`、
`fast_long_hash.py` / `flat_check.py`（线 B 失败留档）、
`cloud_F{1,2}_s*.log`、`cloud_final_validate.log`、`cloud_final_verify.log`、
`cloud_P6_recheck.log`。`runs/` 在 `.gitignore`，不入库。
