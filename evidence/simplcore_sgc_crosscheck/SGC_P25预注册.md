# P25 预注册：把「剩下的最后几项」从 NOT_VERIFIED 变成真跑读数

> 本文件在**任何 P25 产物生成前**写入并推送；配置与判据此处固定，不按结果改。
> 最新口径权威：`SGC_最新口径总纲.md`（§9 云端 `2a90288` 核对、§10 P24 结果索引）。
> P22 / P23 / P24 的读数与结论**不删、不藏、不冲抵**。

## 0. 「剩下的最后几项」精确清单（跑前写死）

从 EasyCore README 的「明确 NOT_VERIFIED」、SimplCore README §1.1「没有做到的」、
`docs/cloud_train/CLOUD_FAST_REPORT.md`「主干本身便宜仍是开放工程项」、
以及本台 §4「未验证」汇总，分成两类：

### A 类：本环境（3 vCPU / 4.4 GiB / gcc 11.4 / 纯 NumPy）**可真做**

| # | 项 | 做法 |
|---|---|---|
| A1 | **16-op 契约 `backend_contract.py`** | 单文件加载真跑，报 16 算子名、禁止项、4 条逐位要求、7 条 conformance 硬闸门 |
| A2 | **`csrc/sc_ref_backend.c` fp32 CPU 参考后端** | gcc 真编译 `-ffp-contract=off`，报 .so 符号数；跑 `validate_backend.py --so` 与 `g8b_claim_audit.py` 的零 torch 链 |
| A3 | **真安慰剂臂**（本台一直缺） | 50M 同协议，主臂换成 TF/RoPE 参照臂，独立 seeds，判「框架偏爱」 |
| A4 | **12-seed + Holm 统计硬度**（云端 V7继续8 同规格） | 6-seed 扩到 12 seeds，配对 bootstrap CI + Holm，给 H1 定论 |
| A5 | **主干便宜性的定义内零训练守护** | 真流式 L=8192 净内存、状态六档恒定、FFT/IIR 对偶、关 sidecar 逐位回 native |

**若 CPU torch 可装**：追加 A6 = `conformance_runner` 9 项 + `test_ref_backend_conformance.py`
（PyTorch 实现充当冻结数值 oracle）；装不上则 A6 保持 NOT_VERIFIED 并如实登记，不硬凑。

### B 类：**物理/结构性不可达**（本轮不假装做到，只把边界写死）

- CUDA / HIP 设备后端、bf16 / TF32 精度策略、`torch.compile` / CUDA Graph（无 GPU、无 nvcc/hipcc）
- `350m/1b/3b` from-scratch 真训、BPE 32k+、真实 GPU 吞吐/显存/FLOPs、FLORES/XTREME/MMLU
- campaign 硬停闸门 / 显存账本 / 1B×24h
- 鸽巢 / CT6 三选一 / CT7 零阶写回速率 / B1 / B4 / 固定状态 O(d) 饱和 / 1M token SNR<1：
  **定理级边界，不因实验变成成立**；「可外推到通用超越顶端架构」维持不成立。

## 1. A3 真安慰剂臂（固定配置）

- 与 P24 逐位同口径：50M `V=65,d=704,hdim=2816,N=6,P=3,K=3,L=128`，
  `spec_gain=0.1`、250 步、lr=3e-4、rng(seed+31337)、90/10 held-out、密集 CE + Adam。
- **主臂换成 TF/RoPE 参照臂**（`lm_lab` 的 rope 臂或本台等价 attention 实现），
  与 `ssm_ltv` 对照臂配对；唯一变量 = 主臂算子。
- seeds 用 **10/11/12**（与 P22 0/1/2、P23 3/4/5/6、P24 7/8/9 全独立）。
- 判据（描述性，不改 H1）：若「换主臂仍能显著赢 ssm_ltv」⇒ **框架偏爱疑云成立**，
  「赢 mamba」判别力不足；若不能 ⇒ 该疑云被削弱。两种结果都如实登记，不冲抵。

## 2. A4 12-seed 统计硬度（固定配置）

- 沿用 P24 的 `g*=0.1`、统一 lr=3e-4、250 步；**不加机制、不调参、不改阈值**。
- 新独立 seeds **10/11/12** 与 A3 共享（同一批训练点复用，避免双重计费）：
  `superpose` / `ssm_ltv` / `native` 各 3 点。
- 主判定 12-seed 配对：`4..9`（P23/P24 已落盘）+ `10..12`，
  每臂 12 读数，2000 次 bootstrap（seed=20261226）。
- 判定口径（跑前写死）：
  - CI95 不含 0 且逐 seed 赢数 ≥10/12 ⇒ **方向可判定**（显著赢 / 显著劣）；
  - CI 跨 0 ⇒ **真实效应接近 0 / 功效不足**，「50M 全面超越 Mamba 谱系」判定为不成立；
  - 报 **Holm 校正**覆盖 12-seed 上的多个配对检验，对齐 EasyCore 18-seed 规格。
- 分组稳定性（描述性）：`S_A=4..6` / `S_B=7..9` / `S_C=10..12` 三组各报 Δ 与 CI，
  **不挑一组上报**。

## 3. A5 主干便宜性零训练守护（固定判据）

`SuperposedSGC` 定义内 9 项守护（P21）之外，再真跑：

| 判据 | 规则 |
|---|---|
| D1 状态恒定 | L=32..1024 六档与 \|V\| 两档，`state_bytes` 恒定 171,232 B（叠加臂）/ 168,960 B（native） |
| D2 缺省兼容 | 关 sidecar 后 logits / loss / grad 与 native 逐位差 0.0 |
| D3 双形式对偶 | FFT ↔ IIR `max\|Δ\|` < 1e-5 |
| D4 严格因果 | 改 future token 后前缀输出差 < 1e-5 |
| D5 真流式净内存 | L=8192 逐 token 流式，RSS 净增量 0 KB 量级（记录实测值） |
| D6 LTI / 纯度 | `a,b` 全常数、AST 禁用标识符命中 []、无 (L,L) |

**ALL_PASS ⇒ 本台口径下「主干便宜」是真跑守护，不是开放项**；
但**不等于** torch 主干 `docs/cloud_train/CLOUD_FAST_REPORT.md` 的严格等价展平（那是不同层级），
如实注明，不冲抵。

## 4. 交付纪律

- 所有 A 类读数写入 `p25_*.json` 与 `P25_剩余项实证报告.md`，append-only 到总纲 §11。
- B 类逐条列在报告「仍不可达」节，不因为 A 类做成而放宽。
- 提交署名一律 `kino-koki`，推送 `kino-koki/EasyCore`。
- 判据在任何 P25 训练产物生成前已写入本文件并推送，**不按结果改**。
