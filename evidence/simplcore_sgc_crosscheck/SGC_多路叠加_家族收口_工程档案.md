# SGC 多路叠加模式与家族收口 · 工程档案（P21）

> **口径版本声明（2026-12-26）**：本文是历史会话内实测记录，数值与结论逐字保留；
> 最新权威口径见 `SGC_最新口径总纲.md`（叠加模式 P21 / 9 项守护 / 家族收口 / P22 预注册判据）。
> 基线：`kino-koki/SimplCore@09239bb` + `kino-koki/EasyCore` 最新；主名 `mixer: sgc` 不动。
> 本文结论按当时台口径成立，与最新口径**各自成立、不得互相冲抵或挑一张报**。


> 口径：基于云端 **`kino-koki/SimplCore@09239bb`**（2026-12-20 学内容修复 / 66/66 门禁版）
> 与 `kino-koki/EasyCore@6e388a4` 全文贴回核对。本台为纯 NumPy CPU 会话内实测记录，
> 不改写两个仓库的 README / LICENSE / 品牌 / 包名；主名 `mixer: sgc` 不动。

---

## 0. 一句话状态

**云端最新版已拉取；「仅留最终几个 SGC 族版本、其余归入 git 历史」在云端最新版里本来就已收口；
本轮新增的是「多路叠加模式」原型 + 8 项守护全过 + 三路分工判据。
叠加模式只做到定义内守护与分工判据，尚未做真实语料端到端实证，也未向 SimplCore 主仓做破坏性清理推送。**

---

## 1. 云端拉取（双通道，因 git pack 流截断）

| 项 | 值 |
|---|---|
| EasyCore 云端 HEAD | `6e388a4`（与本地一致，无新增提交） |
| SimplCore 云端 HEAD | **`09239bb`**（本地 `simplcore_repo` 原停在 `b5e7c09`） |
| SimplCore tree | `f677744f725236b7762e21a92887db8fd40675ba` |
| 失败通道 | `git fetch` / `clone` 反复 `cannot pread pack file: Input/output error`、`index-pack` 无效输出；HTTP/1.1、HTTP/2、单线程 pack、浅克隆均同样截断于约 1.4MB 临时包 |
| 成功通道 | ① `codeload` 取 `refs/heads/main` 源码包（21 MB / 2069 条目，解压 1955 文件到 `simplcore_cloud/`）；② `git fetch --depth=1 --filter=blob:none` 拿到 `09239bb` 的 commit + tree |
| 许可口径 | EasyCore README 记 MITNC-1.0；SimplCore 侧栏 Apache-2.0 标签与源仓库内 LICENSE 描述存在差异，按各自仓库内 LICENSE 为准，本台不判定归属 |

云端最新版关键增量（`CHANGELOG.md` 顶部）：`arch_v4=True` 学内容修复（pre-RMSNorm → mixer → 残差 → GLU FFN → final RMSNorm，零新增参数，`learns_content` False→True，val bpc 4.0000→3.3938）、转正判据 V2 判 `DENIED`（默认 `codec_kind="char"` 不动）、61→66/66 门禁。

---

## 2. 家族收口：仅留最终 5 个，其余归入 git 历史

云端 `simplcore/core/arch/registry.py` 的 `SGC_FAMILY` 是**单一真源**，程序化读出只剩：

| 保留项 | 定位 | 旋钮等价 |
|---|---|---|
| **`sgc`** | **唯一主名 / 当前主架构** | `sgc_u_*` / `sgc_h_long_*` |
| `sgc-nogate` | 消融变体 | `content_gate=False` |
| `sgc-nolocal` | 消融变体 | `local_kernel=1` |
| `sgc-h` | 兼容别名（历史 LSH 召回通路配方） | `sgc_h_*` |
| `sgc-h-long` | 兼容别名（等价 `mixer=sgc` + `sgc_h_long_enabled=true`） | `sgc_h_long_*` |

`_build_sgc` 已在**同一份实现**里原地融入：
`sgc_h_long_enabled=true` → `_build_sgc_h_long`（复用 `LongContextHashSGC`）；
`sgc_u_*` 三旋钮任一打开 → `UnifiedSGC`；否则逐位回 `SpectralGlobalConv`。
关闭时缺省行为逐位不变，既有键与公共 API 全保留 —— 符合 `NAMING_POLICY.md` 第 3/4 节。

**归入 git 历史 / `atlas/legacy_mixers/` 的退役族**：
`sgc-d`（delta 规则矩阵状态，线性 attention 谱系）、`sgc-bind`（字面 softmax + 定容 KV 槽）、
`sgc-r` / MoK `num_kernels`、`snn-sgc`、`srf`、`sgc_multi_scale`、`path_gate`、
Qwen3 形状兼容层。开启这些旋钮会**明确报错**而非静默忽略；冻结数值、守护测试、
协议与源码快照都在 `atlas/legacy_mixers/`。`docs/SGC_FAMILY.md` 本身已标注为历史设计/证伪/审计台账。

⇒ **用户要求的「其他 sgc 族归入 git 历史、仅留下最终保留的几个 sgc 族版本」，云端最新版已满足。**
本轮不重复做破坏性删库推送（会切断证据链、且本地 pack 已损坏），只把叠加模式作为**主名下的旋钮级叠加**接进来，不新增 mixer 名、不扩散后缀。

---

## 3. 多路叠加模式（`sgc_superpose.py` / `SuperposedSGC`）

**叠加 = 三路同时常开 + 常数闭式选型融合，不是可学 softmax 路由。**

### 路 A · 谱主干（家族最优 LM 解）
`SGC50M` 本体：LTI 阻尼振荡基（`a=2ρcosθ, b=−ρ²` 全常数）+ FFT/IIR 双形式 +
短程 gated conv + 选择性写门 + blend + kernel_norm + ρ=1 内生总线。
最优工作点 **`P=3 / spec_gain=0.1`**（P19，均为 `SGC50M.__init__` 已有 kwarg，不进参数 spec / state_bytes）。
擅长：局部与全局统计、真实 LM 建模。

### 路 B · 定容表路（`sgc_h_long_enabled` 五项机制同形 / EasyCore 选择性寻址器）
`J=64` 定容表 `Z` + 单槽 gather + 固定维向量直接注入 + 训练期门参与 +
`E[:,:H]` sidecar 直达 logits（绕过 FFN/RMSNorm 的 V 词稀释）。
擅长：精确内容寻址 / 召回。云端 X-mqar：`sgc-h 0.980` vs 纯 `sgc 0.055` / attention `0.246`；
R40 实测纯 LTI 谱主干 **36/36 `EXACT_RECALL=False`**，定容表路是唯一可达路径。

### 路 C · 系统层触发门 + 弃答契约（R41 / C15 最小充分形态）
5 参数闭式规则，只读严格因果特征：
`f1 = 合法性守卫`（key 标记指示，压 filler 误触发）、**`f2 = 冷存最优相似度`**（唯一判别力来源，
C15 逐列消融：only f2 追平全特征门 0.7186/1.0/0.8362，drop f2 掉到 0.5，f3/f4 冗余）。

`gate = 1[f1>0] · 1[f2 ≥ τ]`，τ 常数 0.5；无候选 / 多义 → 弃答（不注入）。
**0 MAC / 0 参数 / 0 常驻状态**：f2 直接从路 B 已有的 `orr` / `E8` / `uk` 只读张量算，不新增表与缓冲。
擅长：决定**何时检索**（R41 四组件职责正式不重叠）。

### 融合（闭式选型）
```
logits = lg_A + gate[:,None] ⊙ direct_B
```
无 Q/K/V、无 `softmax(QKᵀ)`、无 `(L,L)` 分数矩阵、无跨槽归一化权重、无 RoPE / 位置表、
无随 L 增长 KV；谱态融合系数、触发阈值、弃答契约全为常数 ⇒ `a,b` 仍全常数，**严格 LTI**，
与 Mamba 的输入依赖 LTV 可分。这直接避开云端已证伪的路由糊化：
`sgc_blend` 在召回台启用会掉 −0.090、`local_read` −0.35、`POLE_BANK` −0.389
（稀疏精确保留的绑定被低通平滑糊掉，与 char 级局部统计需求相反）。

---

## 4. 开销几乎为 0：`p21_guards.json` 8 项 ALL_PASS

| 检查 | 实测 | 通过 |
|---|---|---|
| C1 零新增可学参数 | superpose / native / borrow **95,106 逐位相同** | ✓ |
| C2 状态 O(1) | L=32/64/128/256/512/1024 六档恒定；触发门状态 **0 B**；与 L、\|V\| 无关 | ✓ |
| C3 LTI | `a,b` 全常数；闭式选型不引入输入依赖状态转移 | ✓ |
| C4 FFT/IIR 双形式对偶 | max_abs **5.96e-7**（tol 4e-5） | ✓ |
| C5 严格因果 | 前缀 **8.34e-7**，suffix **1.793**（fp32 舍入非泄漏） | ✓ |
| C6 缺省逐位兼容 | 关叠加 vs native **maxdiff 0.0**；关 sidecar 逐位回原臂（borrow 已证 0.0） | ✓ |
| C7 gradcheck | worst **0.0470**（24 检查 / 4 跳过，eps=0.01，tol 0.10） | ✓ |
| C8 AST 纯度 | 禁用标识符命中 **[]**，无 `(L,L)` 矩阵 | ✓ |

常驻状态 = 原生谱状态 + `Z(64×H×4 B)` + 冻结 `keyids(≤32×8 B)`，全部与 L、|V| 无关。
触发门 0 参数 / 0 MAC / 0 状态；缺省（gate 全关）逐位回到 native 主干。

**特性全部保留**：O(1) 便宜、FFT/IIR 对偶、严格因果、LTI 常数极点、纯度、
`sgc_h_long_enabled` 同形的定容表路、`sgc_u_*` 正交旋钮空间、主名 `mixer: sgc` 与
NAMING_POLICY 的「原地改这一份、缺省逐位不变」。

---

## 5. 三路分工：全取家族最优解做最擅长的事（`p21_lanes.json`）

| 路 | 台 | 最优解读数 |
|---|---|---|
| A 谱主干 | LM 台 | `P=3 + spec_gain=0.1`，统一 lr 口径 **−0.1714 CI[−0.3577,−0.0716] 3/3 赢** ssm_ltv，状态省 16.7%；谱路径消融 **−0.5412 CI 全负 3/3** ⇒ 谱算子是必要贡献；对称调参下退化为「更便宜且不输」 |
| B 定容表 | 检索台 | 云端 sgc-h 0.980 / 真源码 0.9974 vs sgc-d 0.6198；本地借用件 50k 检索台 EM 0.533（dbeta=16,H=16）3-seed 阳性，零新增参数 |
| C 触发门 | 何时检索 | R41 可分辨支持 precision 1.0 / recall 1.0，`false_answers=0` 构造性（弃答契约）；通道把召回率从 0.0444 抬到 0.6917（约 20×） |

**三台各自成立、不得互相冲抵或挑一张报**（README §1.1 任务相关旋钮纪律）。
闭式选型按台分工，不引入可学归一化路由。

---

## 6. 诚实边界（未完成的两件事）

1. **叠加模式只有守护 + 分工判据，没有真实语料端到端实证**：P21 跑的是零训练守护
   （小 d=64 / 2 层 / L=32）与已有读数的口径核对。三路同时常开在 80M 真实
   Shakespeare char 台上的 CE 训练、相对 ssm_ltv / rope 的配对 CI、触发门是否真
   学到「何时检索」，**全部 `NOT_VERIFIED`**。守护全过 ≠ 质量赢。
2. **没有向 `kino-koki/SimplCore` 主仓推送任何清理/改写提交**：云端最新版本就已完成
   家族收口，本轮只做本地原型与归档；本地 `simplcore_repo` 的 pack 流截断问题仍在
   （改用 codeload + blobless fetch 绕过）。
3. 沿用既有边界：对照臂是 Mamba 谱系实现非官方 Mamba-2；toy 口径（240KB char / V=65 /
   3~6 seeds）；FLOPs 为 params×tokens 近似；鸽巢 / CT6 / CT7 / B1 / B4 / 固定状态
   O(d) 饱和 / 1M token SNR<1 不翻案；「可外推到通用超越顶端架构」不成立。

---

## 7. 交付清单

| 文件 | 内容 |
|---|---|
| `sgc_superpose.py` | `SuperposedSGC` 三路叠加原型 + `guards()` 8 项守护 + `lane_checks()` 分工判据 |
| `p21_guards.json` | 8 项 ALL_PASS 逐项实测数字 |
| `p21_lanes.json` | 三路分工与家族最优解读数 |
| `SGC_多路叠加_家族收口_工程档案.md` | 本文 |
| `simplcore_cloud/` | 云端 `09239bb` 完整源码快照（1955 文件，codeload） |
| `simplcore_cloud_main.tar.gz` | 云端 main 源码包原档 |
