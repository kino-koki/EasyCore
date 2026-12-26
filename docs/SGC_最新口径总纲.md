# SGC 最新口径总纲（单一真源 · 2026-12-26）

> 本文件是**所有交付文档的最新口径权威**：旧报告数值与结论逐字保留（append-only），
> 只在顶部加口径版本声明指向本文件；本文件列出截至 P22 预注册前已确定、
> 已限定、未验证的全部结论。不改写任何仓库的 README / LICENSE / 品牌 / 包名。

## 1. 基线与版本

| 项 | 值 |
|---|---|
| SimplCore 云端 HEAD | **`2a90288`**（2026-12-26 `ls-remote` 实测；本地快照 `simplcore_cloud_latest/`，1972 文件） |
| 历史基线 | `c7c8c56`（用户贴来的 GitHub 网页缓存快照）→ `09239bb`（上一轮本台拉取）→ `6f30157`（云端 `docs/cloud_train/` 报告所记 HEAD）→ `2a90288`；四者为不同时间点的同一主干，**不互相冲抵** |
| EasyCore 云端 HEAD | 本轮推送后见 `git log`（P23 结果 `341166b`；P24 预注册与结果另计） |
| 拉取方式 | git pack 流截断 ⇒ codeload 源码包（21 MB / 1972 文件）+ `--filter=blob:none` fetch 双通道；带 `Authorization` 头的 codeload 返回 404，改用直连 |
| 主名 | `mixer: sgc` 不动；NAMING_POLICY「原地改这一份、缺省逐位不变」 |
| 许可口径 | EasyCore README 记 MITNC-1.0；SimplCore 侧栏 Apache-2.0 标签与仓内 LICENSE 描述存在差异，按各自仓内 LICENSE 为准，本台不判定归属 |

## 2. 家族收口（云端最新版已满足）

`registry.py::SGC_FAMILY` 单真源只剩 **5 项**：`sgc`（唯一主名，`sgc_u_*` / `sgc_h_long_*` 原地融入）、
`sgc-h` / `sgc-h-long`（兼容别名）、`sgc-nogate` / `sgc-nolocal`（消融）。
`sgc-d` / `sgc-bind` / `sgc-r` / `snn-sgc` / `srf` / `sgc_multi_scale` / MoK / `path_gate`
全部在 `atlas/legacy_mixers/` 与 git 历史，开启明确报错。
**本轮不做破坏性清库推送**（会切断证据链，且本地 pack 已损坏）。

## 3. 叠加模式（P21）：定义内 9 项守护

三路同时常开 + 常数闭式选型，`logits = lg_A + gate ⊙ direct_B`：
- **路 A** 谱主干（LTI 阻尼振荡基、FFT/IIR 双形式、P=3/spec_gain=0.1 最优 kwarg）
- **路 B** 定容表 sidecar（J=64、单槽 gather、`E[:,:H]` 直达 logits；`sgc_h_long_enabled` 同形）
- **路 C** 5 参数闭式触发门 + 弃答契约（f1 合法性守卫、f2 冷存最优相似度唯一判别力，τ=0.5；0 MAC / 0 参数 / 0 状态）

`p21_guards.json` **9 项 ALL_PASS**：零新增参数（95,106 逐位相同）、状态六档恒定、
LTI、FFT/IIR 对偶 5.96e-7、因果前缀 8.34e-7、缺省回 native 0.0、gradcheck 0.0470、
AST 纯度命中 []、**gate 全开 gradcheck（C9）**。

**本轮修掉一处真缺陷并登记**（不删不藏）：`SuperposedSGC.forward` 原先只写
`cache["superpose"]`，父类 `sidecar_bwd` 依赖 `cache["sidecar"]` ⇒ 梯度链与前向
`gate⊙direct` 不一致（gate 关闭时 sidecar 梯度仍回传/或不回传）。修正为把 `g` 折进
`info["uk"]` 再写 `cache["sidecar"]`，并新增 C9 在 `use_gate=False` 下专门覆盖 sidecar
梯度链。修后 9/9 PASS。

## 4. 已确定 / 已限定 / 未验证

**已确定**：便宜（状态 O(1) 与 L、|V| 无关；vs TF KV 3.5×@128 → 223.77×@8192）；
纯度（`a,b` 全常数 LTI，无 QKV / softmax 打分 / (L,L) / RoPE / 随 L 增长 KV）；
真实语料端到端梯度真训（240KB Shakespeare char / V=65）；谱路径在 80M 是必要贡献
（−0.5412 CI 全负 3/3）；预算轴相变（0.019G→5G→10G→20G 斜率单调下降，40G 三点实测
−0.4133 落在 E1 线性预测内）；P19 统一 lr 口径下状态省 16.7% 且显著赢 ssm_ltv
（−0.1714 CI[−0.3577,−0.0716] 3/3）。

**已限定**：P19-D / P20 完整对称调参后 −0.0276 CI 跨 0 ⇒ 强判据只在统一 lr 口径成立，
对称调参下退化为「更便宜且不输」；赢是预算区制依赖（0.019G 三点全劣、40G 三点全线非赢）；
纯 NumPy 墙钟 SGC 比 ssm 慢 9%~13%（实现常数）；赢属于原生谱主干，sidecar 在真实 char-LM 台净负。

**未验证（NOT_VERIFIED）**：三路叠加的端到端质量实证（P22 之前）；
350m/1b/3b、BPE 32k+、GPU 吞吐/bf16/fused kernel、下游与多语言；
真安慰剂臂（主臂换成 TF）与 18-seed / Holm 规格（本台 3~6 seeds、Holm 3/5~5/9）；
40G/80G 完整曲线；鸽巢 / CT6 / CT7 / B1 / B4 / 固定状态 O(d) 饱和 / 1M token SNR<1 不翻案；
「可外推到通用超越顶端架构」不成立。

## 5. P22 预注册判据（产物生成前固定，append-only）

**正式配置**：50M 档 `V=65, d=704, hdim=2816, N=6, P=3, K=3, L=128, spec_gain=0.1`；
240KB Tiny Shakespeare char、90/10 held-out、250 步、端到端梯度 + Adam
（warmup20 + cosine min_lr=3e-5）、grad clip 1.0、rng(seed+31337)、
eval 途中 n_batch=6 终值 8、**3 seeds 配对 (0,1,2)**、统一 lr=3e-4。
三臂 `native` / `superpose` / `ssm_ltv`（Mamba 谱系 LTV）唯一变量；参数 spec
逐位相同 **50,624,646**；状态 native 168,960 / superpose **171,232** / ssm_ltv **202,752 B**
（叠加臂比 Mamba 谱系省 15.6%）。叠加臂 kwarg：`gate="all", tau=0.5, use_gate=True, H=8, dbeta=2.0`。

| 判据 | 规则 |
|---|---|
| **G1 质量显著赢** | Δ(superpose − ssm_ltv) 配对 bootstrap CI95 上界 < 0 且 3/3 seeds 赢 |
| **G2 更便宜且不输** | superpose 状态 ≤ ssm_ltv；Δ(superpose − native) 无显著劣化（CI 下界 ≤ 0） |
| **G3 定义内守护** | `p21_guards.json` 9 项 ALL_PASS |
| **G4 真学到** | val bpc 下降 ≥1.0；`real_word_ratio` ≥0.5；生成样本可读 |
| **G5 对称调参** | ssm 取自身最优 lr（网格 1.5e-4 / 3e-4 / 6e-4）后 Δ 不显著为正；仍显著赢 ⇒ FULL_MAMBA_WIN 候选 |
| **G6 叠加贡献** | superpose vs native 配对：显著优 ⇒ 叠加有效；统计不可分 ⇒ 零代价、未借到增益；显著劣 ⇒ 如实登记 |

**FULL_WIN（"全面超越 Mamba"）= G1 ∧ G2 ∧ G3 ∧ G4 ∧ G5(显著赢) ∧ G6(不劣)**。
否则按分项如实登记，**不挑档、不冲抵、不包装**。判据在任何 P22 训练产物生成前已写入本文件并推送。

## 6. 文档更新口径

旧报告一律 append-only：数值与结论不改，只在顶部加「口径版本声明」指向本文件。
机器可读清单见 `口径更新清单.json`。

## 7. P22 结果索引（训练完成后追加，不改 §5 预注册判据）

- FULL_WIN = **False**
- 结论：全面超越 Mamba 未成立或仅部分成立；按 G1–G6 分项登记，不挑档、不冲抵、不包装
- 逐项读数与报告见 `evidence/simplcore_sgc_crosscheck/P22_正式50M端到端对照报告.md` 与 `p22_official_50m.json`。

## 8. P23 结果索引（append-only，不改 §5 预注册判据）

- g\* = **0.1**（阶段 A 独立 tune seed 标定）
- FULL_MAMBA_WIN_50M = **False**
- 结论：50M 正式档全面超越 Mamba 谱系未成立；按 G1'–G6' 分项登记，与 P22 及 P7/P8/P15 相变律并列，不冲抵、不挑档
- 逐项读数见 `evidence/simplcore_sgc_crosscheck/P23_正式50M定义内选型报告.md` 与 `p23_official.json`。

## 9. 云端 `2a90288` 新增证据的交叉核对（2026-12-26，append-only）

最新版相对本台上一轮快照 `09239bb` **净增 17 个文件、无删除**，全部在 `docs/`：
`cloud_train/`（README + 3 组预注册/报告/读数 + `cloud_train_collect.py`）与
`v7_only_add/V7继续8*`（统计强度复核 + 脚本 + `V7_CONT8_SUMMARY.json`）。
`registry.py::SGC_FAMILY` 仍是 §2 的 5 项，未变；`CHANGELOG.md` 顶部仍是
2026-12-20 `arch_v4` 学内容修复 / 66/66 门禁。

### 9.1 首次真 torch 主干端到端真训（`docs/cloud_train/`）

- 环境补齐 `torch==2.9.1+cu128`（CPU），`validate_imports.py` **8/8 PASS**、
  `verify_pipeline.py --quick` **5/5 PASS + 2 SKIP**（教师侧/语料侧缺料记 SKIP）；
  ⇒ README「本环境无 torch、`validate_imports.py` 未运行」的表述**已被云端实测部分填平**，
  全量 pytest 仍未跑。
- `configs/ci/tiny.yaml` **测试夹具口径**（README §4 明令任何质量数字都不能用它声称），
  char 词表 64、200 步、102,400 token 预算；不构成质量结论，也不改变
  「`general-*` 配方 / 350m/1b/3b 端到端真训尚未执行」。
- **关键负面**：`sgc_h_long_enabled=true` + 建模台旋钮表在端到端真训下
  `main−base` val_loss **+0.5418 CI[+0.5339,+0.5464] 3/3 同号**、训练侧慢 **12.29×**。
  诊断（`CLOUD_DIAG_*`）：主因是**建模台常数增益旋钮搬到端到端真训的幅度失配**
  （`local_read_gain=4` 贡献 +0.5115，占 94%；`sgc_blend=0.1` 实为把谱态主输出乘 0.1）；
  构建器硬编码 `linear`+`analytic_l2`，故「唯一变量是开关」纠正为
  「CLI 唯一变量 + 两处固定差异」。
  修正档 D1（谱态满幅、常数增益全关）**Δ −0.0041 CI[−0.0109,+0.0001] 统计持平**，
  但不宣称优于；等计算量档 D5 负向结论更强。
- 便宜转正（`CLOUD_FAST_*`）：P1–P6 六项全过，12.29× → **1.39×**、
  F2−base Δ −0.0028 CI[−0.0162,+0.0077] 持平、对偶 0.0 / 3.73e-09、
  状态 34,432 B 恒定、缺省逐位不变。**但 F2 是 §6 历史协议别名路径，不是 §1.1 转正主干**；
  主干严格等价展平（不动点迭代）3/3 长度不收敛、如实留档，
  「主干本身便宜仍是开放工程项」。

### 9.2 V7 继续·8：统计强度复核（`docs/v7_only_add/`）

**本轮不加任何机制，只补统计强度**：生成 seeds 4→12、十四档配对 bootstrap CI，
发现 4-seed 排名基本是**评估噪声**（7 个关键对仅 3 对在 3gram 上可分；
「E 最好」「G 差于 H」「L 优于 K」全部不可分并须收回）。S3 逐位核验
前 4 seed 与既有 json 一致，证明不是脚本漂移。

### 9.3 与本台的关系（同向、不冲抵）

- **幅度失配两台同向**：云端 `local_read_gain=4` 是端到端真训负向主因；
  本台叠加臂用 `dbeta=2.0` 且把 `gate` 折进 `uk`，与 native 逐位近似
  （P22 −0.0002 / P23 −0.0119，均统计不可分）⇒ **借对了零成本件，没有把常数增益搬错台**。
- **「赢属于原生谱主干、sidecar 在真实 char-LM 台净负」** 与云端 D1「常数增益全关后统计持平、
  不宣称优于」是同一结论的两种实现层级。
- **统计强度优先**：云端 V7继续8 与 `README` 的「3 seeds、配对 bootstrap CI、
  不得挑一张报」，正是本台 P23 的 3-seed CI 跨 0 之后的下一步依据
  ⇒ P24 定为**补统计强度（扩独立 seeds），不加机制、不改判据、不调参**。
- 口径边界不变：云端 tiny 夹具 torch 真训与本台 240KB char / 50M / 纯 NumPy 真训
  是不同层级，**各自成立、不得互相冲抵或挑一张报**；规模化空白、鸽巢/CT6/CT7/B1/B4 不翻案。

## 10. P24 结果索引（append-only，不改 §5 预注册判据）

- 6-seed 主判定：Δ +0.0144, CI95 [-0.0597,+0.0805], 2/6 赢, 统计不可分
- FULL_MAMBA_WIN_50M_6SEED = **False**
- 结论：**6-seed 方向由 P23 的 −0.0558 翻正为 +0.0144，但 CI 跨 0、统计不可分** ⇒ P23 的 3-seed 负方向是评估噪声；补统计强度后仍无证据支持「50M 档全面超越 Mamba 谱系」，也不宣称显著劣。与云端 V7继续8「4-seed 排名基本是评估噪声」同向，按 H1–H6 分项登记，不冲抵、不挑档
- 逐项读数见 `evidence/simplcore_sgc_crosscheck/P24_正式50M统计强度报告.md` 与 `p24_official.json`；云端证据只读快照见 `cloud_2a90288_evidence/`。

## 11. P25 结果索引（append-only，不改 §5 预注册判据）

- **A 类五项真跑完成**：16-op 契约 / csrc fp32 CPU 参考后端（含 25/25 全算子套件）/ 真安慰剂臂 / 扩独立 seeds 配对 CI + Holm / 正式档便宜性零训练守护（ALL_PASS）。
- A4 主判定：Δ +0.0420, CI95 [-0.0194,+0.0983], 2/9 赢, 统计不可分；FULL_MAMBA_WIN_50M = **False**
- A3：**框架偏爱疑云成立**：换成 TF/RoPE 主臂仍显著赢 mamba ⇒「赢 mamba」判别力不足，不能用来论证 SGC 架构优越
- A6 CPU torch 侧仍 **NOT_VERIFIED**（磁盘 500M 装不全）；B 类物理/结构性不可达逐条见报告 §5。
- 逐项读数见 `evidence/simplcore_sgc_crosscheck/P25_剩余项实证报告.md` 与 `p25_*.json`。
