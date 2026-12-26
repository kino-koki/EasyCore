# 云端最新主干版本真训记录（2026-12-26）

拉取 `origin/main` HEAD `6f30157` 后，在本环境补齐 CPU torch 2.9.1，
按仓库自己的命令真跑：

- `CLOUD_TRAIN_PREREG.md` —— 跑前写死的版本/口径/判据/不做清单
- `CLOUD_TRAIN_REPORT.md` —— 完整报告
- `cloud_train_results.json` —— 7 次真训读数 + 3-seed 配对 bootstrap CI
- `cloud_train_collect.py` —— 汇总与 CI 复现脚本

**口径**：`configs/ci/tiny.yaml` 测试夹具，README §4 明令任何质量数字都不能
用它声称；无 GPU、char 词表 64、102,400 token 预算、200 步。
本目录只登记证据，**不回写 README / CLAIM_STATUS / NAMING_POLICY / 任何配置**。

核心读数：8 项架构自检全 PASS；`sgc_h_long_enabled=true` 开关在主干确实生效
（参数 505,794→510,406，ckpt 出现 10 个 `mixer.mem.*` 键）；
3-seed 配对 `main−base` val_loss +0.5418、CI [0.5339, 0.5464]，
训练侧慢 12.29×。**tiny 夹具口径，不构成质量结论。**

## 追加：负向结果排查（CLOUD_DIAG_*）

`CLOUD_DIAG_PREREG.md` 跑前写死判据；`CLOUD_DIAG_REPORT.md` 完整报告；
`cloud_diag_results.json` 全部读数与 3-seed 配对 CI。

定位到主因是**建模台常数增益旋钮搬到端到端真训的幅度失配**：
`local_read_gain=4` 贡献 +0.5115（占原 +0.5418 差距的 94%）；
`sgc_blend=0.1` 实为把谱态主输出乘 0.1（代价 +0.0333）；
构建器 `_build_sgc_h_long` 硬编码 `linear`+`analytic_l2`，
故原报告「唯一变量是开关」须纠正为「CLI 唯一变量 + 两处固定差异」。

修正档 D1（谱态满幅、常数增益全关）3-seed 与基础档
Δ −0.0041、CI [−0.0109, +0.0001] ⇒ 统计持平、负向消除，但**不宣称优于**；
训练侧仍慢 11.3×。等计算量档 D5（2460 步）基础档降到 1.8642，
main 档仍 3.1956 ⇒ 负向结论在等计算量下更强。

tiny 夹具口径，README 全文与两台旋钮表不变、不冲抵。

## 追加：让便宜也变正（`CLOUD_FAST_*`）

在 README §6 原生 `mixer=sgc-h` 展平协议路径上，P1–P6 六项判据全过：
训练侧 12.29× → **1.39×**（F1 1.22× / F2 1.39×）、
F2−base 质量 Δ −0.0028 CI [−0.0162,+0.0077] 统计持平、
对偶 0.0 / 3.73e-09、状态 34,432 B 恒定、缺省逐位不变、
`validate_imports` 8/8 与 `verify_pipeline --quick` 5/5 全过。
F2 用独立包装脚本把硬编码 `base_scale=0.1` 设为 1.0（不改仓库源码），
消除最后一个质量副作用。

**边界**：F2 是 §6 历史协议别名路径，**不是 §1.1 转正主干**；
主干严格等价展平尝试（不动点迭代）3/3 长度不收敛、如实留档不硬凑，
主干本身便宜仍是开放工程项。另登记两处 README 与实现的口径不一致。
tiny 夹具口径，README 全文与两台旋钮表不变、不冲抵。
