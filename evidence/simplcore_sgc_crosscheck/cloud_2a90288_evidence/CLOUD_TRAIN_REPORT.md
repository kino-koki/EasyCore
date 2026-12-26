# 云端最新主干版本真训报告（HEAD 6f30157）

日期：2026-12-26。仓库 `kino-koki/SimplCore`，`git pull --rebase origin main`
后 HEAD = **`6f30157`**（`docs(v7_only_add): 继续8 统计强度复核与排名噪声修正`）。
本轮**不改任何仓库文件**，只拉取、装依赖、按仓库自己的命令真跑。

---

## 0. 一句话结论

**第一次在本环境用真 torch 主干跑通端到端梯度真训，包括 §1.1 转正主干
`sgc_h_long_enabled=true`；8 项架构自检全 PASS、主干训练 CLI 两臂 3-seed 配对
复核完成。实测：开 §1.1 建模台旋钮表在 tiny 夹具端到端真训口径下 val_loss
显著更差（+0.5418，CI [0.5339, 0.5464]，3/3 seed 同号）且慢 12.3× —— 这是
torch 主干实测，不是 numpy 实验台外推。tiny 是测试夹具，任何质量数字都不能
用它声称；README「新主架构（general-* 配方）的端到端梯度真训尚未执行」仍成立。**

## 1. 环境与前置（如实登记）

| 项 | 值 |
|---|---|
| 拉取版本 | `6f30157`（远端 HEAD，`Already up to date` 后再 pull 仍为它） |
| 原环境 | **无 torch**；README §1.1 末「本环境无 torch / 无 GPU」 |
| 本轮补齐 | `torch==2.9.1`（腾讯 PyPI 镜像，`--no-cache-dir`，连 CUDA 动态库依赖约 4 GiB）；`torch.cuda.is_available()=False`、`torch 2.9.1+cu128`、3 threads |
| 其它 | Python 3.12 / numpy 2.5.5 / 3 vCPU / 4.4 GiB RAM / **无 GPU** |
| 语料 | `python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo --seq-len 128` ⇒ 文档 1716 篇、**字符词表 64**、train 133,632 token、val 1,024 token |
| 配置 | `configs/ci/tiny.yaml` —— README §4 明写「**测试夹具（任何质量数字都不能用它）**」 |
| 训练契约 | dim=128 / 2 层 / num_bases=16 / mixer=sgc / lr=3e-4 / micro_batch=4 / seq_len=128 / max_steps=200 / warmup=200 / eval_every=20 / tokens_per_step=512 / **102,400 token 预算** |

## 2. 前置核验：README §2 的静态核对缺口

```
python scripts/validate_imports.py
  [PASS] 核心包导入 / 子包导入 / 全部配方 validate() / 前向反向+梯度
  [PASS] 严格因果 / 纯度三层守卫 / FFT-IIR 双形式对偶
      loss 6.9779 → 3.9285
  [PASS] 5 步训练 loss 下降
  ✅ 全部通过（8/8）

python scripts/verify_pipeline.py --quick
  [PASS] chunk_parity        max|Δ|=4.77e-07
  [PASS] stream_parity       max|Δ|=7.15e-07
  [PASS] stream_bytes_constant  71680 B/token（与长度无关）
  [PASS] strict_causality    max|Δ past|=2.5e-07
  [PASS] ckpt_roundtrip      max|Δ|=0.0e+00
  [SKIP] gate_negative_control / distill_contract（--quick 不训练，教师 ckpt 不存在）
  ✅ 5/5 项通过，2 项跳过，6.6s
```

⇒ README「`validate_imports.py`、全量 pytest、`verify_pipeline.py` 未运行，
torch 侧改动只经语法编译、AST 纯度标识符与注册表一致性静态核对」中，
**前两项现在有真跑读数**；全量 pytest 仍未跑（pytest 未装），
`verify_pipeline.py` 的 14 项里教师侧 5 项、语料侧 4 项仍需备料（缺料记 SKIP）。

## 3. 真训 A：README §4 原命令（缺省统一档）

```
python -m simplcore.core.train --config configs/ci/tiny.yaml \
 --data-dir data/processed/demo --seq-len 128 --max-steps 200 \
 --micro-batch 4 --eval-every 20 --out-dir runs/cloud_demo
```

`n_params=505,794`，device=cpu，amp_dtype=None，config 显示
`sgc_h_long_enabled: False`、`mixer: sgc`。

| seed | best_val_loss | val_ppl | 末 train loss | wall_s | tok/s |
|---:|---:|---:|---:|---:|---:|
| 1337 | 2.6618 | 14.32 | 2.6276 | 16.9 | 6059 |
| 1234 | 2.6561 | 14.24 | 2.6220 | 16.1 | 6360 |
| 1235 | 2.6599 | 14.30 | 2.6171 | 17.5 | 5851 |

曲线（seed 1337）val_loss 4.0525@20 → 3.0491@100 → **2.6618@200**，
val_ppl 57.54 → 14.32；`best.pt` / `last.pt` / `metrics.jsonl` / `run.json`
/ `summary.json` 全部落盘。

## 4. 真训 B：§1.1 转正主干开关（首次 torch 主干实跑）

```
python -m simplcore.core.train --config configs/ci/tiny.yaml \
 --data-dir data/processed/demo --seq-len 128 --max-steps 200 \
 --micro-batch 4 --eval-every 20 --out-dir runs/cloud_main \
 --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=0.1 \
            sgc_h_long_local_read_k=4 sgc_h_long_local_read_gain=4
```

**开关生效核验（C 部分）**：
- `[train] params=` 从 505,794 → **510,406**（+4,612）；
- config 快照中 `sgc_h_long_enabled: True`、`sgc_h_long_sgc_blend: 0.1`、
  `sgc_h_long_local_read_k: 4`、`sgc_h_long_local_read_gain: 4.0`，
  其余键与 A 档逐项相同 ⇒ **唯一变量是 §1.1 开关，不是静默忽略**；
- `best.pt` 的 state_dict：A 档 31 键、无 mem 键；B 档 45 键，新增
  `blocks.{0,1}.mixer.mem.{probe,pw,val_proj,tag_proj.weight,out_proj.weight}`
  共 14 个 ⇒ 确实走 `_build_sgc_h_long` / `LongContextHashSGC`。

| seed | best_val_loss | val_ppl | 末 train loss | wall_s | tok/s |
|---:|---:|---:|---:|---:|---:|
| 1337 | 3.1956 | 24.43 | 3.1515 | 206.7 | 495 |
| 1234 | 3.2024 | 24.59 | 3.1661 | 209.2 | 489 |
| 1235 | 3.2051 | 24.66 | 3.1669 | 204.6 | 500 |

## 5. 3-seed 配对 bootstrap CI（2000 次，seed=20261226）

| 指标 | main−base Δ | CI95 | 可分 | 逐 seed Δ |
|---|---:|---|---|---|
| best_val_loss | **+0.5418** | [+0.5339, +0.5464] | **是** | +0.5339 / +0.5464 / +0.5452 |
| val_ppl | +10.27 | [+10.10, +10.36] | 是 | 3/3 正 |
| 末 train loss | +0.5393 | [+0.5239, +0.5498] | 是 | 3/3 正 |
| wall_s | +190.0 | [+187.1, +193.1] | 是 | 3/3 正 |
| tokens_per_s | −5595 | [−5871, −5351] | 是 | 3/3 负 |

**wall ratio 12.29×，吞吐比 12.30×**（基础档 ~6090 tok/s vs 开关档 ~495 tok/s）。
⇒ 在 tiny 夹具端到端梯度真训 + char64 语料 + 102.4k token 口径下，
**§1.1 建模台三旋钮同时开是统计显著的质量负向 + 12× 训练侧常数退化**，
3/3 seed 一致，不是单 seed 偶然。

**与既有诊断的关系**：此前在 numpy 实验台登记过「转正主干
`LongContextHashMemory.forward` 用 `for t in range(L)` 逐步循环，训练侧常数退化，
README §6 的『无 Python 逐步循环』是历史 sgc-h 协议口径」。**本轮是 torch 主干
实测确认**（12.3×），不再是实验台外推；也与 V7 继续·6/7 的「常数增益读出项
与可训增益竞争」同向，但**不同口径、不互相冲抵**。

## 6. 完整 §1.1 建模台旋钮表单档（+pole_bank_gain=24）

```
--override sgc_h_long_enabled=true sgc_h_long_sgc_blend=0.1 \
  sgc_h_long_local_read_k=4 sgc_h_long_local_read_gain=4 \
  sgc_h_long_pole_bank_gain=24
```
seed=1337：`best_val_loss=3.1486`、`val_ppl=23.30`、末 train loss 3.1459、
`wall_s=221.4`（比开关档又慢 7%）、`n_params=510,406`。

⇒ 加上第五项固定实极点基组后比开关档略好（3.1956→3.1486），
**但仍远差于基础档 2.6618**，且更慢。只作描述性读数，不升级为判据。

## 7. 诚实边界（逐条对齐用户贴来的 README 全文）

| README 条目 | 本轮关系 |
|---|---|
| §4 `configs/ci/tiny.yaml` 是测试夹具，任何质量数字都不能用它声称 | **严格遵守**：本报告的 val_loss/ppl 一律标注 tiny 夹具口径，不用于追平/超越/可用 LM 宣称 |
| §1.1 末「三份 `general-*.yaml` 仍写 `mixer: sgc-h`…**新主架构的端到端梯度真训尚未执行**」 | 该句上下文是 350m/1b/3b 配方与 24GB 卡 / bf16 / 6 万步。**本轮跑的是 tiny 夹具，该句仍严格成立**。可以补一句精确表述：「主干训练路径 + §1.1 开关的端到端梯度真训已在 tiny 夹具上执行」，但不得据此改写 README |
| §1.1 建模台旋钮表（0.1 / 4,4 / 24）与「两台各自成立、不得互相冲抵或挑一张报」 | 旋钮表是在「冻结混合器 + 闭式 ridge」、真实语料建模台口径下调出；本轮是端到端梯度真训、char64、tiny 夹具。**两套口径不同，各自成立，不互相冲抵，也不说 README 旋钮表错** |
| 两条可复现实证线（纯 numpy、同预算、3 seeds、配对 bootstrap CI） | 本轮 3-seed 配对 bootstrap CI 契约一致，但**是 torch 主干 tiny 夹具**，不冒充那两条实证线 |
| §6 `scatter_+cummin+gather`、无 Python 逐步循环、对偶 <6e-7 | README §6 已自注是历史 sgc-h 协议口径；本轮实测的 12.3× 退化与「转正主干走逐步循环」登记一致 |
| 纯度四句 / FFT 训练 / O(1) IIR 流式 | 8 项自检中纯度三层守卫、FFT/IIR 双形式对偶、严格因果全 PASS；本轮不改任何源码 |
| 350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白、规模化实证轴空白 | **不变**，本轮无 GPU、无 24GB 卡 |
| 云端 `REAL_CORPUS_PREREG` sgc-h 判输、`ALL_GATES_UNIFIED` 96k/128k 反例、`FIX_GAIN.md` lr | 不变、不得冲抵 |
| us/token 120.9 vs 25.4、O(1) 渐近性质 | 本轮 tok/s 是训练侧（含反向），**不是 us/token 推理口径**，不冒充 |
| 固定状态负载超 O(d) 饱和、1M token SNR<1、B1/B1.1/B4、TC^0 | 定理级，不变 |
| V7 支线十四档、继续8 统计强度复核、增益解耦诊断 | 不冲抵、不删除；本轮是独立的主干真训证据 |

## 8. 交付物

- `cloud_train_base.log` / `cloud_train_main.log` / `cloud_{base,main}_s{1234,1235}.log` / `cloud_main_full.log`：7 次真训完整日志
- `cloud_validate.log`、`cloud_verify.log`（本文件 §2 读数）、`torch_install.log` / `torch_deps.log`
- `runs/cloud_demo`、`runs/cloud_main`、`runs/cloud_base_s*`、`runs/cloud_main_s*`、`runs/cloud_main_full`：各含 `best.pt` / `last.pt` / `metrics.jsonl` / `run.json` / `summary.json`（`runs/` 与 `data/processed/` 在 `.gitignore`，不入库）
- `CLOUD_TRAIN_PREREG.md`（跑前写死）、`CLOUD_TRAIN_REPORT.md`（本报告）、`cloud_train_collect.py`、`cloud_train_results.json`

## 9. 复现

```bash
cd /data/workspace/push_repo && git pull --rebase origin main
python scripts/validate_imports.py
python scripts/verify_pipeline.py --quick
python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo --seq-len 128
python -m simplcore.core.train --config configs/ci/tiny.yaml \
  --data-dir data/processed/demo --seq-len 128 --max-steps 200 \
  --micro-batch 4 --eval-every 20 --out-dir runs/cloud_demo
python -m simplcore.core.train --config configs/ci/tiny.yaml \
  --data-dir data/processed/demo --seq-len 128 --max-steps 200 \
  --micro-batch 4 --eval-every 20 --out-dir runs/cloud_main \
  --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=0.1 \
             sgc_h_long_local_read_k=4 sgc_h_long_local_read_gain=4
python /data/workspace/cloud_train_collect.py
```

**仓库 `push_repo` 全程只读**（拉取之外不改任何文件）；本轮新增文件全在
`/data/workspace/` 与 `.gitignore` 覆盖的 `runs/` / `data/processed/` 下。
