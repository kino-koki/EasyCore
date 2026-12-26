# 云端最新主干版本真训预注册（2026-12-26）

## 0. 版本与口径（跑前锁定）

```
仓库 kino-koki/SimplCore，git pull --rebase origin main 后 HEAD = 6f30157
环境：本环境原本无 torch；本轮安装 torch==2.9.1（PyPI 腾讯镜像，
      --no-cache-dir，连同其 CUDA 动态库依赖；torch.cuda.is_available()=False）
      3 vCPU / 4.4 GiB RAM / CPU-only，numpy 2.5.5，Python 3.12
语料：scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo
      --seq-len 128 ⇒ 字符词表 64、train 133,632 token、val 1,024 token
配置：configs/ci/tiny.yaml（README §4 明确为「测试夹具，任何质量数字都不能用它声称」）
      model dim=128 / 2 层 / num_bases=16 / decay_max=256 / mixer=sgc
      train lr=3e-4 / micro_batch=4 / max_steps=200 / warmup=200(CLI)
      seq_len=128 / eval_every=20 / tokens_per_step=512 / 预算 102,400 token
```

**判据（跑前写死）**：只报「主干训练路径可否真跑、§1.1 开关是否生效、
端到端梯度真训下开关的相对读数与吞吐」，**不把 tiny 夹具的 val_loss/ppl
升级为质量结论、不改 README、不宣布规模化实证**。

## 1. 已完成的三步（前置核验）

1. `python scripts/validate_imports.py` —— 8 项独立架构自检
2. `python scripts/verify_pipeline.py --quick` —— 算子层 5 项 + 2 项 SKIP
3. `python -m simplcore.core.train --config configs/ci/tiny.yaml
   --data-dir data/processed/demo --seq-len 128 --max-steps 200
   --micro-batch 4 --eval-every 20 --out-dir runs/cloud_demo`

以及 README §1.1 原命令的开关档：
```
python -m simplcore.core.train --config configs/ci/tiny.yaml
 --data-dir data/processed/demo --seq-len 128 --max-steps 200
 --micro-batch 4 --eval-every 20 --out-dir runs/cloud_main
 --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=0.1
            sgc_h_long_local_read_k=4 sgc_h_long_local_read_gain=4
```

## 2. 追加复核（跑前写死，不按结果加档）

### A. 3-seed 配对复核
seeds = `(1337, 1234, 1235)`（1337 是 CLI 默认，已跑；补两个，不挑 seed）。
两臂各 3 次，唯一变量 = `--seed`；其余与 §1 命令逐项一致。
`out-dir` = `runs/cloud_{base,main}_s{seed}`。

报：每 seed 的 `best_val_loss` / `val_ppl` / 训练末 loss / wall_s / tokens_per_s；
配对差（main−base）与 2000 次配对 bootstrap CI95（固定 seed=20261226）。
判定：`CI 不含 0` ⇒ 该口径下两臂统计可分；`含 0` ⇒ 不可分，不宣称优劣。

### B. 完整 §1.1 建模台旋钮表单档
在开关档基础上再加 `sgc_h_long_pole_bank_gain=24`（README §1.1 表第三行），
seed=1337，其余不变，`out-dir=runs/cloud_main_full`。只报读数，不升级为判据。

### C. 开关生效核验
从落盘 checkpoint 读 state_dict 键，确认 `sgc_h_long_enabled=true` 档确实带
哈希定容表通路参数（`LongContextHashSGC`），且参数量 505,794 → 510,406
不是静默忽略。

## 3. 明确不做

- 不改 configs / 主干源码 / README / CLAIM_STATUS / NAMING_POLICY
- 不用 tiny 夹具的任何数字声称质量、追平、超越、可用 LM
- 不跑 general-350m/1b/3b（需单卡 24GB / bf16 / 6 万步，本环境无 GPU）
- 不冲抵 README 云端两条实证线、两台旋钮表、冻结+ridge 口径与定理级边界
- 不把本轮开关档的负向读数说成「README 旋钮表错」；两套口径不同，各自成立
- 不按结果调 steps / lr / seq / 语料 / seed，不按 val 挑 checkpoint
