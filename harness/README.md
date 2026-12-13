# harness — 会话内实验复现脚本存档

这些脚本用于生成 `../evidence/` 与 `../docs/` 中的数字，
**依赖原始会话的数据底座**（`live_test.py` 及其 `src/` 语料、对照模块、
历轮 JSON 判定文件），不承诺在任意 clone 环境中开箱即跑。

- `run_psi2.py`        真扩词表统一 harness（build / probe / metrics / 训练）
- `run_sgc_neg.py`     3072 样本泄漏负控
- `judge_cheap.py`     参数化 72 实质轴判定 + Holm/Bonferroni
- `sgcv6_final_judge.py`  18 seeds 84 配对终判 + 安慰剂检验
- `analyze_sgc18.py`   18 seeds 判定数据组装

需要自包含、可独立运行的验证入口请用：

```bash
python -m easycore --doctor
python -m easycore --verify
```
