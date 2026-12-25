# -*- coding: utf-8 -*-
"""P22 全自动串行调度（4.4GB 下避免双 50M 进程 OOM；断点自动跳过）。

顺序：主对照 3 臂 × 3 seeds（lr=3e-4）→ G5 ssm lr 网格 2 点 × 3 seeds → 汇总。
已完成自动跳过。预注册判据在 SGC_最新口径总纲.md §5（推送 cea6d7b 时固定）。
"""
from __future__ import annotations
import sys, os, subprocess, json
sys.path.insert(0, "/data/workspace/cpu50m")
import p22_official_50m as P

OUT = "/data/workspace/cpu50m"
PY = sys.executable
LOG = f"{OUT}/p22_run.log"


def run(args):
    with open(LOG, "a", encoding="utf-8") as f:
        r = subprocess.run([PY, f"{OUT}/p22_official_50m.py"] + args, cwd=OUT,
                           stdout=f, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    if r.returncode != 0:
        raise RuntimeError("FAILED " + " ".join(args))


def main():
    # 主对照
    for s in P.SEEDS:
        for arm in ("native", "superpose", "ssm_ltv"):
            run(["--arm", arm, "--lr", str(P.LR), "--seed", str(s)])
    print("P22_MAIN_DONE", flush=True)
    # G5 对称调参：ssm 其余 lr 点
    for lr in (1.5e-4, 6e-4):
        for s in P.SEEDS:
            run(["--arm", "ssm_ltv", "--lr", str(lr), "--seed", str(s)])
    print("P22_G5_DONE", flush=True)
    r = subprocess.run([PY, f"{OUT}/p22_official_50m.py", "--mode", "summ"],
                       cwd=OUT, capture_output=True, text=True,
                       env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\nSUMM rc=%d\n%s\n%s\n" % (r.returncode, r.stdout, r.stderr))
    print("P22_DONE", flush=True)
    print(r.stdout[-4000:], flush=True)


if __name__ == "__main__":
    main()
