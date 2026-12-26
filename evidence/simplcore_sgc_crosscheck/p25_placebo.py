# -*- coding: utf-8 -*-
"""P25-A3：真安慰剂臂（主臂换 TF/rope）补统计硬度，6-seed 配对 + Holm。

复用 placebo_lab.train_one 的既有协议（同 harness、同数据、同 steps/L/lr/seed，
唯一变量=主臂算子），只扩独立 seeds 10/11/12；原有 0/1/2 读数只读不改。
判据见 SGC_P25预注册.md §1（44ebb3e 推送，产物生成前固定）。
"""
from __future__ import annotations
import sys, os, json, itertools
sys.path.insert(0, "/data/workspace/native_final")
sys.path.insert(0, "/data/workspace/lm_lab")
sys.path.insert(0, "/data/workspace/cpu50m")
import numpy as np
import lm_lab as A
from placebo_lab import train_one, paired

OUT = "/data/workspace/cpu50m"
LEVELS = {"small": (32, 56, 800), "large": (64, 112, 220)}
ARMS = ("rope", "mamba")
NEW_SEEDS = (10, 11, 12)
ALL_SEEDS = (0, 1, 2, 10, 11, 12)


def tag(level, arm, seed): return f"p25_pl_{level}_{arm}_s{seed}.json"


def run_all():
    tr, va, V, text = A.load_data()
    for level, arm, seed in itertools.product(LEVELS, ARMS, NEW_SEEDS):
        p = f"{OUT}/{tag(level, arm, seed)}"
        if os.path.exists(p):
            print("SKIP", tag(level, arm, seed), flush=True); continue
        d, hdim, steps = LEVELS[level]
        r = train_one(arm, d, hdim, steps, tr, va, V, seed)
        r["level"] = level
        json.dump(r, open(p, "w"), ensure_ascii=False, indent=2)
        print(f"[{level}/{arm}/s{seed}] val_bpc {r['val_bpc']:.4f} "
              f"wall {r['wall_s']}s", flush=True)
    print("P25_A3_DONE", flush=True)


def holm(pvals):
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [False] * len(pvals); prev = 0.0
    for k, i in enumerate(idx):
        prev = max(prev, min(1.0, (len(pvals) - k) * pvals[i]))
        out[i] = prev < 0.05
    return out


def summarize():
    old = json.load(open(f"{OUT}/placebo_lab.json", encoding="utf-8"))["rows"]
    def get(level, arm, seed):
        if seed in (0, 1, 2):
            for r in old:
                if r.get("level") == level and r["arm"] == arm and r["seed"] == seed:
                    return r["val_bpc"]
            return None
        p = f"{OUT}/{tag(level, arm, seed)}"
        return json.load(open(p))["val_bpc"] if os.path.exists(p) else None
    o = dict(title="P25-A3 真安慰剂臂 6-seed 统计硬度",
             prereg="SGC_P25预注册.md §1",
             protocol="placebo_lab 既有协议：240KB Shakespeare char / L=64 / B=1 / lr=3e-3"
                      " / small(800 步,d32) large(220 步,d64) / 对照臂 mamba",
             seeds=list(ALL_SEEDS), levels=list(LEVELS), checks={}, groups={}, holm={})
    tests, pvals = [], []
    for level in LEVELS:
        ds = []
        for s in ALL_SEEDS:
            a, b = get(level, "rope", s), get(level, "mamba", s)
            if a is not None and b is not None: ds.append(a - b)
        p = paired(ds, seed=20261226, n_boot=2000) if len(ds) == len(ALL_SEEDS) else None
        o["checks"][f"rope_minus_mamba_{level}"] = dict(paired=p, n=len(ds),
            note="CI95 上界<0 ⇒ 换主臂仍显著赢 mamba ⇒ 框架偏爱疑云成立；"
                 "CI 跨 0 ⇒ 疑云被削弱")
        if p:
            tests.append(f"rope_minus_mamba_{level}")
            lo, hi = p["ci95"]; z = abs(p["delta"]) / max(1e-9, (hi - lo) / 3.92)
            import math as _m
            pvals.append(max(1e-6, min(1.0, 2 * (1 - 0.5 * (1 + _m.erf(z / _m.sqrt(2)))))))
        for name, grp in (("S_012", (0, 1, 2)), ("S_10_12", (10, 11, 12))):
            dd = []
            for s in grp:
                a, b = get(level, "rope", s), get(level, "mamba", s)
                if a is not None and b is not None: dd.append(a - b)
            o["groups"][f"{level}_{name}"] = paired(dd, seed=20261226, n_boot=2000) if len(dd) == 3 else None
    rej = holm(pvals) if pvals else []
    o["holm"] = dict(tests=tests, pvals=[round(float(x), 6) for x in pvals],
                     reject=[bool(x) for x in rej], alpha=0.05,
                     note="z 由 bootstrap CI 宽度反推 se；主判定以 CI 是否含 0 为准")
    sig = [k for k, v in o["checks"].items() if v["paired"] and v["paired"]["ci95"][1] < 0]
    o["verdict"] = ("**框架偏爱疑云成立**：换成 TF/RoPE 主臂仍显著赢 mamba ⇒"
                    "「赢 mamba」判别力不足，不能用来论证 SGC 架构优越"
                    if sig else
                    "6-seed 后换主臂未显著赢 mamba ⇒ 框架偏爱疑云被削弱；"
                    "仍按两台各自成立、不冲抵登记")
    json.dump(o, open(f"{OUT}/p25_placebo.json", "w"), ensure_ascii=False, indent=2)
    return o


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=("all", "summ"))
    a = ap.parse_args()
    if a.mode == "all": run_all(); summarize()
    else:
        o = summarize()
        print(json.dumps(dict(checks={k: v["paired"] for k, v in o["checks"].items()},
                              groups=o["groups"], holm=o["holm"], verdict=o["verdict"]),
                         ensure_ascii=False, indent=1))
