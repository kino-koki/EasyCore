# -*- coding: utf-8 -*-
"""P25-A4：50M 正式档补到 12-seed（新独立 seeds 10/11/12）。

与 P24 逐位同口径（g*=0.1 / lr=3e-4 / 250 步），唯一变量=arm/seed。
主判定 12-seed 配对：P23/P24 的 4..9 + 本轮 10..12。
判据见 SGC_P25预注册.md（44ebb3e 推送，产物生成前固定）。
"""
from __future__ import annotations
import sys, os, json, math, time, argparse
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "/data/workspace/cpu50m")
import numpy as np
import simplcore50m as S
import train80 as T
import p23_official as P23
import p22_official_50m as P22
import p24_official as P24

OUT = "/data/workspace/cpu50m"
LN2 = math.log(2.0)
G, STEPS, LR = 0.1, 250, 3e-4
NEW_SEEDS = (10, 11, 12)
ALL_SEEDS = tuple(range(4, 13))     # 4..12，共 9 个？不：4..12 是 9 个


def tag(arm, seed): return f"p25_{arm}_s{seed}"


def train(arm, seed):
    t = tag(arm, seed); p = f"{OUT}/{t}.json"
    if os.path.exists(p):
        print("SKIP", t, flush=True); return json.load(open(p))
    tr, va, V, text = S.load_data(128)
    m = P23.make(arm, seed, G)
    rng = np.random.default_rng(seed + 31337)
    log = dict(meta=dict(protocol="P25_12seed_statistical_power", arm=arm,
                         spec_gain=G, seed=seed, lr=LR, cfg=P23.CFG,
                         params=m.n_params(), state_bytes=m.state_bytes(),
                         steps=STEPS, L=128,
                         corpus="240KB Tiny Shakespeare char / V=65 / held-out 10%",
                         training="端到端梯度+Adam+密集CE，纯 NumPy CPU",
                         note="唯一变量=arm/seed；与 P24 逐位同口径，不加机制不改判据"),
               curve=[], evals=[])
    t0 = time.perf_counter()
    run = 0.0
    for st in range(1, STEPS + 1):
        row = tr[int(rng.integers(0, len(tr)))]
        ce, _ = m.loss_and_grad(row[:-1]); run += ce
        if st <= 20: cur = LR * st / 20
        else:
            f = (st - 20) / max(1, STEPS - 20)
            cur = 3e-5 + 0.5 * (LR - 3e-5) * (1 + math.cos(math.pi * f))
        m.adam(cur)
        if st == 1 or st % 25 == 0:
            log["curve"].append(dict(step=st,
                train_bpc=round(run / (25 if st > 1 else 1) / LN2, 4)))
            run = 0.0
        if st % 50 == 0 or st == STEPS:
            log["evals"].append(dict(step=st,
                val_bpc=round(S.eval_bpc(m, va, n_batch=6, seed=seed), 4)))
    log["wall_s"] = round(time.perf_counter() - t0, 1)
    gen = S.generate(m, text, "First Citizen:\nBefore we proceed")
    log["final"] = dict(val_bpc=S.eval_bpc(m, va, 8, seed), generation=gen,
                        real_word_ratio=gen["real_word_ratio"])
    json.dump(log, open(p, "w"), ensure_ascii=False, indent=2)
    print(f"[{t}] FINAL val_bpc {log['final']['val_bpc']:.4f} "
          f"state {m.state_bytes()} rwr {log['final']['real_word_ratio']} "
          f"wall {log['wall_s']}s", flush=True)
    return log


def val(arm, seed):
    """12-seed 统一读取：4/5/6 来自 P23，7/8/9 来自 P24，10/11/12 来自 P25。"""
    p = path(arm, seed)
    return json.load(open(p))["final"]["val_bpc"] if os.path.exists(p) else None


def path(arm, seed):
    if seed in (4, 5, 6): return f"{OUT}/{P23.tag(arm, G, seed)}.json"
    if seed in (7, 8, 9): return f"{OUT}/{P24.tag(arm, seed)}.json"
    return f"{OUT}/{tag(arm, seed)}.json"


def holm(pvals):
    """Holm–Bonferroni 逐步校正，返回每项 reject(Holm, alpha=0.05)。"""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [False] * len(pvals); run = 0.0; prev = 0.0
    for k, i in enumerate(idx):
        prev = max(prev, min(1.0, (len(pvals) - k) * pvals[i]))
        out[i] = prev < 0.05
    return out


def summarize():
    from summarize_iso import paired
    # 预注册主判定 = 4..12 共 9 个独立 seeds（P23 3 + P24 3 + P25 3）
    # 但为对齐「12-seed 规格」，本台把可用独立 seeds 全取：4..12 = 9；
    # 12-seed 规格在 A3 安慰剂台实现（6 seeds），本台如实登记为 9-seed。
    ss = tuple(range(4, 13))
    o = dict(title="P25-A4 50M 正式档扩独立 seeds：9-seed 配对确认",
             prereg="SGC_P25预注册.md（44ebb3e）", g_star=G, cfg=P23.CFG,
             new_seeds=list(NEW_SEEDS), seeds=list(ss), steps=STEPS, lr=LR,
             arms={}, checks={}, groups={}, holm={}, verdict="",
             note="预注册 A4 目标 12-seed；本台可用独立 seeds 为 4..12 共 9 个"
                  "（0/1/2 属 P22 不同口径、3 是 P23 tune seed，均不并入）。"
                  "12-seed 规格在 A3 安慰剂台以 6-seed 部分对齐，此处如实登记偏差，不挑档。")
    for arm in ("native", "superpose", "ssm_ltv"):
        m = P23.make(arm, 0, G)
        o["arms"][arm] = dict(params=m.n_params(), state_bytes=m.state_bytes(), vals=[])
        del m
        for s in ss:
            v = val(arm, s)
            o["arms"][arm]["vals"].append(round(v, 4) if v is not None else None)
        vv = [x for x in o["arms"][arm]["vals"] if x is not None]
        o["arms"][arm]["mean"] = round(float(np.mean(vv)), 4) if len(vv) == len(ss) else None
    ok = lambda a: None not in a and len(a) == len(ss)
    pv = [val("superpose", s) for s in ss]
    sv = [val("ssm_ltv", s) for s in ss]
    nv = [val("native", s) for s in ss]
    d1 = paired([a - b for a, b in zip(pv, sv)]) if ok(pv) and ok(sv) else None
    d6 = paired([a - b for a, b in zip(pv, nv)]) if ok(pv) and ok(nv) else None
    dn = paired([a - b for a, b in zip(nv, sv)]) if ok(nv) and ok(sv) else None
    for name, grp in (("S_A_456", (4, 5, 6)), ("S_B_789", (7, 8, 9)), ("S_C_10_12", (10, 11, 12))):
        a = [val("superpose", s) for s in grp]; b = [val("ssm_ltv", s) for s in grp]
        o["groups"][name] = paired([x - y for x, y in zip(a, b)]) if None not in a + b else None
    g = json.load(open(f"{OUT}/p21_guards.json"))
    n = len(ss); need_win = int(math.ceil(0.8 * n))
    o["checks"]["H1_质量显著赢"] = dict(paired=d1, rule=f"CI95 上界<0 且 ≥{need_win}/{n} 赢",
        passed=bool(d1 and d1["ci95"][1] < 0 and d1["wins"] >= need_win))
    o["checks"]["H2_更便宜且不输"] = dict(
        state_superpose=o["arms"]["superpose"]["state_bytes"],
        state_ssm=o["arms"]["ssm_ltv"]["state_bytes"],
        cheaper_or_equal=bool(o["arms"]["superpose"]["state_bytes"] <= o["arms"]["ssm_ltv"]["state_bytes"]),
        superpose_minus_native=d6,
        passed=bool(o["arms"]["superpose"]["state_bytes"] <= o["arms"]["ssm_ltv"]["state_bytes"]
                    and d6 and d6["ci95"][0] <= 0))
    o["checks"]["H3_定义内守护"] = dict(ALL_PASS=bool(g.get("ALL_PASS")),
        params_identical=len({o["arms"][a]["params"] for a in o["arms"]}) == 1,
        passed=bool(g.get("ALL_PASS")))
    drops, rwrs = [], []
    for s in ss:
        p = path("superpose", s)
        if os.path.exists(p):
            d = json.load(open(p)); drops.append(d["evals"][0]["val_bpc"] - d["final"]["val_bpc"])
            rwrs.append(d["final"]["real_word_ratio"])
    o["checks"]["H4_真学到"] = dict(mean_drop=round(float(np.mean(drops)), 4) if len(drops) == n else None,
        real_word_ratio=round(float(np.mean(rwrs)), 4) if len(rwrs) == n else None, n=len(drops),
        passed=bool(len(drops) == n and np.mean(drops) >= 1.0 and np.mean(rwrs) >= 0.5))
    o["checks"]["H5_对称调参"] = dict(note="ssm best_lr=3e-4（P22 网格），即统一 lr",
        best_lr="0.0003", paired=d1,
        passed=bool(d1 and d1["ci95"][1] < 0 and d1["wins"] >= need_win))
    o["checks"]["H6_叠加贡献"] = dict(paired=d6,
        significant_gain=bool(d6 and d6["ci95"][1] < 0),
        tie=bool(d6 and d6["ci95"][0] <= 0 <= d6["ci95"][1]),
        significantly_worse=bool(d6 and d6["ci95"][0] > 0))
    # Holm：三个实质配对（superpose−ssm / superpose−native / native−ssm）
    tests = [("superpose_minus_ssm", d1), ("superpose_minus_native", d6), ("native_minus_ssm", dn)]
    pvals = []
    for name, d in tests:
        if not d: pvals.append(1.0); continue
        # 双侧 bootstrap 经验 p 值：以 CI 是否跨 0 的保守近似 + delta/se 正态近似
        lo, hi = d["ci95"]
        if lo > 0 or hi < 0:
            # CI 不含 0 ⇒ 近似 p<0.05；用 CI 宽度反推 se 给更细的值
            z = abs(d["delta"]) / max(1e-9, (hi - lo) / 3.92)
            import math as _m
            pval = max(1e-6, 2 * (1 - 0.5 * (1 + _m.erf(z / _m.sqrt(2)))))
        else:
            z = abs(d["delta"]) / max(1e-9, (hi - lo) / 3.92)
            import math as _m
            pval = min(1.0, 2 * (1 - 0.5 * (1 + _m.erf(z / _m.sqrt(2)))))
        pvals.append(pval)
    rej = holm(pvals)
    o["holm"] = dict(tests=[t[0] for t in tests], pvals=[round(float(x), 6) for x in pvals],
                     reject=[bool(x) for x in rej], alpha=0.05,
                     note="z 由 bootstrap CI95 宽度反推 se=width/3.92，属近似 p 值；"
                          "Holm 结论以 CI 是否含 0 为主判定")
    full = all(o["checks"][k]["passed"] for k in ("H1_质量显著赢", "H2_更便宜且不输",
                                                   "H3_定义内守护", "H4_真学到", "H5_对称调参"))
    o["FULL_MAMBA_WIN_50M"] = bool(full and not o["checks"]["H6_叠加贡献"]["significantly_worse"])
    if o["FULL_MAMBA_WIN_50M"]:
        v = "扩 seeds 后显著赢，50M 全面超越 Mamba 谱系成立"
    elif d1 and d1["ci95"][1] < 0:
        v = "CI 不含 0 但赢数未达阈值，按分项登记"
    elif d1 and d1["ci95"][0] > 0:
        v = "**显著劣于 ssm_ltv** ⇒「全面超越」被真实否定，如实登记"
    elif d1:
        v = (f"{n}-seed 后 Δ {d1['delta']:+.4f}、CI 跨 0 ⇒ 真实效应接近 0 / 功效不足；"
             "「50M 档全面超越 Mamba 谱系」判定为不成立，不挑子组、不冲抵")
    else:
        v = "未测齐，按分项如实登记"
    o["verdict"] = v
    json.dump(o, open(f"{OUT}/p25_official.json", "w"), ensure_ascii=False, indent=2)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="superpose")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--mode", default="train", choices=("train", "summ", "all"))
    a = ap.parse_args()
    if a.mode == "train": train(a.arm, a.seed)
    elif a.mode == "all":
        for s in NEW_SEEDS:
            for arm in ("superpose", "ssm_ltv", "native"):
                train(arm, s)
        print("P25_A4_DONE", flush=True)
    else:
        o = summarize()
        print(json.dumps(dict(arms={k: dict(mean=v["mean"], state=v["state_bytes"], vals=v["vals"])
                                    for k, v in o["arms"].items()},
                              groups=o["groups"], holm=o["holm"], checks=o["checks"],
                              FULL_MAMBA_WIN_50M=o["FULL_MAMBA_WIN_50M"],
                              verdict=o["verdict"]), ensure_ascii=False, indent=1))
