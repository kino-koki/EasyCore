# -*- coding: utf-8 -*-
"""P23：50M 正式档定义内 kwarg 选型 + 独立 seeds 确认（判据见 SGC_P23预注册.md）。

唯一变量=spec_gain（定义内已有 kwarg）、arm、seed；其余与 P22 逐位同口径。
"""
from __future__ import annotations
import sys, os, json, math, time, argparse
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "/data/workspace/cpu50m")
import numpy as np
import simplcore50m as S
import sgc30m as M
import sgc_superpose as SU
import train80 as T
import p22_official_50m as P

OUT = "/data/workspace/cpu50m"
LN2 = math.log(2.0)
CFG = dict(V=65, d=704, hdim=2816, N=6, P=3, K=3, L=128)
STEPS, LR = 250, 3e-4
SUPER_KW = P.SUPER_KW
G_GRID = (0.1, 0.25, 0.4)
TUNE_SEED = 3
TEST_SEEDS = (4, 5, 6)


def tag(arm, g, seed):
    gs = ("%g" % g).replace(".", "p")
    return f"p23_{arm}_g{gs}_s{seed}"


def make(arm, seed, g):
    cfg = dict(CFG, spec_gain=g)
    if arm == "ssm_ltv": return M.make("ssm_ltv", seed=seed, **cfg)
    if arm == "native": return M.make("native", seed=seed, **cfg)
    if arm == "superpose": return SU.SuperposedSGC(seed=seed, **dict(cfg, **SUPER_KW))
    raise ValueError(arm)


def train(arm, g, seed):
    t = tag(arm, g, seed); p = f"{OUT}/{t}.json"
    if os.path.exists(p):
        print("SKIP", t, flush=True); return json.load(open(p))
    tr, va, V, text = S.load_data(128)
    m = make(arm, seed, g)
    rng = np.random.default_rng(seed + 31337)
    log = dict(meta=dict(protocol="P23_50M_in_framework_selection", arm=arm,
                         spec_gain=g, seed=seed, lr=LR, cfg=CFG,
                         superpose_kw=(SUPER_KW if arm == "superpose" else None),
                         params=m.n_params(), state_bytes=m.state_bytes(),
                         steps=STEPS, L=128,
                         corpus="240KB Tiny Shakespeare char / V=65 / held-out 10%",
                         training="端到端梯度+Adam+密集CE，纯 NumPy CPU",
                         note="唯一变量=spec_gain(定义内 kwarg)/arm/seed；与 P22 逐位同口径"),
               curve=[], evals=[])
    t0 = time.perf_counter(); run = 0.0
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
                train_bpc=round(run / (25 if st > 1 else 1) / LN2, 4),
                sec_per_step=round((time.perf_counter() - t0) / st, 3)))
            run = 0.0
        if st % 50 == 0 or st == STEPS:
            log["evals"].append(dict(step=st,
                val_bpc=round(S.eval_bpc(m, va, n_batch=6, seed=seed), 4)))
    log["wall_s"] = round(time.perf_counter() - t0, 1)
    gen = S.generate(m, text, "First Citizen:\nBefore we proceed")
    log["final"] = dict(val_bpc=S.eval_bpc(m, va, 8, seed), generation=gen,
                        real_word_ratio=gen["real_word_ratio"],
                        us_per_token=round(log["wall_s"] * 1e6 / (STEPS * 128), 1))
    json.dump(log, open(p, "w"), ensure_ascii=False, indent=2)
    print(f"[{t}] FINAL val_bpc {log['final']['val_bpc']:.4f} "
          f"state {m.state_bytes()} rwr {log['final']['real_word_ratio']} "
          f"wall {log['wall_s']}s", flush=True)
    return log


def val(arm, g, seed):
    p = f"{OUT}/{tag(arm, g, seed)}.json"
    return json.load(open(p))["final"]["val_bpc"] if os.path.exists(p) else None


def summarize():
    from summarize_iso import paired
    o = dict(title="P23 50M 正式档定义内选型 + 独立 seeds 确认",
             prereg="SGC_P23预注册.md（e7a95e4 推送，产物生成前固定）",
             cfg=CFG, g_grid=list(G_GRID), tune_seed=TUNE_SEED,
             test_seeds=list(TEST_SEEDS), steps=STEPS, lr=LR,
             stageA={}, arms={}, checks={}, FULL_MAMBA_WIN_50M=False, verdict="")
    # 阶段 A
    for g in G_GRID:
        v = val("superpose", g, TUNE_SEED)
        o["stageA"][str(g)] = round(v, 4) if v is not None else None
    done = {k: v for k, v in o["stageA"].items() if v is not None}
    gstar = float(min(done, key=done.get)) if done else None
    o["g_star"] = gstar
    # 阶段 B 账本
    for arm in ("native", "superpose", "ssm_ltv"):
        m = make(arm, 0, gstar or 0.25)
        o["arms"][arm] = dict(params=m.n_params(), state_bytes=m.state_bytes(), vals=[])
        del m
        for s in TEST_SEEDS:
            v = val(arm, gstar, s) if gstar else None
            if v is not None: o["arms"][arm]["vals"].append(round(v, 4))
        o["arms"][arm]["mean"] = (round(float(np.mean(o["arms"][arm]["vals"])), 4)
                                  if o["arms"][arm]["vals"] else None)
    pv = [val("superpose", gstar, s) for s in TEST_SEEDS] if gstar else []
    sv = [val("ssm_ltv", gstar, s) for s in TEST_SEEDS] if gstar else []
    nv = [val("native", gstar, s) for s in TEST_SEEDS] if gstar else []
    ok = lambda a: None not in a and len(a) == 3
    d1 = paired([a - b for a, b in zip(pv, sv)]) if ok(pv) and ok(sv) else None
    d6 = paired([a - b for a, b in zip(pv, nv)]) if ok(pv) and ok(nv) else None
    g = json.load(open(f"{OUT}/p21_guards.json"))
    o["checks"]["G1_质量显著赢"] = dict(paired=d1,
        passed=bool(d1 and d1["ci95"][1] < 0 and d1["wins"] == 3))
    o["checks"]["G2_更便宜且不输"] = dict(
        state_superpose=o["arms"]["superpose"]["state_bytes"],
        state_ssm=o["arms"]["ssm_ltv"]["state_bytes"],
        cheaper_or_equal=bool(o["arms"]["superpose"]["state_bytes"] <= o["arms"]["ssm_ltv"]["state_bytes"]),
        superpose_minus_native=d6,
        passed=bool(o["arms"]["superpose"]["state_bytes"] <= o["arms"]["ssm_ltv"]["state_bytes"]
                    and d6 and d6["ci95"][0] <= 0))
    o["checks"]["G3_定义内守护"] = dict(ALL_PASS=bool(g.get("ALL_PASS")),
        params_identical=len({o["arms"][a]["params"] for a in o["arms"]}) == 1,
        passed=bool(g.get("ALL_PASS")))
    f0 = None
    if gstar:
        p0 = f"{OUT}/{tag('superpose', gstar, TEST_SEEDS[0])}.json"
        if os.path.exists(p0): f0 = json.load(open(p0))["evals"][0]["val_bpc"]
    drop = (f0 - o["arms"]["superpose"]["mean"]) if (f0 and o["arms"]["superpose"]["mean"]) else None
    rwr = [json.load(open(f"{OUT}/{tag('superpose', gstar, s)}.json"))["final"]["real_word_ratio"]
           for s in TEST_SEEDS] if gstar and all(os.path.exists(f"{OUT}/{tag('superpose', gstar, s)}.json") for s in TEST_SEEDS) else []
    o["checks"]["G4_真学到"] = dict(first_eval_bpc=f0, drop=round(drop, 4) if drop else None,
        real_word_ratio=round(float(np.mean(rwr)), 4) if rwr else None,
        passed=bool(drop is not None and drop >= 1.0 and rwr and np.mean(rwr) >= 0.5))
    o["checks"]["G5_对称调参"] = dict(
        note="沿用 P22 已测 ssm lr 网格（best_lr=3e-4），P23 统一 lr 即 ssm 自身最优",
        best_lr="0.0003", paired=d1,
        passed=bool(d1 and d1["ci95"][0] <= 0),
        significant_win=bool(d1 and d1["ci95"][1] < 0 and d1["wins"] == 3))
    o["checks"]["G6_叠加贡献"] = dict(paired=d6,
        significant_gain=bool(d6 and d6["ci95"][1] < 0),
        significantly_worse=bool(d6 and d6["ci95"][0] > 0),
        tie=bool(d6 and d6["ci95"][0] <= 0 <= d6["ci95"][1]))
    need = ["G1_质量显著赢", "G2_更便宜且不输", "G3_定义内守护", "G4_真学到", "G5_对称调参"]
    o["FULL_MAMBA_WIN_50M"] = bool(all(o["checks"][k]["passed"] for k in need)
                                   and o["checks"]["G5_对称调参"]["significant_win"]
                                   and not o["checks"]["G6_叠加贡献"]["significantly_worse"])
    o["verdict"] = ("**50M 正式档全面超越 Mamba 谱系成立**：定义内选型后独立 seeds 显著赢、"
                    "状态更小、守护全过、真学到、对称调参确认"
                    if o["FULL_MAMBA_WIN_50M"] else
                    "50M 正式档全面超越 Mamba 谱系未成立；按 G1'–G6' 分项登记，"
                    "与 P22 及 P7/P8/P15 相变律并列，不冲抵、不挑档")
    json.dump(o, open(f"{OUT}/p23_official.json", "w"), ensure_ascii=False, indent=2)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="superpose")
    ap.add_argument("--g", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=TUNE_SEED)
    ap.add_argument("--mode", default="train", choices=("train", "summ", "stageA", "stageB"))
    a = ap.parse_args()
    if a.mode == "train": train(a.arm, a.g, a.seed)
    elif a.mode == "stageA":
        for g in G_GRID: train("superpose", g, TUNE_SEED)
        train("ssm_ltv", 0.1, TUNE_SEED)
    elif a.mode == "stageB":
        s = summarize() if os.path.exists(f"{OUT}/p23_official.json") else None
        g = s["g_star"] if s else None
        if g is None:
            done = {}
            for x in G_GRID:
                v = val("superpose", x, TUNE_SEED)
                if v is not None: done[str(x)] = v
            g = float(min(done, key=done.get)) if len(done) == len(G_GRID) else None
        print("g_star =", g, flush=True)
        if g:
            for seed in TEST_SEEDS:
                for arm in ("superpose", "ssm_ltv", "native"):
                    train(arm, g, seed)
    else:
        o = summarize()
        print(json.dumps(dict(stageA=o["stageA"], g_star=o["g_star"],
                              arms={k: dict(mean=v["mean"], state=v["state_bytes"])
                                    for k, v in o["arms"].items()},
                              checks=o["checks"],
                              FULL_MAMBA_WIN_50M=o["FULL_MAMBA_WIN_50M"],
                              verdict=o["verdict"]), ensure_ascii=False, indent=1))
