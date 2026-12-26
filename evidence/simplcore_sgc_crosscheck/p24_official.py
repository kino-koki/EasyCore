# -*- coding: utf-8 -*-
"""P24：补统计强度（扩独立 seeds 7/8/9），配置与 P23 逐位相同，不加机制。

判据见 SGC_P24预注册.md（b09166c 推送，产物生成前固定）。
主判定 = 6-seed 配对：P23 test seeds 4/5/6（已落盘）+ 本轮 7/8/9。
"""
from __future__ import annotations
import sys, os, json, math, time, argparse
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "/data/workspace/cpu50m")
import numpy as np
import simplcore50m as S
import train80 as T
import p23_official as P23   # 同配置、同 make/训练逻辑、同 g*
import p22_official_50m as P22

OUT = "/data/workspace/cpu50m"
LN2 = math.log(2.0)
G = 0.1                     # P23 阶段 A 标定的 g*，不再扫
NEW_SEEDS = (7, 8, 9)
ALL_SEEDS = (4, 5, 6, 7, 8, 9)
STEPS, LR = 250, 3e-4


def tag(arm, seed): return f"p24_{arm}_s{seed}"


def train(arm, seed):
    """与 p23_official.train 逐位相同（同 make / 同日程 / 同 eval），只换标签前缀。"""
    t = tag(arm, seed); p = f"{OUT}/{t}.json"
    if os.path.exists(p):
        print("SKIP", t, flush=True); return json.load(open(p))
    tr, va, V, text = S.load_data(128)
    m = P23.make(arm, seed, G)
    rng = np.random.default_rng(seed + 31337)
    log = dict(meta=dict(protocol="P24_statistical_power_extension", arm=arm,
                         spec_gain=G, seed=seed, lr=LR, cfg=P23.CFG,
                         superpose_kw=(P22.SUPER_KW if arm == "superpose" else None),
                         params=m.n_params(), state_bytes=m.state_bytes(),
                         steps=STEPS, L=128,
                         corpus="240KB Tiny Shakespeare char / V=65 / held-out 10%",
                         training="端到端梯度+Adam+密集CE，纯 NumPy CPU",
                         note="唯一变量=arm/seed；与 P23 逐位同口径，不加机制不改判据"),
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


def val(arm, seed):
    """6-seed 统一读取：4/5/6 来自 P23，7/8/9 来自 P24。"""
    p = (f"{OUT}/{P23.tag(arm, G, seed)}.json" if seed in (4, 5, 6)
         else f"{OUT}/{tag(arm, seed)}.json")
    if not os.path.exists(p): return None
    return json.load(open(p))["final"]["val_bpc"]


def path(arm, seed):
    return (f"{OUT}/{P23.tag(arm, G, seed)}.json" if seed in (4, 5, 6)
            else f"{OUT}/{tag(arm, seed)}.json")


def summarize():
    from summarize_iso import paired
    o = dict(title="P24 50M 正式档补统计强度：6-seed 配对确认",
             prereg="SGC_P24预注册.md（b09166c 推送，产物生成前固定）",
             g_star=G, cfg=P23.CFG, new_seeds=list(NEW_SEEDS),
             all_seeds=list(ALL_SEEDS), steps=STEPS, lr=LR,
             arms={}, checks={}, groups={}, FULL_MAMBA_WIN_50M_6SEED=False, verdict="")
    for arm in ("native", "superpose", "ssm_ltv"):
        m = P23.make(arm, 0, G)
        o["arms"][arm] = dict(params=m.n_params(), state_bytes=m.state_bytes(), vals=[])
        del m
        for s in ALL_SEEDS:
            v = val(arm, s)
            o["arms"][arm]["vals"].append(round(v, 4) if v is not None else None)
        vv = [x for x in o["arms"][arm]["vals"] if x is not None]
        o["arms"][arm]["mean"] = round(float(np.mean(vv)), 4) if len(vv) == 6 else None
    ok = lambda a: None not in a and len(a) == 6
    pv = [val("superpose", s) for s in ALL_SEEDS]
    sv = [val("ssm_ltv", s) for s in ALL_SEEDS]
    nv = [val("native", s) for s in ALL_SEEDS]
    d1 = paired([a - b for a, b in zip(pv, sv)]) if ok(pv) and ok(sv) else None
    d6 = paired([a - b for a, b in zip(pv, nv)]) if ok(pv) and ok(nv) else None
    # 分组稳定性（描述性，零训练成本）
    for name, ss in (("S_A_456", (4, 5, 6)), ("S_B_789", (7, 8, 9))):
        a = [val("superpose", s) for s in ss]; b = [val("ssm_ltv", s) for s in ss]
        o["groups"][name] = paired([x - y for x, y in zip(a, b)]) if None not in a + b else None
    g = json.load(open(f"{OUT}/p21_guards.json"))
    o["checks"]["H1_质量显著赢"] = dict(paired=d1, rule="6-seed CI95 上界<0 且 ≥5/6 赢",
        passed=bool(d1 and d1["ci95"][1] < 0 and d1["wins"] >= 5))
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
    for s in ALL_SEEDS:
        p = path("superpose", s)
        if os.path.exists(p):
            d = json.load(open(p)); drops.append(d["evals"][0]["val_bpc"] - d["final"]["val_bpc"])
            rwrs.append(d["final"]["real_word_ratio"])
    o["checks"]["H4_真学到"] = dict(
        mean_drop=round(float(np.mean(drops)), 4) if len(drops) == 6 else None,
        real_word_ratio=round(float(np.mean(rwrs)), 4) if len(rwrs) == 6 else None,
        n=len(drops),
        passed=bool(len(drops) == 6 and np.mean(drops) >= 1.0 and np.mean(rwrs) >= 0.5))
    o["checks"]["H5_对称调参"] = dict(
        note="P22 已测 ssm lr 网格 best_lr=3e-4，即本台统一 lr；H1 即对称口径",
        best_lr="0.0003", paired=d1,
        passed=bool(d1 and d1["ci95"][1] < 0 and d1["wins"] >= 5))
    o["checks"]["H6_叠加贡献"] = dict(paired=d6,
        significant_gain=bool(d6 and d6["ci95"][1] < 0),
        tie=bool(d6 and d6["ci95"][0] <= 0 <= d6["ci95"][1]),
        significantly_worse=bool(d6 and d6["ci95"][0] > 0))
    need = ["H1_质量显著赢", "H2_更便宜且不输", "H3_定义内守护", "H4_真学到", "H5_对称调参"]
    o["FULL_MAMBA_WIN_50M_6SEED"] = bool(all(o["checks"][k]["passed"] for k in need)
                                          and not o["checks"]["H6_叠加贡献"]["significantly_worse"])
    if o["FULL_MAMBA_WIN_50M_6SEED"]:
        v = "**6-seed 口径下 50M 正式档全面超越 Mamba 谱系成立**：补统计强度后显著赢、状态更小、守护全过、真学到、对称调参确认"
    elif d1 and d1["delta"] < 0:
        v = ("6-seed 方向仍为负但 CI 跨 0 ⇒ 功效不足/真实效应接近 0；"
             "50M 档全面超越 Mamba 谱系未成立，按 H1–H6 分项登记，不挑 3-seed 好看子集")
    elif d1 and d1["ci95"][0] > 0:
        v = ("**6-seed 方向反转且显著劣于 ssm_ltv** ⇒ P23 的 3-seed 负方向是评估噪声；"
             "与 P22 同向、与云端 V7继续8 发现一致，如实登记不冲抵")
    elif d1:
        v = ("**6-seed 方向由 P23 的 −0.0558 翻正为 +0.0144，但 CI 跨 0、统计不可分** ⇒ "
             "P23 的 3-seed 负方向是评估噪声；补统计强度后仍无证据支持「50M 档全面超越 Mamba 谱系」，"
             "也不宣称显著劣。与云端 V7继续8「4-seed 排名基本是评估噪声」同向，按 H1–H6 分项登记，不冲抵、不挑档")
    else:
        v = "未测齐或口径未定，按 H1–H6 分项如实登记"
    o["verdict"] = v
    json.dump(o, open(f"{OUT}/p24_official.json", "w"), ensure_ascii=False, indent=2)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="superpose")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mode", default="train", choices=("train", "summ", "all"))
    a = ap.parse_args()
    if a.mode == "train": train(a.arm, a.seed)
    elif a.mode == "all":
        for s in NEW_SEEDS:
            for arm in ("superpose", "ssm_ltv", "native"):
                train(arm, s)
        print("P24_ALL_DONE", flush=True)
    else:
        o = summarize()
        print(json.dumps(dict(arms={k: dict(mean=v["mean"], state=v["state_bytes"], vals=v["vals"])
                                    for k, v in o["arms"].items()},
                              groups=o["groups"], checks=o["checks"],
                              FULL_MAMBA_WIN_50M_6SEED=o["FULL_MAMBA_WIN_50M_6SEED"],
                              verdict=o["verdict"]), ensure_ascii=False, indent=1))
