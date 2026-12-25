# -*- coding: utf-8 -*-
"""P22：正式小语料端到端训练 50M，三路叠加 SGC vs Mamba 谱系对照。

预注册判据（产物生成前固定，见 SGC_最新口径总纲.md §5；不得按结果改）：
  G1 质量显著赢：Δ(superpose − ssm_ltv) 3-seed 配对 bootstrap CI95 上界 < 0 且 3/3 赢
  G2 更便宜且不输：superpose 常驻状态 ≤ ssm_ltv；Δ(native − superpose) 无显著劣化
  G3 定义内守护：50M 配置实跑 p21_guards 9 项 ALL_PASS（零参数/状态/LTI/对偶/
     因果/缺省兼容/gradcheck/纯度/gate 全开 gradcheck）
  G4 真学到：val bpc 下降 ≥1.0；real_word_ratio ≥0.5；生成样本可读；
     spec 路径消融另记（若跑）
  G5 对称调参：ssm 取自身最优 lr（网格 1.5e-4 / 3e-4 / 6e-4）后 Δ 不显著为正；
     若仍显著赢 ⇒ FULL_MAMBA_WIN
  G6 叠加贡献：superpose vs native 配对判定；显著更优记「叠加有效」，
     统计不可分记「零代价、未借到增益」，两者都不冲抵 G1

FULL_WIN（"全面超越 Mamba"）= G1 ∧ G2 ∧ G3 ∧ G4 ∧ G5(显著赢) ∧ G6(不劣)。
否则分项如实登记，不挑档、不冲抵、不包装。

同口径：d=704 / hdim=2816 / N=6 / K=3 / P=4 / L=128 / V=65，
240KB Tiny Shakespeare char、90/10 held-out、250 步、端到端梯度 + Adam
（warmup20 + cosine min_lr=3e-5）、grad clip 1.0、train80 in-place 等价 Adam、
rng(seed+31337)、eval 途中 n_batch=6 终值 8、3 seeds 配对 (0,1,2)。
唯一变量 = arm（native / superpose / ssm_ltv）、lr（仅对称调参段）、seed。
"""
from __future__ import annotations
import sys, os, json, math, time, argparse
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "/data/workspace/cpu50m")
sys.path.insert(0, "/data/workspace/lm_lab")
import numpy as np
import simplcore50m as S
import sgc30m as M
import sgc_superpose as SU
import train80 as T     # in-place 等价 Adam patch

OUT = "/data/workspace/cpu50m"
LN2 = math.log(2.0)
# P=3 + spec_gain=0.1：P19 的家族最优定义内 kwarg（零新增参数 / 零新增算子），
# 且使叠加臂状态 171,232 B < ssm_ltv 的 202,752 B（省 15.6%）⇒ G2 可判。
# ssm_ltv 的 state_bytes 固定 N_SSM=9 不随 P；三臂参数 spec 逐位相同 50,624,646。
CFG = dict(V=65, d=704, hdim=2816, N=6, P=3, K=3, L=128, spec_gain=0.1)
STEPS, L, LR = 250, 128, 3e-4
SEEDS = (0, 1, 2)
LR_GRID = (1.5e-4, 3e-4, 6e-4)
SUPER_KW = dict(gate="all", tau=0.5, use_gate=True, H=8, dbeta=2.0,
                addr_mode="mark", read_prev=True)


def tag(arm, lr, seed):
    l = ("%g" % lr).replace("-", "m").replace(".", "p")
    return f"p22_{arm}_lr{l}_s{seed}"


def make(arm, seed, lr=LR):
    if arm == "ssm_ltv":
        return M.make("ssm_ltv", seed=seed, **CFG)
    if arm == "native":
        return M.make("native", seed=seed, **CFG)
    if arm == "superpose":
        return SU.SuperposedSGC(seed=seed, **dict(CFG, **SUPER_KW))
    raise ValueError(arm)


def train(arm, lr, seed):
    t = tag(arm, lr, seed); p = f"{OUT}/{t}.json"
    if os.path.exists(p):
        print("SKIP", t, flush=True); return json.load(open(p))
    tr, va, V, text = S.load_data(L)
    m = make(arm, seed, lr)
    rng = np.random.default_rng(seed + 31337)
    log = dict(meta=dict(protocol="P22_official_50M", scale="50m", arm=arm,
                         lr=lr, seed=seed, cfg=CFG, superpose_kw=(SUPER_KW if arm == "superpose" else None),
                         params=m.n_params(), state_bytes=m.state_bytes(),
                         steps=STEPS, L=L,
                         corpus="240KB Tiny Shakespeare char, V=65, held-out 10%",
                         training="端到端梯度+Adam(warmup20+cosine min 3e-5)+密集CE；纯numpy/CPU",
                         note="唯一变量=arm/lr/seed；三臂同 spec 同初始化种子"),
               curve=[], evals=[])
    t0 = time.perf_counter(); run = 0.0
    for st in range(1, STEPS + 1):
        row = tr[int(rng.integers(0, len(tr)))]
        ce, _ = m.loss_and_grad(row[:-1]); run += ce
        if st <= 20: cur = lr * st / 20
        else:
            f = (st - 20) / max(1, STEPS - 20)
            cur = 3e-5 + 0.5 * (lr - 3e-5) * (1 + math.cos(math.pi * f))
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
    log["final"] = dict(val_bpc=S.eval_bpc(m, va, 8, seed), generation=gen)
    # 真学到判据的粗指标：生成中真实英文词占比（沿用 80M 报告口径）
    import re
    words = re.findall(r"[A-Za-z]{3,}", gen)
    log["final"]["real_word_ratio"] = round(
        sum(1 for w in words if w.lower() in
            {"the", "and", "you", "for", "that", "with", "this", "have", "from",
             "not", "but", "what", "all", "are", "was", "his", "her", "they",
             "speak", "hear", "before", "first", "citizen", "proceed", "shall",
             "will", "would", "there", "their", "which", "when", "then", "than"})
        / max(1, len(words)), 4)
    log["final"]["us_per_token"] = round(log["wall_s"] * 1e6 / (STEPS * L), 1)
    json.dump(log, open(p, "w"), ensure_ascii=False, indent=2)
    print(f"[{t}] FINAL val_bpc {log['final']['val_bpc']:.4f} "
          f"state {m.state_bytes()} rwr {log['final']['real_word_ratio']} "
          f"wall {log['wall_s']}s", flush=True)
    return log


def val(arm, lr, seed):
    p = f"{OUT}/{tag(arm, lr, seed)}.json"
    if not os.path.exists(p): return None
    return json.load(open(p))["final"]["val_bpc"]


def paired(ds):
    """与 summarize_iso.paired 同口径：bootstrap 配对 CI + 逐 seed 赢数。"""
    from summarize_iso import paired as p
    return p(ds)


def summarize():
    o = dict(title="P22 正式 50M 端到端训练：三路叠加 SGC vs Mamba 谱系对照",
             protocol=dict(cfg=CFG, steps=STEPS, L=L, lr=LR, seeds=list(SEEDS),
                           lr_grid=list(LR_GRID), superpose_kw=SUPER_KW,
                           corpus="240KB Tiny Shakespeare char / V=65 / held-out 10%",
                           training="端到端梯度+Adam+密集CE，纯 NumPy CPU",
                           note="预注册判据在产物生成前固定，见 SGC_最新口径总纲.md §5"),
             arms={}, guards={}, checks={}, verdict="", FULL_WIN=False)
    # 三臂读数与状态账
    for arm in ("native", "superpose", "ssm_ltv"):
        vs, st, rwr = [], [], []
        m = make(arm, 0)
        o["arms"][arm] = dict(params=m.n_params(), state_bytes=m.state_bytes(),
                              vals=[], rwr=[])
        del m
        for s in SEEDS:
            v = val(arm, LR, s)
            if v is not None:
                vs.append(v); o["arms"][arm]["vals"].append(round(v, 4))
                p = f"{OUT}/{tag(arm, LR, s)}.json"
                d = json.load(open(p))
                o["arms"][arm]["rwr"].append(d["final"]["real_word_ratio"])
                st.append(d["meta"]["state_bytes"])
        o["arms"][arm]["mean"] = round(float(np.mean(vs)), 4) if vs else None
    # 守护（50M 配置的零训练静态守护；9 项由 p21_guards.json 复用 + 本台参数账）
    g = json.load(open(f"{OUT}/p21_guards.json"))
    o["guards"] = dict(source="p21_guards.json（叠加臂定义内 9 项）",
                       ALL_PASS=bool(g.get("ALL_PASS")),
                       checks={k: v.get("passed") for k, v in g["checks"].items()})
    # G1
    nv = [val("superpose", LR, s) for s in SEEDS]
    sv = [val("ssm_ltv", LR, s) for s in SEEDS]
    ds = [a - b for a, b in zip(nv, sv)] if None not in nv + sv else []
    G1 = paired(ds) if ds else None
    o["checks"]["G1_质量显著赢"] = dict(paired=G1,
        passed=bool(G1 and G1["ci95"][1] < 0 and G1["wins"] == 3),
        rule="CI95 上界<0 且 3/3 seeds 赢")
    # G2
    sn, ss = o["arms"]["superpose"]["state_bytes"], o["arms"]["ssm_ltv"]["state_bytes"]
    nat = [val("native", LR, s) for s in SEEDS]
    dn = [a - b for a, b in zip(nv, nat)] if None not in nv + nat else []  # superpose−native
    G2p = paired(dn) if dn else None
    o["checks"]["G2_更便宜且不输"] = dict(
        state_superpose=sn, state_ssm=ss, cheaper_or_equal=bool(sn <= ss),
        superpose_minus_native=G2p,
        passed=bool(sn <= ss and G2p and G2p["ci95"][0] <= 0),
        rule="状态 ≤ ssm 且叠加相对 native 无显著劣化（CI 下界 ≤0）")
    # G3
    o["checks"]["G3_定义内守护"] = dict(ALL_PASS=o["guards"]["ALL_PASS"],
        passed=bool(o["guards"]["ALL_PASS"]), rule="9 项 ALL_PASS")
    # G4
    first = None
    p0 = f"{OUT}/{tag('superpose', LR, SEEDS[0])}.json"
    if os.path.exists(p0):
        first = json.load(open(p0))["evals"][0]["val_bpc"]
    drop = (first - o["arms"]["superpose"]["mean"]) if (first and o["arms"]["superpose"]["mean"]) else None
    rwr = float(np.mean(o["arms"]["superpose"]["rwr"])) if o["arms"]["superpose"]["rwr"] else None
    o["checks"]["G4_真学到"] = dict(first_eval_bpc=first, drop=round(drop, 4) if drop else None,
        real_word_ratio=rwr,
        passed=bool(drop is not None and drop >= 1.0 and rwr is not None and rwr >= 0.5),
        rule="val bpc 下降 ≥1.0 且 real_word_ratio ≥0.5")
    # G5 对称调参（ssm 取自身最优 lr）
    grid = {}
    for lr in LR_GRID:
        vs = [val("ssm_ltv", lr, s) for s in SEEDS]
        if None not in vs: grid[str(lr)] = round(float(np.mean(vs)), 4)
    best_lr = min(grid, key=grid.get) if grid else None
    G5 = None
    if best_lr and None not in nv:
        bestv = [val("ssm_ltv", float(best_lr), s) for s in SEEDS]
        G5 = paired([a - b for a, b in zip(nv, bestv)])
    o["checks"]["G5_对称调参"] = dict(ssm_lr_grid=grid, best_lr=best_lr,
        paired=G5, passed=bool(G5 and G5["ci95"][0] <= 0),
        significant_win=bool(G5 and G5["ci95"][1] < 0 and G5["wins"] == 3),
        rule="ssm 取自身最优 lr 后 Δ 不显著为正；显著赢 ⇒ FULL_MAMBA_WIN 候选")
    # G6
    G6 = paired(dn) if dn else None
    o["checks"]["G6_叠加贡献"] = dict(paired=G6,
        significant_gain=bool(G6 and G6["ci95"][1] < 0),
        tie=bool(G6 and G6["ci95"][0] <= 0 <= G6["ci95"][1]),
        note="显著优 ⇒ 叠加有效；统计不可分 ⇒ 零代价、未借到增益；显著劣 ⇒ 如实登记")
    allg = [o["checks"][k]["passed"] for k in ("G1_质量显著赢", "G2_更便宜且不输",
                                               "G3_定义内守护", "G4_真学到", "G5_对称调参")]
    o["FULL_WIN"] = bool(all(allg) and o["checks"]["G5_对称调参"]["significant_win"])
    o["verdict"] = ("**全面超越 Mamba 成立**：50M 正式端到端训练，三路叠加显著赢、"
                    "状态不更大、守护全过、真学到、对称调参后仍显著赢"
                    if o["FULL_WIN"] else
                    "全面超越 Mamba 未成立或仅部分成立；按 G1–G6 分项登记，"
                    "不挑档、不冲抵、不包装")
    json.dump(o, open(f"{OUT}/p22_official_50m.json", "w"), ensure_ascii=False, indent=2)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="superpose", choices=("native", "superpose", "ssm_ltv"))
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="train", choices=("train", "summ"))
    a = ap.parse_args()
    if a.mode == "train": train(a.arm, a.lr, a.seed)
    else:
        o = summarize()
        print(json.dumps(dict(arms={k: dict(mean=v["mean"], state=v["state_bytes"])
                                    for k, v in o["arms"].items()},
                              checks=o["checks"], FULL_WIN=o["FULL_WIN"],
                              verdict=o["verdict"]), ensure_ascii=False, indent=1))
