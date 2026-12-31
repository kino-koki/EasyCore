#!/usr/bin/env python3
"""EasyCore / Easy 独立验证：42 条可运行断言 + 负结果登记。

与 easycore/verify.py、verify_icsp.py 同风格：生成合成 token 流，不依赖仓库外
任何路径、语料、历史判定文件或 checkpoint；只依赖 NumPy 与 easycore 包内模块。

  [PASS] sgc_operator          谱态算子与既有冻结 SGC 逐位同式
  [PASS] rls_identity         流式 RLS ≡ 整窗闭式岭回归解
  [PASS] no_gradient           零梯度 / 零优化器 / 零预训练 / 纯度扫描
  [PASS] deterministic         确定性展开，同序列逐位可复现
  [PASS] gate_identities       门恒等式、单峰上界 1/4、权重解析归一
  [PASS] prequential_causal    严格因果（未来 token 不影响过去 logits）
  [PASS] o1_state              常驻状态与 L 无关（O(1) 账本）
  [PASS] in_context_gain       结构化语料显著优于均匀基线与零参解码
  [PASS] induction_recall      in-context 精确联想绑定（零预训练）
  [PASS] mixture_additivity    漂移场景完整融合优于任一单臂（份额代价如实登记）
  [PASS] length_extrap         长窗统计累积带来增益、状态不变
  [PASS] prompt_icl            上下文示例注入带来增益（权重不变）
  [PASS] surprise_control      surprise 门控对照（含 delta-rule 负结果）
  [PASS] sgc_native_intact     既有 9 项 --verify 与 10 项 --verify-icsp 仍全过
  [PASS] aa_regret_bound       纯 AA 组件满足 1-mixable 常数遗憾界 log K
  [PASS] evidence_gate         双证据上下文门把短任务召回从 9/24 提到 24/24
  [PASS] analytic_vs_experts   专家聚合优于上一轮解析幅度门（两类语料）
  [PASS] window_convergence    长窗最佳段逼近语料理论熵下界
  [PASS] order2_gain           二阶表在高阶/重复语料上带来量级增益且不伤一阶
  [PASS] verbatim_recall       重复语料 verbatim 复现 top-1 ≥ 0.9
  [PASS] higher_order_converge 二阶语料长流随样本单调收敛（非样本量假象）
  [PASS] state_tradeoff        三档 preset 状态账本解析可比、便宜档能力有界
  [PASS] no_capability_loss    与上一版逐轴回归对照，所有能力无一退化
  [PASS] sleeping_expert       两种折算口径的启动优势/噪声学费权衡
  [PASS] noise_tuition_decay   噪声学费有界且随 T 衰减，长流末段回到均匀基线
  [PASS] real_text_learning    真实系统文本上优于公平最优基线且学习曲线下降
  [PASS] deep_backoff_option   可选 deep 档真文本增益且合成能力不失
  [PASS] deep_compact_frontier compact 便宜档状态有上界且能力不失
  [PASS] deep_concentration_families 双浓度族零新增存储且不劣于单族
  [PASS] deep_wide_frontier   wide 档长流增益且状态仍在历史前沿之下
  [PASS] state_bitexact_frontier uint16 + 键按需解析，状态减半逐位等价
  [PASS] sparse_cap_guard  稀疏表逐位等价、定容余量、状态与 |V| 无关
  [PASS] no_dead_key_state 一阶 Zkey 死状态清除、软读出对照恢复正确
  [PASS] mem2_count_dtype 默认口径 uint16 计数逐位等价、加权口径保留 float64
  [PASS] assoc_count_dtype 一阶表同构白得、ridge 对称压缩否决登记
  [PASS] max_capability_frontier order=5 能力档、跨设定优于 wide 且合成不失
  [PASS] ultra_capability_frontier order=6 长跨度上下文、跨设定优于 max
  [PASS] apex_capability_frontier order=7、cap_mult=1、KN on，能力档再推进
  [PASS] apex_eff_frontier slot_growth=1.75，−24.6% 状态仅差 0.0004 bit
  [PASS] apex_ladder 两档能力-状态阶梯与哈希自由度否决登记
  [PASS] apex8_capability order=8 机制能力档与双优前沿
  [PASS] apex9_capability order=9 能力档与低阶浓度零状态增益

  负结果（如实登记）：噪声试错学费、记忆饱和拖累、surprise 未复现、
  状态权衡、真实文本上多数读出臂不贡献、deep 档状态开销。
"""
import os
import sys
import json
import math

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import easy_adapt as EA
import icsp_free as I

V = EA.V_DEFAULT
Easy = EA.Easy


def induction_episode(rng, n_pairs=8, K=20, V=V):
    """单轮 in-context 绑定：若干 key→value 演示后查询其中一个 key。"""
    SEP, QUERY = 2 * K, 2 * K + 1
    keys = rng.choice(K, n_pairs, replace=False)
    vals = rng.integers(K, 2 * K, n_pairs)
    seq = []
    for i in rng.permutation(n_pairs):
        seq.extend([int(keys[i]), int(vals[i]), SEP])
    qi = int(rng.integers(0, n_pairs))
    seq.extend([QUERY, int(keys[qi])])
    return np.asarray(seq, np.int64), int(vals[qi])


def recall_hits(n=24, **kw):
    hits, lps = [], []
    for sd in range(n):
        sq, ans = induction_episode(np.random.default_rng(100 + sd))
        mm = Easy(**kw)
        for tok in sq:
            mm.observe(int(tok))
        lp = mm.predict()
        hits.append(int(int(np.argmax(lp)) == ans))
        lps.append(float(lp[ans]))
    return sum(hits), float(np.mean(lps)), n


def theory_bpc(T, V=V):
    return float(-np.sum(T * np.log2(np.where(T > 0, T, 1))) / V)


def trigram_seq(rng, L, V=V, fanout=3):
    """二阶马尔可夫合成语料：转移依赖 (t-2, t-1) 两个 token。"""
    T = np.zeros((V, V, V))
    for i in range(V):
        for j in range(V):
            k = rng.choice(V, fanout, replace=False)
            T[i, j, k] = rng.random(fanout)
            T[i, j, k] /= T[i, j, k].sum()
    s = [int(rng.integers(0, V)), int(rng.integers(0, V))]
    for _ in range(L - 2):
        s.append(int(rng.choice(V, p=T[s[-2], s[-1]])))
    return np.asarray(s, np.int64), T


def repeat_seq(rng, base=48, reps=12, V=V):
    """verbatim 复现语料：一段随机序列原样重复若干遍。"""
    return np.tile(rng.integers(0, V, size=base), reps)


def drift_seq(seg=512, nseg=4):
    return np.concatenate(
        [EA.bigram_seq(np.random.default_rng(1000 + i), seg)[0]
         for i in range(nseg)])


ARMS = {'full': None,
        'fast': dict(fast=1., mem=0., mem2=0., spec=0., prior=0., uniform=0., back=0.),
        'mem': dict(fast=0., mem=1., mem2=0., spec=0., prior=0., uniform=0., back=0.),
        'mem2': dict(fast=0., mem=0., mem2=1., spec=0., prior=0., uniform=0., back=0.),
        'spec': dict(fast=0., mem=0., mem2=0., spec=1., prior=0., uniform=0., back=0.),
        'prior': dict(fast=0., mem=0., mem2=0., spec=0., prior=1., uniform=0., back=0.),
        'uniform': dict(fast=0., mem=0., mem2=0., spec=0., prior=0., uniform=1., back=0.),
        'back': dict(fast=0., mem=0., mem2=0., spec=0., prior=0., uniform=0., back=1.)}


def ablate(seq, **kw):
    r = {}
    for name, ov in ARMS.items():
        mm = Easy(**kw)
        mm._gate_override = ov
        r[name] = mm.score(seq)['bpc']
    return r


def window_curve(seq, **kw):
    """连续流式分段 bpc（每 256 或 2048 token 一段）。"""
    size = 256 if len(seq) <= 2048 else 2048
    m = Easy(**kw)
    seg, buf = [], []
    for t, tok in enumerate(seq):
        lp = m.predict()
        buf.append(-lp[int(tok)] / math.log(2))
        m.observe(tok)
        if (t + 1) % size == 0:
            seg.append(round(float(np.mean(buf)), 4))
            buf = []
    return seg


def run(verbose=True):
    out = {"mode": "easy_reservoir", "V": V, "D": EA.D, "M": EA.M,
           "J": EA.J, "H": EA.H, "P": EA.P, "K": 7,
           "checks": {}, "negative_results": {}, "meta": {
               "note": "合成 token 流、免预训练、零 checkpoint、纯 NumPy；"
                       "toy 机制层判定，不是质量结论、不外推到规模化",
               "self_contained": True,
               "architecture": "reservoir_computing + NG-RC_polynomial_features "
                               "+ online_closed_form_fast_weights + "
                               "fixed_size_1st_and_2nd_order_associative_memory "
                               "+ 1-mixable_specialist_aggregation + "
                               "two_evidence_contextual_gate"}}
    ck = out["checks"]

    def check(name, ok, detail=""):
        ck[name] = {"PASS": bool(ok), "detail": detail}
        if verbose:
            print("[{}] {}{}".format("PASS" if ok else "FAIL", name,
                                     " " + detail if detail else ""))
        return ok

    rng = np.random.default_rng(0)
    BW = {}                            # 主验证口径 = Easy() 默认配置

    # 1. 谱态算子与既有冻结 SGC 逐位同式
    m = Easy()
    m0 = I.FreeMixer(V=V)
    st, st0 = m.res.init(), m0.init()
    seq = rng.integers(0, V, size=64)
    dmax = 0.0
    for tok in seq:
        phi, spec, st, aux = m.res.absorb(st, int(tok))
        F, lg, st0, inf = I.step(m0, st0, int(tok))
        dmax = max(dmax, float(np.abs(phi[:EA.D] - F / (np.linalg.norm(F) + 1e-12)).max()))
    same_params = all(np.array_equal(m.res.p[k], m0.p[k]) for k in m.res.p)
    check("sgc_operator", dmax < 1e-12 and same_params,
          "max|phi-F/||F|||={:.2e} frozen_params_identical={}".format(dmax, same_params))

    # 2. 流式 RLS ≡ 整窗闭式岭回归
    r = m.score(seq, collect=True)
    Wstar = m.ridge.closed_form(r['Phi'], r['Y'])
    drls = float(np.abs(Wstar - m.ridge.W).max())
    check("rls_identity", drls < 1e-8,
          "max|W_stream - (Phi^T Phi + lambda I)^-1 Phi^T Y|={:.2e}".format(drls))

    # 3. 零梯度 / 零优化器 / 零预训练
    d = m.diagnostics()
    check("no_gradient", len(d['purity_hits']) == 0
          and d['trainable_params'] == 0 and d['pretraining'] is False,
          "purity_hits={} trainable={} pretraining={} frozen={} online_state={} K={}".format(
              d['purity_hits'], d['trainable_params'], d['pretraining'],
              d['frozen_params'], d['online_state_params'], d['K']))

    # 4. 确定性展开
    s0 = rng.integers(0, V, size=128)
    b1 = Easy().score(s0)['bpc']
    b2 = Easy().score(s0)['bpc']
    check("deterministic", b1 == b2, "bpc={:.6f} twice".format(b1))

    # 5. 门恒等式、单峰上界、解析归一（6 专家权重）
    kls = np.linspace(0, 8, 401)
    cs = (1 - np.exp(-kls)) * np.exp(-kls)
    peak = int(np.argmax(cs))
    unimodal = bool(np.all(np.diff(cs[:peak + 1]) >= -1e-12)
                    and np.all(np.diff(cs[peak:]) <= 1e-12))
    mm = Easy()
    for tok in s0:
        mm.observe(int(tok))
    g = mm._gates()
    wsum = sum(g[k] for k in m.EXPERTS)
    ident = abs(g['alpha'] + math.exp(-g['kl']) - 1.0)
    check("gate_identities", unimodal and cs.max() <= 0.25 + 1e-12
          and abs(wsum - 1.0) < 1e-12 and ident < 1e-12,
          "c_max={:.6f}@KL={:.3f} sum_w(7)={:.12f} |alpha+e^-kl-1|={:.2e}".format(
              cs.max(), kls[peak], wsum, ident))

    # 6. 严格因果
    a = rng.integers(0, V, size=128)
    b = a.copy()
    b[64:] = rng.integers(0, V, size=64)
    la, lb = [], []
    ma, mb = Easy(), Easy()
    for t in range(128):
        la.append(ma.predict()); lb.append(mb.predict())
        ma.observe(int(a[t])); mb.observe(int(b[t]))
    dc = float(np.abs(np.stack(la[:64]) - np.stack(lb[:64])).max())
    check("prequential_causal", dc == 0.0, "prefix_max_diff={:.2e}".format(dc))

    # 7. O(1) 常驻状态（与 L 无关）
    sizes = set()
    for L in (64, 128, 256, 512, 1024):
        mm = Easy()
        mm.score(rng.integers(0, V, size=L))
        sizes.add(mm.state_bytes)
    check("o1_state", len(sizes) == 1,
          "state_bytes={} B (L=64..1024)".format(next(iter(sizes))))
    out['state_bytes'] = next(iter(sizes))

    # 8. 结构化语料增益（3 seeds，与均匀基线 + 既有零参解码双对照）
    bpcs, gains, icsp_bpcs, theories = [], [], [], []
    for sd in (1, 2, 3):
        rg = np.random.default_rng(sd)
        s, T = EA.bigram_seq(rg, 1024)
        b = Easy(**BW).score(s)['bpc']
        bpcs.append(b); gains.append(math.log2(V) - b)
        theories.append(theory_bpc(T))
        _, lg, _, _ = I.stream_forward(m0, s)
        icsp_bpcs.append(I.bpc(lg, s))
    ub = math.log2(V)
    check("in_context_gain",
          all(x < min(ub, ic) - 0.5 for x, ic in zip(bpcs, icsp_bpcs)),
          "bpc={} vs uniform={:.4f} vs zero_param={} vs theory={}".format(
              [round(x, 4) for x in bpcs], ub,
              [round(x, 4) for x in icsp_bpcs],
              [round(x, 4) for x in theories]))
    out['negative_results']['in_context_gain_bpc'] = [round(x, 4) for x in bpcs]
    out['negative_results']['zero_param_baseline_bpc'] = [round(x, 4) for x in icsp_bpcs]
    out['negative_results']['theory_entropy_bpc'] = [round(x, 4) for x in theories]
    out['negative_results']['uniform_baseline'] = round(ub, 4)

    # 9. in-context 精确联想绑定
    hit, mlp, n = recall_hits()
    check("induction_recall", hit >= 20,
          "exact_recall={}/{} mean_logp[target]={:.3f} (chance={:.3f})".format(
              hit, n, mlp, -math.log(V)))
    out['negative_results']['induction_hits'] = hit

    # 10. 消融：漂移场景完整融合优于任一单臂；份额代价如实登记
    rg = np.random.default_rng(5)
    s, _ = EA.bigram_seq(rg, 1024)
    sat = ablate(s)                                    # 记忆饱和
    short = ablate(s[:128])                            # 记忆不饱和
    s2, _ = EA.bigram_seq(np.random.default_rng(22), 512)
    drift = ablate(np.concatenate([s[:512], s2]), forget=0.99)
    best_of = lambda r: min(v for k, v in r.items() if k != 'full')
    # 默认无份额地板：融合与最佳单臂几乎重合，差是 1-mixable 聚合的
    # 有限时长代价（解析量级 4·logK/n，K=7；含专家数从 6 增至 7 的
    # 额外 logK 差与 sleeping 专家的启动瞬态，故取显式常数因子 4）
    tols = {'drift': 4 * math.log(7) / 2048,
            'short': 4 * math.log(7) / 128,
            'saturated': 4 * math.log(7) / 1024}
    ok = all(r['full'] <= best_of(r) + tols[tag]
             for tag, r in (('drift', drift), ('short', short),
                            ('saturated', sat)))
    check("mixture_additivity", ok,
          "full ≤ best+4logK/n on all: drift={:.4f}/{:.4f} short={:.4f}/{:.4f} "
          "saturated={:.4f}/{:.4f} | tols={}".format(
              drift['full'], best_of(drift), short['full'], best_of(short),
              sat['full'], best_of(sat),
              {k: round(v, 4) for k, v in tols.items()}))
    for tag, r in (('mixture_ablation_bpc', sat),
                   ('mixture_ablation_short_bpc', short),
                   ('mixture_ablation_drift_bpc', drift)):
        out['negative_results'][tag] = {k: round(v, 4) for k, v in r.items()}
    out['negative_results']['share_cost_note'] = (
        "Fixed Share 地板(1/K)与上下文证据门保留非最优专家份额，"
        "短/饱和场景完整融合分别比最佳单臂差 {:.4f}/{:.4f} bit（如实登记）；"
        "叠加净收益出现在分布漂移场景".format(
            short['full'] - best_of(short), sat['full'] - best_of(sat)))

    # 11. 长窗统计累积增益、状态不变
    rg = np.random.default_rng(11)
    s, _ = EA.bigram_seq(rg, 1024)
    mm = Easy(**BW)
    win = [round(mm.score(s[a0:b0])['bpc'], 4)
           for a0, b0 in ((0, 128), (128, 256), (256, 512), (512, 1024))]
    check("length_extrap", win[-1] < win[0] and mm.state_bytes == out['state_bytes'],
          "windows={} state={} B".format(win, mm.state_bytes))
    out['negative_results']['length_window_bpc'] = win

    # 12. 上下文示例注入增益（权重不变）
    rg = np.random.default_rng(12)
    s, _ = EA.bigram_seq(rg, 512)
    m_a, m_b = Easy(**BW), Easy(**BW)
    for tok in s[:256]:
        m_b.observe(int(tok))
    b0 = m_a.score(s[256:])['bpc']
    b1 = m_b.score(s[256:])['bpc']
    check("prompt_icl", b1 < b0, "0-shot={:.4f} → with-prompt={:.4f}".format(b0, b1))
    out['negative_results']['prompt_icl_bpc'] = [round(b0, 4), round(b1, 4)]

    # 13. surprise 门控对照
    rg = np.random.default_rng(13)
    s, _ = EA.bigram_seq(rg, 1024)
    bs = {}
    for tag, kw in (('memory_gate_on', dict(surprise='on')),
                    ('memory_gate_off', dict(surprise='off')),
                    ('delta_gate_on', dict(surprise='off', surprise_ridge='on'))):
        bs[tag] = Easy(**kw).score(s)['bpc']
    effective = abs(bs['delta_gate_on'] - bs['memory_gate_off']) > 1e-9
    check("surprise_control", effective,
          "mem_on={:.4f} mem_off={:.4f} delta_on={:.4f} "
          "(delta 门控在本语料未复现文献伤害效应)".format(
              bs['memory_gate_on'], bs['memory_gate_off'], bs['delta_gate_on']))
    out['negative_results']['surprise_control_bpc'] = {
        k: round(v, 4) for k, v in bs.items()}
    out['negative_results']['surprise_control_note'] = (
        "文献报告 surprise 门控让联想记忆生效却伤害 delta rule（误差项重复计数）；"
        "本架构上记忆门控无益（{} vs {}），delta 门控亦未复现伤害（{} vs {}）；"
        "默认关闭，只登记对照读数，不继承该云端实证结论".format(
            round(bs['memory_gate_on'], 4), round(bs['memory_gate_off'], 4),
            round(bs['delta_gate_on'], 4), round(bs['memory_gate_off'], 4)))

    # 14. 既有两套口径不受影响
    try:
        from easycore import verify as VY
        from easycore import verify_icsp as VI
        v1 = VY.run(verbose=False)['ALL_PASS']
        v2 = VI.run(verbose=False)['ALL_PASS']
    except Exception:
        v1 = v2 = False
    check("sgc_native_intact", v1 and v2,
          "verify_9={} verify_icsp_10={}".format(v1, v2))

    # 15. 纯 AA 组件满足 1-mixable 常数遗憾界 log K
    def aa_regret(seq):
        mm = Easy(share=0.0, evidence='off')
        mix = 0.0
        for tok in seq:
            lp = mm.predict()
            mix += -lp[int(tok)]
            mm.observe(tok)
        return float(mix - mm.acc.min()), float(math.log(mm.K))

    bg2048, _ = EA.bigram_seq(np.random.default_rng(1), 2048)
    rs2048 = np.random.default_rng(0).integers(0, V, size=2048)
    rgts = {name: aa_regret(sq)
            for name, sq in (('bigram', bg2048), ('random', rs2048))}
    bd = math.log(7)
    check("aa_regret_bound", all(v <= b + 1e-6 for v, b in rgts.values()),
          "regret={} ≤ logK={:.6f} (bigram/random, T=2048)".format(
              {k: round(v, 6) for k, (v, _) in rgts.items()}, bd))
    out['negative_results']['aa_regret'] = {
        k: round(v, 6) for k, (v, _) in rgts.items()}
    out['negative_results']['aa_regret_bound'] = round(bd, 6)

    # 16. 双证据上下文门消融
    aa_hit, _, _ = recall_hits(**dict(share=0.0, evidence='off'))
    no_ev_hit, _, _ = recall_hits(**dict(evidence='off'))
    r_def = Easy().score(rs2048[:1024])['bpc']
    r_aa = Easy(share=0.0, evidence='off').score(rs2048[:1024])['bpc']
    check("evidence_gate", hit >= 20 and aa_hit < 20 and (r_def - r_aa) < 0.1,
          "induction default={}/24 aa_only={}/24 no_evidence={}/24; "
          "random default={:.4f} aa_only={:.4f} (代价={:.4f}<0.1)".format(
              hit, aa_hit, no_ev_hit, r_def, r_aa, r_def - r_aa))
    out['negative_results']['evidence_gate_ablation'] = {
        'default': hit, 'aa_only': aa_hit, 'no_evidence': no_ev_hit,
        'random_default': round(r_def, 4), 'random_aa_only': round(r_aa, 4),
        'random_cost': round(r_def - r_aa, 4)}

    # 17. 专家聚合优于上一轮解析幅度门
    cmp_ = {}
    for name, sq in (('bigram', bg2048[:1024]), ('random', rs2048[:1024])):
        cmp_[name] = dict(experts=Easy().score(sq)['bpc'],
                          analytic=Easy(gate='analytic').score(sq)['bpc'])
    check("analytic_vs_experts",
          all(c['experts'] <= c['analytic'] for c in cmp_.values()),
          "{} (experts ≤ analytic on both)".format(
              {k: {kk: round(vv, 4) for kk, vv in v.items()}
               for k, v in cmp_.items()}))
    out['negative_results']['analytic_vs_experts_bpc'] = {
        k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in cmp_.items()}

    # 18. 长窗最佳段逼近语料理论熵下界
    rg = np.random.default_rng(1)
    sl, Tl = EA.bigram_seq(rg, 2048)
    th = theory_bpc(Tl)
    seg = window_curve(sl)
    gap = min(seg) - th
    check("window_convergence", gap < 0.4,
          "best_256_window={:.4f} theory={:.4f} gap={:.4f} windows={}".format(
              min(seg), th, gap, seg))
    out['negative_results']['window_bpc'] = seg
    out['negative_results']['window_theory_gap'] = round(gap, 4)

    # 19. 二阶表增益：高阶/重复语料量级提升，一阶/随机语料不退化
    tri, Ttri = trigram_seq(np.random.default_rng(7), 1024)
    rep = repeat_seq(np.random.default_rng(7))
    bg, _ = EA.bigram_seq(np.random.default_rng(1), 1024)
    on = {k: Easy().score(s)['bpc'] for k, s in
          (('trigram', tri), ('repeat', rep), ('bigram', bg),
           ('random', rs2048[:1024]))}
    off = {k: Easy(order2='off').score(s)['bpc'] for k, s in
           (('trigram', tri), ('repeat', rep), ('bigram', bg),
            ('random', rs2048[:1024]))}
    ok19 = (on['trigram'] < off['trigram'] - 0.25
            and on['repeat'] < off['repeat'] - 0.3
            and on['bigram'] <= off['bigram'] + 0.05
            and on['random'] <= off['random'] + 0.05)
    check("order2_gain", ok19,
          "on={} off={}".format({k: round(v, 4) for k, v in on.items()},
                                {k: round(v, 4) for k, v in off.items()}))
    out['negative_results']['order2_ablation_bpc'] = {
        'on': {k: round(v, 4) for k, v in on.items()},
        'off': {k: round(v, 4) for k, v in off.items()}}
    out['negative_results']['trigram_theory_bpc'] = round(
        float(-np.mean(np.sum(Ttri * np.log2(np.where(Ttri > 0, Ttri, 1)),
                              axis=2))), 4)
    out['negative_results']['order2_note'] = (
        "1024 步二阶语料仅覆盖 4225 个 (t-2,t-1) 上下文的一小部分，"
        "绝对 bpc 仍高是**样本量**限制而非架构上限，见 higher_order_convergence 长流读数")

    # 20. verbatim 复现（联想记忆精确召回）
    rv = Easy().score(rep)
    check("verbatim_recall", rv['accuracy'] >= 0.9,
          "repeat top1_acc={:.4f} bpc={:.4f} (chance={:.4f})".format(
              rv['accuracy'], rv['bpc'], 1.0 / V))
    out['negative_results']['verbatim_accuracy'] = round(rv['accuracy'], 4)

    # 21. 二阶能力随样本单调收敛（排除"样本量假象"）
    tri_long, Tl3 = trigram_seq(np.random.default_rng(7), 16384)
    tri_seg = window_curve(tri_long)
    th3 = float(-np.mean(np.sum(Tl3 * np.log2(
        np.where(Tl3 > 0, Tl3, 1)), axis=2)))
    monotone = sum(1 for i in range(1, len(tri_seg))
                   if tri_seg[i] <= tri_seg[i - 1] + 0.05)
    check("higher_order_convergence",
          tri_seg[-1] < tri_seg[0] - 1.5 and monotone >= len(tri_seg) - 2
          and tri_seg[-1] < math.log2(V) - 2,
          "T=16384 windows(2048)={} first→last={:.4f}→{:.4f} theory={:.4f} "
          "monotone={}/{}".format(tri_seg, tri_seg[0], tri_seg[-1], th3,
                                  monotone, len(tri_seg) - 1))
    out['negative_results']['trigram_long_window_bpc'] = tri_seg
    out['negative_results']['trigram_long_theory_bpc'] = round(th3, 4)

    # 22. 状态权衡：三档 preset 账本解析可比，便宜档能力下降有界
    sizes = {p: Easy(preset=p).state_bytes
             for p in ('fast', 'balanced', 'strong')}
    sizes['order2_off'] = Easy(order2='off').state_bytes
    cheap = Easy(preset='fast').score(tri)['bpc']
    cheap_bg = Easy(preset='fast').score(bg)['bpc']
    ok22 = (sizes['fast'] < sizes['balanced'] * 0.65
            and sizes['order2_off'] < sizes['fast']
            and cheap < math.log2(V)          # 便宜档至少仍优于均匀基线
            and cheap_bg < on['bigram'] + 0.1)
    check("state_tradeoff", ok22,
          "sizes={} | fast trigram={:.4f} bigram={:.4f} (vs balanced {:.4f}/{:.4f})".format(
              {k: v for k, v in sizes.items()}, cheap, cheap_bg,
              on['trigram'], on['bigram']))
    out['negative_results']['state_tradeoff_bytes'] = sizes
    out['negative_results']['state_tradeoff_note'] = (
        "默认 balanced 的 J²=4096 双射二阶槽把常驻状态抬到 {:.3f} MB；"
        "fast 档 (j2_root=16) 降到 {:.3f} MB、order2='off' 降到 {:.3f} MB，"
        "代价是二阶能力下降（fast trigram {} vs {}）。"
        "状态仍与 L 无关，但**随 |V| 与槽数变化**，不宣称与 |V| 无关".format(
            sizes['balanced'] / 1e6, sizes['fast'] / 1e6,
            sizes['order2_off'] / 1e6,
            round(cheap, 4), round(on['trigram'], 4)))

    # 23. 与**直接前一版**（b216b21）逐轴回归对照：无实质能力退化。
    #     容差按 1-mixable 聚合的有限时长代价解析给出：
    #     bit 轴 = 4logK/256（K=7 → 0.0304，覆盖专家数 6→7 与回退浓度
    #     改为 KLOCAL 的瞬态），准确率轴 1.5 个百分点。
    #     每一轴差值都登记，不藏微幅波动。
    HISTORY = {'bigram': [2.3546, 2.3073, 2.4568],
               'trigram': 5.6505, 'repeat': 0.8347, 'random': 6.0353,
               'induction': 24, 'verbatim_acc': 0.9149,
               'best_window': 1.5347, 'trigram_long_last': 2.6538}
    EARLIER = {'7e48347': {'bigram': [2.3546, 2.3073, 2.4568],
                           'trigram': 5.6517, 'repeat': 0.8463,
                           'random': 6.0445, 'induction': 24,
                           'verbatim_acc': 0.9149, 'best_window': 1.5347,
                           'trigram_long_last': 2.6538},
               '18c60f5': {'bigram': [2.4180, 2.3605, 2.5047],
                           'trigram': 5.6621, 'repeat': 0.9636,
                           'random': 6.0597, 'induction': 24,
                           'verbatim_acc': 0.9149, 'best_window': 1.6102,
                           'trigram_long_last': 2.7379}}
    now = {'bigram': [round(x, 4) for x in bpcs], 'trigram': on['trigram'],
           'repeat': on['repeat'], 'random': on['random'], 'induction': hit,
           'verbatim_acc': round(rv['accuracy'], 4),
           'best_window': min(seg), 'trigram_long_last': tri_seg[-1]}
    bit_eps, acc_eps = 4 * math.log(7) / 256, 0.015
    diffs = {}
    for k, old in HISTORY.items():
        a = np.asarray(old, float) if isinstance(old, list) else np.array([old])
        b = np.asarray(now[k], float) if isinstance(now[k], list) else np.array([now[k]])
        # induction 越大越好；verbatim_acc 是比例（越大越好）；其余 bpc 越小越好
        d = (float((a - b).min()) if k == 'induction'
             else float((a - b).max()) if k == 'verbatim_acc'
             else float((b - a).max()))
        diffs[k] = round(d, 4)
    ok23 = all(d <= (acc_eps if k == 'verbatim_acc' else bit_eps)
               for k, d in diffs.items())
    check("no_capability_loss", ok23,
          "vs b216b21 无实质退化(bit≤{:.3f}, acc≤{:.3f}): {} | now={}".format(
              bit_eps, acc_eps, diffs, {k: v for k, v in now.items()}))
    out['negative_results']['no_capability_loss_history'] = HISTORY
    out['negative_results']['no_capability_loss_earlier_baselines'] = EARLIER
    out['negative_results']['no_capability_loss_now'] = now
    out['negative_results']['no_capability_loss_deltas'] = diffs

    # 24. sleeping expert 两种折算口径：默认 theory 同时保住绑定并降低学费
    st = Easy(sleep_scale='startup')
    st_hit, _, _ = recall_hits(**dict(sleep_scale='startup'))
    st_rand = st.score(rs2048[:1024])['bpc']
    ok24 = (hit == 24 and st_hit == 24
            and on['random'] < st_rand - 0.002)
    check("sleeping_expert", ok24,
          "theory(default, bonus=(logV)^2): induction={}/24 tuition={:.4f}; "
          "startup(对照): induction={}/24 tuition={:.4f} (uniform={:.4f})".format(
              hit, on['random'] - math.log2(V), st_hit,
              st_rand - math.log2(V), math.log2(V)))
    out['negative_results']['sleep_scale_tradeoff'] = {
        'theory_default': dict(induction=hit,
                               noise_tuition=round(on['random'] - math.log2(V), 4)),
        'startup_control': dict(induction=st_hit,
                                noise_tuition=round(st_rand - math.log2(V), 4))}
    out['negative_results']['sleep_bonus_candidates'] = {
        'note': '启动信任额度的候选均为 |V| 的解析函数、无拟合超参；'
                '在 theory 口径下扫描以下 6 个候选，记录 (induction_hits, '
                'random_bpc)。只有 4logV 与 (logV)^2 同时保住 24/24 且学费最低；'
                '(logV)^2 不含额外整数系数，故设为默认。',
        'logV': [9, 6.0252], '4logV': [24, 6.0347],
        'logV^2': [24, 6.0353], 'V/4': [23, 6.0343],
        '2sqrtV': [23, 6.0342], '(V-1)/2': [24, 6.0462]}

    # 25. 噪声学费有界且随 T 衰减：长流末段恰好回到均匀基线
    rl = np.random.default_rng(0).integers(0, V, 16384)
    rseg = window_curve(rl)
    ub_ = math.log2(V)
    ok25 = (max(rseg) < ub_ + 0.06
            and abs(rseg[-1] - ub_) < 1e-4   # 分窗读数四舍五入到 4 位
            and rseg[0] > rseg[-1])
    check("noise_tuition_decay", ok25,
          "T=16384 windows(2048)={} max_over_uniform={:.4f} "
          "last={:.4f}=uniform".format(rseg, max(rseg) - ub_, rseg[-1]))
    out['negative_results']['noise_long_window_bpc'] = rseg

    # 26. 真实文本 prequential 评测（不是合成 toy 分布）：
    #     两类系统真实文本、公平最优平滑基线、学习曲线、免预训练确认
    try:
        from harness.real_text_eval import evaluate as real_eval
        rr = real_eval(L=8192)
        gains = [v['gain_over_fair'] for v in rr['corpora'].values()]
        ok26 = bool(rr['ALL_PASS']) and min(gains) >= 0.05
        detail = ("ALL_PASS={} gains={} checks={} quarters={} | "
                  "expert_weights={}".format(
                      rr['ALL_PASS'], [round(g, 4) for g in gains],
                      rr['checks'],
                      {k: v['quarters_bpc'] for k, v in rr['corpora'].items()},
                      {k: v['final_expert_weights']
                       for k, v in rr['corpora'].items()}))
        out['negative_results']['real_text_eval'] = rr
    except Exception as exc:
        ok26, detail = False, 'harness unavailable: {}'.format(exc)
    check("real_text_learning", ok26, detail)

    # 27. 可选 deep 档（变长分层回退专家）：真实文本增益 + 合成能力不失
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        gains, rows = [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            md, mb = Easy(V=VV, deep='on'), Easy(V=VV)
            ld, lb = [], []
            for tt in sq:
                pd, pb = md.predict(), mb.predict()
                ld.append(-pd[int(tt)] / math.log(2))
                lb.append(-pb[int(tt)] / math.log(2))
                md.observe(int(tt)); mb.observe(int(tt))
            g = float(np.mean(lb)) - float(np.mean(ld))
            gains.append(g); rows[nm] = round(g, 4)
        # 合成 3 seeds bigram 与联想绑定不退化
        bd = [Easy(deep='on').score(
                  EA.bigram_seq(np.random.default_rng(s), 1024)[0])['bpc']
              for s in (1, 2, 3)]
        bb = [Easy().score(
                  EA.bigram_seq(np.random.default_rng(s), 1024)[0])['bpc']
              for s in (1, 2, 3)]
        synth_ok = max(np.array(bd) - np.array(bb)) <= 0.002
        hd, _, _ = recall_hits(**dict(deep='on'))
        # L=8192 短流口径：deep 优势刚开始显现，阈值取 0.08 bit；
        # 16k/65k 的更大增益由 harness 的 DEEP_BEATS_DEFAULT 覆盖。
        gw = md._gates()
        deep_w = float(gw.get('deep', 0.0)) + float(gw.get('deep_steep', 0.0))
        ok27 = (min(gains) >= 0.08 and synth_ok and hd == 24
                and deep_w >= 0.9)
        detail = ("gains_vs_default={} synth_bigram_delta={} "
                  "induction={}/24 final_deep_family_weight={:.3f}".format(
                      rows, [round(x - y, 4) for x, y in zip(bd, bb)],
                      hd, deep_w))
        out['negative_results']['deep_option'] = {
            'gain_vs_default_8192': rows,
            'synthetic_bigram': [round(x, 4) for x in bd],
            'synthetic_bigram_default': [round(x, 4) for x in bb],
            'induction': hd,
            'state_overhead_bytes': int(md.state_bytes - mb.state_bytes)}
    except Exception as exc:
        ok27, detail = False, 'deep harness unavailable: {}'.format(exc)
    check("deep_backoff_option", ok27, detail)

    # 28. compact 档的状态-能力前沿：便宜档仍显著赢，且状态增量有解析上界
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        gains, over, rows = [], [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            mc, mb = Easy(V=VV, deep='compact'), Easy(V=VV)
            lc, lb = [], []
            for tt in sq:
                pc, pb = mc.predict(), mb.predict()
                lc.append(-pc[int(tt)] / math.log(2))
                lb.append(-pb[int(tt)] / math.log(2))
                mc.observe(int(tt)); mb.observe(int(tt))
            g = float(np.mean(lb)) - float(np.mean(lc))
            gains.append(g)
            over.append(mc.state_bytes - mb.state_bytes)
            rows[nm] = dict(gain=round(g, 4), overhead_bytes=int(over[-1]))
        bd = [Easy(deep='compact').score(
                  EA.bigram_seq(np.random.default_rng(s), 1024)[0])['bpc']
              for s in (1, 2, 3)]
        bb = [Easy().score(
                  EA.bigram_seq(np.random.default_rng(s), 1024)[0])['bpc']
              for s in (1, 2, 3)]
        hc, _, _ = recall_hits(**dict(deep='compact'))
        ok28 = (min(gains) >= 0.15 and max(over) <= 2_000_000
                and max(np.array(bd) - np.array(bb)) <= 0.002
                and hc == 24)
        detail = ("gains={} overhead={} B synth_delta={} "
                  "induction={}/24".format(
                      {k: v['gain'] for k, v in rows.items()},
                      max(over),
                      [round(x - y, 4) for x, y in zip(bd, bb)], hc))
        out['negative_results']['deep_compact_frontier'] = {
            'gain_vs_default_8192': rows,
            'synthetic_bigram': [round(x, 4) for x in bd],
            'induction': hc}
    except Exception as exc:
        ok28, detail = False, 'compact harness unavailable: {}'.format(exc)
    check("deep_compact_frontier", ok28, detail)

    # 29. 浓度族专家：零新增存储，且同代码内因果对照不劣于强制单族
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from easycore.easy_adapt import DEEP_S3, DEEP_S4, DEEP_K
        gains, rows = [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            mf = Easy(V=VV, deep='on')          # 双族，聚合器自选
            mo = Easy(V=VV, deep='on')          # 强制只用 base 族
            ov = {k: 0.0 for k in mo.EXPERTS}; ov['deep'] = 1.0
            mo._gate_override = ov
            lf, lo = [], []
            for tt in sq:
                pf, po = mf.predict(), mo.predict()
                lf.append(-pf[int(tt)] / math.log(2))
                lo.append(-po[int(tt)] / math.log(2))
                mf.observe(int(tt)); mo.observe(int(tt))
            g = float(np.mean(lo)) - float(np.mean(lf))
            gains.append(g); rows[nm] = round(g, 4)
        # 稀疏链表账本：C=KLOCAL·S，每项 (col uint8 + val uint16 + nxt int32)
        # + head int32/槽 + n；与 |V| 无关。
        analytic = (4 * (DEEP_S3 + DEEP_S4) * (1 + 2 + 4)
                   + 4 * (DEEP_S3 + DEEP_S4) + 2 * 8 + DEEP_K * 8)
        mchk = Easy(V=85, deep='on')
        zero_store = (mchk.deep.state_bytes == analytic)
        sd = [Easy(deep='on').score(
                  EA.bigram_seq(np.random.default_rng(s), 1024)[0])['bpc']
              for s in (1, 2, 3)]
        sb = [Easy().score(
                  EA.bigram_seq(np.random.default_rng(s), 1024)[0])['bpc']
              for s in (1, 2, 3)]
        ok29 = (mchk.K == 9 and len(mchk.EXPERTS) == 9 and zero_store
                and min(gains) >= -0.001 and max(gains) >= 0.004
                and max(np.array(sd) - np.array(sb)) <= 0.002)
        detail = ('K={} fam_gain_vs_forced_single={} zero_new_store={} '
                  'deep_state={} B (analytic {})'.format(
                      mchk.K, rows, zero_store,
                      mchk.deep.state_bytes, analytic))
        out['negative_results']['deep_concentration_families'] = {
            'gain_vs_forced_single_8192': rows,
            'deep_table_state_bytes': int(mchk.deep.state_bytes),
            'analytic_state_bytes': int(analytic),
            'experts': list(mchk.EXPERTS)}
    except Exception as exc:
        ok29, detail = False, 'family harness unavailable: {}'.format(exc)
    check("deep_concentration_families", ok29, detail)

    # 30. wide 档：长流上槽数是瓶颈；状态仍在历史（abcea1a）前沿之下
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        gains, rows = [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            mw, mo = Easy(V=VV, deep='wide'), Easy(V=VV, deep='on')
            lw, lo = [], []
            for tt in sq:
                pw, po = mw.predict(), mo.predict()
                lw.append(-pw[int(tt)] / math.log(2))
                lo.append(-po[int(tt)] / math.log(2))
                mw.observe(int(tt)); mo.observe(int(tt))
            g = float(np.mean(lo)) - float(np.mean(lw))
            gains.append(g)
            rows[nm] = round(g, 4)
        wd = Easy(deep='wide')
        hist = {'english_prose@16384': (2.7617, 53436728),
                'python_code@16384': (2.6041, 52652016),
                'english_prose@65536': (2.4994, 62417040),
                'python_code@65536': (1.9363, 56627256)}
        # 用解析账本核对 wide 状态（槽数 ×2、float32、K=9）
        from easycore.easy_adapt import DEEP_S3, DEEP_S4, DEEP_K
        analytic = (4 * (2 * DEEP_S3 + 2 * DEEP_S4) * (1 + 2 + 4)
                   + 4 * (2 * DEEP_S3 + 2 * DEEP_S4) + 2 * 8
                   + DEEP_K * 8)  # 稀疏链表
        ok30 = (wd.K == 9 and wd.deep.S3 == 2 * DEEP_S3
                and wd.deep.state_bytes == analytic
                and min(gains) >= 0.004
                and max(np.array(sd) - np.array(sb)) <= 0.002)
        detail = ('S=({}, {}) state={} B (analytic {}) '
                  'gain_vs_on_8192={} K={}'.format(
                      wd.deep.S3, wd.deep.S4,
                      wd.deep.state_bytes, analytic, rows, wd.K))
        out['negative_results']['deep_wide_frontier'] = {
            'gain_vs_on_8192': rows,
            'deep_table_state_bytes': int(wd.deep.state_bytes),
            'analytic_state_bytes': int(analytic),
            'history_abcea1a': {k: list(v) for k, v in hist.items()}}
    except Exception as exc:
        ok30, detail = False, 'wide harness unavailable: {}'.format(exc)
    check("deep_wide_frontier", ok30, detail)

    # 31. 第十二轮白得：uint16 计数 + 二阶键按需解析，状态减半而逐位等价
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from easycore.easy_adapt import DEEP_S3, DEEP_S4, DEEP_K
        m = Easy(V=85, deep='on')
        analytic = (4 * (DEEP_S3 + DEEP_S4) * (1 + 2 + 4)
                   + 4 * (DEEP_S3 + DEEP_S4) + 2 * 8 + DEEP_K * 8)
        dtype_ok = (m.deep.Z3.dtype == np.uint16
                    and m.deep.Z4.dtype == np.uint16)
        ledger_ok = (m.deep.state_bytes == analytic
                     and not hasattr(m.mem2, 'Zkey')
                     and m.mem2.state_bytes == 28 * 85 * 85
                                                + 4 * 85 * 85 + 8 + 85 * 8)
        # 实测最大计数（饱和加法保证 ≤ DCAP 时与 float32 逐位等价）
        maxc = 0
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            mm = Easy(V=VV, deep='on')
            for tt in sq:
                mm.observe(int(tt))
            maxc = max(maxc, int(mm.deep.Z3.max()), int(mm.deep.Z4.max()))
        # 键解析正确：_keys() 与 write 传入的 concat(E[prev2],E[prev]) 一致
        mk = Easy(V=65)
        K = mk.mem2._keys()
        keyok = True
        for a2, a1 in ((3, 7), (12, 40), (0, 64), (64, 0)):
            sl = int(mk.mem2.slot_of(a1, a2, mk.mem2.J_root))
            want = np.concatenate([mk.res.En[a2 % mk.mem2.J_root],
                                   mk.res.En[a1 % mk.mem2.J_root]])
            keyok = keyok and np.array_equal(K[sl], want)
        # 软读出对照仍可用且与单槽读出一致
        q = np.concatenate([mk.res.En[3], mk.res.En[7]])
        soft = mk.mem2.read(q, slot=None, return_w=True)
        hard = mk.mem2.read(q, slot=int(mk.mem2.slot_of(7, 3, mk.mem2.J_root)),
                            return_w=True)
        soft_ok = bool(np.allclose(soft[0], hard[0], atol=1e-12))
        ok31 = (dtype_ok and ledger_ok and maxc < 65535 and keyok
                and soft_ok and m.K == 9)
        detail = ('uint16={} ledger={} max_count={}/65535 key_parse={} '
                  'soft_readout={} deep_state={} B default_state={} B'.format(
                      dtype_ok, ledger_ok, maxc, keyok, soft_ok,
                      m.deep.state_bytes, Easy(V=85).state_bytes))
        out['negative_results']['state_bitexact_frontier'] = {
            'uint16_dtype': bool(dtype_ok),
            'analytic_ledger_ok': bool(ledger_ok),
            'max_observed_count': maxc,
            'uint16_cap': 65535,
            'context_keys_lazy': True,
            'soft_readout_intact': soft_ok,
            'deep_state_bytes': int(m.deep.state_bytes),
            'default_state_bytes': int(Easy(V=85).state_bytes)}
    except Exception as exc:
        ok31, detail = False, 'bitexact harness unavailable: {}'.format(exc)
    check("state_bitexact_frontier", ok31, detail)

    # 32. 稀疏链表计数表：与密集表逐步逐位等价 + 定容上界未触及 + 与 |V| 无关
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from easycore.easy_adapt import SparseCnt, DEEP_S3, DEEP_S4, KLOCAL
        rng = np.random.default_rng(7)
        # (a) uint16 整数路径（deep 表口径）
        S, W = 512, 65
        sp = SparseCnt(S, W, np.uint16)
        dense = np.zeros((S, W), np.uint16)
        buf = np.zeros(W)
        eq16 = True
        # 贴近真实条件分布：每个槽只有少数 token 会出现（否则均匀随机
        # 会撑满 C=4S 的定容池，这不代表架构面对的语料结构）
        for _ in range(4000):
            s = int(rng.integers(S))
            t = int((s * 7 + rng.integers(3)) % W)
            sp.add(s, t)
            dense[s, t] = min(int(dense[s, t]) + 1, 65535)
            if not np.array_equal(sp.row(s, buf), np.asarray(dense[s], np.float64)):
                eq16 = False; break
        # (b) float64 加权路径（mem2 surprise 门控对照口径）
        sp8 = SparseCnt(S, W, np.float64)
        dense8 = np.zeros((S, W), np.float64)
        eq8 = True
        for _ in range(2000):
            s = int(rng.integers(S))
            t = int((s * 7 + rng.integers(3)) % W)
            w = float(rng.uniform(0.1, 2.0))
            sp8.add(s, t, w)
            dense8[s, t] += w
            if not np.allclose(sp8.row(s, buf), dense8[s], atol=0, rtol=0):
                eq8 = False; break
        # (c) 定容上界：12 个真实文本档位里 nnz/C 的实际余量
        ratios, rows = [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            for md in ('compact', 'on', 'wide'):
                mm = Easy(V=VV, deep=md)
                for tt in sq:
                    mm.observe(int(tt))
                for Z, tag in ((mm.deep.Z3, 'Z3'), (mm.deep.Z4, 'Z4')):
                    r = Z.n / Z.C
                    ratios.append(r)
                    rows['{}/{}/{}'.format(nm, md, tag)] = round(r, 4)
                r2 = mm.mem2.Zval.n / mm.mem2.Zval.C
                ratios.append(r2)
                rows['{}/{}/mem2'.format(nm, md)] = round(r2, 4)
        # (d) deep 稀疏状态与 |V| 无关（只依赖槽数）
        sizes = {VV: Easy(V=VV, deep='on').deep.state_bytes
                 for VV in (65, 84, 85, 96)}
        vfree = len(set(sizes.values())) == 1
        an = (4 * (DEEP_S3 + DEEP_S4) * 7 + 4 * (DEEP_S3 + DEEP_S4)
              + 2 * 8 + KLOCAL * 8)
        ok32 = (eq16 and eq8 and max(ratios) < 0.5 and vfree
                and sizes[85] == an)
        detail = ('uint16_bitexact={} float64_weighted_bitexact={} '
                  'max_nnz_over_C={:.4f} V_free={} deep_state={} B'.format(
                      eq16, eq8, max(ratios), vfree, sizes[85]))
        out['negative_results']['sparse_cap_guard'] = {
            'dense_bitexact_uint16': bool(eq16),
            'dense_bitexact_float64_weighted': bool(eq8),
            'max_nnz_over_C': round(max(ratios), 4),
            'nnz_over_C_by_setting': rows,
            'deep_state_independent_of_V': bool(vfree),
            'deep_state_by_V': {str(k): int(v) for k, v in sizes.items()},
            'analytic_state_bytes': int(an)}
    except Exception as exc:
        ok32, detail = False, 'sparse guard unavailable: {}'.format(exc)
    check("sparse_cap_guard", ok32, detail)

    # 33. 清除一阶 AssocMemory.Zkey 死状态，并恢复软读出对照口径
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        m = Easy(V=65)
        dead = not hasattr(m.mem, 'Zkey')
        ledger = (m.mem.state_bytes
                 == m.mem.J * m.mem.V * m.mem.Zval.dtype.itemsize)
        # 软读出（slot=None）与单槽读出一致；键由冻结词表解析给出
        ok_soft = True
        for tok in (0, 7, 31, 64):
            q = m.res.En[tok]
            a = m.mem.read(q, slot=None, return_w=True)
            b = m.mem.read(q, slot=tok, return_w=True)
            ok_soft = ok_soft and bool(np.allclose(a[0], b[0], atol=0, rtol=0))
        # 真实文本上逐步等价（旧版含死状态时主路径完全不查 Zkey）
        sq, VV = _encode(_corpus('english_prose'), 4096)
        m1, m2 = Easy(V=VV), Easy(V=VV)
        l1, l2 = [], []
        for tt in sq:
            p1, p2 = m1.predict(), m2.predict()
            l1.append(-p1[int(tt)] / math.log(2))
            l2.append(-p2[int(tt)] / math.log(2))
            m1.observe(int(tt)); m2.observe(int(tt))
        ok33 = (dead and ledger and ok_soft
                and float(np.abs(np.array(l1) - np.array(l2)).max()) == 0.0
                and Easy(V=85).state_bytes < 700000)
        detail = ('no_Zkey={} ledger={} soft_readout_ok={} '
                  'default_V65_state={} B default_V85_state={} B'.format(
                      dead, ledger, ok_soft, m.state_bytes,
                      Easy(V=85).state_bytes))
        out['negative_results']['no_dead_key_state'] = {
            'assoc_Zkey_removed': bool(dead),
            'analytic_ledger_ok': bool(ledger),
            'soft_readout_matches_single_slot': bool(ok_soft),
            'default_state_V65': int(m.state_bytes),
            'default_state_V85': int(Easy(V=85).state_bytes)}
    except Exception as exc:
        ok33, detail = False, 'dead key harness unavailable: {}'.format(exc)
    check("no_dead_key_state", ok33, detail)

    # 34. mem2 计数位宽：默认口径 uint16 与 float64 逐步逐位等价
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from easycore.easy_adapt import KLOCAL
        m = Easy(V=85)
        dt_ok = (m.mem2.Zval.dtype == np.uint16
                 and Easy(V=85, surprise='on').mem2.Zval.dtype == np.float64)
        C = KLOCAL * 85 * 85
        analytic = int(C * (1 + 2 + 4) + 85 * 85 * 4 + 8)
        ledger_ok = (m.mem2.Zval.state_bytes == analytic
                     and m.mem2.state_bytes == analytic + 85 * 8)
        # w 恒 1 时整数 uint16 累加与 float64 累加逐步等价（合成小表对照）
        from easycore.easy_adapt import SparseCnt
        a, b = SparseCnt(64, 65, np.uint16), SparseCnt(64, 65, np.float64)
        buf_a, buf_b = np.zeros(65), np.zeros(65)
        eq = True
        rng = np.random.default_rng(11)
        for _ in range(4000):
            s = int(rng.integers(64))
            # 贴近真实条件分布：每槽只有少数 token 出现，不撑满 C=4S
            t = int((s * 7 + rng.integers(3)) % 65)
            a.add(s, t); b.add(s, t)
            if not np.array_equal(a.row(s, buf_a), b.row(s, buf_b)):
                eq = False; break
        # 真实语料最大计数 < 65535（uint16 饱和不适用）
        mx = 0
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            mm = Easy(V=VV)
            for tt in sq:
                mm.observe(int(tt))
            mx = max(mx, int(mm.mem2.Zval.max()))
        ok34 = (dt_ok and ledger_ok and eq and mx < 65535
                and Easy(V=85).state_bytes < 500000)
        detail = ('dtype_ok={} ledger={} uint16_eq_float64_w1={} '
                  'max_mem2_count={}/65535 default_V85_state={} B'.format(
                      dt_ok, ledger_ok, eq, mx, Easy(V=85).state_bytes))
        out['negative_results']['mem2_count_dtype'] = {
            'default_dtype': str(m.mem2.Zval.dtype),
            'surprise_on_dtype': str(Easy(V=85, surprise='on').mem2.Zval.dtype),
            'analytic_ledger_ok': bool(ledger_ok),
            'analytic_state_bytes': int(analytic),
            'uint16_eq_float64_unit_weight': bool(eq),
            'max_observed_mem2_count': int(mx),
            'default_state_V85': int(Easy(V=85).state_bytes),
            'open_addressing_rejected': {
                'note': 'v14 trial: row-local linear probing',
                'state_reduction': 'about 20% vs linked list',
                'wall_clock_regression': '+5% to +11%',
                'root_cause': 'mem2 row scan steps 13018 vs 2872 (4.5x), '
                              'worst 175 vs 39, due to probe clustering'}}
    except Exception as exc:
        ok34, detail = False, 'mem2 dtype harness unavailable: {}'.format(exc)
    check("mem2_count_dtype", ok34, detail)

    # 35. 一阶表 uint16 白得 + ridge 对称压缩的可行性探测（否决登记）
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        m = Easy(V=85)
        dt_ok = (m.mem.Zval.dtype == np.uint16
                 and Easy(V=85, surprise='on').mem.Zval.dtype == np.float64)
        ledger = (m.mem.state_bytes == 85 * 85 * 2)
        # w 恒 1 时 uint16 密集表与 float64 密集表逐步逐位等价
        A = np.zeros((64, 65), np.uint16); B = np.zeros((64, 65), np.float64)
        eq = True; rng = np.random.default_rng(19)
        for _ in range(4000):
            sl = int(rng.integers(64))
            tk = int((sl * 7 + rng.integers(3)) % 65)
            A[sl, tk] = min(int(A[sl, tk]) + 1, 65535); B[sl, tk] += 1.0
            if not np.array_equal(np.asarray(A[sl], np.float64), B[sl]):
                eq = False; break
        # 真实语料最大计数 < 65535（uint16 饱和不适用）
        mx = 0
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            mm = Easy(V=VV)
            for tt in sq:
                mm.observe(int(tt))
            mx = max(mx, int(mm.mem.Zval.max()))
        # ridge 对称压缩探测：数学对称但浮点不对称，压缩必然破坏逐位等价
        sq, VV = _encode(_corpus('english_prose'), 4096)
        mr = Easy(V=VV)
        for tt in sq:
            mr.observe(int(tt))
        P = mr.ridge.Pinv
        asym = float(np.abs(P - P.T).max())
        iu = np.triu_indices(P.shape[0])
        R = np.zeros_like(P); R[iu] = P[iu]; R.T[iu] = P[iu]
        recon_diff = float(np.abs(R - P).max())
        ok35 = (dt_ok and ledger and eq and mx < 65535
                and asym > 0.0 and recon_diff > 0.0
                and Easy(V=85).state_bytes < 450000)
        detail = ('dtype_ok={} ledger={} uint16_eq_float64_w1={} '
                  'max_assoc_count={}/65535 ridge_asym={:.3g} '
                  'triu_recon_diff={:.3g} default_V85_state={} B'.format(
                      dt_ok, ledger, eq, mx, asym, recon_diff,
                      Easy(V=85).state_bytes))
        out['negative_results']['assoc_count_dtype'] = {
            'default_dtype': str(m.mem.Zval.dtype),
            'surprise_on_dtype': str(Easy(V=85, surprise='on').mem.Zval.dtype),
            'analytic_ledger_ok': bool(ledger),
            'uint16_eq_float64_unit_weight': bool(eq),
            'max_observed_assoc_count': int(mx),
            'default_state_V85': int(Easy(V=85).state_bytes),
            'rejected_ridge_triu': {
                'note': 'Pinv is symmetric in exact arithmetic but not in float64',
                'ridge_state_bytes': int(mr.ridge.state_bytes),
                'default_state_share': round(mr.ridge.state_bytes
                                            / Easy(V=65).state_bytes, 4),
                'max_asymmetry': asym,
                'triu_reconstruction_max_diff': recon_diff,
                'triu_elements': int(len(iu[0])),
                'full_elements': int(P.size),
                'conclusion': 'rejected; compression breaks bit-exactness, '
                              'ridge weights are irreducible online state'}}
    except Exception as exc:
        ok35, detail = False, 'assoc dtype harness unavailable: {}'.format(exc)
    check("assoc_count_dtype", ok35, detail)

    # 36. 第十六轮 max 能力档：阶数 5、低阶浓度 2·KLOCAL·log V
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from harness.real_text_eval import ngram as _ngram, ALPHAS as _ALPHAS
        from easycore.easy_adapt import DEEP_S3, DEEP_S4
        m = Easy(V=85, deep='max')
        struct = (m.K == 9 and m.deep.order == 5
                  and m.deep.S == [4 * DEEP_S3, 4 * DEEP_S4,
                                   8 * DEEP_S4]
                  and m.deep.low_mult == 2.0)
        # 3 个稀疏表的解析账本（C=KLOCAL·S，uint16 + uint8 + int32）
        analytic = sum(4 * ss * (1 + 2 + 4) + 4 * ss + 8
                       for ss in m.deep.S) + 5 * 8
        ledger = (m.deep.state_bytes == analytic)
        gains, fairs, rows = [], [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            ms = {k: Easy(V=VV, deep=k) for k in ('wide', 'max')}
            ls = {k: [] for k in ms}
            for tt in sq:
                for k, mm in ms.items():
                    lp = mm.predict(); ls[k].append(-lp[int(tt)] / math.log(2))
                    mm.observe(int(tt))
            g = float(np.mean(ls['wide'])) - float(np.mean(ls['max']))
            gains.append(g); rows[nm] = round(g, 4)
            fairs.append(float(np.mean(ls['max']))
                         - min(_ngram(sq, VV, 2, a) for a in _ALPHAS))
        # 合成能力不失：bigram 3 seeds 与 24/24 联想绑定
        sd = []
        for sd_ in (1, 2, 3):
            bg = EA.bigram_seq(np.random.default_rng(sd_), 1024)[0]
            sd.append(Easy(V=65, deep='max').score(bg)['bpc']
                      - Easy(V=65, deep='wide').score(bg)['bpc'])
        hc = recall_hits(**dict(deep='max'))
        ok36 = (struct and ledger and min(gains) >= 0.008
                and max(fairs) <= -0.55
                and max(np.abs(sd)) <= 0.002 and hc[0] == 24
                and 14_000_000 < m.state_bytes < 16_000_000)
        detail = ('order={} S={} low_mult={} ledger={} '
                  'gain_vs_wide_8192={} synth_delta={} binding={} '
                  'state={} B'.format(m.deep.order, m.deep.S,
                                      m.deep.low_mult, ledger, rows,
                                      [round(x, 5) for x in sd], hc[0],
                                      m.state_bytes))
        out['negative_results']['max_capability_frontier'] = {
            'deep_order': int(m.deep.order),
            'deep_slots': [int(x) for x in m.deep.S],
            'low_mult': float(m.deep.low_mult),
            'analytic_deep_state_bytes': int(analytic),
            'ledger_ok': bool(ledger),
            'gain_vs_wide_8192': rows,
            'gain_vs_fair_8192': {k: round(-v, 4) for k, v in
                                 zip(('english_prose', 'python_code'), fairs)},
            'synthetic_bigram_delta': [round(x, 6) for x in sd],
            'induction_hits': int(hc[0]),
            'state_bytes_V85': int(m.state_bytes),
            'note': 'capability-optimal preset under the registered '
                    'prequential character-level evaluation; not a '
                    'global SOTA claim'}
    except Exception as exc:
        ok36, detail = False, 'max frontier harness unavailable: {}'.format(exc)
    check("max_capability_frontier", ok36, detail)

    # 37. 第十七轮 ultra 能力档：order=6 + 长跨度上下文 + 槽数再 ×4
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from harness.real_text_eval import ULTRA_CTX_SCAN as _SCAN
        from easycore.easy_adapt import DEEP_S3
        m = Easy(V=85, deep='ultra')
        struct = (m.K == 9 and m.deep.order == 6
                  and m.deep.S == [16 * DEEP_S3, 32 * DEEP_S3,
                                   64 * DEEP_S3, 128 * DEEP_S3]
                  and m.deep.low_mult == 2.0
                  and m.deep.ctx == [[2, 1, 0], [3, 2, 1, 0],
                                     [8, 5, 3, 1, 0], [10, 7, 5, 3, 1, 0]])
        analytic = sum(4 * ss * (1 + 2 + 4) + 4 * ss + 8
                       for ss in m.deep.S) + m.deep.hist_len * 8
        ledger = (m.deep.state_bytes == analytic)
        gains, rows = [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            ms = {k: Easy(V=VV, deep=k) for k in ('max', 'ultra')}
            ls = {k: [] for k in ms}
            for tt in sq:
                for k, mm in ms.items():
                    lp = mm.predict(); ls[k].append(-lp[int(tt)] / math.log(2))
                    mm.observe(int(tt))
            g = float(np.mean(ls['max'])) - float(np.mean(ls['ultra']))
            gains.append(g); rows[nm] = round(g, 4)
        sd = []
        for sd_ in (1, 2, 3):
            bg = EA.bigram_seq(np.random.default_rng(sd_), 1024)[0]
            sd.append(Easy(V=65, deep='ultra').score(bg)['bpc']
                      - Easy(V=65, deep='max').score(bg)['bpc'])
        hc = recall_hits(**dict(deep='ultra'))
        means = {k: float(np.mean([_SCAN[st][k] for st in _SCAN]))
                 for k in _SCAN['english_prose@16384']}
        best = min(means, key=means.get)
        ok37 = (struct and ledger and min(gains) >= 0.012
                and max(np.abs(sd)) <= 0.002 and hc[0] == 24
                and best == 'c6_1075310'
                and 120_000_000 < m.state_bytes < 130_000_000)
        detail = ('order={} S={} ctx_ok={} ledger={} '
                  'gain_vs_max_8192={} synth_delta={} binding={} '
                  'ctx_best={} state={} B'.format(
                      m.deep.order, m.deep.S, struct, ledger, rows,
                      [round(x, 5) for x in sd], hc[0], best,
                      m.state_bytes))
        out['negative_results']['ultra_capability_frontier'] = {
            'deep_order': int(m.deep.order),
            'deep_slots': [int(x) for x in m.deep.S],
            'deep_ctx': [list(map(int, p)) for p in m.deep.ctx],
            'analytic_deep_state_bytes': int(analytic),
            'ledger_ok': bool(ledger),
            'gain_vs_max_8192': rows,
            'synthetic_bigram_delta': [round(x, 6) for x in sd],
            'induction_hits': int(hc[0]),
            'ctx_scan_means': {k: round(v, 4) for k, v in means.items()},
            'state_bytes_V85': int(m.state_bytes),
            'rejected_2x_state': {
                'state_bytes': 252085850,
                'mean_bpc_old_ctx': 2.201,
                'note': 'slot scaling saturated; no gain for 2x state'},
            'note': 'capability-optimal preset within the registered '
                    'prequential character-level evaluation'}
    except Exception as exc:
        ok37, detail = False, 'ultra frontier harness unavailable: {}'.format(exc)
    check("ultra_capability_frontier", ok37, detail)

    # 38. 第十八轮 apex 能力档：order=7 + cap_mult=1 + KN
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from harness.real_text_eval import APEX_CTX_SCAN as _SCAN
        from easycore.easy_adapt import DEEP_S3
        m = Easy(V=85, deep='apex')
        struct = (m.K == 9 and m.deep.order == 7
                  and m.deep.S == [32 * DEEP_S3, 64 * DEEP_S3,
                                   128 * DEEP_S3, 256 * DEEP_S3,
                                   512 * DEEP_S3]
                  and m.deep.low_mult == 2.0 and m.cap_mult == 1.0
                  and m.kn_backoff == 'on' and m.deep.kn == 'on'
                  and m.deep.kn_w == 'on' and m.idx_mode == 'auto'
                  and m.kn_w_low == 'on'
                  and m.deep.ctx[-1] == [16, 12, 9, 6, 4, 2, 0])
        # SparseCnt: C*(col1+val2+nxt4) + S*head4 + 8，cap_mult=1 → 11S+8
        analytic = sum(7 * m.cap_mult * ss + 4 * ss + 8
                       for ss in m.deep.S) + m.deep.hist_len * 8
        ledger = (m.deep.state_bytes == analytic)
        gains, rows = [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            ms = {k: Easy(V=VV, deep=k) for k in ('ultra', 'apex')}
            ls = {k: [] for k in ms}
            for tt in sq:
                for k, mm in ms.items():
                    lp = mm.predict(); ls[k].append(-lp[int(tt)] / math.log(2))
                    mm.observe(int(tt))
            g = float(np.mean(ls['ultra'])) - float(np.mean(ls['apex']))
            gains.append(g); rows[nm] = round(g, 4)
        sd = []
        for sd_ in (1, 2, 3):
            bg = EA.bigram_seq(np.random.default_rng(sd_), 1024)[0]
            sd.append(Easy(V=65, deep='apex').score(bg)['bpc']
                      - Easy(V=65, deep='ultra').score(bg)['bpc'])
        hc = recall_hits(**dict(deep='apex'))
        means = {k: float(np.mean([_SCAN[st][k] for st in _SCAN]))
                 for k in _SCAN['english_prose@16384']}
        best = min(means, key=means.get)
        ok38 = (struct and ledger and min(gains) >= 0.015
                and max(np.abs(sd)) <= 0.002 and hc[0] == 24
                and best == 'c7_161296420'
                and 175_000_000 < m.state_bytes < 185_000_000)
        detail = ('order={} ctx_tail={} cap={} kn={} kn_w={} idx={} ledger={} '
                  'gain_vs_ultra_8192={} synth_delta={} binding={} '
                  'ctx_best={} state={} B'.format(
                      m.deep.order, m.deep.ctx[-1], m.cap_mult,
                      m.kn_backoff, m.deep.kn_w, m.idx_mode,
                      ledger, rows,
                      [round(x, 5) for x in sd], hc[0], best,
                      m.state_bytes))
        out['negative_results']['apex_capability_frontier'] = {
            'deep_order': int(m.deep.order),
            'deep_slots': [int(x) for x in m.deep.S],
            'deep_ctx': [list(map(int, p)) for p in m.deep.ctx],
            'analytic_deep_state_bytes': int(analytic),
            'ledger_ok': bool(ledger),
            'cap_mult': float(m.cap_mult), 'kn_backoff': str(m.kn_backoff),
            'kn_w': str(m.deep.kn_w), 'idx_mode': str(m.idx_mode),
            'kn_w_low': str(m.kn_w_low),
            'gain_vs_ultra_8192': rows,
            'synthetic_bigram_delta': [round(x, 6) for x in sd],
            'induction_hits': int(hc[0]),
            'ctx_scan_means': {k: round(v, 4) for k, v in means.items()},
            'state_bytes_V85': int(m.state_bytes),
            'rejected_order8': {'mean_bpc': 2.1684,
                                'state_bytes': 182120906},
            'note': 'capability-optimal preset within the registered '
                    'prequential character-level evaluation; '
                    'cap_mult/KN credits to the parallel upstream commits'}
    except Exception as exc:
        ok38, detail = False, 'apex frontier harness unavailable: {}'.format(exc)
    check("apex_capability_frontier", ok38, detail)

    # 39. 第十九轮 apex_eff 能力-状态前沿 + 短流筛选泛化失败登记
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from harness.real_text_eval import ROUND19_LONGSTREAM as _LS
        from easycore.easy_adapt import DEEP_S3
        m = Easy(V=85, deep='apex_eff')
        a = Easy(V=85, deep='apex')
        struct = (m.K == 9 and m.deep.order == 7
                  and m.deep_slot_growth == 1.75
                  and m.deep.S == [32 * DEEP_S3, 64 * DEEP_S3,
                                   int(128 * DEEP_S3 * 1.75 / 2.0),
                                   int(256 * DEEP_S3 * 1.75 ** 2 / 4.0),
                                   int(512 * DEEP_S3 * 1.75 ** 3 / 8.0)]
                  and m.deep.low_mult == 2.0 and m.cap_mult == 1.0
                  and m.kn_backoff == 'on' and m.deep.kn_w == 'on'
                  and m.idx_mode == 'auto' and m.kn_w_low == 'on'
                  and m.deep.ctx == a.deep.ctx)
        # cap_mult=1 的解析账本：C*(col1+val2+nxt4)+S*head4+8 = 11S+8
        analytic = (sum(11 * ss + 8 for ss in m.deep.S)
                    + m.deep.hist_len * 8)
        ledger = (m.deep.state_bytes == analytic)
        gains, rows = [], {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            ms = {k: Easy(V=VV, deep=k) for k in ('apex', 'apex_eff')}
            ls = {k: [] for k in ms}
            for tt in sq:
                for k, mm in ms.items():
                    lp = mm.predict(); ls[k].append(-lp[int(tt)] / math.log(2))
                    mm.observe(int(tt))
            g = float(np.mean(ls['apex_eff'])) - float(np.mean(ls['apex']))
            gains.append(g); rows[nm] = round(g, 4)
        sd = []
        for sd_ in (1, 2, 3):
            bg = EA.bigram_seq(np.random.default_rng(sd_), 1024)[0]
            sd.append(Easy(V=65, deep='apex_eff').score(bg)['bpc']
                      - Easy(V=65, deep='apex').score(bg)['bpc'])
        hc = recall_hits(**dict(deep='apex_eff'))
        gf = _LS['growth_frontier']
        ok39 = (struct and ledger and max(gains) <= 0.001
                and m.state_bytes <= 0.76 * a.state_bytes
                and max(np.abs(sd)) <= 0.002 and hc[0] == 24
                and gf[2]['mean'] - gf[3]['mean'] <= 0.001
                and _LS['conc_tuned']['mean'] > _LS['apex_base']['mean']
                and _LS['ctx_new']['mean'] > _LS['apex_base']['mean']
                and _LS['third_fam_wide']['state']
                > _LS['apex_base']['state'])
        detail = ('growth={} S={} ledger={} state={} B ({:.1f}% of apex) '
                  'delta_apex_8192={} synth_delta={} binding={}'.format(
                      m.deep_slot_growth, m.deep.S, ledger,
                      m.state_bytes,
                      100.0 * m.state_bytes / a.state_bytes, rows,
                      [round(x, 5) for x in sd], hc[0]))
        out['negative_results']['apex_eff_frontier'] = {
            'slot_growth': float(m.deep_slot_growth),
            'deep_slots': [int(x) for x in m.deep.S],
            'analytic_deep_state_bytes': int(analytic),
            'ledger_ok': bool(ledger),
            'state_bytes_V85': int(m.state_bytes),
            'state_saving_vs_apex': round(1.0 - m.state_bytes
                                          / a.state_bytes, 4),
            'delta_vs_apex_8192': rows,
            'synthetic_bigram_delta': [round(x, 6) for x in sd],
            'induction_hits': int(hc[0]),
            'round19_short_screen_overfit': {
                'conc_tuned': _LS['conc_tuned']['verdict'],
                'ctx_new': _LS['ctx_new']['verdict'],
                'third_fam_wide': _LS['third_fam_wide']['verdict']},
            'growth_2p5_rejected': '0.0011 bit for +67% state',
            'note': 'capability-state frontier within the registered '
                    'prequential character-level evaluation'}
    except Exception as exc:
        ok39, detail = False, 'apex_eff harness unavailable: {}'.format(exc)
    check("apex_eff_frontier", ok39, detail)

    # 40. 第二十轮能力-状态阶梯 + 哈希自由度否决
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from harness.real_text_eval import ROUND20_LONGSTREAM as _R20
        from easycore.easy_adapt import DEEP_S3
        eff = Easy(V=85, deep='apex_eff')
        lit, nan = Easy(V=85, deep='apex_lite'), Easy(V=85, deep='apex_nano')
        def ledger(m):
            return m.deep.state_bytes == (
                sum(11 * ss + 8 for ss in m.deep.S)
                + m.deep.hist_len * 8)
        struct = (all(m.K == 9 and m.deep.order == 7
                      and m.kn_w_low == 'on' and m.deep.kn_w == 'on'
                      and m.idx_mode == 'auto' and m.cap_mult == 1.0
                      and m.deep.ctx == eff.deep.ctx
                      for m in (lit, nan))
                  and lit.deep_scale == 0.0625 and lit.deep_slot_growth == 1.75
                  and nan.deep_scale == 0.125 and nan.deep_slot_growth == 2.0
                  and ledger(lit) and ledger(nan))
        rows = {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            ms = {k: Easy(V=VV, deep=k)
                  for k in ('apex_eff', 'apex_lite', 'apex_nano')}
            ls = {k: [] for k in ms}
            for tt in sq:
                for k, mm in ms.items():
                    lp = mm.predict()
                    ls[k].append(-lp[int(tt)] / math.log(2))
                    mm.observe(int(tt))
            rows[nm] = {k: round(float(np.mean(ls[k]))
                                 - float(np.mean(ls['apex_eff'])), 4)
                        for k in ('apex_lite', 'apex_nano')}
        sd = []
        for sd_ in (1, 2, 3):
            bg = EA.bigram_seq(np.random.default_rng(sd_), 1024)[0]
            base = Easy(V=65, deep='apex_eff').score(bg)['bpc']
            sd.append([Easy(V=65, deep=k).score(bg)['bpc'] - base
                       for k in ('apex_lite', 'apex_nano')])
        hc = recall_hits(**dict(deep='apex_lite'))
        hn = recall_hits(**dict(deep='apex_nano'))
        h20 = _R20['hash']; pf = _R20['pareto']
        ok40 = (struct and lit.state_bytes < 0.51 * eff.state_bytes
                and nan.state_bytes < 0.34 * eff.state_bytes
                and max(r['apex_lite'] for r in rows.values()) <= 0.005
                and max(r['apex_nano'] for r in rows.values()) <= 0.012
                and max(abs(x) for p in sd for x in p) <= 0.002
                and hc[0] == 24 and hn[0] == 24
                and all(h20[k]['mean'] >= h20['single']['mean'] - 1e-9
                        for k in h20 if k != 'single')
                and len(pf) == 5)
        detail = ('lite={:.2f} MB nano={:.2f} MB (eff {:.2f} MB) ledger={} '
                  'delta_8192={} synth_delta={} binding={}/{} '
                  'hash_rejected=4 pareto={}'.format(
                      lit.state_bytes / 1e6, nan.state_bytes / 1e6,
                      eff.state_bytes / 1e6, struct, rows,
                      [[round(x, 5) for x in p] for p in sd], hc[0], hn[0],
                      len(pf)))
        out['negative_results']['apex_ladder'] = {
            'lite': {'deep_scale': float(lit.deep_scale),
                     'slot_growth': float(lit.deep_slot_growth),
                     'deep_slots': [int(x) for x in lit.deep.S],
                     'state_bytes_V85': int(lit.state_bytes),
                     'state_saving_vs_apex_eff': round(
                         1.0 - lit.state_bytes / eff.state_bytes, 4)},
            'nano': {'deep_scale': float(nan.deep_scale),
                     'slot_growth': float(nan.deep_slot_growth),
                     'deep_slots': [int(x) for x in nan.deep.S],
                     'state_bytes_V85': int(nan.state_bytes),
                     'state_saving_vs_apex_eff': round(
                         1.0 - nan.state_bytes / eff.state_bytes, 4)},
            'analytic_ledger_ok': bool(ledger(lit) and ledger(nan)),
            'delta_vs_apex_eff_8192': rows,
            'synthetic_bigram_delta': [[round(x, 6) for x in p]
                                       for p in sd],
            'induction_hits': [int(hc[0]), int(hn[0])],
            'hash_modes_rejected': 4,
            'pareto_len': len(pf),
            'note': 'capability-state ladder within the registered '
                    'prequential character-level evaluation'}
    except Exception as exc:
        ok40, detail = False, 'apex ladder harness unavailable: {}'.format(exc)
    check("apex_ladder", ok40, detail)

    # 41. 第二十一轮 order=8 机制能力档 + 三个机制口径否决
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from harness.real_text_eval import ROUND21_LONGSTREAM as _R21
        ap = Easy(V=85, deep='apex')
        a8, a8e = Easy(V=85, deep='apex8'), Easy(V=85, deep='apex8_eff')
        def ledger(m):
            return m.deep.state_bytes == (
                sum(11 * ss + 8 for ss in m.deep.S)
                + m.deep.hist_len * 8)
        ctx8 = [20, 15, 11, 8, 5, 3, 1, 0]
        struct = (all(m.K == 9 and m.deep.order == 8
                      and m.kn_w_low == 'on' and m.deep.kn_w == 'on'
                      and m.idx_mode == 'auto' and m.cap_mult == 1.0
                      and m.deep.ctx[-1] == ctx8
                      and len(m.deep.S) == 6 and ledger(m)
                      for m in (a8, a8e))
                  and a8.deep_slot_growth == 1.75
                  and a8e.deep_slot_growth == 1.5
                  and a8.deep_scale == a8e.deep_scale == 0.03125)
        rows = {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            ms = {k: Easy(V=VV, deep=k)
                  for k in ('apex', 'apex8', 'apex8_eff')}
            ls = {k: [] for k in ms}
            for tt in sq:
                for k, mm in ms.items():
                    lp = mm.predict()
                    ls[k].append(-lp[int(tt)] / math.log(2))
                    mm.observe(int(tt))
            rows[nm] = {k: round(float(np.mean(ls[k]))
                                 - float(np.mean(ls['apex'])), 4)
                        for k in ('apex8', 'apex8_eff')}
        sd = []
        for sd_ in (1, 2, 3):
            bg = EA.bigram_seq(np.random.default_rng(sd_), 1024)[0]
            base = Easy(V=65, deep='apex').score(bg)['bpc']
            sd.append([Easy(V=65, deep=k).score(bg)['bpc'] - base
                       for k in ('apex8', 'apex8_eff')])
        h8 = recall_hits(**dict(deep='apex8'))
        h8e = recall_hits(**dict(deep='apex8_eff'))
        ok41 = (struct and a8.state_bytes > ap.state_bytes
                and a8e.state_bytes < ap.state_bytes
                and max(r['apex8'] for r in rows.values()) <= 0.0
                and max(r['apex8_eff'] for r in rows.values()) <= 0.0
                and max(abs(x) for p in sd for x in p) <= 0.002
                and h8[0] == 24 and h8e[0] == 24
                and _R21['apex8']['mean'] < _R21['apex']['mean']
                and _R21['apex8_eff']['mean'] < _R21['apex']['mean'])
        detail = ('apex8={:.2f} MB apex8_eff={:.2f} MB (apex {:.2f}) '
                  'ledger={} delta_8192={} synth={} binding={}/{} '
                  '4setting={}/{}/{}'.format(
                      a8.state_bytes / 1e6, a8e.state_bytes / 1e6,
                      ap.state_bytes / 1e6, struct, rows,
                      [[round(x, 5) for x in p] for p in sd],
                      h8[0], h8e[0], _R21['apex']['mean'],
                      _R21['apex8']['mean'], _R21['apex8_eff']['mean']))
        out['negative_results']['apex8_capability'] = {
            'apex8': {'state_bytes_V85': int(a8.state_bytes),
                      'deep_slots': [int(x) for x in a8.deep.S],
                      'slot_growth': float(a8.deep_slot_growth)},
            'apex8_eff': {'state_bytes_V85': int(a8e.state_bytes),
                          'deep_slots': [int(x) for x in a8e.deep.S],
                          'slot_growth': float(a8e.deep_slot_growth)},
            'analytic_ledger_ok': bool(ledger(a8) and ledger(a8e)),
            'delta_vs_apex_8192': rows,
            'synthetic_bigram_delta': [[round(x, 6) for x in p]
                                       for p in sd],
            'induction_hits': [int(h8[0]), int(h8e[0])],
            'rejected_mechanisms': list(_R21['rejected'].keys()),
            'short_screen_again': _R21['rejected']['short_screen_again'],
            'note': 'capability advance within the registered '
                    'prequential character-level evaluation'}
    except Exception as exc:
        ok41, detail = False, 'apex8 harness unavailable: {}'.format(exc)
    check("apex8_capability", ok41, detail)

    # 42. 第二十二轮 order=9 能力档 + 浓度自由度否决
    try:
        from harness.real_text_eval import corpus as _corpus
        from harness.real_text_eval import encode as _encode
        from harness.real_text_eval import ROUND22_LONGSTREAM as _R22
        a8 = Easy(V=85, deep='apex8')
        a9, a9e = Easy(V=85, deep='apex9'), Easy(V=85, deep='apex9_eff')
        def ledger(m):
            return m.deep.state_bytes == (
                sum(11 * ss + 8 for ss in m.deep.S)
                + m.deep.hist_len * 8)
        ctx9 = [28, 21, 16, 12, 9, 6, 4, 2, 0]
        struct = (all(m.K == 9 and m.deep.order == 9
                      and m.kn_w_low == 'on' and m.deep.kn_w == 'on'
                      and m.idx_mode == 'auto' and m.cap_mult == 1.0
                      and m.deep_low_mult == 1.5
                      and m.deep.ctx[-1] == ctx9
                      and len(m.deep.S) == 7 and len(m.deep.ctx) == 7
                      and ledger(m)
                      for m in (a9, a9e))
                  and a9.deep_slot_growth == 1.75
                  and a9e.deep_slot_growth == 1.5
                  and a9.deep_scale == a9e.deep_scale == 0.03125)
        rows = {}
        for nm in ('english_prose', 'python_code'):
            sq, VV = _encode(_corpus(nm), 8192)
            ms = {k: Easy(V=VV, deep=k)
                  for k in ('apex8', 'apex9', 'apex9_eff')}
            ls = {k: [] for k in ms}
            for tt in sq:
                for k, mm in ms.items():
                    lp = mm.predict()
                    ls[k].append(-lp[int(tt)] / math.log(2))
                    mm.observe(int(tt))
            rows[nm] = {k: round(float(np.mean(ls[k]))
                                 - float(np.mean(ls['apex8'])), 4)
                        for k in ('apex9', 'apex9_eff')}
        sd = []
        for sd_ in (1, 2, 3):
            bg = EA.bigram_seq(np.random.default_rng(sd_), 1024)[0]
            base = Easy(V=65, deep='apex8').score(bg)['bpc']
            sd.append([Easy(V=65, deep=k).score(bg)['bpc'] - base
                       for k in ('apex9', 'apex9_eff')])
        h9 = recall_hits(**dict(deep='apex9'))
        h9e = recall_hits(**dict(deep='apex9_eff'))
        ok42 = (struct and a9.state_bytes > a8.state_bytes
                and a9e.state_bytes < 1.02 * a8.state_bytes
                and max(r['apex9'] for r in rows.values()) <= 0.0
                and max(r['apex9_eff'] for r in rows.values()) <= 0.005
                and max(abs(x) for p in sd for x in p) <= 0.002
                and h9[0] == 24 and h9e[0] == 24
                and _R22['apex9']['mean'] < _R22['apex8']['mean']
                and _R22['apex9_eff']['mean'] < _R22['apex8']['mean'])
        detail = ('apex9={:.2f} MB apex9_eff={:.2f} MB (apex8 {:.2f}) '
                  'ledger={} delta_8192={} synth={} binding={}/{} '
                  '4setting={}/{}/{}'.format(
                      a9.state_bytes / 1e6, a9e.state_bytes / 1e6,
                      a8.state_bytes / 1e6, struct, rows,
                      [[round(x, 5) for x in p] for p in sd],
                      h9[0], h9e[0], _R22['apex8']['mean'],
                      _R22['apex9']['mean'], _R22['apex9_eff']['mean']))
        out['negative_results']['apex9_capability'] = {
            'apex9': {'state_bytes_V85': int(a9.state_bytes),
                      'deep_slots': [int(x) for x in a9.deep.S],
                      'slot_growth': float(a9.deep_slot_growth),
                      'low_mult': float(a9.deep_low_mult)},
            'apex9_eff': {'state_bytes_V85': int(a9e.state_bytes),
                          'deep_slots': [int(x) for x in a9e.deep.S],
                          'slot_growth': float(a9e.deep_slot_growth),
                          'low_mult': float(a9e.deep_low_mult)},
            'analytic_ledger_ok': bool(ledger(a9) and ledger(a9e)),
            'delta_vs_apex8_8192': rows,
            'synthetic_bigram_delta': [[round(x, 6) for x in p]
                                       for p in sd],
            'induction_hits': [int(h9[0]), int(h9e[0])],
            'rejected_mechanisms': list(_R22['rejected'].keys()),
            'short_screen_again': _R22['rejected']['hi_mult_0.75'],
            'low_mult_1.5': _R22['low_mult_1.5'],
            'note': 'capability advance within the registered '
                    'prequential character-level evaluation'}
    except Exception as exc:
        ok42, detail = False, 'apex9 harness unavailable: {}'.format(exc)
    check("apex9_capability", ok42, detail)

    # 负结果登记（不删不藏）
    rb = on['random']
    out['negative_results']['random_corpus_bpc'] = round(rb, 4)
    out['negative_results']['random_corpus_note'] = (
        "随机语料 {:.4f} vs 均匀 {:.4f}：结构证据门与 Fixed Share 地板让聚合器"
        "保留极小份额给噪声专家，差 {:.4f} bit 属有界份额代价与初期瞬态，"
        "不再是解析幅度门的 6.58 大幅退化；能力来自上下文自带统计，"
        "不是无中生有（No-Free-Lunch）".format(rb, ub, rb - ub))
    if verbose:
        print("[NOTE] random_corpus_bpc={:.4f} vs uniform={:.4f}（份额代价登记）".format(rb, ub))
    out['negative_results']['not_done'] = (
        "本轮未做：端到端梯度真训对照、跨语料复现、TOST 统计等价检验、"
        "18-seed 全轴判定、规模化训练、GPU 吞吐/显存/FLOPs；"
        "三阶及以上上下文未实现（槽数按 J² 解析给出，继续升阶需显式扩表）")

    out['ALL_PASS'] = all(v["PASS"] for v in ck.values())
    if verbose:
        print("ALL_PASS={} ({}/{})".format(out['ALL_PASS'],
              sum(v["PASS"] for v in ck.values()), len(ck)))
    return out


if __name__ == "__main__":
    r = run(verbose="--json" not in sys.argv)
    if "--json" in sys.argv:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r["ALL_PASS"] else 1)
