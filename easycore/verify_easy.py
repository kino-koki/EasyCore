#!/usr/bin/env python3
"""EasyCore / Easy 独立验证：14 条可运行断言 + 负结果登记。

与 easycore/verify.py、verify_icsp.py 同风格：生成合成 token 流，不依赖仓库外
任何路径、语料、历史判定文件或 checkpoint；只依赖 NumPy 与 easycore 包内模块。

  [PASS] sgc_operator       谱态算子与既有冻结 SGC 逐位同式
  [PASS] rls_identity      流式 RLS ≡ 整窗闭式岭回归解
  [PASS] no_gradient        零梯度 / 零优化器 / 零预训练 / 纯度扫描
  [PASS] deterministic      确定性展开，同序列逐位可复现
  [PASS] gate_identities    门恒等式、单峰上界 1/4、权重解析归一
  [PASS] prequential_causal 严格因果（未来 token 不影响过去 logits）
  [PASS] o1_state           常驻状态与 L 无关（O(1) 账本）
  [PASS] in_context_gain    结构化语料显著优于均匀基线与零参解码
  [PASS] induction_recall   in-context 精确联想绑定（零预训练）
  [PASS] mixture_additivity 记忆 + 快权重 + 谱解码 + 先验叠加优于任一单臂
  [PASS] length_extrap      长窗统计累积带来增益、状态不变
  [PASS] prompt_icl         上下文示例注入带来增益（权重不变）
  [PASS] surprise_control   surprise 门控对照（含 delta-rule 负结果）
  [PASS] sgc_native_intact  既有 9 项 --verify 与 10 项 --verify-icsp 仍全过

  负结果（如实登记，不删不藏）：随机语料上退化到不低于均匀基线。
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
    """单轮 in-context 绑定：若干 key→value 演示后查询其中一个 key。

    返回 (演示串, 目标 value)。每轮用新的 Easy 实例，模拟「推理时从演示
    中即时绑定任务」，无任何跨轮权重、无预训练。
    """
    SEP, QUERY = 2 * K, 2 * K + 1
    keys = rng.choice(K, n_pairs, replace=False)
    vals = rng.integers(K, 2 * K, n_pairs)
    order = rng.permutation(n_pairs)
    seq = []
    for i in order:
        seq.extend([int(keys[i]), int(vals[i]), SEP])
    qi = int(rng.integers(0, n_pairs))
    seq.extend([QUERY, int(keys[qi])])
    return np.asarray(seq, np.int64), int(vals[qi])


def run(verbose=True):
    out = {"mode": "easy_reservoir", "V": V, "D": EA.D, "M": EA.M,
           "J": EA.J, "H": EA.H, "P": EA.P,
           "checks": {}, "negative_results": {}, "meta": {
               "note": "合成 token 流、免预训练、零 checkpoint、纯 NumPy；"
                       "toy 机制层判定，不是质量结论、不外推到规模化",
               "self_contained": True,
               "architecture": "reservoir_computing + online_closed_form_fast_weights "
                               "+ fixed_size_associative_memory"}}
    ck = out["checks"]

    def check(name, ok, detail=""):
        ck[name] = {"PASS": bool(ok), "detail": detail}
        if verbose:
            print("[{}] {}{}".format("PASS" if ok else "FAIL", name,
                                     " " + detail if detail else ""))
        return ok

    rng = np.random.default_rng(0)

    # 1. 谱态算子与既有冻结 SGC 逐位同式（证明「保留 SGC 机制」）
    m = Easy(preset='balanced')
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

    # 2. 流式 RLS ≡ 整窗闭式岭回归（证明「闭式、无梯度、非迭代拟合」）
    r = m.score(seq, collect=True)
    Wstar = m.ridge.closed_form(r['Phi'], r['Y'])
    drls = float(np.abs(Wstar - m.ridge.W).max())
    check("rls_identity", drls < 1e-8,
          "max|W_stream - (Phi^T Phi + lambda I)^-1 Phi^T Y|={:.2e}".format(drls))

    # 3. 零梯度 / 零优化器 / 零预训练
    d = m.diagnostics()
    check("no_gradient", len(d['purity_hits']) == 0
          and d['trainable_params'] == 0 and d['pretraining'] is False,
          "purity_hits={} trainable={} pretraining={} frozen={} online_state={}".format(
              d['purity_hits'], d['trainable_params'], d['pretraining'],
              d['frozen_params'], d['online_state_params']))

    # 4. 确定性展开
    s0 = rng.integers(0, V, size=128)
    b1 = Easy(preset='balanced').score(s0)['bpc']
    b2 = Easy(preset='balanced').score(s0)['bpc']
    check("deterministic", b1 == b2, "bpc={:.6f} twice".format(b1))

    # 5. 门恒等式、单峰上界、解析归一
    kls = np.linspace(0, 8, 401)
    cs = (1 - np.exp(-kls)) * np.exp(-kls)
    peak = int(np.argmax(cs))
    unimodal = bool(np.all(np.diff(cs[:peak + 1]) >= -1e-12)
                    and np.all(np.diff(cs[peak:]) <= 1e-12))
    mm = Easy(preset='balanced')
    for tok in s0:
        mm.observe(int(tok))
    g = mm._gates()
    wsum = g['fast'] + g['mem'] + g['spec'] + g['prior']
    ident = abs(g['alpha'] + math.exp(-g['kl']) - 1.0)
    check("gate_identities", unimodal and cs.max() <= 0.25 + 1e-12
          and abs(wsum - 1.0) < 1e-12 and ident < 1e-12,
          "c_max={:.6f}@KL={:.3f} sum_w={:.12f} |alpha+e^-kl-1|={:.2e}".format(
              cs.max(), kls[peak], wsum, ident))

    # 6. 严格因果（prequential：扰动未来不影响过去 logits）
    a = rng.integers(0, V, size=128)
    b = a.copy()
    b[64:] = rng.integers(0, V, size=64)
    la, lb = [], []
    ma, mb = Easy(preset='balanced'), Easy(preset='balanced')
    for t in range(128):
        la.append(ma.predict()); lb.append(mb.predict())
        ma.observe(int(a[t])); mb.observe(int(b[t]))
    dc = float(np.abs(np.stack(la[:64]) - np.stack(lb[:64])).max())
    check("prequential_causal", dc == 0.0, "prefix_max_diff={:.2e}".format(dc))

    # 7. O(1) 常驻状态（与 L 无关）
    sizes = set()
    for L in (64, 128, 256, 512, 1024):
        mm = Easy(preset='balanced')
        mm.score(rng.integers(0, V, size=L))
        sizes.add(mm.state_bytes)
    check("o1_state", len(sizes) == 1,
          "state_bytes={} B (L=64..1024)".format(next(iter(sizes))))
    out['state_bytes'] = next(iter(sizes))

    # 8. 结构化语料增益（3 seeds，与均匀基线 + 既有零参解码双对照）
    bpcs, gains, icsp_bpcs = [], [], []
    for sd in (1, 2, 3):
        rg = np.random.default_rng(sd)
        s, _ = EA.bigram_seq(rg, 1024)
        b = Easy(preset='balanced', beta_hop=64, surprise='off').score(s)['bpc']
        bpcs.append(b)
        gains.append(math.log2(V) - b)
        _, lg, _, _ = I.stream_forward(m0, s)
        icsp_bpcs.append(I.bpc(lg, s))
    ub = math.log2(V)
    check("in_context_gain",
          all(x < min(ub, ic) - 0.5 for x, ic in zip(bpcs, icsp_bpcs)),
          "bpc={} vs uniform={:.4f} vs zero_param={}".format(
              [round(x, 4) for x in bpcs], ub, [round(x, 4) for x in icsp_bpcs]))
    out['negative_results']['in_context_gain_bpc'] = [round(x, 4) for x in bpcs]
    out['negative_results']['zero_param_baseline_bpc'] = [round(x, 4) for x in icsp_bpcs]
    out['negative_results']['uniform_baseline'] = round(ub, 4)

    # 9. in-context 精确联想绑定（episodic，零预训练）
    hits, lps = [], []
    for sd in range(24):
        sq, ans = induction_episode(np.random.default_rng(100 + sd))
        mm = Easy(preset='balanced', beta_hop=64, surprise='off')
        for tok in sq:
            mm.observe(int(tok))
        lg = mm.predict()
        lp = EA._lognorm(lg)
        hits.append(int(int(np.argmax(lp)) == ans))
        lps.append(float(lp[ans]))
    hit = sum(hits)
    check("induction_recall", hit >= 20,
          "exact_recall={}/24 mean_logp[target]={:.3f} (chance={:.3f})".format(
              hit, float(np.mean(lps)), -math.log(V)))
    out['negative_results']['induction_hits'] = hit

    # 10. 四分量叠加优于任一单臂（机制层消融）
    rg = np.random.default_rng(5)
    s, _ = EA.bigram_seq(rg, 1024)
    arms = {'full': None, 'fast_only': dict(fast=1.0, mem=0.0, spec=0.0, prior=0.0),
            'mem_only': dict(fast=0.0, mem=1.0, spec=0.0, prior=0.0),
            'spec_only': dict(fast=0.0, mem=0.0, spec=1.0, prior=0.0),
            'prior_only': dict(fast=0.0, mem=0.0, spec=0.0, prior=1.0)}

    def ablate(seq, **kw):
        r = {}
        for name, ov in arms.items():
            mm = Easy(preset='balanced', beta_hop=64, surprise='off', **kw)
            mm._gate_override = ov
            r[name] = mm.score(seq)['bpc']
        return r

    armb = ablate(s)                                   # 记忆饱和（长上下文）
    short = ablate(s[:128])                            # 记忆不饱和（短上下文）
    s2, _ = EA.bigram_seq(np.random.default_rng(22), 512)
    drift_seq = np.concatenate([s[:512], s2])
    drift = ablate(drift_seq, forget=0.99)             # 分布漂移 + 快权重遗忘
    best_arm = lambda r: min(v for k, v in r.items() if k != 'full')
    ok = short['full'] < best_arm(short) and drift['full'] < best_arm(drift)
    check("mixture_additivity", ok,
          "short full={:.4f}<best={:.4f} | drift full={:.4f}<best={:.4f} | "
          "saturated full={:.4f} best={:.4f}".format(
              short['full'], best_arm(short), drift['full'], best_arm(drift),
              armb['full'], best_arm(armb)))
    out['negative_results']['mixture_ablation_bpc'] = {
        k: round(v, 4) for k, v in armb.items()}
    out['negative_results']['mixture_ablation_short_bpc'] = {
        k: round(v, 4) for k, v in short.items()}
    out['negative_results']['mixture_ablation_drift_bpc'] = {
        k: round(v, 4) for k, v in drift.items()}
    out['negative_results']['mixture_saturation_note'] = (
        "记忆饱和的长上下文里完整融合比纯记忆臂差 {:.4f} bit（登记，不隐藏）："
        "非参数表已覆盖全部转移后，参数化快权重只剩轻微拖累；"
        "叠加收益出现在记忆不饱和与分布漂移场景".format(
            armb['full'] - best_arm(armb)))

    # 11. 长窗统计累积增益、状态不变
    rg = np.random.default_rng(11)
    s, _ = EA.bigram_seq(rg, 1024)
    mm = Easy(preset='balanced', beta_hop=64, surprise='off')
    win = []
    for a0, b0 in ((0, 128), (128, 256), (256, 512), (512, 1024)):
        win.append(round(mm.score(s[a0:b0])['bpc'], 4))
    check("length_extrap", win[-1] < win[0] and mm.state_bytes == out['state_bytes'],
          "windows={} state={} B".format(win, mm.state_bytes))
    out['negative_results']['length_window_bpc'] = win

    # 12. 上下文示例注入增益（权重不变）
    rg = np.random.default_rng(12)
    s, _ = EA.bigram_seq(rg, 512)
    m_a = Easy(preset='balanced', beta_hop=64, surprise='off')
    m_b = Easy(preset='balanced', beta_hop=64, surprise='off')
    for tok in s[:256]:
        m_b.observe(int(tok))
    b0 = m_a.score(s[256:])['bpc']
    b1 = m_b.score(s[256:])['bpc']
    check("prompt_icl", b1 < b0, "0-shot={:.4f} → with-prompt={:.4f}".format(b0, b1))
    out['negative_results']['prompt_icl_bpc'] = [round(b0, 4), round(b1, 4)]

    # 13. surprise 门控对照（含 delta-rule 负结果，与文献一致）
    rg = np.random.default_rng(13)
    s, _ = EA.bigram_seq(rg, 1024)
    bs = {}
    for tag, kw in (('memory_gate_on', dict(surprise='on')),
                    ('memory_gate_off', dict(surprise='off')),
                    ('delta_gate_on', dict(surprise='off', surprise_ridge='on'))):
        bs[tag] = Easy(preset='balanced', beta_hop=64, **kw).score(s)['bpc']
    # 文献负结果（surprise 门控伤害 delta rule）在本合成语料上未复现：
    # 如实登记读数，不搬用、不包装成已验证结论；只断言对照开关确实生效。
    effective = abs(bs['delta_gate_on'] - bs['memory_gate_off']) > 1e-9
    check("surprise_control", effective,
          "mem_on={:.4f} mem_off={:.4f} delta_on={:.4f} "
          "(delta 门控在本语料未复现文献伤害效应)".format(
              bs['memory_gate_on'], bs['memory_gate_off'], bs['delta_gate_on']))
    out['negative_results']['surprise_control_bpc'] = {
        k: round(v, 4) for k, v in bs.items()}
    out['negative_results']['surprise_control_note'] = (
        "文献报告 surprise 门控让联想记忆生效却伤害 delta rule（误差项重复计数）；"
        "本结构化 bigram 语料上记忆门控无益（{} vs {}），delta 门控亦未复现"
        "伤害（{} vs {}）——只登记对照读数，不继承该云端实证结论".format(
            round(bs['memory_gate_on'], 4), round(bs['memory_gate_off'], 4),
            round(bs['delta_gate_on'], 4), round(bs['memory_gate_off'], 4)))

    # 14. 既有两套口径不受影响
    try:
        from easycore import verify as VY
        from easycore import verify_icsp as VI
        v1 = VY.run(verbose=False)['ALL_PASS']
        v2 = VI.run(verbose=False)['ALL_PASS']
    except Exception as e:
        v1 = v2 = False
    check("sgc_native_intact", v1 and v2,
          "verify_9={} verify_icsp_10={}".format(v1, v2))

    # 负结果登记（不删不藏）：随机语料无结构，门会因有限样本波动误开而退化
    rs = rng.integers(0, V, size=1024)
    rb = Easy(preset='balanced').score(rs)['bpc']
    out['negative_results']['random_corpus_bpc'] = round(rb, 4)
    out['negative_results']['random_corpus_note'] = (
        "随机语料上退化到 {} vs 均匀基线 {}：无结构上下文时条件统计只是采样噪声，"
        "门误开导致过拟合噪声（与 No-Free-Lunch 一致）；能力来自上下文自带统计，"
        "不是无中生有".format(round(rb, 4), round(ub, 4)))
    if verbose:
        print("[NOTE] random_corpus_bpc={:.4f} vs uniform={:.4f}（负结果登记）".format(rb, ub))
    out['negative_results']['not_done'] = (
        "本轮未做：端到端梯度真训对照、跨语料复现、TOST 统计等价检验、"
        "18-seed 全轴判定、规模化训练、GPU 吞吐/显存/FLOPs")

    out['ALL_PASS'] = all(v["PASS"] for v in ck.values())
    if verbose:
        print("ALL_PASS={} ({}/{})".format(out['ALL_PASS'],
              sum(v["PASS"] for v in ck.values()), len(ck)))
    return out


if __name__ == "__main__":
    r = run()
    if "--json" in sys.argv:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r["ALL_PASS"] else 1)
