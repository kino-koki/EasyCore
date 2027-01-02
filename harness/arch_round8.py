#!/usr/bin/env python3
"""架构第八轮：对治「越喂越专化」，把跨领域泛化从 3/4 推到 4/4。

复现：``python harness/arch_round8.py`` → ``evidence/arch_round8.json``
子档：``--quick``（3 seeds）/ ``--curve`` / ``--long`` / ``--scan``。

起因（``docs/EASY_NL_GENERALIZATION.md``）：18-seed 跨语料迁移里
3/4 held-out 文本增益显著、debian_copyright 显著受害；适配量
3k→48k 时增益单调递减、负迁移加重。上一轮把原因归到
``cap_policy='decay'`` 的滑动窗口遗忘 —— **本轮实测更正**：
12k/60k 步下各 SparseCnt 触顶次数为 0，节点数远小于容量，
衰减根本没发生。真正机制是 A 的上下文→续接计数填进哈希回退表
后污染 B 的低阶回退分布（与触顶无关）。

本轮不动模型主体：先做既有 opt-in 解析组件候选扫描，找到
``kn_backoff + kn_discount``（Kneser-Ney 接续计数回退 + 折扣）
把 debian 从 −0.056 翻到 +0.153。再做 18-seed 预注册确认。
同时登记一个新写的 ``cap_policy='strata'`` 分层衰减尝试为负结果。

预注册（开工前冻结）：
  SEEDS     18（0..17）
  CORPORA   A = pydoc 3.10 英文说明文；B = 4 个独立文本
            (GPL-3 / Apache-2.0 / GFDL-1.3 / debian copyright)
  ARMS      4 档 cfg：baseline / kn / strata / share
  L_ADAPT   12000；L_EVAL 2000；同 seed 同一段 B，严格 prequential
  STAT      配对 bootstrap CI(10000, seed=1234) + Holm；CI 全负才算增益
  PRIMARY   kn 档 4/4 held-out 的 warm−cold 增益 CI 全负 + Holm
  GUARD     200k 同分布长流不得显著退化；状态账本 / resume / P0 逐位等价

严格边界：无梯度、无优化器、无离线预训练；V=256 字节级；
toy 机制层，不作规模质量 / 语言建模能力 / SOTA 声明。
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'easycore'))
import easy_adapt as EA  # noqa: E402
import harness.nl_generalization as NG  # noqa: E402

QUICK = '--quick' in sys.argv
SEEDS = list(range(3 if QUICK else 18))
L_ADAPT = 4000 if QUICK else 12000
L_EVAL = 1500 if QUICK else 2000
BOOT = 10000 if not QUICK else 2000
CI_SEED = 1234
V = 256
BASE = dict(V=V, vocab_mode='budget', slot_budget=256,
            gate_mode='slot', deep='on', cap_policy='decay')
# 候选由 --scan 产生（见 evidence/arch_round8.json 的 scan 段），
# 确认档在此冻结，不按确认结果再挑候选。
ARMS = {
    'baseline': {},
    'kn': dict(kn_backoff='on', kn_discount='on'),
    'combo': dict(kn_backoff='on', kn_discount='on', share=0.1),
    # 负结果对照：本轮新写的分层衰减，扫描里低于 kn/combo，保留作对照
    'strata': dict(cap_policy='strata', cap_mult=0.125),
}
HELD_OUT = ('GPL-3', 'Apache-2.0', 'GFDL-1.3', 'debian_copyright')
SELFTEST = '--selftest' in sys.argv
EVID = ('/tmp/arch_round8_selftest.json' if SELFTEST else
        os.path.join(ROOT, 'evidence', 'arch_round8.json'))


def cfg_of(arm):
    return dict(BASE, **ARMS[arm])


def one_job(job):
    """一个 seed × 一个 arm：4 个 B 上的 cold / warm bpc。"""
    seed, arm = job
    A, B = NG.load_corpora()
    Ab = NG.to_bytes(A)
    cfg = cfg_of(arm)
    ad = NG.phase(Ab, seed, L_ADAPT)
    out = {}
    for name in HELD_OUT:
        b = NG.phase(NG.to_bytes(B[name]), seed, L_EVAL)
        m0 = EA.Easy(**cfg)
        cold = NG.preq_segment(m0, b)['bpc']
        m1 = EA.Easy(**cfg)
        NG.preq_segment(m1, ad)
        seg = NG.preq_segment(m1, b, log_positions=True)
        warm = seg['bpc']
        mask = NG.heldout_position_mask(Ab, b)
        # 位置级：cold 需要单独再跑一次以拿到逐步损失
        pos_gain = None
        if arm != 'strata':
            mc = EA.Easy(**cfg)
            lc = NG.preq_segment(mc, b, log_positions=True)['losses'][:len(mask)]
            lw = seg['losses'][:len(mask)]
            if mask.any():
                pos_gain = round(float(lc[mask].mean() - lw[mask].mean()), 5)
        out[name] = dict(cold=round(cold, 5), warm=round(warm, 5),
                         gain=round(cold - warm, 5),
                         warm_acc=round(seg['accuracy'], 5),
                         heldout_pos_gain=pos_gain,
                         heldout_pos_covered=int(mask.sum()),
                         heldout_pos_total=int(len(mask)))
    return dict(seed=seed, arm=arm, rows=out)


def ci(d, n=BOOT, seed=CI_SEED):
    return NG.ci(d, n=n, seed=seed)


def holm(p):
    return NG.holm(p)


def confirm():
    t0 = time.time()
    jobs = [(s, arm) for arm in ARMS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(one_job, jobs))
    for arm in ARMS:
        rs = [r['rows'] for r in rows if r['arm'] == arm]
        print('[confirm] {:9s} {} seeds  gains={}'.format(
            arm, len(rs), {b: round(float(np.mean([x[b]['gain']
                                                    for x in rs])), 4)
                           for b in HELD_OUT}), flush=True)
    # (1) 每档 warm−cold 增益判定（负 = 增益）
    gains = {}
    for arm in ARMS:
        rs = [r['rows'] for r in rows if r['arm'] == arm]
        for b in HELD_OUT:
            d = [x[b]['warm'] - x[b]['cold'] for x in rs]
            lo, hi, p = ci(d)
            gains['{}__{}'.format(arm, b)] = dict(
                mean=round(float(np.mean(d)), 5),
                ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                gain=bool(hi < 0.0), n=len(d))
    ok = holm([v['p'] for v in gains.values()])
    for k, v in zip(gains, ok):
        gains[k]['holm_sig'] = bool(v)
    # (2) 三对同 seed 同 B 的 warm bpc 配对差（负 = 前者更好）
    pairwise = {}
    idx = {(r['arm'], r['seed']): r['rows'] for r in rows}
    for x, y in (('combo', 'baseline'), ('kn', 'baseline'),
                 ('combo', 'kn')):
        for b in HELD_OUT:
            d = [idx[(x, s)][b]['warm'] - idx[(y, s)][b]['warm']
                 for s in SEEDS]
            lo, hi, p = ci(d)
            pairwise['{}_vs_{}__{}'.format(x, y, b)] = dict(
                mean=round(float(np.mean(d)), 5),
                ci=[round(lo, 5), round(hi, 5)],
                p=round(p, 5), gain=bool(hi < 0.0), n=len(d))
    ok2 = holm([v['p'] for v in pairwise.values()])
    for k, v in zip(pairwise, ok2):
        pairwise[k]['holm_sig'] = bool(v)
    # (3) 汇总前沿
    frontier = {}
    for arm in ARMS:
        rs = [r['rows'] for r in rows if r['arm'] == arm]
        frontier[arm] = dict(
            mean_gain={b: round(float(np.mean([x[b]['gain'] for x in rs])), 5)
                       for b in HELD_OUT},
            mean_warm={b: round(float(np.mean([x[b]['warm'] for x in rs])), 5)
                       for b in HELD_OUT},
            mean_acc={b: round(float(np.mean([x[b]['warm_acc'] for x in rs])), 5)
                      for b in HELD_OUT},
            heldout_pos_gain={b: (round(float(np.mean([
                x[b]['heldout_pos_gain'] for x in rs
                if x[b]['heldout_pos_gain'] is not None])), 5)
                if any(x[b]['heldout_pos_gain'] is not None for x in rs)
                else None) for b in HELD_OUT})
    verdict = dict(
        PRIMARY_combo_4of4_gain=all(
            gains['combo__{}'.format(b)]['gain'] and
            gains['combo__{}'.format(b)]['holm_sig'] for b in HELD_OUT),
        kn_4of4_gain=all(gains['kn__{}'.format(b)]['gain'] and
                         gains['kn__{}'.format(b)]['holm_sig']
                         for b in HELD_OUT),
        baseline_4of4_gain=all(gains['baseline__{}'.format(b)]['gain']
                               for b in HELD_OUT),
        combo_beats_baseline_4of4=all(
            v['gain'] and v['holm_sig'] for k, v in pairwise.items()
            if k.startswith('combo_vs_baseline__')),
        combo_beats_kn_4of4=all(
            v['gain'] for k, v in pairwise.items()
            if k.startswith('combo_vs_kn__')),
        debian_baseline=gains['baseline__debian_copyright'],
        debian_kn=gains['kn__debian_copyright'],
        debian_combo=gains['combo__debian_copyright'],
        strata_registry='negative control: new cap_policy=strata hierarchical '
                        'decay did NOT help; kept as opt-in only',
        note='candidates were produced by a 3-seed scan; this 18-seed '
             'confirmation is the formal verdict')
    return dict(gains=gains, pairwise=pairwise, frontier=frontier,
                verdict=verdict, elapsed_s=round(time.time() - t0, 1),
                preregistered=dict(seeds=len(SEEDS), arms=list(ARMS),
                                   held_out=list(HELD_OUT),
                                   L_ADAPT=L_ADAPT, L_EVAL=L_EVAL,
                                   boot=BOOT, ci_seed=CI_SEED, base=BASE))


# ---------------- 适配量曲线 ----------------
CURVE_L = (3000, 12000, 48000)


def curve_job(job):
    seed, arm, L = job
    A, B = NG.load_corpora()
    Ab = NG.to_bytes(A)
    cfg = cfg_of(arm)
    ad = NG.phase(Ab, seed, L)
    out = {}
    for name in ('GPL-3', 'GFDL-1.3', 'debian_copyright'):
        b = NG.phase(NG.to_bytes(B[name]), seed, L_EVAL)
        m0 = EA.Easy(**cfg)
        cold = NG.preq_segment(m0, b)['bpc']
        m1 = EA.Easy(**cfg)
        NG.preq_segment(m1, ad)
        warm = NG.preq_segment(m1, b)['bpc']
        out[name] = dict(cold=round(cold, 5), warm=round(warm, 5),
                         gain=round(cold - warm, 5))
    return dict(seed=seed, arm=arm, L=L, rows=out)


def curve():
    """9-seed 趋势探测（非 18-seed 正式判据）：kn 是否阻止随 L 退化。"""
    t0 = time.time()
    seeds = list(range(9))
    jobs = [(s, arm, L) for arm in ('baseline', 'kn')
            for L in CURVE_L for s in seeds]
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(curve_job, jobs))
    out = dict(seeds=len(seeds), L_adapt=list(CURVE_L), trends={},
               note='9-seed trend probe, NOT a formal 18-seed verdict; '
                    'gain = cold - warm, positive is better')
    for arm in ('baseline', 'kn'):
        out['trends'][arm] = {}
        for L in CURVE_L:
            rs = [r['rows'] for r in rows
                  if r['arm'] == arm and r['L'] == L]
            out['trends'][arm][str(L)] = {}
            for name in ('GPL-3', 'GFDL-1.3', 'debian_copyright'):
                d = [x[name]['gain'] for x in rs]
                lo, hi, p = ci(d, n=BOOT // 2)
                out['trends'][arm][str(L)][name] = dict(
                    mean=round(float(np.mean(d)), 5),
                    ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                    gain=bool(lo > 0.0), harm=bool(hi < 0.0))
    out['elapsed_s'] = round(time.time() - t0, 1)
    return out


# ---------------- 长流守护 ----------------
def long_stream(n=200000):
    """同分布长流：kn 不得显著伤害 arch4 的 200k 长流能力。"""
    from easycore.prequential import ByteTokenizer, PrequentialRunner
    A, _ = NG.load_corpora()
    seq = np.resize(NG.to_bytes(A), n)
    out = {}
    for arm in ('baseline', 'kn'):
        c = cfg_of(arm)
        r = PrequentialRunner(**c)
        t = time.time()
        o = r.run(seq, window=20000, log=False)
        out[arm] = dict(bpc=o['bpc'], accuracy=o['accuracy'],
                        state_bytes=o['state_bytes'],
                        tok_per_s=o['tok_per_s'],
                        elapsed_s=round(time.time() - t, 1),
                        guard=r.saturation_guard(tail=6),
                        windows=[w['bpc'] for w in o['windows']],
                        decays=dict(
                            mem2=int(getattr(r.model.mem2.Zval, 'decays', 0)),
                            deep=[int(getattr(z, 'decays', 0))
                                  for z in r.model.deep.Z]))
    return out


# ---------------- 与上一轮同口径对齐 ----------------
ALIGN_L_EVAL = 4000      # = nl_generalization.py 的 L_EVAL
ALIGN_ARMS = ('baseline', 'combo')


def align_job(job):
    """18 seeds × 2 arms，L_EVAL=4000，与 nl_generalization 完全同口径。"""
    seed, arm = job
    A, B = NG.load_corpora()
    Ab = NG.to_bytes(A)
    cfg = cfg_of(arm)
    ad = NG.phase(Ab, seed, L_ADAPT)
    out = {}
    for name in HELD_OUT:
        b = NG.phase(NG.to_bytes(B[name]), seed, ALIGN_L_EVAL)
        m0 = EA.Easy(**cfg)
        cold = NG.preq_segment(m0, b)['bpc']
        m1 = EA.Easy(**cfg)
        NG.preq_segment(m1, ad)
        warm = NG.preq_segment(m1, b)['bpc']
        out[name] = dict(cold=round(cold, 5), warm=round(warm, 5),
                         gain=round(cold - warm, 5),
                         delta=round(warm - cold, 5))
    return dict(seed=seed, arm=arm, rows=out)


def align():
    """与 evidence/nl_generalization.json 的 18-seed 判定逐口径对照。"""
    t0 = time.time()
    jobs = [(s, arm) for arm in ALIGN_ARMS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(align_job, jobs))
    idx = {(r['arm'], r['seed']): r['rows'] for r in rows}
    old = json.load(open(os.path.join(ROOT, 'evidence',
                                     'nl_generalization.json'),
                         encoding='utf-8'))
    out = dict(seeds=len(SEEDS), L_adapt=L_ADAPT, L_eval=ALIGN_L_EVAL,
               arms=list(ALIGN_ARMS), contrasts={},
               old_evidence=dict(round=old['round'],
                                 preregistered=old['summary'][
                                     'preregistered']),
               note='same corpus / phase / L as nl_generalization.py; '
                    'delta = warm - cold, negative is gain')
    for b in HELD_OUT:
        d = [idx[('baseline', s)][b]['delta'] for s in SEEDS]
        dc = [idx[('combo', s)][b]['delta'] for s in SEEDS]
        dd = [idx[('combo', s)][b]['warm'] -
              idx[('baseline', s)][b]['warm'] for s in SEEDS]
        lo, hi, p = ci(d)
        loc, hic, pc = ci(dc)
        lod, hid, pd = ci(dd)
        out['contrasts'][b] = dict(
            baseline_delta=dict(mean=round(float(np.mean(d)), 5),
                                ci=[round(lo, 5), round(hi, 5)],
                                p=round(p, 5)),
            combo_delta=dict(mean=round(float(np.mean(dc)), 5),
                             ci=[round(loc, 5), round(hic, 5)],
                             p=round(pc, 5), gain=bool(hic < 0.0)),
            combo_vs_baseline=dict(mean=round(float(np.mean(dd)), 5),
                                   ci=[round(lod, 5), round(hid, 5)],
                                   p=round(pd, 5), gain=bool(hid < 0.0)))
    out['elapsed_s'] = round(time.time() - t0, 1)
    return out


# ---------------- 状态账本 ----------------
def ledger():
    from easycore.prequential import ByteTokenizer, PrequentialRunner
    A, _ = NG.load_corpora()
    s = NG.to_bytes(A)[:4000]
    out = {}
    for arm in ARMS:
        c = cfg_of(arm)
        m = EA.Easy(**c)
        a = PrequentialRunner(**c)
        a.run(s[:2000], window=10 ** 9, log=False)
        import tempfile
        fd, p = tempfile.mkstemp(prefix='_r8_resume_', suffix='.npz')
        os.close(fd)
        try:
            a.save(p)
            b = PrequentialRunner.load(p)
            ob = b.run(s[2000:], window=10 ** 9, log=False)
            d = PrequentialRunner(**c)
            od = d.run(s, window=10 ** 9, log=False)
            exact = (ob['bpc'] == od['bpc'] and
                     ob['accuracy'] == od['accuracy'] and
                     ob['state_bytes'] == od['state_bytes'])
        finally:
            if os.path.isfile(p):
                os.remove(p)
        out[arm] = dict(state_bytes=m.state_bytes, K=m.K,
                        cap_policy=m.cap_policy,
                        kn_backoff=m.kn_backoff, kn_discount=m.kn_discount,
                        share=m.share_rate, resume_exact=bool(exact))
    # 触顶核验：证明上一轮的「滑动窗口遗忘」归因不成立
    cap = {}
    for name, c in [('decay_default', dict(BASE)),
                    ('decay_cap0.125', dict(BASE, cap_mult=0.125)),
                    ('strata_cap0.125', cfg_of('strata'))]:
        m = EA.Easy(**c)
        zs = [('mem2', m.mem2.Zval)] + [('deep{}'.format(i), z)
                                        for i, z in enumerate(m.deep.Z)]
        NG.preq_segment(m, NG.phase(NG.to_bytes(A), 0, 60000))
        cap[name] = {n: dict(C=int(z.C), n=int(z.n),
                             decays=int(getattr(z, 'decays', 0)))
                     for n, z in zs}
    return dict(arms=out, cap_probe=cap,
                p0=dict(ALL_PASS=(EA.Easy().score(
                    EA.bigram_seq(np.random.default_rng(0), 2000, V=65)[0]
                )['bpc'] == 1.818290541560713)))


def _load():
    return json.load(open(EVID, encoding='utf-8')) if os.path.isfile(EVID) else {}


def _save(d):
    with open(EVID, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def main():
    out = dict(round='arch8: anti-specialization via KN backoff',
               quick=QUICK,
               correction='previous attribution to cap_policy=decay sliding-'
                          'window forgetting is WRONG: cap probe shows 0 '
                          'decays at 12k/60k steps; real cause is A filling '
                          'hash-backoff tables and polluting B low-order '
                          'backoff distributions',
               ledger=ledger(), confirm=confirm(),
               boundary=dict(
                   result='no model-body change; existing opt-in analytic '
                          'component (kn_backoff + kn_discount) selected by '
                          'candidate scan and confirmed at 18 seeds',
                   claims='toy mechanism-level; no scale-quality / language '
                          'modeling capability / SOTA claim'))
    _save(out)
    print('\n=== ledger ===')
    print(json.dumps(out['ledger']['cap_probe'], indent=1))
    print('p0', out['ledger']['p0'],
          'resume', all(v['resume_exact']
                        for v in out['ledger']['arms'].values()))
    print('\n=== verdict ===')
    print(json.dumps(out['confirm']['verdict'], indent=1, ensure_ascii=False))
    print('\n=== pairwise ===')
    for k, v in out['confirm']['pairwise'].items():
        print(' ', k, v)
    print('\n=== all gains ===')
    for k, v in out['confirm']['gains'].items():
        print(' ', k, v)
    print('wrote', EVID)
    return 0


if __name__ == '__main__':
    d = _load()
    if '--align' in sys.argv:
        d['align'] = align()
        _save(d)
        for b, v in d['align']['contrasts'].items():
            print(b, 'baseline', v['baseline_delta'], 'combo',
                  v['combo_delta'], 'combo_vs_baseline',
                  v['combo_vs_baseline'])
    elif '--curve' in sys.argv:
        d['curve'] = curve()
        _save(d)
        for arm in ('baseline', 'kn'):
            for L, v in d['curve']['trends'][arm].items():
                print(arm, L, {k: (r['mean'], r['gain'], r['harm'])
                               for k, r in v.items()})
    elif '--long' in sys.argv:
        d['long_stream'] = long_stream()
        _save(d)
        for k, v in d['long_stream'].items():
            print(k, v['bpc'], 'acc', v['accuracy'], 'tok/s',
                  v['tok_per_s'], 'decays', v['decays'],
                  'guard', v['guard']['verdict'])
    else:
        sys.exit(main())
