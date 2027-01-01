#!/usr/bin/env python3
"""第十七轮 T1：连续相容性信号 bridge 的正式判别（评估集单向使用）。

信号由训练流内部验证集锁定（见 FREEZE17.md / internal_probe17.json），
本脚本只在最终判定时使用 pure_clean / eval3。

    python bridge17.py
"""
import os
import sys
import json
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up16', '/data/workspace/power_up15',
           '/data/workspace/power_up14', '/data/workspace/power_up13',
           '/data/workspace/power_up12', '/data/workspace/power_up11',
           '/data/workspace/power_up10', '/data/workspace/power_up9',
           '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import power_judge2 as PJ       # noqa: E402
import generalize as G          # noqa: E402
import data_axis as DA          # noqa: E402
import class16 as C             # noqa: E402

EVID = os.path.join(HERE, 'evidence')
SPECIAL = {0, 1, 2}


def make_signals(seq, V):
    """只由训练流闭式计数导出全部信号函数。"""
    C1 = Counter(seq)
    C2 = Counter(zip(seq, seq[1:]))
    L = defaultdict(set)
    R = defaultdict(set)
    for a, b in zip(seq, seq[1:]):
        L[b].add(a); R[a].add(b)
    S, _, _ = C.signatures(seq, V)
    def cos(u, v):
        a, b = S[u], S[v]
        out = []
        for x, y in ((a[0], b[0]), (a[1], b[1])):
            ks = set(x) | set(y)
            dot = sum(x.get(k, 0) * y.get(k, 0) for k in ks)
            n0 = (sum(t * t for t in x.values()) ** .5)
            n1 = (sum(t * t for t in y.values()) ** .5)
            out.append(dot / (n0 * n1 + 1e-12))
        return 0.5 * (out[0] + out[1])
    def f(name, g):
        a, b, c = g
        x, y, n = C2[(a, b)], C2[(b, c)], C1[b]
        if name == 'comp':
            return float(x > 0 and y > 0)
        if name == 'bridge':
            return float(np.log1p(x / (n + 1)) + np.log1p(y / (n + 1)))
        if name == 'sum_log':
            return float(np.log1p(x + y))
        if name == 'prod_log':
            return float(np.log1p(x) * np.log1p(y))
        if name == 'min_log':
            return float(np.log1p(min(x, y)))
        if name == 'ctxcos':
            return float(cos(a, c))
        if name == 'jac_left':
            return float(len(R[a] & L[c]) / max(1, len(R[a] | L[c])))
        if name == 'unigram':
            return float(np.prod([np.log((C1[v] + 1) / (len(seq) + V)) for v in g]))
        raise ValueError(name)
    return f, dict(C1=C1, C2=C2, state_bytes=4 * (len(C1) + len(C2)))


def auc(p, q):
    a = np.sort(np.asarray(p, np.float64))
    b = np.asarray(q, np.float64)
    lo = np.searchsorted(a, b, 'left'); hi = np.searchsorted(a, b, 'right')
    return float(1.0 - (lo + 0.5 * (hi - lo)).sum() / (len(a) * len(b)))


def boot_auc(p, q, n=10000, seed=20270101):
    rng = np.random.default_rng(seed)
    p, q = np.asarray(p, float), np.asarray(q, float)
    o = np.empty(n)
    for i in range(n):
        o[i] = auc(rng.choice(p, len(p), True), rng.choice(q, len(q), True))
    return [round(float(np.percentile(o, 2.5)), 4),
            round(float(np.percentile(o, 97.5)), 4)]


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    seq = list(map(int, wd['train']))
    V = wd['V']
    f, meta = make_signals(seq, V)
    print('[signals] state={}B C1={} C2={}'.format(
        meta['state_bytes'], len(meta['C1']), len(meta['C2'])), flush=True)

    pure = [g for g in sets['pure'] if not (set(g) & SPECIAL)]
    freq = meta['C1']; N = len(seq)
    vocab = [v for v in range(V) if v not in SPECIAL and freq[v] > 0]
    pr = np.array([freq[v] for v in vocab], float); pr /= pr.sum()
    rng = np.random.default_rng(20270101)
    all3 = set(Counter(zip(seq, seq[1:], seq[2:])))
    def sample(n, uniform=False):
        out = []
        while len(out) < n:
            if uniform:
                g = tuple(int(x) for x in rng.choice(vocab, 3))
            else:
                g = tuple(int(x) for x in rng.choice(vocab, 3, p=pr))
            if g not in all3 and g not in eval3:
                out.append(g)
        return out
    neg_u = sample(len(pure))
    neg_f = sample(len(pure), uniform=True)
    print('[sets] pure_clean={} neg_unigram={} neg_uniform={}'.format(
        len(pure), len(neg_u), len(neg_f)), flush=True)

    names = ('comp', 'bridge', 'sum_log', 'prod_log', 'min_log',
             'ctxcos', 'jac_left', 'unigram')
    P = {k: np.array([f(k, g) for g in pure], float) for k in names}
    Q = {k: np.array([f(k, g) for g in neg_u], float) for k in names}
    QF = {k: np.array([f(k, g) for g in neg_f], float) for k in names}
    rows = []
    print('\n=== T1 formal discrimination (eval info used ONLY here) ===', flush=True)
    for k in names:
        A, ci, A2 = auc(P[k], Q[k]), boot_auc(P[k], Q[k]), auc(P[k], QF[k])
        rows.append(dict(signal=k, auc=A, ci95=ci, auc_vs_uniform=A2,
                         mean_pos=round(float(P[k].mean()), 4),
                         mean_neg=round(float(Q[k].mean()), 4)))
        print('  {:10s} AUC={:.4f} CI={} vs_uniform={:.4f} '
              'mean_pos={:.4f} mean_neg={:.4f}'.format(
                  k, A, ci, A2, P[k].mean(), Q[k].mean()), flush=True)

    # bridge vs 各基线的 AUC 差（配对 bootstrap）
    deltas = {}
    rng2 = np.random.default_rng(20270101)
    idx_p = rng2.integers(0, len(pure), (4000, len(pure)))
    idx_q = rng2.integers(0, len(neg_u), (4000, len(neg_u)))
    for k in names:
        if k == 'bridge': continue
        dd = np.array([auc(P['bridge'][ip], Q['bridge'][iq])
                       - auc(P[k][ip], Q[k][iq])
                       for ip, iq in zip(idx_p, idx_q)])
        deltas[k] = dict(mean_diff=round(float(dd.mean()), 4),
                         ci95=[round(float(np.percentile(dd, 2.5)), 4),
                               round(float(np.percentile(dd, 97.5)), 4)])
        print('  [bridge - {:10s}] diff={:+.4f} CI={}'.format(
            k, deltas[k]['mean_diff'], deltas[k]['ci95']), flush=True)

    b = next(r for r in rows if r['signal'] == 'bridge')
    passed = bool(b['ci95'][0] > 0.5 and deltas['comp']['ci95'][0] > 0)
    print('\n[T1 PASS]', passed, flush=True)

    out = dict(mode='bridge17',
               selection=dict(note='信号 bridge 由训练流内部验证集锁定',
                              internal_probe=json.load(open(
                                  os.path.join(EVID, 'internal_probe17.json')))),
               setup=dict(n_pure_clean=len(pure),
                          n_neg_unigram=len(neg_u),
                          n_neg_uniform=len(neg_f),
                          signal_state_bytes=meta['state_bytes']),
               discrimination=rows, auc_deltas=deltas, t1_pass=passed,
               note='评估集信息只用于正式判别；信号由训练流内部验证选定；'
                    '判别信号不等于生成能力或组合泛化')
    json.dump(out, open(os.path.join(EVID, 'bridge17.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] bridge17.json')
    return out


if __name__ == '__main__':
    main()
