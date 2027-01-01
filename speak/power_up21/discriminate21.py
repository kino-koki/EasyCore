#!/usr/bin/env python3
"""第二十一轮 T1：闭式 ridge 读出对未见合法组合的正式判别。

评估集信息只在这里单向使用；λ/β 由 select21 训练流内部验证给定。

    python discriminate21.py
"""
import os
import sys
import json
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up20', '/data/workspace/power_up19',
           '/data/workspace/power_up18', '/data/workspace/power_up17',
           '/data/workspace/power_up16', '/data/workspace/power_up15',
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

import ridge21 as R21              # noqa: E402
import bridge17 as BR             # noqa: E402
import power_judge2 as PJ         # noqa: E402
import data_axis as DA            # noqa: E402
import generalize as G            # noqa: E402

EVID = os.path.join(HERE, 'evidence')
SPECIAL = {0, 1, 2}


def boot_auc(p, q, n=10000, seed=20270101):
    rng = np.random.default_rng(seed)
    p, q = np.asarray(p, float), np.asarray(q, float)
    o = np.empty(n)
    for i in range(n):
        o[i] = R21.auc(rng.choice(p, len(p), True),
                       rng.choice(q, len(q), True))
    return [round(float(np.percentile(o, 2.5)), 4),
            round(float(np.percentile(o, 97.5)), 4)]


def main():
    sel = json.load(open(os.path.join(EVID, 'select21.json'),
                         encoding='utf-8'))
    lam, beta = sel['lam_selected'], sel['beta_selected']
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    seq = list(map(int, wd['train'])); V = wd['V']
    R = R21.RidgeReadout(seq, V, lam)
    f, meta = BR.make_signals(seq, V)
    print('[ridge] λ={} β={} W={}B'.format(lam, beta, R.state_bytes), flush=True)

    pure = [g for g in sets['pure'] if not (set(g) & SPECIAL)]
    freq = meta['C1']; vocab = [v for v in range(V)
                                if v not in SPECIAL and freq[v] > 0]
    pr = np.array([freq[v] for v in vocab], float); pr /= pr.sum()
    rng = np.random.default_rng(20270101)
    all3 = set(Counter(zip(seq, seq[1:], seq[2:])))
    def sample(n, uniform=False):
        out = []
        while len(out) < n:
            g = (tuple(int(x) for x in rng.choice(vocab, 3))
                 if uniform else
                 tuple(int(x) for x in rng.choice(vocab, 3, p=pr)))
            if g not in all3 and g not in eval3:
                out.append(g)
        return out
    neg_u, neg_f = sample(len(pure)), sample(len(pure), uniform=True)
    print('[sets] pure_clean={} neg_u={} neg_f={}'.format(
        len(pure), len(neg_u), len(neg_f)), flush=True)

    names = ('ridge', 'bridge', 'comp', 'unigram')
    P, Q, QF = {}, {}, {}
    for k in names:
        if k == 'ridge':
            P[k] = np.array([R.score_vec(a, b)[c] for a, b, c in pure])
            Q[k] = np.array([R.score_vec(a, b)[c] for a, b, c in neg_u])
            QF[k] = np.array([R.score_vec(a, b)[c] for a, b, c in neg_f])
        else:
            P[k] = np.array([f(k, g) for g in pure])
            Q[k] = np.array([f(k, g) for g in neg_u])
            QF[k] = np.array([f(k, g) for g in neg_f])
    rows = []
    print('\n=== T1 formal discrimination (eval info ONLY here) ===', flush=True)
    for k in names:
        A, ci, A2 = R21.auc(P[k], Q[k]), boot_auc(P[k], Q[k]), R21.auc(P[k], QF[k])
        rows.append(dict(signal=k, auc=round(A, 4), ci95=ci,
                         auc_vs_uniform=round(A2, 4),
                         mean_pos=round(float(P[k].mean()), 4),
                         mean_neg=round(float(Q[k].mean()), 4)))
        print('  {:8s} AUC={:.4f} CI={} vs_uniform={:.4f} '
              'mean_pos={:.4f} mean_neg={:.4f}'.format(
                  k, A, ci, A2, P[k].mean(), Q[k].mean()), flush=True)

    rng2 = np.random.default_rng(20270101)
    ip = rng2.integers(0, len(pure), (4000, len(pure)))
    iq = rng2.integers(0, len(neg_u), (4000, len(neg_u)))
    deltas = {}
    for k in names:
        if k == 'ridge': continue
        dd = np.array([R21.auc(P['ridge'][a], Q['ridge'][b])
                       - R21.auc(P[k][a], Q[k][b])
                       for a, b in zip(ip, iq)])
        deltas[k] = dict(mean_diff=round(float(dd.mean()), 4),
                         ci95=[round(float(np.percentile(dd, 2.5)), 4),
                               round(float(np.percentile(dd, 97.5)), 4)])
        print('  [ridge - {:8s}] diff={:+.4f} CI={}'.format(
            k, deltas[k]['mean_diff'], deltas[k]['ci95']), flush=True)

    r = next(x for x in rows if x['signal'] == 'ridge')
    out = dict(mode='discriminate21', lam=lam, beta=beta,
               W_bytes=R.state_bytes,
               setup=dict(n_pure_clean=len(pure), n_neg_unigram=len(neg_u),
                          n_neg_uniform=len(neg_f)),
               discrimination=rows, auc_deltas=deltas,
               t1_pass=bool(r['ci95'][0] > 0.5),
               ridge_beats_bridge=bool(deltas['bridge']['ci95'][0] > 0),
               note='λ/β 由训练流内部验证选定；评估集只用于正式判别；'
                    '判别不等于生成能力或组合泛化')
    json.dump(out, open(os.path.join(EVID, 'discriminate21.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[T1 PASS]', out['t1_pass'],
          '[ridge beats bridge]', out['ridge_beats_bridge'], flush=True)
    print('[saved] discriminate21.json')
    return out


if __name__ == '__main__':
    main()
