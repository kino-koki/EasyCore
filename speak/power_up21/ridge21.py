#!/usr/bin/env python3
"""第二十一轮：E1 同构的闭式可学习分布式读出 + 训练流内部验证选参。

    python ridge21.py
"""
import os
import sys
import json
import time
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

import power_judge2 as PJ       # noqa: E402
import generalize as G          # noqa: E402
import bridge17 as BR           # noqa: E402

EVID = os.path.join(HERE, 'evidence')
LAMS = [1.0, 10.0, 100.0, 1000.0]
BETAS = [0.0, 5.0, 20.0, 50.0, 100.0]
SPECIAL = {0, 1, 2}


class RidgeReadout:
    """W = solve(Phi^T Phi + lam I, Phi^T Y)，闭式、无梯度、E1 同构。"""

    def __init__(self, seq, V, lam=100.0):
        self.V = V
        self.lam = lam
        A = np.zeros((2 * V, 2 * V), np.float64)
        B = np.zeros((2 * V, V), np.float64)
        for a, b, c in zip(seq, seq[1:], seq[2:]):
            ia, ib, ic = a, V + b, c
            A[ia, ia] += 1.; A[ib, ib] += 1.
            A[ia, ib] += 1.; A[ib, ia] += 1.
            B[ia, ic] += 1.; B[ib, ic] += 1.
        A.flat[::2 * V + 1] += lam
        self.W = np.linalg.solve(A, B)      # (2V, V)
        self.state_bytes = int(self.W.nbytes)

    def score_vec(self, a, b):
        return self.W[a, :] + self.W[self.V + b, :]

    def q(self, a, b, beta, vocab):
        z = beta * self.score_vec(a, b)[vocab]
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        return p


def auc(p, q):
    a = np.sort(np.asarray(p, float)); b = np.asarray(q, float)
    lo = np.searchsorted(a, b, 'left'); hi = np.searchsorted(a, b, 'right')
    return float(1.0 - (lo + .5 * (hi - lo)).sum() / (len(a) * len(b)))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    seq = list(map(int, wd['train']))
    V = wd['V']
    n = int(len(seq) * .8)
    fit, hold = seq[:n], seq[n:]
    C1 = Counter(fit)
    vocab = [v for v in range(V) if v not in SPECIAL and C1[v] > 0]
    pr = np.array([C1[v] for v in vocab], float); pr /= pr.sum()
    rng = np.random.default_rng(20270101)
    fit3 = set(zip(fit, fit[1:], fit[2:]))
    hold3 = set(zip(hold, hold[1:], hold[2:])) - fit3
    use = [t for t in zip(hold, hold[1:], hold[2:]) if t in hold3]
    neg = []
    while len(neg) < len(use):
        g = tuple(int(x) for x in rng.choice(vocab, 3, p=pr))
        if g not in fit3 and g not in hold3:
            neg.append(g)
    print('[internal] fit={} hold={} novel_pos={} neg={} vocab={}'.format(
        len(fit), len(hold), len(use), len(neg), len(vocab)), flush=True)
    # 对齐到 Composer.vocab 顺序（非特殊、C1>0）
    vidx = np.array(vocab, int)

    print('\n=== internal λ selection (TRAIN STREAM ONLY) ===', flush=True)
    lam_rows, Ws = [], {}
    for lam in LAMS:
        t = time.time()
        R = RidgeReadout(fit, V, lam)
        Ws[lam] = R
        p = np.array([R.score_vec(a, b)[c] for a, b, c in use], float)
        q = np.array([R.score_vec(a, b)[c] for a, b, c in neg], float)
        A = auc(p, q)
        lam_rows.append(dict(lam=lam, internal_auc=round(A, 4),
                             solve_s=round(time.time() - t, 3)))
        print('  λ={:>6.0f} internal AUC={:.4f} ({:.2f}s)'.format(
            lam, A, time.time() - t), flush=True)
    lam_star = max(lam_rows, key=lambda x: x['internal_auc'])['lam']
    R = Ws[lam_star]
    print('  [λ selected]', lam_star, flush=True)

    print('\n=== internal β selection (TRAIN STREAM ONLY) ===', flush=True)
    beta_rows = []
    for beta in BETAS:
        vals = []
        for a, b, c in use:
            p = R.q(a, b, beta, vidx)
            j = vocab.index(c) if c in vocab else -1
            vals.append(np.log(max(p[j] if j >= 0 else 1. / len(vocab), 1e-12)))
        v = float(np.mean(vals))
        beta_rows.append(dict(beta=beta, mean_logq=round(v, 6)))
        print('  β={:>6.0f} internal mean logQ(true c)={:.6f}'.format(
            beta, v), flush=True)
    beta_star = max(beta_rows, key=lambda x: x['mean_logq'])['beta']
    print('  [β selected]', beta_star, flush=True)

    out = dict(mode='select21', lams=LAMS, betas=BETAS,
               lam_selected=lam_star, beta_selected=beta_star,
               lam_rows=lam_rows, beta_rows=beta_rows,
               W_shape=list(R.W.shape), W_bytes=R.state_bytes,
               internal_n=len(use), vocab_size=len(vocab),
               note='λ/β 完全由训练流前 80%/后 20% 内部验证选定；'
                    '评估集未参与；W 为整窗批量闭式解，按 E1 与流式 '
                    'OnlineRidge 逐位等价（可折叠进推理流）')
    json.dump(out, open(os.path.join(EVID, 'select21.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] select21.json')
    return out


if __name__ == '__main__':
    main()
