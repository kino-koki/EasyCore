#!/usr/bin/env python3
"""第二十三轮：训练流内部验证选 β（提议分布温度）+ epoch 判别诊断。

β 完全由训练流内部 logQ 曲线给定；epoch 判别曲线是**只读诊断**，
明确不用于选参、不作通过判据（主判据仍是 select23 选出的 epoch=1）。

    python select_beta23.py
"""
import os
import sys
import json
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up22', '/data/workspace/power_up21',
           '/data/workspace/power_up20', '/data/workspace/power_up19',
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

import train23 as T23             # noqa: E402
import ridge21 as R21             # noqa: E402
import power_judge2 as PJ         # noqa: E402
import generalize as G            # noqa: E402
import data_axis as DA            # noqa: E402

EVID = os.path.join(HERE, 'evidence')
BETAS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
SPECIAL = {0, 1, 2}


def logq_row(M, a, b, vocab, beta):
    lp = M.score(a, b)          # (V,) log softmax
    z = beta * lp[vocab]
    z -= z.max()
    p = np.exp(z); p /= p.sum()
    return np.log(np.maximum(p, 1e-12)), p


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    seq = list(map(int, wd['train']))
    n = int(len(seq) * .8)
    fit, hold = seq[:n], seq[n:]
    a, b, c = T23.triples(fit)
    ha, hb, hc = T23.triples(hold)
    fit3 = set(zip(a.tolist(), b.tolist(), c.tolist()))
    mask = np.array([g not in fit3 for g in
                     zip(ha.tolist(), hb.tolist(), hc.tolist())])
    use = list(zip(ha[mask].tolist(), hb[mask].tolist(), hc[mask].tolist()))
    C1 = Counter(fit)
    vocab = np.array([v for v in range(wd['V'])
                      if v not in SPECIAL and C1[v] > 0], int)
    sel = json.load(open(os.path.join(EVID, 'select23.json'),
                         encoding='utf-8'))
    ep = sel['epoch_selected']
    # 重建选定 epoch 的权重
    M = T23.TinyLM(); rng = np.random.default_rng(T23.SEED)
    for _ in range(ep):
        idx = rng.permutation(len(a))
        for s in range(0, len(idx), T23.BATCH):
            j = idx[s:s + T23.BATCH]
            M.step(a[j], b[j], c[j])
    print('[β selection] epoch={} internal_novel={} vocab={}'.format(
        ep, len(use), len(vocab)), flush=True)
    rows = []
    for beta in BETAS:
        vals = []
        for aa, bb, cc in use:
            lg, _ = logq_row(M, aa, bb, vocab, beta)
            j = int(np.where(vocab == cc)[0][0]) if cc in vocab else -1
            vals.append(lg[j] if j >= 0 else np.log(1. / len(vocab)))
        v = float(np.mean(vals))
        rows.append(dict(beta=beta, mean_logq=round(v, 6)))
        print('  β={:>5.0f} internal mean logQ(true c)={:.6f}'.format(
            beta, v), flush=True)
    beta_star = max(rows, key=lambda x: x['mean_logq'])['beta']
    print('  [β selected by TRAIN-STREAM INTERNAL]', beta_star, flush=True)

    # epoch 判别曲线：只读诊断，不用于选参（主判据仍 epoch=1）
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    pure = [g for g in sets['pure'] if not (set(g) & SPECIAL)]
    pr = np.array([C1[v] for v in vocab], float); pr /= pr.sum()
    rng2 = np.random.default_rng(20270101)
    all3 = set(Counter(zip(seq, seq[1:], seq[2:])))
    neg = []
    while len(neg) < len(pure):
        g = tuple(int(x) for x in rng2.choice(vocab, 3, p=pr))
        if g not in all3 and g not in eval3:
            neg.append(g)
    Mc = T23.TinyLM(); rng3 = np.random.default_rng(T23.SEED)
    diag = []
    print('\n[epoch discrimination curve: READ-ONLY DIAGNOSTIC, '
          'NOT used for selection]', flush=True)
    for e in range(1, T23.EPOCHS + 1):
        idx = rng3.permutation(len(a))
        for s in range(0, len(idx), T23.BATCH):
            j = idx[s:s + T23.BATCH]
            Mc.step(a[j], b[j], c[j])
        A = R21.auc(Mc.score_batch(pure), Mc.score_batch(neg))
        diag.append(dict(epoch=e, auc=round(A, 4)))
        print('  ep{:02d} AUC={:.4f}'.format(e, A), flush=True)

    out = dict(mode='select_beta23', epoch=ep, betas=BETAS,
               beta_selected=beta_star, beta_rows=rows,
               epoch_diagnostic=diag,
               diagnostic_note='epoch→AUC 曲线仅作只读诊断，'
                              '不用于选参、不作通过判据；'
                              '正式 T1 仍用 select23 内部验证选出的 epoch=1',
               n_internal_novel=len(use), vocab_size=len(vocab),
               note='β 由训练流内部 logQ 曲线选定，评估集未参与')
    json.dump(out, open(os.path.join(EVID, 'select_beta23.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] select_beta23.json')
    return out


if __name__ == '__main__':
    main()
