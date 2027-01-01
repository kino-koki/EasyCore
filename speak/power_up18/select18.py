#!/usr/bin/env python3
"""第十八轮：训练流内部验证选 λ（评估集绝不参与）。

对训练流后 20% 的每个 (a,b,真实c)，按
q(c) ∝ exp(λ·bridge(a,b,c)) 算真实 c 的平均对数概率增益；
闭式、解析、只用训练流 C1/C2。

    python select18.py
"""
import os
import sys
import json
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up17', '/data/workspace/power_up16',
           '/data/workspace/power_up15', '/data/workspace/power_up14',
           '/data/workspace/power_up13', '/data/workspace/power_up12',
           '/data/workspace/power_up11', '/data/workspace/power_up10',
           '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import power_judge2 as PJ       # noqa: E402
import speak_words as W         # noqa: E402

EVID = os.path.join(HERE, 'evidence')
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 4.0]


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    seq = list(map(int, wd['train']))
    V = wd['V']
    n = int(len(seq) * 0.8)
    fit, hold = seq[:n], seq[n:]
    C1 = Counter(fit)
    C2 = Counter(zip(fit, fit[1:]))
    vocab = [v for v in range(V) if C1[v] > 0 and v not in (0, 1, 2)]
    # 预计算 bridge(a,b,c) 只依赖 C2[(a,b)], C2[(b,c)], C1[b]
    def bridge(a, b, c):
        x, y, nb = C2[(a, b)], C2[(b, c)], C1[b]
        return float(np.log1p(x / (nb + 1)) + np.log1p(y / (nb + 1)))
    triples = list(zip(hold, hold[1:], hold[2:]))
    # 内部 held-out 中 (a,b) 在 fit 里出现过的子集
    use = [t for t in triples if C2[(t[0], t[1])] > 0]
    print('[internal] fit={} hold={} triples={} usable={} vocab={}'.format(
        len(fit), len(hold), len(triples), len(use), len(vocab)), flush=True)

    # 对每个 (a,b) 缓存候选 c 的 bridge 向量
    cache = {}
    for a, b, c in use:
        k = (a, b)
        if k not in cache:
            z = np.array([bridge(a, b, cc) for cc in vocab], np.float64)
            cache[k] = z
    rows = []
    print('\n=== internal λ selection (TRAIN STREAM ONLY) ===', flush=True)
    for lam in LAMBDAS:
        vals = []
        for a, b, c in use:
            z = lam * cache[(a, b)]
            z = z - z.max()
            p = np.exp(z); p /= p.sum()
            j = vocab.index(c) if c in vocab else -1
            vals.append(np.log(max(p[j] if j >= 0 else 1.0 / len(vocab), 1e-12)))
        v = float(np.mean(vals))
        rows.append(dict(lam=lam, mean_logprob=round(v, 6)))
        print('  λ={:.1f} internal mean logP(true c)={:.6f}'.format(lam, v),
              flush=True)
    best = max(rows, key=lambda r: r['mean_logprob'])
    print('  [selected λ by TRAIN-ONLY criterion]', best, flush=True)

    out = dict(mode='select18', lambdas=LAMBDAS, rows=rows,
               selected_lambda=best['lam'],
               internal_n=len(use), vocab_size=len(vocab),
               note='λ 完全由训练流内部 held-out 的 bridge 偏置条件似然选定；'
                    '评估集信息未参与；q(c) ∝ exp(λ·bridge(a,b,c))')
    json.dump(out, open(os.path.join(EVID, 'select18.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] select18.json')
    return out


if __name__ == '__main__':
    main()
