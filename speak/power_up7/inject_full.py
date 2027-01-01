#!/usr/bin/env python3
"""补充对照：去掉 top-20000 截断，用全量 229030 个解析组合片段注入。

排除「失败是 top-N 截断造成的实现选择」这一替代解释。

    python inject_full.py
"""
import os
import sys
import json
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import data_axis as DA          # noqa: E402
import generalize as G          # noqa: E402
import compose7 as C7           # noqa: E402
import inject as IJ             # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def full_pool(wd, cs, d):
    seq = list(wd['train'])
    bi = Counter(tuple(seq[i:i + 2]) for i in range(len(seq) - 1))
    frags, ws = [], []
    for g in cs['comp']:
        s = bi.get((g[0], g[1]), 0) + bi.get((g[1], g[2]), 0)
        if s <= 0:
            continue
        raw = ' '.join(wd['inv'][t] for t in g).encode('utf-8')
        if all(b in d['idx'] for b in raw) and all(c < 128 for c in raw):
            frags.append(raw); ws.append(s)
    w = np.asarray(ws, np.float64); w /= w.sum()
    return dict(frags=frags, prob=w, n_kept=len(frags))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    cs = C7.compose_sets(wd)
    ip = full_pool(wd, cs, d)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    print('[full inject pool]', ip['n_kept'])
    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot = time.time() - t0
    print('[boot] {:.1f}s'.format(boot))
    rows = []
    for pj in (0.15, 0.30):
        t1 = time.time()
        pool = IJ.build_pool_compose(d, m, wd, cs, ip, rank3, ps, pj, n=24)
        C7.annotate(pool, wd, sets, cs)
        r = C7.evaluate(pool, wd, eval3, held4, bl_full, bl_pure,
                        sets, cs, w_comp=0.0, w_bad=0.0)
        allg = set(); ni = []
        for cands in pool.values():
            for c in cands:
                allg |= c['g3']; ni.append(c['n_inject'])
        row = {k: v for k, v in r.items() if k != 'rows'}
        row.update(p_inject=pj, n_frags=ip['n_kept'],
                   mean_inject=round(float(np.mean(ni)), 2),
                   union_comp=len(allg & cs['comp']),
                   union_pure=len(allg & sets['pure']),
                   union_comp_hit_pure=len(allg & cs['comp'] & sets['pure']),
                   pool_s=round(time.time() - t1, 1))
        rows.append(row)
        print('pj={:.2f} ALL={} full={} pure={:.4f} comp={:.4f} '
              'union_comp={} union_pure={}'.format(
                  pj, row['ALL'], row['full_hit3'], row['pure_hit3'],
                  row['mean_composable'], row['union_comp'],
                  row['union_pure']))
    out = dict(mode='inject_full', boot_s=round(boot, 1),
               n_frags=ip['n_kept'], rows=rows,
               topn_reference=dict(n_frags=20000,
                                   p015=dict(ALL=0.906, pure=0.0045,
                                             union_comp=1457, union_pure=39),
                                   p030=dict(ALL=0.812, pure=0.0073,
                                             union_comp=1297, union_pure=40)),
               note='排除 top-N 截断解释；其余口径与 inject.py 完全相同')
    json.dump(out, open(os.path.join(EVID, 'inject_full.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] inject_full.json')
    return out


if __name__ == '__main__':
    main()
