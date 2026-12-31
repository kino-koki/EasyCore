#!/usr/bin/env python3
"""第十一轮补充：钉死「似然 vs 局部结构」反相关 + 负权重（典型性）对照。

    python corr11.py
"""
import os
import sys
import json
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up10', '/data/workspace/power_up9',
           '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cfg100m as C              # noqa: E402
import byte_power4 as B4         # noqa: E402
import data_axis as DA           # noqa: E402
import generalize as G           # noqa: E402
import opt9 as O9                # noqa: E402
import round3b as RB             # noqa: E402
import power_judge2 as PJ        # noqa: E402
import bridge11 as BR            # noqa: E402
import power_judge2 as PJ2       # noqa: E402
import speak_words as W          # noqa: E402
import talk as T                 # noqa: E402
from easy_adapt import Easy      # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def tier(tag, cfg_model):
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    bi, g4 = O9.train_grams(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    print('\n===== {} ====='.format(tag), flush=True)
    t0 = time.time()
    m = (C.make(dd) if cfg_model == '100m'
         else Easy(V=dd['V'], **dict(B4.CFG)))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    O9.annotate(pool, wd, bi, g4, ref6)
    t2 = time.time()
    se = BR.self_ll(pool, dd, m, wd, lambda p: p, n=16)
    ll_s = time.time() - t2
    print('[self-eval {} {:.1f}s mu={:.4f} sigma={:.4f}]'.format(
        se['n_scored'], ll_s, se['mu'], se['sigma']), flush=True)

    # 相关性：只用训练流 score3 与模型自评（合法），另附评估用诊断相关
    llv, scv, hf, hp = [], [], [], []
    for (ptxt, sd), cands in pool.items():
        for j, c in enumerate(cands[:16]):
            key = (ptxt, sd, j)
            llv.append(se['raw'][key])
            scv.append(c['f']['score3'])
            js = PJ2.to_word_s(c['text'], wd)
            jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
            jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                             bl_pure['unigram'])
            hf.append(jf['G4_hit3']); hp.append(jp['G4_hit3'])
    corr = dict(
        ll_vs_train_score3=round(float(np.corrcoef(llv, scv)[0, 1]), 4),
        ll_vs_full_hit3=round(float(np.corrcoef(llv, hf)[0, 1]), 4),
        ll_vs_pure_hit3=round(float(np.corrcoef(llv, hp)[0, 1]), 4),
        train_score3_vs_full_hit3=round(float(np.corrcoef(scv, hf)[0, 1]), 4),
        n=len(llv),
        note='ll_vs_train_score3 只用训练流与模型分布（合法）；'
             '含 hit3 的两项是评估诊断，不参与生成/重排')
    print('[corr]', corr, flush=True)

    # 负权重（典型性方向）对照
    rows = []
    long_ref = 0.4203 if cfg_model == '100m' else 0.4441
    for wll in (-0.1, -0.3, -0.6, -1.0):
        r = BR.evaluate(pool, wd, eval3, held4, bl_full, bl_pure, sets,
                        BR.CFG, se['z'], wll, boot, int(m.state_bytes),
                        0.0, ll_s, long_ref)
        r['tier'] = tag
        rows.append(r)
        print('  w_ll={:.1f} ALL={} full={:.4f} pure={:.4f} '
              'union={} U={:.4f}'.format(
                  wll, r['ALL'], r['full_hit3'], r['pure_hit3'],
                  r['union_distinct_3grams'], r['U']), flush=True)
    return dict(tier=tag, corr=corr,
                self_eval=dict(mu=se['mu'], sigma=se['sigma'],
                               n=se['n_scored'], wall_s=round(ll_s, 1)),
                negative_rows=rows)


def main():
    a = tier('100m', '100m')
    b = tier('5m', '5m')
    out = dict(mode='corr11', tiers=dict(m100=a, m5=b),
               reference=dict(m100=dict(full=0.5958, pure=0.0020,
                                        ALL=1.0, union=270),
                              m5=dict(full=0.6136, pure=0.0144,
                                      ALL=1.0, union=228)),
               note='负权重作方向对照（典型性 vs 似然）；不落地为默认；'
                    '主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'corr11.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] corr11.json')
    return out


if __name__ == '__main__':
    main()
