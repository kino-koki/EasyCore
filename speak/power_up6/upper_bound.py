#!/usr/bin/env python3
"""补充审计：随机/池子可达对照 + pure 集合本身的口径检查。

    python upper_bound.py
"""
import os
import sys
import json
import math
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import round3b as RB            # noqa: E402
import data_axis as DA          # noqa: E402
import generalize as G          # noqa: E402
import speak_words as W         # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    pure = sets['pure']

    # --- pure 集合本身口径：含 unk(0) 的比例 ---
    unk = wd['idx'].get('<unk>', 0)
    with_unk = sum(1 for g in pure if unk in g)
    eval_with_unk = sum(1 for g in eval3 if unk in g)
    train3 = sets['train3']
    print('[purity of the yardstick] pure={} eval3={}'.format(len(pure), len(eval3)))
    print('  pure 含 unk 的 3-gram: {} ({:.4f})'.format(
        with_unk, with_unk / len(pure)))
    print('  eval3 含 unk 的 3-gram: {} ({:.4f})'.format(
        eval_with_unk, eval_with_unk / len(eval3)))
    pure_clean = set(g for g in pure if unk not in g)
    print('  pure_clean (去 unk) =', len(pure_clean))

    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot = time.time() - t0
    pool = RB.build_pool_train(d, m, wd, rank3, ps, n=24)
    G.annotate(pool, wd, sets)
    print('[boot] {:.1f}s'.format(boot))

    # --- 随机从池子选（不用任何重排信息） ---
    groups = list(pool.items())
    rng = np.random.default_rng(20270101)
    reps = 2000
    vals = np.zeros(reps)
    vals_clean = np.zeros(reps)
    for it in range(reps):
        hs, hsc = [], []
        for _, cands in groups:
            c = cands[int(rng.integers(len(cands)))]
            g = c['g3']
            hs.append(len(g & pure) / max(1, len(g)))
            hsc.append(len(g & pure_clean) / max(1, len(g)))
        vals[it] = np.mean(hs)
        vals_clean[it] = np.mean(hsc)
    rnd = dict(reps=reps,
               mean_pure_hit3=round(float(vals.mean()), 4),
               ci95=[round(float(np.percentile(vals, 2.5)), 4),
                     round(float(np.percentile(vals, 97.5)), 4)],
               max_pure_hit3=round(float(vals.max()), 4),
               mean_pure_clean_hit3=round(float(vals_clean.mean()), 4),
               note='完全不重排，随机取每组一个候选')

    # --- oracle 上界（诊断用，引用评估集，绝不用于生成） ---
    orc = []
    for _, cands in groups:
        orc.append(max(len(c['g3'] & pure) / max(1, len(c['g3']))
                       for c in cands))
    oracle = dict(mean=round(float(np.mean(orc)), 4),
                  max=round(float(np.max(orc)), 4),
                  note='假设能看评估集挑最好候选（诊断上界，不落地）')

    bl_pure = T.baselines_eval(wd, pure, n=50)
    bl_clean = T.baselines_eval(wd, pure_clean, n=50)
    out = dict(mode='upper_bound',
               V=d['V'], boot_s=round(boot, 1),
               pure=len(pure), pure_clean=len(pure_clean),
               pure_with_unk=with_unk,
               pure_with_unk_ratio=round(with_unk / len(pure), 4),
               eval3_with_unk_ratio=round(eval_with_unk / len(eval3), 4),
               baselines_pure=bl_pure, baselines_pure_clean=bl_clean,
               random_from_pool=rnd, oracle=oracle,
               best_wn1_pure_hit3=0.0107,
               baseline_unigram=bl_pure['unigram'],
               note='随机/oracle 均为诊断对照；不参与生成、重排或默认配置；'
                    '主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'upper_bound.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[random]', rnd)
    print('[oracle]', oracle)
    print('[baselines] pure={} clean={}'.format(bl_pure, bl_clean))
    return out


if __name__ == '__main__':
    main()
