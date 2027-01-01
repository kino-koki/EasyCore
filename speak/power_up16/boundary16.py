#!/usr/bin/env python3
"""第十六轮 T3：把「可组合空间」与「真实未见短语」的规模对比钉成数字。

    python boundary16.py
"""
import os
import sys
import json
import time
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up15', '/data/workspace/power_up14',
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
import generalize as G          # noqa: E402
import data_axis as DA          # noqa: E402
import class16 as C             # noqa: E402

EVID = os.path.join(HERE, 'evidence')
SPECIAL = {0, 1, 2}


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    seq = list(map(int, wd['train']))
    bigr = set(zip(seq, seq[1:]))
    succ = defaultdict(set)
    for a, b in bigr:
        succ[b].add(a)
    # 传递闭包可组合 3-gram：(a,b) 与 (b,c) 都在 bigram
    t0 = time.time()
    comp = set()
    for (b, c) in bigr:
        for a in succ[b]:
            comp.add((a, b, c))
    novel_comp = comp - sets['train3']
    pure_clean = set(g for g in sets['pure'] if not (set(g) & SPECIAL))
    cover = novel_comp & pure_clean
    print('[space] bigram={} transitive_comp={} novel_comp={} '
          '({:.2f}s)'.format(len(bigr), len(comp), len(novel_comp),
                              time.time() - t0), flush=True)
    print('[coverage] pure_clean={} covered={} ratio={:.4f}'.format(
        len(pure_clean), len(cover),
        len(cover) / max(1, len(pure_clean))), flush=True)
    print('[density] real_phrases_per_novel_composable={:.6f}'.format(
        len(cover) / max(1, len(novel_comp))), flush=True)

    c16 = json.load(open(os.path.join(EVID, 'class16.json'),
                         encoding='utf-8'))
    r16 = json.load(open(os.path.join(EVID, 'rerank16.json'),
                         encoding='utf-8'))
    rows = {r['method']: r for r in c16['discrimination']}
    base = r16['grid'][0]
    summary = dict(
        composable_space=len(comp),
        novel_composable=len(novel_comp),
        pure_clean=len(pure_clean),
        pure_covered_by_composable=len(cover),
        coverage_of_pure=round(len(cover) / max(1, len(pure_clean)), 4),
        real_density_in_space=round(len(cover) / max(1, len(novel_comp)), 6),
        auc_composable=rows['composable']['auc_vs_unigram'],
        auc_composable_ci=rows['composable']['auc_ci95'],
        auc_class=rows['class']['auc_vs_unigram'],
        auc_class_ci=rows['class']['auc_ci95'],
        auc_unigram=rows['unigram']['auc_vs_unigram'],
        pure_composable_rate=rows['composable']['mean_pos'],
        random_novel_composable_rate=rows['composable']['mean_neg'],
        generated_comp3=base['comp3'],
        generated_unseen_comp=base['unseen_comp'],
        generated_pure_hit3=base['pure'],
        generated_full_hit3=base['full'],
        note='可组合空间巨大但真实短语极稀疏；生成器已近 100% 可组合，'
             '却仍几乎不命中真实未见短语 → 可组合性是必要非充分条件')
    print('\n[boundary summary]', json.dumps(summary, ensure_ascii=False,
                                             indent=1), flush=True)
    json.dump(dict(mode='boundary16', summary=summary,
                   t1_pass=c16['t1_pass'],
                   t2_passing=r16['passing']),
              open(os.path.join(EVID, 'boundary16.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] boundary16.json')
    return summary


if __name__ == '__main__':
    main()
