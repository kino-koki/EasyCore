#!/usr/bin/env python3
"""第七轮：训练流 bigram 传递组合（解析可组合性）+ 组合泛化重测。

    python compose7.py
"""
import os
import sys
import json
import math
import time
import copy
from collections import defaultdict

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
import round3b as RB            # noqa: E402
import data_axis as DA          # noqa: E402
import generalize as G          # noqa: E402
import final_tune3 as FT        # noqa: E402
import speak_words as W         # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def compose_sets(wd):
    """只引用训练流：bigram 表 → 可组合新颖 3-gram 闭包。"""
    seq = list(wd['train'])
    bigram = set(tuple(seq[i:i + 2]) for i in range(len(seq) - 1))
    gram3 = set(tuple(seq[i:i + 3]) for i in range(len(seq) - 2))
    prv, nxt = defaultdict(list), defaultdict(list)
    for a, b in bigram:
        nxt[a].append(b)
        prv[b].append(a)
    comp = set()
    for y in set(prv) | set(nxt):
        for a in prv[y]:
            for c in nxt[y]:
                g = (a, y, c)
                if g not in gram3:
                    comp.add(g)
    return dict(bigram=bigram, gram3=gram3, comp=comp,
                nxt=nxt, prv=prv,
                state_bytes_upper=wd['V'] ** 2,
                note='bigram 表可解析重建整个 comp；真正新增的显式可寻址状态'
                     '是 V^2 uint8 表（64 KB），comp 为即时派生、不落盘')


def annotate(pool, wd, sets, cs):
    for cands in pool.values():
        for c in cands:
            g = G.g3(c['text'], wd)
            c['g3'] = g
            n = max(1, len(g))
            c['hit_train3'] = len(g & sets['train3']) / n
            c['hit_rank3'] = len(g & sets['rank3']) / n
            novel = g - sets['train3']
            c['composable'] = len(g & cs['comp']) / n
            c['bad_novel'] = len(novel - cs['comp']) / n
            c['novelty'] = len(novel) / n
            c['n_comp'] = len(g & cs['comp'])
    return pool


def evaluate(pool, wd, eval3, held4, bl_full, bl_pure, sets, cs,
             w_comp=0.0, w_bad=0.0, w_end=0.08, n_cands=24):
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for c in cands[:n_cands]:
            sc = (c['rank']['score']
                  + w_end * (1.0 if FT.ends_sentence(c['text']) else 0.0)
                  + w_comp * c['composable']
                  - w_bad * c['bad_novel'])
            scored.append((sc, c))
        scored.sort(key=lambda x: -x[0])
        c = scored[0][1]
        r = c['rank']
        js = PJ.to_word_s(r['text'], wd)
        jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
        jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                         bl_pure['unigram'])
        rows.append(dict(prompt=ptxt, seed=sd, text=r['text'],
                         full_hit3=jf['G4_hit3'], pure_hit3=jp['G4_hit3'],
                         ALL=jf['ALL'], G1=jf['G1'], G2=jf['G2'],
                         G3=jf['G3'], G4=jf['G4'],
                         composable=c['composable'],
                         bad_novel=c['bad_novel'],
                         novelty=c['novelty'],
                         n_comp=c['n_comp'],
                         n_pure_hits=len(c['g3'] & sets['pure'])))
    n = len(rows)
    fv = np.array([r['full_hit3'] for r in rows], np.float64)
    pv = np.array([r['pure_hit3'] for r in rows], np.float64)
    cv = np.array([r['composable'] for r in rows], np.float64)
    rng = np.random.default_rng(20270101)
    bf = rng.choice(fv, (10000, n), replace=True).mean(1)
    bp = rng.choice(pv, (10000, n), replace=True).mean(1)
    return dict(w_comp=w_comp, w_bad=w_bad, n_cands=n_cands,
                ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                g1=round(sum(r['G1'] for r in rows) / n, 3),
                g2=round(sum(r['G2'] for r in rows) / n, 3),
                g3=round(sum(r['G3'] for r in rows) / n, 3),
                g4=round(sum(r['G4'] for r in rows) / n, 3),
                full_hit3=round(float(fv.mean()), 4),
                full_ci=[round(float(np.percentile(bf, 2.5)), 4),
                         round(float(np.percentile(bf, 97.5)), 4)],
                pure_hit3=round(float(pv.mean()), 4),
                pure_ci=[round(float(np.percentile(bp, 2.5)), 4),
                         round(float(np.percentile(bp, 97.5)), 4)],
                pure_pos=int((pv > bl_pure['unigram']).sum()),
                mean_composable=round(float(cv.mean()), 4),
                mean_bad_novel=round(float(np.mean(
                    [r['bad_novel'] for r in rows])), 4),
                mean_n_comp=round(float(np.mean(
                    [r['n_comp'] for r in rows])), 2),
                mean_n_pure_hits=round(float(np.mean(
                    [r['n_pure_hits'] for r in rows])), 3),
                rows=rows)


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    cs = compose_sets(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)

    # --- 结构证据（只用训练流 + 评估诊断，不参与生成） ---
    struct = dict(
        V=wd['V'], n_train_words=len(wd['train']),
        n_bigram=len(cs['bigram']), n_gram3=len(cs['gram3']),
        n_train3_text=len(sets['train3']),
        n_composable_novel=len(cs['comp']),
        composable_hit_pure=len(cs['comp'] & sets['pure']),
        composable_hit_pure_ratio=round(len(cs['comp'] & sets['pure']) /
                                        max(1, len(cs['comp'])), 4),
        pure_covered=len(cs['comp'] & sets['pure']),
        pure_coverage=round(len(cs['comp'] & sets['pure']) /
                            len(sets['pure']), 4),
        composable_hit_eval3=len(cs['comp'] & eval3),
        state_bytes_upper=cs['state_bytes_upper'],
        state_note=cs['note'],
        note='命中 pure 的比例是评估诊断，绝不参与生成/重排')
    print('[struct]')
    for k, v in struct.items():
        print('  ', k, v)

    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot = time.time() - t0
    print('[boot] {:.1f}s V={} state={}B'.format(boot, d['V'], m.state_bytes))

    pool = RB.build_pool_train(d, m, wd, rank3, ps, n=24)
    annotate(pool, wd, sets, cs)
    # 池子诊断
    allg = set()
    for cands in pool.values():
        for c in cands:
            allg |= c['g3']
    pool_diag = dict(n_cands=sum(len(v) for v in pool.values()),
                     union_3grams=len(allg),
                     union_in_comp=len(allg & cs['comp']),
                     union_in_pure=len(allg & sets['pure']),
                     union_comp_hit_pure=len(allg & cs['comp'] & sets['pure']),
                     comp_real_ratio=round(len(allg & cs['comp'] & sets['pure']) /
                                           max(1, len(allg & cs['comp'])), 4))
    print('[pool diag]', pool_diag)

    # --- 组合扫描 ---
    configs = []
    for wc in (0.0, 0.1, 0.3, 0.6, 1.0):
        for wb in (0.0, 0.3):
            r = evaluate(pool, wd, eval3, held4, bl_full, bl_pure,
                         sets, cs, w_comp=wc, w_bad=wb)
            configs.append({k: v for k, v in r.items() if k != 'rows'})
            print('wc={:.1f} wb={:.1f} ALL={} full={} pure={:.4f} '
                  'comp={:.4f} bad={:.4f} n_comp={:.1f}'.format(
                      wc, wb, r['ALL'], r['full_hit3'], r['pure_hit3'],
                      r['mean_composable'], r['mean_bad_novel'],
                      r['mean_n_comp']))
    out = dict(mode='compose7',
               setup=dict(V=d['V'], boot_s=round(boot, 1),
                          state_bytes=int(m.state_bytes),
                          baselines_full=bl_full, baselines_pure=bl_pure,
                          eval3=len(eval3), pure=len(sets['pure']),
                          prompts=len(ps)),
               struct=struct, pool_diag=pool_diag, configs=configs,
               prev=dict(pure_best=0.0107, random_ci=[0.0014, 0.0207],
                         unigram_baseline=0.04594771241830065,
                         full_hit3=0.7325, ALL=1.0),
               note='comp 只由训练流 bigram 解析派生；评估集绝不参与生成/重排；'
                    '主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'compose7.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] compose7.json')
    return out


if __name__ == '__main__':
    main()
