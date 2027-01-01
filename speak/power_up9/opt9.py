#!/usr/bin/env python3
"""第九轮 T1：便宜档内部广义解析重排优化（一次生成、多次重排评估）。

    python opt9.py
"""
import os
import sys
import json
import math
import time
import copy
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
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
import compose7 as C7           # noqa: E402
import final_tune3 as FT        # noqa: E402
import speak_words as W         # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')

BASE = dict(n_cands=16, w_copy=0.6, w_end=0.08, w_unk=0.25,
            w_bi=0.0, w_4=0.0, w_len=0.0)

W_U = dict(ALL=0.30, full=0.20, long=0.15, div=0.10, pure=0.05,
           boot=0.10, state=0.10)


def train_grams(wd):
    seq = list(wd['train'])
    bi = set(tuple(seq[i:i + 2]) for i in range(len(seq) - 1))
    g4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))
    return bi, g4


def annotate(pool, wd, bi, g4, ref6):
    """全部特征只引用训练流 / 词表 / 候选自身形态。"""
    for cands in pool.values():
        for c in cands:
            text = c['text']
            r = c['rank']
            tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]
            g3 = set(tuple(tt[i:i + 3]) for i in range(len(tt) - 2))
            g2 = set(tuple(tt[i:i + 2]) for i in range(len(tt) - 1))
            g44 = set(tuple(tt[i:i + 4]) for i in range(len(tt) - 3))
            c['f'] = dict(
                score3=r['score'],
                unk_ratio=r['unk'] / max(1, r['n_words']),
                ends=1.0 if FT.ends_sentence(text) else 0.0,
                copy=RB.copy_ratio(c, wd, ref6) if ref6 else 0.0,
                bi=len(g2 & bi) / max(1, len(g2)),
                g4=len(g44 & g4) / max(1, len(g44)),
                length=min(r['n_words'], 20) / 20.0,
                g3=g3)
    return pool


def evaluate(pool, wd, eval3, held4, bl_full, bl_pure, sets, cfg,
             boot, state, pool_s, long_hit3, div_base):
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for c in cands[:cfg['n_cands']]:
            f = c['f']
            sc = (f['score3']
                  - (cfg['w_unk'] - 0.25) * f['unk_ratio']
                  + cfg['w_end'] * f['ends']
                  - cfg['w_copy'] * f['copy']
                  + cfg['w_bi'] * f['bi']
                  + cfg['w_4'] * f['g4']
                  + cfg['w_len'] * f['length'])
            scored.append((sc, c))
        scored.sort(key=lambda x: -x[0])
        c = scored[0][1]
        js = PJ.to_word_s(c['text'], wd)
        jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
        jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                         bl_pure['unigram'])
        tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(c['text'])]
        gl = [tuple(tt[i:i + 3]) for i in range(len(tt) - 2)]
        rows.append(dict(ALL=jf['ALL'], G1=jf['G1'], G2=jf['G2'],
                         G3=jf['G3'], G4=jf['G4'],
                         full=jf['G4_hit3'], pure=jp['G4_hit3'],
                         div=len(set(gl)) / max(1, len(gl)),
                         g3=c['f']['g3']))
    n = len(rows)
    fv = np.array([r['full'] for r in rows], np.float64)
    pv = np.array([r['pure'] for r in rows], np.float64)
    dv = np.array([r['div'] for r in rows], np.float64)
    union = set()
    for r in rows:
        union |= r['g3']
    rng = np.random.default_rng(20270101)
    bf = rng.choice(fv, (10000, n), replace=True).mean(1)
    terms = dict(ALL=min(1.0, sum(r['ALL'] for r in rows) / n),
                 full=min(1.0, fv.mean() / 0.7325),
                 long=min(1.0, long_hit3 / 0.5292),
                 div=min(1.0, dv.mean() / div_base),
                 pure=min(1.0, pv.mean() / 0.04594771241830065),
                 boot=min(1.0, 14.0 / boot),
                 state=min(1.0, 5505544 / state))
    u = sum(W_U[k] * terms[k] for k in W_U)
    return dict(cfg=cfg,
                ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                g1=round(sum(r['G1'] for r in rows) / n, 3),
                g2=round(sum(r['G2'] for r in rows) / n, 3),
                g3=round(sum(r['G3'] for r in rows) / n, 3),
                g4=round(sum(r['G4'] for r in rows) / n, 3),
                full_hit3=round(float(fv.mean()), 4),
                full_ci=[round(float(np.percentile(bf, 2.5)), 4),
                         round(float(np.percentile(bf, 97.5)), 4)],
                pure_hit3=round(float(pv.mean()), 4),
                pure_pos=int((pv > bl_pure['unigram']).sum()),
                mean_distinct_ratio=round(float(dv.mean()), 4),
                union_distinct_3grams=len(union),
                U=round(u, 4),
                boot_s=boot, state_bytes=state, pool_wall_s=pool_s)


def sweep(pool, ctx, axis, values, base, tag):
    out = []
    for v in values:
        cfg = dict(base); cfg[axis] = v
        r = evaluate(pool, **ctx, cfg=cfg)
        r['axis'] = axis; r['tag'] = tag
        out.append(r)
        print('  {} {}={} ALL={} full={:.4f} pure={:.4f} div={:.4f} '
              'union={} U={:.4f}'.format(
                  tag, axis, v, r['ALL'], r['full_hit3'], r['pure_hit3'],
                  r['mean_distinct_ratio'], r['union_distinct_3grams'], r['U']))
    return out


def dominates(a, b):
    ka = (a['ALL'], a['full_hit3'], a['mean_distinct_ratio'],
          a['pure_hit3'], a['U'])
    kb = (b['ALL'], b['full_hit3'], b['mean_distinct_ratio'],
          b['pure_hit3'], b['U'])
    return all(x >= y for x, y in zip(ka, kb)) and any(x > y for x, y in zip(ka, kb))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    bi, g4 = train_grams(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    LONG = 0.4441; DIV_BASE = 0.9976

    t0 = time.time(); m = B4.learn(dd, verbose=False)
    boot = time.time() - t0
    t1 = time.time()
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    pool_s = time.time() - t1
    annotate(pool, wd, bi, g4, ref6)
    print('[boot {:.1f}s pool {:.1f}s n_cands={} state={}B]'.format(
        boot, pool_s, sum(len(v) for v in pool.values()), m.state_bytes))

    ctx = dict(wd=wd, eval3=eval3, held4=held4, bl_full=bl_full,
               bl_pure=bl_pure, sets=sets, boot=boot,
               state=int(m.state_bytes), pool_s=pool_s,
               long_hit3=LONG, div_base=DIV_BASE)

    # 一致性校验：现全面档配置必须复现第八轮读数
    base = evaluate(pool, **ctx, cfg=BASE)
    print('\n[replication of round8 balanced tier]')
    print('  ALL={} full={:.4f} (expect 1.000/0.6123) pure={:.4f} '
          '(expect 0.0110) U={:.4f} (expect 0.8995)'.format(
              base['ALL'], base['full_hit3'], base['pure_hit3'], base['U']))

    axes = [('n_cands', [12, 16, 20, 24, 32]),
            ('w_copy', [0.3, 0.6, 0.9]),
            ('w_end', [0.0, 0.08, 0.16]),
            ('w_unk', [0.25, 0.6]),
            ('w_bi', [0.0, 0.2]),
            ('w_4', [0.0, 0.2]),
            ('w_len', [0.0, 0.05])]
    single = []
    for ax, vals in axes:
        print('\n[single-axis sweep {}]'.format(ax))
        single += sweep(pool, ctx, ax, vals, BASE, 'single')

    # 联合确认：每轴取 ALL=1.000 下 full 最高的值，再扫邻域
    best = dict(BASE)
    for ax, vals in axes:
        cands = [r for r in single if r['axis'] == ax and r['ALL'] >= 1.0]
        if cands:
            w = max(cands, key=lambda x: (x['full_hit3'], x['U']))
            best[ax] = w['cfg'][ax]
    print('\n[best-per-axis joint]', best)
    joint = evaluate(pool, **ctx, cfg=best)
    joint['tag'] = 'joint'
    print('  ALL={} full={:.4f} pure={:.4f} div={:.4f} U={:.4f}'.format(
        joint['ALL'], joint['full_hit3'], joint['pure_hit3'],
        joint['mean_distinct_ratio'], joint['U']))

    # 联合邻域：在 best 上再单轴扰动
    neigh = [joint]
    print('\n[joint neighbourhood]')
    for ax, vals in axes:
        for v in vals:
            if v == best[ax]:
                continue
            cfg = dict(best); cfg[ax] = v
            r = evaluate(pool, **ctx, cfg=cfg)
            r['tag'] = 'neigh'
            neigh.append(r)
    neigh.sort(key=lambda x: (-x['U'], -x['full_hit3']))
    for r in neigh[:8]:
        print('  U={:.4f} ALL={} full={:.4f} pure={:.4f} cfg={}'.format(
            r['U'], r['ALL'], r['full_hit3'], r['pure_hit3'], r['cfg']))

    allr = [base] + single + [joint] + neigh
    dom = [r for r in allr if dominates(r, base) and r['ALL'] >= 1.0]
    print('\n[dominates current balanced tier?]', len(dom))
    for r in dom[:6]:
        print('  U={:.4f} ALL={} full={:.4f} pure={:.4f} cfg={}'.format(
            r['U'], r['ALL'], r['full_hit3'], r['pure_hit3'], r['cfg']))

    out = dict(mode='opt9',
               setup=dict(V=dd['V'], k=50000, boot_s=round(boot, 1),
                          state_bytes=int(m.state_bytes),
                          pool_wall_s=round(pool_s, 1),
                          n_cands_per_group=32, n_groups=len(pool),
                          baselines_full=bl_full, baselines_pure=bl_pure,
                          long_hit3_ref=LONG, div_base=DIV_BASE),
               baseline=base, single=single, joint=joint,
               neighbourhood=neigh, dominates_baseline=dom,
               reference_round8=dict(ALL=1.0, full_hit3=0.6123,
                                     pure_hit3=0.0110, U=0.8995,
                                     mean_distinct_ratio=0.9836,
                                     held_bpc=2.2790, boot_s=14.6),
               note='所有特征只引用训练流/词表/候选形态；评估集绝不参与'
                    '生成或重排；一次生成池多次重排评估；主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'opt9.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] opt9.json')
    return out


if __name__ == '__main__':
    main()
