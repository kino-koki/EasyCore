#!/usr/bin/env python3
"""第十轮主实验：100M 档 vs 5.5MB 全面档，逐轴同尺子对照。

    python scale100m.py
"""
import os
import sys
import json
import math
import time
import copy
import resource

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cfg100m as C              # noqa: E402
import data_axis as DA           # noqa: E402
import generalize as G           # noqa: E402
import opt9 as O9                # noqa: E402
import round3b as RB             # noqa: E402
import power_judge2 as PJ        # noqa: E402
import long_extend as LE         # noqa: E402
import speak_words as W          # noqa: E402
import talk as T                 # noqa: E402

EVID = os.path.join(HERE, 'evidence')

CFG = dict(n_cands=16, w_copy=0.6, w_end=0.08, w_unk=0.25,
           w_bi=0.2, w_4=0.0, w_len=0.0)   # 第九轮支配配置，一字不改


def held_bpc(d, m, n=3000):
    mm = copy.deepcopy(m)
    tot, cnt = 0.0, 0
    for tt in d['test'][:n]:
        tot += -float(mm.predict()[int(tt)]) / math.log(2); cnt += 1
        mm.observe(int(tt))
    return round(tot / cnt, 4)


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    bi, g4 = O9.train_grams(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)

    print('=== construct + 50k prequential boot ===')
    t0 = time.time()
    m = C.make(dd)
    ctor = time.time() - t0
    t1 = time.time()
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t1
    print('[ctor {:.2f}s boot {:.2f}s total {:.2f}s]'.format(
        ctor, boot, ctor + boot))
    led = C.ledger(m)
    print('[ledger] total={:,} deep={:.2f}% K={} order={} cap={} idx={}'.format(
        led['total'], led['dominant_pct'] * 100, led['K'],
        led['deep_order'], led['cap_mult'], led['idx_mode']))
    cap = C.cap_headroom(m)
    print('[cap] max nnz/C = {:.4f}, overflow={}'.format(
        max(x['nnz_per_C'] for x in cap), any(x['overflow'] for x in cap)))
    print('[rss after boot] {} KB'.format(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

    hb = held_bpc(dd, m)
    print('[held-out prequential bpc]', hb)

    print('\n=== 32-group frozen metric (same pool builder, only model tier differs) ===')
    t1 = time.time()
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    pool_s = time.time() - t1
    O9.annotate(pool, wd, bi, g4, ref6)
    print('[pool] {} groups x {} cands, {:.1f}s'.format(
        len(pool), len(next(iter(pool.values()))), pool_s))
    # 长程先实测 6 trials x 24 句（与第九轮同口径）
    print('\n=== long confirmation (6 trials x 24 sentences) ===')
    lrows = [LE.one(dd, m, wd, eval3, held4, bl, rank3, ps, sd, 24)
             for sd in range(6)]
    ls = LE.summarize(lrows, bl, 24)
    print('  words={} hit3={} hit4={} head={} tail={} coh={} state_const={}'.format(
        ls['mean_words'], ls['mean_hit3'], ls['mean_hit4'],
        ls['mean_head_hit3'], ls['mean_tail_hit3'],
        ls['coherent_rate'], ls['state_constant']))

    DIV_BASE = 0.9976
    ctx = dict(wd=wd, eval3=eval3, held4=held4, bl_full=bl_full,
               bl_pure=bl_pure, sets=sets, boot=boot,
               state=int(m.state_bytes), pool_s=pool_s,
               long_hit3=ls['mean_hit3'], div_base=DIV_BASE)
    main_row = O9.evaluate(pool, **ctx, cfg=CFG)
    main_row['held_bpc'] = hb
    print('\n[main row] ALL={} g1..g4={}/{}/{}/{} full={:.4f} pure={:.4f} '
          'div={:.4f} union={} U={:.4f}'.format(
              main_row['ALL'], main_row['g1'], main_row['g2'],
              main_row['g3'], main_row['g4'], main_row['full_hit3'],
              main_row['pure_hit3'], main_row['mean_distinct_ratio'],
              main_row['union_distinct_3grams'], main_row['U']))

    # 5.5MB 参照（第九轮同口径落盘读数）
    ref5 = json.load(open('/data/workspace/power_up9/evidence/opt9.json',
                          encoding='utf-8'))['baseline']
    ref5u = json.load(open('/data/workspace/power_up9/evidence/usability9.json',
                           encoding='utf-8'))
    print('\n=== axis-by-axis vs 5.5MB balanced tier ===')
    cmp = [
        ('state_bytes', ref5['state_bytes'], main_row['state_bytes']),
        ('boot_s', ref5['boot_s'], main_row['boot_s']),
        ('pool_wall_s', ref5['pool_wall_s'], main_row['pool_wall_s']),
        ('ALL', ref5['ALL'], main_row['ALL']),
        ('full_hit3', ref5['full_hit3'], main_row['full_hit3']),
        ('pure_hit3', ref5['pure_hit3'], main_row['pure_hit3']),
        ('mean_distinct_ratio', ref5['mean_distinct_ratio'],
         main_row['mean_distinct_ratio']),
        ('union_distinct_3grams', ref5['union_distinct_3grams'],
         main_row['union_distinct_3grams']),
        ('held_bpc', 2.2790, hb),
        ('long_hit3', ref5u['long_confirm']['mean_hit3'], ls['mean_hit3']),
        ('long_hit4', ref5u['long_confirm']['mean_hit4'], ls['mean_hit4']),
        ('long_words', ref5u['long_confirm']['mean_words'], ls['mean_words']),
        ('U', ref5['U'], main_row['U'])]
    for k, a, b in cmp:
        print('  {:24s} {:>14} -> {:>14}'.format(k, a, b))

    out = dict(mode='scale100m',
               cfg_model=C.CFG100M, cfg_rerank=CFG,
               setup=dict(V=dd['V'], k=50000,
                          baselines_full=bl_full, baselines_pure=bl_pure),
               ctor_s=round(ctor, 2), boot_s=round(boot, 2),
               ledger=led, cap_headroom=cap,
               rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               held_bpc=hb,
               pool_wall_s=round(pool_s, 1),
               long=dict(mean_words=ls['mean_words'],
                         mean_hit3=ls['mean_hit3'], mean_hit4=ls['mean_hit4'],
                         head=ls['mean_head_hit3'], tail=ls['mean_tail_hit3'],
                         coherent_rate=ls['coherent_rate'],
                         shape_rate=ls['shape_rate'],
                         state_constant=ls['state_constant'],
                         rows=lrows),
               main_row=main_row,
               ref_5m=dict(opt9_baseline=ref5,
                           usability=dict(cold_boot=ref5u['cold_start']['mean_boot_s'],
                                          first_ms=ref5u['cold_start']['mean_first_ms'],
                                          chat_ALL=ref5u['chat']['ALL'],
                                          chat_hit3=ref5u['chat']['mean_hit3'],
                                          long_wall=ref5u['long_mode']['wall_s'],
                                          long_words=ref5u['long_mode']['n_words'],
                                          peak_rss_kb=ref5u['peak_rss_kb'],
                                          long_confirm=ref5u['long_confirm'])),
               comparison=[dict(axis=k, v5=a, v100=b) for k, a, b in cmp],
               note='同一池构造器/重排配置/判据/语料；唯一变量是模型状态档位'
                    '（5.5MB max 档 -> 98.76MB ultra 档）；U 权重沿用 FREEZE8')
    json.dump(out, open(os.path.join(EVID, 'scale100m.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] scale100m.json')
    return out


if __name__ == '__main__':
    main()
