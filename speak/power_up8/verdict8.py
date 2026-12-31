#!/usr/bin/env python3
"""第八轮收口：两档 24 句长程确认 + 综合分/Pareto 前沿/推荐默认。

    python verdict8.py
"""
import os
import sys
import json
import math
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import data_axis as DA          # noqa: E402
import generalize as G          # noqa: E402
import compose7 as C7           # noqa: E402
import long_extend as LE        # noqa: E402

EVID = os.path.join(HERE, 'evidence')

W = dict(ALL=0.30, full=0.20, long=0.15, div=0.10, pure=0.05,
         boot=0.10, state=0.10)


def score(r, long_hit3, div_base, boot_ref=14.0, state_ref=5505544):
    terms = dict(
        ALL=min(1.0, r['ALL']),
        full=min(1.0, r['full_hit3'] / 0.7325),
        long=min(1.0, long_hit3 / 0.5292),
        div=min(1.0, r['mean_distinct_ratio'] / div_base),
        pure=min(1.0, r['pure_hit3'] / 0.04594771241830065),
        boot=min(1.0, boot_ref / max(1e-9, r['boot_s'])),
        state=min(1.0, state_ref / max(1e-9, r['state_bytes'])))
    u = sum(W[k] * terms[k] for k in W)
    return round(u, 4), {k: round(v, 4) for k, v in terms.items()}


def long_confirm(d, m, wd, eval3, held4, bl, rank3, ps, tag):
    rows = [LE.one(d, m, wd, eval3, held4, bl, rank3, ps, sd, 24)
            for sd in range(6)]
    s = LE.summarize(rows, bl, 24)
    print('[long {}] words={} hit3={} hit4={} head={} tail={} coh={} '
          'state_const={}'.format(tag, s['mean_words'], s['mean_hit3'],
                                  s['mean_hit4'], s['mean_head_hit3'],
                                  s['mean_tail_hit3'], s['coherent_rate'],
                                  s['state_constant']))
    return dict(tag=tag, mean_hit3=s['mean_hit3'], mean_hit4=s['mean_hit4'],
                mean_words=s['mean_words'], coherent_rate=s['coherent_rate'],
                shape_rate=s['shape_rate'], state_constant=s['state_constant'],
                head=s['mean_head_hit3'], tail=s['mean_tail_hit3'],
                rows=rows)


def dominates(a, b):
    """a 支配 b：所有轴不差且至少一轴更好（越大越好轴取负号统一）。"""
    ka = (a['ALL'], a['full_hit3'], a['mean_distinct_ratio'],
          a['pure_hit3'], -a['held_bpc'], -a['boot_s'],
          -a['state_bytes'], -a['pool_wall_s'])
    kb = (b['ALL'], b['full_hit3'], b['mean_distinct_ratio'],
          b['pure_hit3'], -b['held_bpc'], -b['boot_s'],
          -b['state_bytes'], -b['pool_wall_s'])
    return all(x >= y for x, y in zip(ka, kb)) and any(x > y for x, y in zip(ka, kb))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    b = json.load(open(os.path.join(EVID, 'balance8.json'), encoding='utf-8'))
    div_base = max(r['mean_distinct_ratio'] for r in b['quality'])
    print('[div baseline]', div_base)

    # 两档长程确认（同一分句续写机制，与重排配置无关，按档各一次）
    t0 = time.time(); m = B4.learn(d, verbose=False)
    lq = long_confirm(d, m, wd, eval3, held4, bl, rank3, ps, 'Q')
    dd = dict(d); dd['train'] = d['train'][:50000]
    t0 = time.time(); mc = B4.learn(dd, verbose=False)
    lc = long_confirm(dd, mc, wd, eval3, held4, bl, rank3, ps, 'C')

    # 综合分
    scored = []
    for r in b['quality'] + b['quality_inject']:
        u, t = score(r, lq['mean_hit3'], div_base)
        scored.append(dict(r, U=u, U_terms=t, long_hit3=lq['mean_hit3']))
    for r in b['cheap']:
        u, t = score(r, lc['mean_hit3'], div_base)
        scored.append(dict(r, U=u, U_terms=t, long_hit3=lc['mean_hit3']))
    # 现默认（用上轮已落盘读数作为参照行）
    cur = b['current_default']
    u_cur, t_cur = score(dict(ALL=cur['ALL'], full_hit3=cur['full_hit3'],
                              pure_hit3=cur['pure_hit3'],
                              mean_distinct_ratio=div_base,
                              held_bpc=2.0379, boot_s=cur['boot_s'],
                              state_bytes=cur['state_bytes'],
                              pool_wall_s=30.0),
                         0.4734, div_base)
    print('[U current default]', u_cur)

    scored.sort(key=lambda x: -x['U'])
    print('\n[U top 10]')
    for r in scored[:10]:
        print('  U={:.4f} {} nc={} wc={:.1f} pj={} ALL={} full={:.4f} '
              'pure={:.4f} div={:.4f} bpc={} boot={}s'.format(
                  r['U'], r['tag'], r['cfg']['n_cands'], r['cfg']['w_copy'],
                  r['cfg']['p_inject'], r['ALL'], r['full_hit3'],
                  r['pure_hit3'], r['mean_distinct_ratio'], r['held_bpc'],
                  r['boot_s']))

    # Pareto 前沿（越高越好的轴 + 越低越好的轴，统一为越大越好）
    def key(r):
        return (r['ALL'], r['full_hit3'], r['mean_distinct_ratio'],
                r['pure_hit3'], -r['held_bpc'], -r['boot_s'],
                -r['state_bytes'], -r['pool_wall_s'])
    front = [a for a in scored if not any(dominates(c, a) for c in scored)]
    front.sort(key=lambda x: -x['U'])
    print('\n[Pareto front]', len(front))
    for r in front:
        print('  U={:.4f} {} nc={} wc={:.1f} pj={} ALL={} full={:.4f} '
              'pure={:.4f} boot={}s'.format(
                  r['U'], r['tag'], r['cfg']['n_cands'], r['cfg']['w_copy'],
                  r['cfg']['p_inject'], r['ALL'], r['full_hit3'],
                  r['pure_hit3'], r['boot_s']))

    # 推荐：U 最高且 ALL=1.000（不牺牲冻结主判据）
    elig = [r for r in scored if r['ALL'] >= 1.0]
    rec = max(elig, key=lambda x: x['U']) if elig else scored[0]
    cur_dom = any(dominates(r, dict(cur,
                                    full_hit3=cur['full_hit3'],
                                    mean_distinct_ratio=div_base,
                                    pure_hit3=cur['pure_hit3'],
                                    held_bpc=2.0379,
                                    pool_wall_s=30.0))
                  for r in scored)
    print('\n[recommend]', rec['tag'], rec['cfg'], 'U', rec['U'])
    print('[current dominated by any grid config?]', cur_dom)

    out = dict(mode='verdict8',
               weights=W,
               div_baseline=div_base,
               long_quality=lq, long_cheap=lc,
               U_current_default=u_cur, U_terms_current=t_cur,
               scored=scored, pareto_front=front,
               recommend=dict(tag=rec['tag'], cfg=rec['cfg'], U=rec['U'],
                              ALL=rec['ALL'], full_hit3=rec['full_hit3'],
                              pure_hit3=rec['pure_hit3'],
                              mean_distinct_ratio=rec['mean_distinct_ratio'],
                              held_bpc=rec['held_bpc'],
                              boot_s=rec['boot_s'],
                              state_bytes=rec['state_bytes']),
               current_default_dominated=cur_dom,
               note='U 是显式权重的辅助裁决，不替代任何单轴；'
                    '纯度权重仅 0.05（降纯度的量化体现）；便宜合计 0.20')
    json.dump(out, open(os.path.join(EVID, 'verdict8.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] verdict8.json')
    return out


if __name__ == '__main__':
    main()
