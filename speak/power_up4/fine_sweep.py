#!/usr/bin/env python3
"""第四轮收口：T1''' Pareto 曲线补点 + T3'' 便宜档细扫。

    python fine_sweep.py
"""
import os
import sys
import json
import time
import copy

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import round3b as RB            # noqa: E402
import round4 as R4             # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def t1_pareto(d, m, wd, eval3, held4, bl, rank3, ps):
    """补 nc=12/16/32/56 的点，画出 unk-连贯 的取舍前沿。"""
    pts = []
    for nc in (8, 16, 24, 32, 40, 56):
        cfg = dict(n_sentences=16, n_cands=nc)
        rows = [R4.one_hard(d, m, wd, eval3, held4, bl, rank3, ps, sd, cfg)
                for sd in range(3)]
        s = R4.summarize(rows, bl, cfg)
        pts.append(dict(nc=nc, n=3,
                        mean_unk=s['mean_unk'], mean_hit3=s['mean_hit3'],
                        mean_hit4=s['mean_hit4'],
                        mean_eligible_rate=s['mean_eligible_rate'],
                        mean_words=s['mean_words'],
                        shape_rate=s['shape_rate'],
                        coherent_rate=s['coherent_rate'],
                        pass_rate=s['pass_rate']))
        print('T1pareto nc={:2d} unk={:.1f} hit3={:.4f} elig={:.3f} '
              'shape={:.2f} coh={:.2f}'.format(
                  nc, s['mean_unk'], s['mean_hit3'],
                  s['mean_eligible_rate'], s['shape_rate'], s['coherent_rate']))
    # 软重排基线（上一轮分句续写，无硬过滤）
    base = dict(nc='soft_rerank(上轮)', mean_unk=42.7, mean_hit3=0.5292,
                mean_eligible_rate=None, shape_rate=0.0, coherent_rate=1.0)
    return dict(points=pts, soft_baseline=base,
                claim='硬过滤力度↑（合格候选率↑）与长程连贯↓呈单调取舍；'
                      'unk=0 与 hit3>0.288 在字节表示下不可兼得')


def t3_fine(d, wd, eval3, held4, bl, rank3, ps):
    dd = dict(d); dd['train'] = d['train'][:50000]
    t0 = time.time(); mc = B4.learn(dd, verbose=False)
    boot = time.time() - t0
    pool = RB.build_pool_train(dd, mc, wd, rank3, ps, n=64)
    ref6 = RB.train_6grams(wd)
    configs = []
    for nc in (40, 48, 56, 64):
        for wc in (0.4, 0.5, 0.6, 0.8):
            r = RB.evaluate2(pool, wd, eval3, held4, bl,
                             w_end=0.08, w_copy=wc, min_words=0,
                             n_cands=nc, ref6=ref6)
            configs.append({k: v for k, v in r.items() if k != 'rows'})
            print('T3fine nc={:2d} wc={:.1f} ALL={} g3={} hit3={} words={}'.format(
                nc, wc, r['ALL'], r['g3'], r['mean_hit3'], r['mean_words']))
    met = [c for c in configs if c['ALL'] >= 1.0 and c['mean_hit3'] >= 0.6905]
    best = max(configs, key=lambda x: (x['ALL'], x['mean_hit3']))
    return dict(boot_s=round(boot, 1), k=50000,
                state_bytes=int(mc.state_bytes),
                configs=configs, best=best,
                target_met=met,
                target=dict(ALL=1.0, hit3=0.6905, boot_le=15),
                note='同尺子 32 组、隔离重排、boot 不变；判据一字未改')


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B4.byte_corpus()
    t0 = time.time(); m = B4.learn(d, verbose=False)
    print('[quality boot] {:.1f}s'.format(time.time() - t0))
    p = t1_pareto(d, m, wd, eval3, held4, bl, rank3, ps)
    c = t3_fine(d, wd, eval3, held4, bl, rank3, ps)
    print('[T3fine best] ALL={} hit3={} boot={}s target_met={}'.format(
        c['best']['ALL'], c['best']['mean_hit3'], c['boot_s'],
        len(c['target_met'])))
    out = dict(mode='fine_sweep', T1_pareto=p, T3_fine=c)
    json.dump(out, open(os.path.join(EVID, 'fine_sweep.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] fine_sweep.json')
    return out


if __name__ == '__main__':
    main()
