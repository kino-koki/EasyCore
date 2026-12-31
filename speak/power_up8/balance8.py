#!/usr/bin/env python3
"""第八轮：多轴全面权衡（降纯度为记录轴）+ 便宜账 + 弱组合项。

    python balance8.py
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
import round3b as RB            # noqa: E402
import data_axis as DA          # noqa: E402
import generalize as G          # noqa: E402
import compose7 as C7           # noqa: E402
import inject as IJ             # noqa: E402
import final_tune3 as FT        # noqa: E402
import speak_words as W         # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def held_bpc(d, m, n=3000):
    mm = copy.deepcopy(m)
    tot, cnt = 0.0, 0
    for tt in d['test'][:n]:
        tot += -float(mm.predict()[int(tt)]) / math.log(2); cnt += 1
        mm.observe(int(tt))
    return round(tot / cnt, 4)


def evaluate_multi(pool, d, m, wd, eval3, held4, bl_full, bl_pure,
                   sets, cs, ref6, cfg, boot, pool_s, tag):
    """多轴评估：主判据 + 纯度记录轴 + 多样性 + bpc + 便宜账。"""
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for c in cands[:cfg['n_cands']]:
            r = c['rank']
            sc = (r['score']
                  + cfg['w_end'] * (1.0 if FT.ends_sentence(c['text']) else 0.0)
                  + cfg.get('w_comp', 0.0) * c.get('composable', 0.0)
                  - cfg['w_copy'] * (0.0 if ref6 is None else
                                     RB.copy_ratio(c, wd, ref6)))
            scored.append((sc, c))
        scored.sort(key=lambda x: -x[0])
        c = scored[0][1]
        js = PJ.to_word_s(c['rank']['text'], wd)
        jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
        jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                         bl_pure['unigram'])
        g = c.get('g3') or G.g3(c['rank']['text'], wd)
        tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(c['rank']['text'])]
        gl = [tuple(tt[i:i + 3]) for i in range(len(tt) - 2)]
        rows.append(dict(text=c['rank']['text'],
                         ALL=jf['ALL'], G1=jf['G1'], G2=jf['G2'],
                         G3=jf['G3'], G4=jf['G4'],
                         full_hit3=jf['G4_hit3'], pure_hit3=jp['G4_hit3'],
                         distinct_ratio=len(set(gl)) / max(1, len(gl)),
                         g3=g))
    n = len(rows)
    fv = np.array([r['full_hit3'] for r in rows], np.float64)
    pv = np.array([r['pure_hit3'] for r in rows], np.float64)
    dv = np.array([r['distinct_ratio'] for r in rows], np.float64)
    union = set()
    for r in rows:
        union |= r['g3']
    rng = np.random.default_rng(20270101)
    bf = rng.choice(fv, (10000, n), replace=True).mean(1)
    return dict(tag=tag, cfg=cfg,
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
                held_bpc=held_bpc(d, m),
                boot_s=round(boot, 1),
                state_bytes=int(m.state_bytes),
                pool_wall_s=round(pool_s, 1))


def grid(d, m, wd, eval3, held4, bl_full, bl_pure, sets, cs,
         rank3, ps, ref6, boot, pool, pool_s, tag):
    out = []
    for nc in (12, 16, 24):
        for wc in (0.0, 0.3, 0.6):
            cfg = dict(n_cands=nc, w_copy=wc, w_end=0.08, w_comp=0.0,
                       p_inject=0.0)
            r = evaluate_multi(pool, d, m, wd, eval3, held4,
                               bl_full, bl_pure, sets, cs, ref6,
                               cfg, boot, pool_s, tag)
            out.append(r)
            print('  {} nc={:2d} wc={:.1f} ALL={} full={:.4f} pure={:.4f} '
                  'div={:.4f} union={} bpc={} boot={}s'.format(
                      tag, nc, wc, r['ALL'], r['full_hit3'], r['pure_hit3'],
                      r['mean_distinct_ratio'], r['union_distinct_3grams'],
                      r['held_bpc'], r['boot_s']))
    return out


def weak_inject(d, m, wd, eval3, held4, bl_full, bl_pure, sets, cs,
                rank3, ps, ref6, boot, ip):
    out = []
    for pj in (0.03, 0.06):
        t0 = time.time()
        pool = IJ.build_pool_compose(d, m, wd, cs, ip, rank3, ps, pj, n=24)
        C7.annotate(pool, wd, sets, cs)
        pool_s = time.time() - t0
        cfg = dict(n_cands=24, w_copy=0.0, w_end=0.08, w_comp=0.0,
                   p_inject=pj)
        r = evaluate_multi(pool, d, m, wd, eval3, held4,
                           bl_full, bl_pure, sets, cs, ref6,
                           cfg, boot, pool_s, 'Q_inject')
        out.append(r)
        print('  Q_inject pj={:.2f} ALL={} full={:.4f} pure={:.4f} '
              'div={:.4f} union={} ({:.1f}s)'.format(
                  pj, r['ALL'], r['full_hit3'], r['pure_hit3'],
                  r['mean_distinct_ratio'], r['union_distinct_3grams'],
                  pool_s))
    return out


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    cs = C7.compose_sets(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)

    # ===== 质量档 =====
    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot_q = time.time() - t0
    t1 = time.time()
    pool_q = RB.build_pool_train(d, m, wd, rank3, ps, n=24)
    C7.annotate(pool_q, wd, sets, cs)
    pool_qs = time.time() - t1
    print('[Q boot {:.1f}s pool {:.1f}s V={} state={}B]'.format(
        boot_q, pool_qs, d['V'], m.state_bytes))
    q = grid(d, m, wd, eval3, held4, bl_full, bl_pure, sets, cs,
             rank3, ps, ref6, boot_q, pool_q, pool_qs, 'Q')
    ip = IJ.build_inject_pool(wd, cs, d)
    qi = weak_inject(d, m, wd, eval3, held4, bl_full, bl_pure, sets, cs,
                     rank3, ps, ref6, boot_q, ip)

    # ===== 便宜档 =====
    dd = dict(d); dd['train'] = d['train'][:50000]
    t0 = time.time(); mc = B4.learn(dd, verbose=False)
    boot_c = time.time() - t0
    t1 = time.time()
    pool_c = RB.build_pool_train(dd, mc, wd, rank3, ps, n=24)
    C7.annotate(pool_c, wd, sets, cs)
    pool_cs = time.time() - t1
    print('[C boot {:.1f}s pool {:.1f}s]'.format(boot_c, pool_cs))
    c = grid(dd, mc, wd, eval3, held4, bl_full, bl_pure, sets, cs,
             rank3, ps, ref6, boot_c, pool_c, pool_cs, 'C')

    out = dict(mode='balance8',
               setup=dict(V=d['V'], state_bytes=int(m.state_bytes),
                          baselines_full=bl_full, baselines_pure=bl_pure,
                          eval3=len(eval3), pure=len(sets['pure']),
                          prompts=len(ps)),
               quality=q, quality_inject=qi, cheap=c,
               current_default=dict(tag='Q', n_cands=24, w_copy=0.0,
                                    w_end=0.08, w_comp=0.0, p_inject=0.0,
                                    ALL=1.0, full_hit3=0.7325,
                                    pure_hit3=0.0, boot_s=60.5,
                                    state_bytes=5505544),
               note='主判据一字未改；pure 降为记录轴不设门槛；'
                    '生成/重排只引用训练流；所有配置同尺子 32 组')
    json.dump(out, open(os.path.join(EVID, 'balance8.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] balance8.json')
    return out


if __name__ == '__main__':
    main()
