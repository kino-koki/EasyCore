#!/usr/bin/env python3
"""第十一轮：模型自评重排（LM likelihood rerank），两档桥接检验。

    python bridge11.py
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
import long_extend as LE         # noqa: E402
import speak_words as W          # noqa: E402
import talk as T                 # noqa: E402

EVID = os.path.join(HERE, 'evidence')

CFG = dict(n_cands=16, w_copy=0.6, w_end=0.08, w_unk=0.25,
           w_bi=0.2, w_4=0.0, w_len=0.0)   # 第九轮支配配置

W_U = dict(ALL=0.30, full=0.20, long=0.15, div=0.10, pure=0.05,
           boot=0.10, state=0.10)
DIV_BASE = 0.9976


def self_ll(pool, d, m, wd, prime_prompt, n=16):
    """模型自评：只用自身 predict()，副本 teacher-forcing，不写回主状态。

    返回每候选 ll/byte 的池内 z 分（只用候选自身集合，不引用评估集）。
    """
    raw = {}
    for (ptxt, sd), cands in pool.items():
        for j, c in enumerate(cands[:n]):
            mm = copy.deepcopy(m)
            B4.prime(mm, d, prime_prompt(ptxt))
            ll, nb = 0.0, 0
            for b in c['text'].encode('utf-8'):
                t = d['idx'].get(b)
                if t is None:
                    break
                ll += float(mm.predict()[int(t)]); nb += 1
                mm.observe(int(t))
            raw[(ptxt, sd, j)] = ll / max(1, nb)
    vals = np.asarray(list(raw.values()), np.float64)
    mu, sd_ = float(vals.mean()), float(vals.std())
    if sd_ < 1e-12:
        sd_ = 1.0
    z = {k: (v - mu) / sd_ for k, v in raw.items()}
    return dict(z=z, raw=raw, mu=mu, sigma=sd_,
                n_scored=len(raw),
                note='teacher-forcing 自评只用模型 predict()；'
                     '在副本上进行、不写回主状态；z 归一化只用候选自身集合')


def evaluate(pool, wd, eval3, held4, bl_full, bl_pure, sets,
             cfg, llz, w_ll, boot, state, pool_s, ll_s, long_hit3):
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for j, c in enumerate(cands[:cfg['n_cands']]):
            f = c['f']
            sc = (f['score3']
                  - (cfg['w_unk'] - 0.25) * f['unk_ratio']
                  + cfg['w_end'] * f['ends']
                  - cfg['w_copy'] * f['copy']
                  + cfg['w_bi'] * f['bi']
                  + cfg['w_4'] * f['g4']
                  + cfg['w_len'] * f['length']
                  + w_ll * llz.get((ptxt, sd, j), 0.0))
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
                 div=min(1.0, dv.mean() / DIV_BASE),
                 pure=min(1.0, pv.mean() / 0.04594771241830065),
                 boot=min(1.0, 14.0 / boot),
                 state=min(1.0, 5505544 / state))
    u = sum(W_U[k] * terms[k] for k in W_U)
    return dict(w_ll=w_ll,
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
                U=round(u, 4), boot_s=round(boot, 1),
                state_bytes=int(state), pool_wall_s=round(pool_s, 1),
                ll_wall_s=round(ll_s, 1))


def tier(tag, cfg_model, long_ref):
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    bi, g4 = O9.train_grams(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)

    print('\n===== tier {} ====='.format(tag), flush=True)
    t0 = time.time()
    m = (C.make(dd) if cfg_model == '100m' else
         Easy(V=dd['V'], **dict(B4.CFG)))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    print('[boot {:.2f}s state={:,}B]'.format(boot, m.state_bytes), flush=True)

    t1 = time.time()
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    pool_s = time.time() - t1
    O9.annotate(pool, wd, bi, g4, ref6)
    print('[pool 32x32 {:.1f}s]'.format(pool_s), flush=True)

    t2 = time.time()
    se = self_ll(pool, dd, m, wd, lambda p: p, n=16)
    ll_s = time.time() - t2
    print('[self-eval {} cands {:.1f}s mu={:.4f} sigma={:.4f}]'.format(
        se['n_scored'], ll_s, se['mu'], se['sigma']), flush=True)

    rows = []
    for wll in (0.0, 0.1, 0.3, 0.6, 1.0, 2.0):
        r = evaluate(pool, wd, eval3, held4, bl_full, bl_pure, sets,
                     CFG, se['z'], wll, boot, int(m.state_bytes),
                     pool_s, ll_s, long_ref)
        r['tier'] = tag
        rows.append(r)
        print('  w_ll={:.1f} ALL={} g1..g4={}/{}/{}/{} full={:.4f} '
              'pure={:.4f} div={:.4f} union={} U={:.4f}'.format(
                  wll, r['ALL'], r['g1'], r['g2'], r['g3'], r['g4'],
                  r['full_hit3'], r['pure_hit3'],
                  r['mean_distinct_ratio'], r['union_distinct_3grams'],
                  r['U']), flush=True)
    return dict(tier=tag, boot_s=round(boot, 2),
                state_bytes=int(m.state_bytes),
                self_eval=dict(n=se['n_scored'], mu=se['mu'],
                               sigma=se['sigma'], wall_s=round(ll_s, 1),
                               note=se['note']),
                rows=rows), (dd, m, wd, eval3, held4, bl, rank3, ps)


# 延迟导入，避免 5.5MB 档受影响
from easy_adapt import Easy  # noqa: E402


def main():
    r100, obj100 = tier('100m', '100m', 0.4203)
    r5, obj5 = tier('5m', '5m', 0.4441)
    out = dict(mode='bridge11', cfg_rerank=CFG,
               model_cfg_100m=C.CFG100M, model_cfg_5m=dict(B4.CFG),
               tiers=dict(m100=r100, m5=r5),
               reference=dict(
                   m100=dict(full=0.5958, pure=0.0020, ALL=1.0, U=0.7854,
                             bpc=2.1918, union=270),
                   m5=dict(full=0.6136, pure=0.0144, ALL=1.0, U=0.9077,
                           bpc=2.2790, union=228)),
               note='w_ll=0 应与第十轮 100M / 第九轮 5.5MB 逐位一致；'
                    '自评只用模型 predict() 与候选自身集合；'
                    '主判据一字未改；U 权重沿用 FREEZE8')
    json.dump(out, open(os.path.join(EVID, 'bridge11.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] bridge11.json')
    return out


if __name__ == '__main__':
    main()
