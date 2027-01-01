#!/usr/bin/env python3
"""第十八轮 T1：bridge 引导解码（改采样路径）的可证伪检验。

唯一变量 = 解码器的词首字节偏置 λ；重排/修复/detok/判据全部沿用冻结默认。
共享一次 boot；λ 网格由训练流内部验证预选（select18.json）。

    python power18.py
"""
import os
import sys
import json
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up17', '/data/workspace/power_up16',
           '/data/workspace/power_up15', '/data/workspace/power_up14',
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

import decode_bridge18 as DB      # noqa: E402
import bridge17 as BR             # noqa: E402
import power14 as P               # noqa: E402
import sym14 as S                 # noqa: E402
import detok13 as D               # noqa: E402
import repair12 as R              # noqa: E402
import ngram_repair as NG         # noqa: E402
import byte_power4 as B4          # noqa: E402
import data_axis as DA            # noqa: E402
import generalize as G            # noqa: E402
import opt9 as O9                 # noqa: E402
import round3b as RB              # noqa: E402
import power_judge2 as PJ         # noqa: E402
import speak_words as W           # noqa: E402
import talk as T                  # noqa: E402
from easy_adapt import Easy       # noqa: E402

EVID = os.path.join(HERE, 'evidence')
N_CANDS = 16
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 4.0]


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    bi, g4 = O9.train_grams(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    tv = R.train_vocab(d)
    rep = NG.NGramRepairer(tv, rank3, wd, topk=8)
    sr = S.train_sym_rules(d['train_text'],
                           D.train_punct_rules(d['train_text']))
    sel = json.load(open(os.path.join(EVID, 'select18.json'),
                         encoding='utf-8'))
    lam_star = sel['selected_lambda']
    print('[λ selected by TRAIN-ONLY internal validation]', lam_star, flush=True)

    B = DB.BridgeBias(wd, dd)
    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    print('[boot {:.2f}s state={}B bias_table={}B]'.format(
        boot, m.state_bytes, B.state_bytes), flush=True)

    def build_pool(lam):
        pool = {}
        t1 = time.time()
        nbias = []
        for pr in ps:
            ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
            pwords = [wd['idx'].get(w.lower(), 0)
                      for w in ptxt.strip().split()]
            for sd in (0, 1, 2, 3):
                cands = []
                for c in range(N_CANDS):
                    mm = copy.deepcopy(m)
                    B4.prime(mm, dd, ptxt)
                    s = DB.decode_bridge(mm, dd, B, pwords,
                                         lam=lam,
                                         seed=51000 + sd * 131 + c * 7)
                    r = B4.rank_on_train(dd, wd, s, rank3)
                    cands.append(dict(rank=r, text=r['text']))
                    nbias.append(s['n_bias'])
                pool[(ptxt, sd)] = cands
        wall = time.time() - t1
        O9.annotate(pool, wd, bi, g4, ref6)
        return pool, wall, float(np.mean(nbias))

    def evaluate(pool):
        rows = []
        for (ptxt, sd), cands in pool.items():
            scored = []
            for c in cands[:R.CFG['n_cands']]:
                x = c['f']
                sc = (x['score3']
                      - (R.CFG['w_unk'] - .25) * x['unk_ratio']
                      + R.CFG['w_end'] * x['ends']
                      - R.CFG['w_copy'] * x['copy']
                      + R.CFG['w_bi'] * x['bi']
                      + R.CFG['w_4'] * x['g4']
                      + R.CFG['w_len'] * x['length'])
                scored.append((sc, c))
            scored.sort(key=lambda x: -x[0])
            c = scored[0][1]
            txt = P.detok_thresh(W.tokenize(rep(c['text'])['text']),
                                 sr['rules'], 0.7)
            j = P.judge(wd, eval3, held4, bl_full, bl_pure, sets, tv, txt)
            rows.append(j)
        return rows

    print('\n=== T1: sampler-path bias λ sweep ===', flush=True)
    outrows, rows_by = [], {}
    for lam in LAMBDAS:
        pool, wall, nb = build_pool(lam)
        rows = evaluate(pool)
        rows_by[str(lam)] = rows
        agg = P.summarize(rows, ['ALL', 'full', 'pure', 'unk', 'div'],
                          boot, int(m.state_bytes), wall)
        agg.update(lam=lam, pool_wall_s=round(wall, 1),
                   mean_n_bias=round(nb, 2),
                   ALL_exact=round(sum(r['ALL'] for r in rows) / len(rows), 4),
                   g1=round(sum(r['G1'] for r in rows) / len(rows), 4),
                   g2=round(sum(r['G2'] for r in rows) / len(rows), 4),
                   g3=round(sum(r['G3'] for r in rows) / len(rows), 4),
                   g4=round(sum(r['G4'] for r in rows) / len(rows), 4))
        outrows.append(agg)
        print('  λ={:.1f} ALL={} g4={} full={:.4f} pure={:.4f} '
              'unk={:.4f} div={:.4f} U={:.4f} | pool={:.1f}s n_bias={:.2f}'.format(
                  lam, agg['ALL_exact'], agg['g4'], agg['full'], agg['pure'],
                  agg['unk'], agg['div'], agg['U'], wall, nb), flush=True)

    r0 = rows_by['0.0']
    rng = np.random.default_rng(20270101)
    print('\n=== paired bootstrap vs λ=0 ===', flush=True)
    for row in outrows:
        rows = rows_by[str(row['lam'])]
        for k in ('full', 'pure'):
            dd_ = np.array([r[k] for r in rows]) - np.array([r[k] for r in r0])
            bs = rng.choice(dd_, (10000, len(dd_)), replace=True).mean(1)
            row['d_' + k] = round(float(dd_.mean()), 4)
            row['d_' + k + '_ci'] = [round(float(np.percentile(bs, 2.5)), 4),
                                     round(float(np.percentile(bs, 97.5)), 4)]
        print('  λ={:.1f} ALL={} d_full={:+.4f} CI={} d_pure={:+.4f} CI={}'.format(
            row['lam'], row['ALL_exact'], row['d_full'], row['d_full_ci'],
            row['d_pure'], row['d_pure_ci']), flush=True)

    base = outrows[0]
    passing = [r for r in outrows
               if r['ALL_exact'] >= base['ALL_exact']
               and r['g1'] >= base['g1'] and r['g2'] >= base['g2']
               and r['g3'] >= base['g3'] and r['g4'] >= base['g4']
               and (r['d_full_ci'][0] > 0 or r['d_pure_ci'][0] > 0)]
    star = next(r for r in outrows if r['lam'] == lam_star)
    print('\n[passing configs]', [r['lam'] for r in passing], flush=True)
    print('[λ* = {}] 判据: ALL/G 不退化={} CI 下界>0={}'.format(
        lam_star,
        all(star[k] >= base[k] for k in ('ALL_exact', 'g1', 'g2', 'g3', 'g4')),
        star['d_full_ci'][0] > 0 or star['d_pure_ci'][0] > 0), flush=True)

    out = dict(mode='power18', lambdas=LAMBDAS,
               selected_lambda=lam_star,
               setup=dict(boot_s=round(boot, 2),
                          state_model=int(m.state_bytes),
                          bias_table_bytes=B.state_bytes,
                          n_cands=N_CANDS, n_groups=32),
               grid=outrows,
               passing=[dict(lam=r['lam']) for r in passing],
               t1_criteria=dict(
                   bitexact_gate=json.load(open(
                       os.path.join(EVID, 'gate18.json'),
                       encoding='utf-8'))['bitexact'],
                   star_shape_ok=bool(all(
                       star[k] >= base[k]
                       for k in ('ALL_exact', 'g1', 'g2', 'g3', 'g4'))),
                   star_ci_positive=bool(star['d_full_ci'][0] > 0
                                         or star['d_pure_ci'][0] > 0)),
               note='唯一变量是解码器词首字节 bridge 偏置 λ；重排/修复/'
                    'detok/判据全部沿用冻结默认；λ 由训练流内部验证选定；'
                    '配对 bootstrap 10000 次；评估集信息单向用于判定')
    out['t1_pass'] = bool(all(out['t1_criteria'].values()))
    json.dump(out, open(os.path.join(EVID, 'power18.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[T1 PASS]', out['t1_pass'], flush=True)
    print('[saved] power18.json')
    return out


if __name__ == '__main__':
    main()
