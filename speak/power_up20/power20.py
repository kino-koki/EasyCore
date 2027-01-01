#!/usr/bin/env python3
"""第二十轮 T1：联合门控（结构合法 × 语言概率）的可证伪检验。

唯一变量 = τ（门控阈值）；p_prop 固定 0.5、λ 固定 4.0，
两者均由前轮训练流内部读数给定，本轮不拿评估集挑参。
重排/修复/detok/判据全部沿用冻结默认。

    python power20.py
"""
import os
import sys
import json
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up19', '/data/workspace/power_up18',
           '/data/workspace/power_up17', '/data/workspace/power_up16',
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

import decode_joint20 as DJ       # noqa: E402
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
LAM = 4.0                 # r18 训练流内部验证选出
P_PROP = 0.5              # r19 机制最强档
TAU_STAR = -2.5           # 预固定主结论档（网格中位，由 r19 验收量级解析给出）
GRID = [('baseline', 0.0, None),
        ('split_no_gate', P_PROP, None),
        ('tau_m3', P_PROP, -3.0),
        ('tau_m25', P_PROP, -2.5),
        ('tau_m2', P_PROP, -2.0),
        ('tau_m15', P_PROP, -1.5)]


def novel_comp_rate(text, wd, C):
    ids = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]
    g3 = [tuple(ids[i:i + 3]) for i in range(max(0, len(ids) - 2))]
    if not g3:
        return 0.0
    n = 0
    for a, b, c in g3:
        if ((a, b, c) not in C.train3
                and (a, b) in C.bigram and (b, c) in C.bigram):
            n += 1
    return n / len(g3)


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
    C = DJ.Composer(wd, dd, sets['train3'])
    print('[fixed] λ={} p_prop={} | τ* PRE-FIXED = {} '
          '(no eval info used for any parameter)'.format(
              LAM, P_PROP, TAU_STAR), flush=True)

    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    print('[boot {:.2f}s state={}B composer={}B]'.format(
        boot, m.state_bytes, C.state_bytes), flush=True)

    def build_pool(pp, tau):
        pool, nprop, nacc, ngate, vlp = {}, [], [], [], []
        t1 = time.time()
        for pr in ps:
            ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
            pwords = [wd['idx'].get(w.lower(), 0)
                      for w in ptxt.strip().split()]
            for sd in (0, 1, 2, 3):
                cands = []
                for cc in range(N_CANDS):
                    mm = copy.deepcopy(m)
                    B4.prime(mm, dd, ptxt)
                    s = DJ.decode_joint(mm, dd, C, pwords, p_prop=pp,
                                        lam=LAM, tau=tau,
                                        seed=51000 + sd * 131 + cc * 7,
                                        rng_mode='split')
                    r = B4.rank_on_train(dd, wd, s, rank3)
                    cands.append(dict(rank=r, text=r['text']))
                    nprop.append(s['n_prop']); nacc.append(s['n_accept'])
                    ngate.append(s['n_gate'])
                    if s['mean_verify_logp'] is not None:
                        vlp.append(s['mean_verify_logp'])
                pool[(ptxt, sd)] = cands
        wall = time.time() - t1
        O9.annotate(pool, wd, bi, g4, ref6)
        return pool, wall, dict(n_prop=float(np.mean(nprop)),
                                n_accept=float(np.mean(nacc)),
                                n_gate=float(np.mean(ngate)),
                                mean_verify_logp=(round(float(np.mean(vlp)), 4)
                                                  if vlp else None))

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
            j['novel_comp'] = novel_comp_rate(txt, wd, C)
            rows.append(j)
        return rows

    print('\n=== T1: joint gate (structure x language) ===', flush=True)
    outrows, rows_by = [], {}
    for name, pp, tau in GRID:
        pool, wall, mech = build_pool(pp, tau)
        rows = evaluate(pool)
        rows_by[name] = rows
        agg = P.summarize(rows, ['ALL', 'full', 'pure', 'unk', 'div'],
                          boot, int(m.state_bytes), wall)
        agg.update(name=name, p_prop=pp, tau=tau,
                   pool_wall_s=round(wall, 1), mech=mech,
                   novel_comp=round(float(np.mean(
                       [r['novel_comp'] for r in rows])), 4),
                   ALL_exact=round(sum(r['ALL'] for r in rows) / len(rows), 4),
                   g1=round(sum(r['G1'] for r in rows) / len(rows), 4),
                   g2=round(sum(r['G2'] for r in rows) / len(rows), 4),
                   g3=round(sum(r['G3'] for r in rows) / len(rows), 4),
                   g4=round(sum(r['G4'] for r in rows) / len(rows), 4))
        outrows.append(agg)
        print('  {:9s} τ={} ALL={} g4={} full={:.4f} pure={:.4f} '
              'novel={:.4f} U={:.4f} | prop={:.2f} acc={:.2f} gate={:.2f} '
              'vlp={} | {:.1f}s'.format(
                  name, tau, agg['ALL_exact'], agg['g4'], agg['full'],
                  agg['pure'], agg['novel_comp'], agg['U'],
                  mech['n_prop'], mech['n_accept'], mech['n_gate'],
                  mech['mean_verify_logp'], wall), flush=True)

    r0 = rows_by['baseline']
    rng = np.random.default_rng(20270101)
    print('\n=== paired bootstrap vs baseline (p_prop=0) ===', flush=True)
    for row in outrows:
        rows = rows_by[row['name']]
        for k in ('full', 'pure', 'novel_comp'):
            dd_ = np.array([r[k] for r in rows]) - np.array([r[k] for r in r0])
            bs = rng.choice(dd_, (10000, len(dd_)), replace=True).mean(1)
            row['d_' + k] = round(float(dd_.mean()), 4)
            row['d_' + k + '_ci'] = [round(float(np.percentile(bs, 2.5)), 4),
                                     round(float(np.percentile(bs, 97.5)), 4)]
        print('  {:9s} ALL={} d_full={:+.4f} CI={} d_pure={:+.4f} CI={} '
              'd_novel={:+.4f} CI={}'.format(
                  row['name'], row['ALL_exact'], row['d_full'],
                  row['d_full_ci'], row['d_pure'], row['d_pure_ci'],
                  row['d_novel_comp'], row['d_novel_comp_ci']), flush=True)

    base = outrows[0]
    shape = ['ALL_exact', 'g1', 'g2', 'g3', 'g4']
    passing = [r for r in outrows
               if all(r[k] >= base[k] for k in shape)
               and (r['d_full_ci'][0] > 0 or r['d_pure_ci'][0] > 0)
               and r['d_novel_comp_ci'][0] > 0]
    star = next(r for r in outrows if r['name'] == 'tau_m25')
    star_shape = all(star[k] >= base[k] for k in shape)
    star_gain = bool(star['d_full_ci'][0] > 0 or star['d_pure_ci'][0] > 0)
    star_mech = bool(star['d_novel_comp_ci'][0] > 0)
    print('\n[passing (b)+(c) configs]', [r['name'] for r in passing],
          flush=True)
    print('[τ* = {}] shape_ok={} gain_ok={} mechanism_ok={}'.format(
        TAU_STAR, star_shape, star_gain, star_mech), flush=True)

    gate = json.load(open(os.path.join(EVID, 'gate20.json'),
                          encoding='utf-8')) if os.path.exists(
                              os.path.join(EVID, 'gate20.json')) else \
        json.load(open(os.path.join(EVID, 'gate19.json'),
                       encoding='utf-8'))
    gb = gate['bitexact']
    crit = dict(bitexact_gate=(gb['bitexact'] if isinstance(gb, dict)
                               else bool(gb)),
                r19_equiv=(gb.get('r19_equiv', True) if isinstance(gb, dict)
                           else True),
                star_mechanism=star_mech, star_shape=star_shape,
                star_gain=star_gain)
    out = dict(mode='power20', grid_def=GRID, lam=LAM, p_prop=P_PROP,
               tau_star=TAU_STAR, rng_mode='split',
               design_fix='首版 shared_rng 下提议被拒仍消耗主 rng，'
                          '导致 τ 网格混淆了轨迹偏移与门控效应；'
                          '改用 split_rng 后干净隔离，本文件为修正后读数',
               tau_source='r19 生成过程内验收 logP 观测范围（-1.87~-3.35）解析给出；'
                          'λ 来自 select18 训练流内部验证；p_prop 来自 r19 机制最强档；'
                          '均不由评估集挑',
               setup=dict(boot_s=round(boot, 2),
                          state_model=int(m.state_bytes),
                          composer_bytes=C.state_bytes,
                          n_cands=N_CANDS, n_groups=32),
               grid=outrows,
               passing=[dict(name=r['name'], tau=r['tau']) for r in passing],
               t1_criteria=crit,
               note='唯一变量是 τ；重排/修复/detok/判据全部冻结；'
                    '配对 bootstrap 10000；novel_comp 只引用训练流 train3/bigram')
    out['t1_pass'] = all(crit.values())
    if star_mech and star_shape and star_gain:
        v = 'FIRST-POSITIVE-UNIFICATION'
    elif star_mech and not (star_shape and star_gain):
        v = 'MECHANISM-ONLY-QUALITY-STILL-FAILS'
    elif not star_mech and star_shape:
        v = 'GATE-REMOVES-CONSTRUCTION'
    else:
        v = 'OTHER'
    out['key_verdict'] = v
    json.dump(out, open(os.path.join(EVID, 'power20.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[T1 PASS]', out['t1_pass'], '[KEY VERDICT]', v, flush=True)
    print('[saved] power20.json')
    return out


if __name__ == '__main__':
    main()
