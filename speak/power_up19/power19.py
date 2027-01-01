#!/usr/bin/env python3
"""第十九轮 T1：提议-验收式组合构造的可证伪检验。

唯一变量 = p_prop；λ 固定为第十八轮训练流内部验证选出的 4.0。
重排/修复/detok/判据全部沿用冻结默认；评估集信息单向用于判定。

    python power19.py
"""
import os
import sys
import json
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up18', '/data/workspace/power_up17',
           '/data/workspace/power_up16', '/data/workspace/power_up15',
           '/data/workspace/power_up14', '/data/workspace/power_up13',
           '/data/workspace/power_up12', '/data/workspace/power_up11',
           '/data/workspace/power_up10', '/data/workspace/power_up9',
           '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import decode_compose19 as DC     # noqa: E402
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
LAM = 4.0              # 第十八轮训练流内部验证选出，本轮固定
P_PROPS = [0.0, 0.1, 0.25, 0.5, 1.0]


def novel_comp_rate(text, wd, C):
    """只引用训练流：不在 train3 且可组合的 3-gram 占比。"""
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
    C = DC.Composer(wd, dd, sets['train3'])
    print('[λ fixed by r18 TRAIN-ONLY internal validation]', LAM, flush=True)

    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    print('[boot {:.2f}s state={}B composer={}B]'.format(
        boot, m.state_bytes, C.state_bytes), flush=True)

    def build_pool(pp):
        pool, nprop, nacc, vlp = {}, [], [], []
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
                    s = DC.decode_compose(mm, dd, C, pwords, p_prop=pp,
                                          lam=LAM,
                                          seed=51000 + sd * 131 + cc * 7)
                    r = B4.rank_on_train(dd, wd, s, rank3)
                    cands.append(dict(rank=r, text=r['text']))
                    nprop.append(s['n_prop']); nacc.append(s['n_accept'])
                    if s['mean_verify_logp'] is not None:
                        vlp.append(s['mean_verify_logp'])
                pool[(ptxt, sd)] = cands
        wall = time.time() - t1
        O9.annotate(pool, wd, bi, g4, ref6)
        return pool, wall, dict(n_prop=float(np.mean(nprop)),
                                n_accept=float(np.mean(nacc)),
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

    print('\n=== T1: propose-verify compositional construction ===', flush=True)
    outrows, rows_by = [], {}
    for pp in P_PROPS:
        pool, wall, mech = build_pool(pp)
        rows = evaluate(pool)
        rows_by[str(pp)] = rows
        agg = P.summarize(rows, ['ALL', 'full', 'pure', 'unk', 'div'],
                          boot, int(m.state_bytes), wall)
        agg.update(p_prop=pp, pool_wall_s=round(wall, 1), mech=mech,
                   novel_comp=round(float(np.mean(
                       [r['novel_comp'] for r in rows])), 4),
                   ALL_exact=round(sum(r['ALL'] for r in rows) / len(rows), 4),
                   g1=round(sum(r['G1'] for r in rows) / len(rows), 4),
                   g2=round(sum(r['G2'] for r in rows) / len(rows), 4),
                   g3=round(sum(r['G3'] for r in rows) / len(rows), 4),
                   g4=round(sum(r['G4'] for r in rows) / len(rows), 4))
        outrows.append(agg)
        print('  p={:.2f} ALL={} g4={} full={:.4f} pure={:.4f} '
              'novel_comp={:.4f} U={:.4f} | prop={:.2f} acc={:.2f} '
              'verify_lp={} pool={:.1f}s'.format(
                  pp, agg['ALL_exact'], agg['g4'], agg['full'], agg['pure'],
                  agg['novel_comp'], agg['U'], mech['n_prop'],
                  mech['n_accept'], mech['mean_verify_logp'], wall), flush=True)

    r0 = rows_by['0.0']
    rng = np.random.default_rng(20270101)
    print('\n=== paired bootstrap vs p_prop=0 ===', flush=True)
    for row in outrows:
        rows = rows_by[str(row['p_prop'])]
        for k in ('full', 'pure', 'novel_comp'):
            dd_ = np.array([r[k] for r in rows]) - np.array([r[k] for r in r0])
            bs = rng.choice(dd_, (10000, len(dd_)), replace=True).mean(1)
            row['d_' + k] = round(float(dd_.mean()), 4)
            row['d_' + k + '_ci'] = [round(float(np.percentile(bs, 2.5)), 4),
                                     round(float(np.percentile(bs, 97.5)), 4)]
        print('  p={:.2f} ALL={} d_full={:+.4f} CI={} d_pure={:+.4f} CI={} '
              'd_novel_comp={:+.4f} CI={}'.format(
                  row['p_prop'], row['ALL_exact'], row['d_full'],
                  row['d_full_ci'], row['d_pure'], row['d_pure_ci'],
                  row['d_novel_comp'], row['d_novel_comp_ci']), flush=True)

    base = outrows[0]
    shape = ['ALL_exact', 'g1', 'g2', 'g3', 'g4']
    passing = [r for r in outrows
               if all(r[k] >= base[k] for k in shape)
               and (r['d_full_ci'][0] > 0 or r['d_pure_ci'][0] > 0)]
    mech_ok = any(r['d_novel_comp_ci'][0] > 0 for r in outrows[1:])
    print('\n[passing configs]', [r['p_prop'] for r in passing], flush=True)
    print('[mechanism (b): novel_comp CI>0 anywhere]', mech_ok, flush=True)

    gate = json.load(open(os.path.join(EVID, 'gate19.json'),
                          encoding='utf-8'))
    crit = dict(bitexact_gate=gate['bitexact']['bitexact'] if isinstance(
                    gate['bitexact'], dict) else gate['bitexact'],
                mechanism_established=mech_ok,
                generation_pass=bool(passing))
    out = dict(mode='power19', p_props=P_PROPS, lam=LAM,
               lam_source='select18.json (training-stream internal, r18)',
               setup=dict(boot_s=round(boot, 2),
                          state_model=int(m.state_bytes),
                          composer_bytes=C.state_bytes,
                          n_cands=N_CANDS, n_groups=32),
               grid=outrows,
               passing=[dict(p_prop=r['p_prop']) for r in passing],
               t1_criteria=crit,
               note='唯一变量是 p_prop；λ 由训练流内部验证固定；'
                    '重排/修复/detok/判据全部冻结；配对 bootstrap 10000；'
                    'novel_comp 只引用训练流 train3/bigram')
    out['t1_pass'] = all(crit.values())
    out['key_verdict'] = ('MECHANISM-WORKS-QUALITY-FAILS'
                          if crit['mechanism_established']
                          and not crit['generation_pass'] else
                          ('FULL-PASS' if out['t1_pass'] else 'OTHER'))
    json.dump(out, open(os.path.join(EVID, 'power19.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[T1 PASS]', out['t1_pass'], '[KEY VERDICT]', out['key_verdict'],
          flush=True)
    print('[saved] power19.json')
    return out


if __name__ == '__main__':
    main()
