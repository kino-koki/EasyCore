#!/usr/bin/env python3
"""第二十三轮 T2：梯度训练语言模型作提议分布的生成检验（冻结判据）。

epoch 由 select23 训练流内部验证给定（=1）；β 由 select_beta23
训练流内部 logQ 曲线给定（=1.0）；p_prop/τ/rng_mode 沿用前轮。
评估集不参与任何参数选择。重排/修复/detok/n_cands=16 全部冻结。

    python power23.py
"""
import os
import sys
import json
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up22', '/data/workspace/power_up21',
           '/data/workspace/power_up20', '/data/workspace/power_up19',
           '/data/workspace/power_up18', '/data/workspace/power_up17',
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

import decode_learned23 as DL      # noqa: E402
import train23 as T23             # noqa: E402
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
LAM_BRIDGE = 4.0
P_PROP = 0.5
TAU_STAR = -2.5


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
    sel = json.load(open(os.path.join(EVID, 'select23.json'),
                         encoding='utf-8'))
    bsel = json.load(open(os.path.join(EVID, 'select_beta23.json'),
                          encoding='utf-8'))
    BETA = bsel['beta_selected']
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
    C = DL.Composer(wd, dd, sets['train3'])
    LEARNED = T23.TinyLM()
    z = np.load(os.path.join(EVID, 'weights23.npz'))
    for k in LEARNED.params:
        setattr(LEARNED, k, z[k])
    print('[TRAIN-ONLY params] epoch={} β={} | p_prop={} τ*={} split_rng'
          .format(sel['epoch_selected'], BETA, P_PROP, TAU_STAR), flush=True)
    print('[learned LM params] {}B (新增常驻状态，如实登记)'.format(
        LEARNED.state_bytes()), flush=True)

    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    print('[boot {:.2f}s model_state={}B composer={}B]'.format(
        boot, m.state_bytes, C.state_bytes), flush=True)

    GRID = [('baseline', 0.0, None, None),
            ('learned_no_gate', P_PROP, None, LEARNED),
            ('learned_gate', P_PROP, TAU_STAR, LEARNED),
            ('learned_gate_strict', P_PROP, -1.5, LEARNED)]

    def build_pool(pp, tau, learned):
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
                    s = DL.decode_joint(mm, dd, C, pwords, p_prop=pp,
                                        lam=LAM_BRIDGE, tau=tau,
                                        seed=51000 + sd * 131 + cc * 7,
                                        rng_mode='split', learned=learned,
                                        beta=BETA)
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

    print('\n=== T2: gradient-trained LM as proposal ===', flush=True)
    outrows, rows_by = [], {}
    for name, pp, tau, learned in GRID:
        pool, wall, mech = build_pool(pp, tau, learned)
        rows = evaluate(pool)
        rows_by[name] = rows
        agg = P.summarize(rows, ['ALL', 'full', 'pure', 'unk', 'div'],
                          boot, int(m.state_bytes), wall)
        agg.update(name=name, p_prop=pp, tau=tau,
                   use_learned=(learned is not None),
                   pool_wall_s=round(wall, 1), mech=mech,
                   novel_comp=round(float(np.mean(
                       [r['novel_comp'] for r in rows])), 4),
                   ALL_exact=round(sum(r['ALL'] for r in rows) / len(rows), 4),
                   g1=round(sum(r['G1'] for r in rows) / len(rows), 4),
                   g2=round(sum(r['G2'] for r in rows) / len(rows), 4),
                   g3=round(sum(r['G3'] for r in rows) / len(rows), 4),
                   g4=round(sum(r['G4'] for r in rows) / len(rows), 4))
        outrows.append(agg)
        print('  {:19s} τ={} ALL={} g4={} full={:.4f} pure={:.4f} '
              'novel={:.4f} U={:.4f} | prop={:.2f} acc={:.2f} vlp={} '
              '| {:.1f}s'.format(
                  name, tau, agg['ALL_exact'], agg['g4'], agg['full'],
                  agg['pure'], agg['novel_comp'], agg['U'],
                  mech['n_prop'], mech['n_accept'],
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
        print('  {:19s} ALL={} d_full={:+.4f} CI={} d_pure={:+.4f} CI={} '
              'd_novel={:+.4f} CI={}'.format(
                  row['name'], row['ALL_exact'], row['d_full'],
                  row['d_full_ci'], row['d_pure'], row['d_pure_ci'],
                  row['d_novel_comp'], row['d_novel_comp_ci']), flush=True)

    base = outrows[0]
    shape = ['ALL_exact', 'g1', 'g2', 'g3', 'g4']
    passing = [r for r in outrows
               if all(r[k] >= base[k] for k in shape)
               and (r['d_full_ci'][0] > 0 or r['d_pure_ci'][0] > 0)]
    mech_ok = any(r['d_novel_comp_ci'][0] > 0 for r in outrows[1:])
    print('\n[passing (c) configs]', [r['name'] for r in passing], flush=True)
    print('[mechanism (b): novel CI>0 anywhere]', mech_ok, flush=True)

    gate = json.load(open(os.path.join(EVID, 'gate23.json'),
                          encoding='utf-8'))
    gb = gate['bitexact']
    crit = dict(bitexact_gate=(gb['bitexact'] if isinstance(gb, dict)
                               else bool(gb)),
                mechanism=mech_ok,
                generation=bool(passing))
    out = dict(mode='power23', epoch=sel['epoch_selected'],
               beta=BETA,
               param_source='select23.json + select_beta23.json（均为训练流内部验证）',
               p_prop=P_PROP, tau_star=TAU_STAR, rng_mode='split',
               setup=dict(boot_s=round(boot, 2),
                          state_model=int(m.state_bytes),
                          composer_bytes=C.state_bytes,
                          learned_params_bytes=LEARNED.state_bytes(),
                          train_s=sel['total_train_s'],
                          n_cands=N_CANDS, n_groups=32),
               grid=outrows,
               passing=[dict(name=r['name']) for r in passing],
               t2_criteria=crit,
               note='epoch/β 由训练流内部验证给定；p_prop/τ/rng_mode 沿用前轮；'
                    '重排/修复/detok/判据全部冻结；配对 bootstrap 10000')
    out['t2_pass'] = all(crit.values())
    out['key_verdict'] = ('FIRST-POSITIVE-GRADIENT-TRAINING'
                          if out['t2_pass'] else
                          ('MECHANISM-ONLY-NO-GAIN'
                           if mech_ok and not passing else
                           'GRADIENT-TRAINING-ALSO-FAILS'))
    json.dump(out, open(os.path.join(EVID, 'power23.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[T2 PASS]', out['t2_pass'], '[KEY VERDICT]',
          out['key_verdict'], flush=True)
    print('[saved] power23.json')
    return out


if __name__ == '__main__':
    main()
