#!/usr/bin/env python3
"""第十七轮 T2/T3：连续 bridge 信号接入重排的可用化检验 + 机制性对照。

共享一次 boot + 32x32 候选池；主判据一字未改。
    python rerank17.py
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up16', '/data/workspace/power_up15',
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


def cand_mean(text, wd, f, name):
    ids = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]
    g3 = [tuple(ids[i:i + 3]) for i in range(max(0, len(ids) - 2))]
    if not g3:
        return 0.0
    return float(np.mean([f(name, g) for g in g3]))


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
    seq = list(map(int, wd['train']))
    f, meta = BR.make_signals(seq, wd['V'])
    print('[signals] state={}B'.format(meta['state_bytes']), flush=True)

    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    t1 = time.time()
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    pool_s = time.time() - t1
    O9.annotate(pool, wd, bi, g4, ref6)
    print('[boot {:.2f}s pool {:.1f}s]'.format(boot, pool_s), flush=True)

    for cands in pool.values():
        for c in cands:
            c['mb'] = cand_mean(c['text'], wd, f, 'bridge')
            c['ms'] = cand_mean(c['text'], wd, f, 'sum_log')
            c['mj'] = cand_mean(c['text'], wd, f, 'jac_left')
    allmb = np.array([c['mb'] for cands in pool.values() for c in cands])
    print('[NON-SATURATION CHECK] pool mean_bridge: '
          'min={:.4f} max={:.4f} std={:.4f} n={} unique={}'.format(
              allmb.min(), allmb.max(), allmb.std(), len(allmb),
              len(np.unique(np.round(allmb, 6)))), flush=True)

    def pick(sig, w):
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
                if sig:
                    sc += w * c[{'bridge': 'mb', 'sum_log': 'ms',
                                 'jac_left': 'mj'}[sig]]
                scored.append((sc, c))
            scored.sort(key=lambda x: -x[0])
            c = scored[0][1]
            txt = P.detok_thresh(W.tokenize(rep(c['text'])['text']),
                                 sr['rules'], 0.7)
            j = P.judge(wd, eval3, held4, bl_full, bl_pure, sets, tv, txt)
            j['mb'] = c['mb']
            rows.append(j)
        return rows

    grid = [(None, 0.0)] + [('bridge', w) for w in
                            (0.05, 0.15, 0.3, 0.6, 1.2)] + \
           [('sum_log', 0.6), ('jac_left', 0.6)]
    rows0, outrows, stored = None, [], {}
    for sig, w in grid:
        rows = pick(sig, w)
        key = (sig or 'baseline', w)
        stored[str(key)] = rows
        if sig is None:
            rows0 = rows
        agg = P.summarize(rows, ['ALL', 'full', 'pure', 'unk', 'div', 'mb'],
                          boot, int(m.state_bytes), pool_s)
        agg.update(signal=sig or 'baseline', w=w,
                   ALL_exact=round(sum(r['ALL'] for r in rows) / len(rows), 4),
                   g4=round(sum(r['G4'] for r in rows) / len(rows), 4))
        rng = np.random.default_rng(20270101)
        for k in ('full', 'pure', 'mb'):
            dd_ = np.array([r[k] for r in rows]) - np.array([r[k] for r in rows0])
            bs = rng.choice(dd_, (10000, len(dd_)), replace=True).mean(1)
            agg['d_' + k] = round(float(dd_.mean()), 4)
            agg['d_' + k + '_ci'] = [round(float(np.percentile(bs, 2.5)), 4),
                                     round(float(np.percentile(bs, 97.5)), 4)]
        outrows.append(agg)
        print('  {:9s} w={:.2f} ALL={} g4={} full={:.4f}(d{:+.4f}) '
              'pure={:.4f}(d{:+.4f}) mb={:.4f}(d{:+.4f}) U={:.4f}'.format(
                  agg['signal'], w, agg['ALL_exact'], agg['g4'], agg['full'],
                  agg['d_full'], agg['pure'], agg['d_pure'], agg['mb'],
                  agg['d_mb'], agg['U']), flush=True)

    base = outrows[0]
    passing = [r for r in outrows
               if r['ALL_exact'] >= base['ALL_exact']
               and r['g4'] >= base['g4']
               and (r['d_full_ci'][0] > 0 or r['d_pure_ci'][0] > 0)]
    print('\n[passing configs]',
          [(r['signal'], r['w']) for r in passing], flush=True)

    out = dict(mode='rerank17', cfg_rerank=R.CFG,
               setup=dict(boot_s=round(boot, 2), pool_wall_s=round(pool_s, 1),
                          state_model=int(m.state_bytes),
                          signal_state_bytes=meta['state_bytes']),
               nonsaturation=dict(pool_n=int(len(allmb)),
                                  min=round(float(allmb.min()), 4),
                                  max=round(float(allmb.max()), 4),
                                  std=round(float(allmb.std()), 4),
                                  unique_6dp=int(len(np.unique(np.round(allmb, 6)))),
                                  generated_comp3_baseline=1.0),
               grid=outrows,
               passing=[dict(signal=r['signal'], w=r['w']) for r in passing],
               note='bridge 由训练流内部验证锁定；主判据一字未改；'
                    '配对 bootstrap 10000 次；对照 sum_log / jac_left')
    json.dump(out, open(os.path.join(EVID, 'rerank17.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] rerank17.json')
    return out


if __name__ == '__main__':
    main()
