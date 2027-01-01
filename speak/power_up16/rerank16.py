#!/usr/bin/env python3
"""第十六轮 T2：把 T1 胜出的「可组合性信号」与类表示信号接入重排的可证伪检验。

共享一次 boot + 32x32 候选池；主判据一字未改。
    python rerank16.py
"""
import os
import sys
import json
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up15', '/data/workspace/power_up14',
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

import class16 as C              # noqa: E402
import power14 as P              # noqa: E402
import sym14 as S                # noqa: E402
import detok13 as D              # noqa: E402
import repair12 as R             # noqa: E402
import ngram_repair as NG        # noqa: E402
import byte_power4 as B4         # noqa: E402
import data_axis as DA           # noqa: E402
import generalize as G           # noqa: E402
import opt9 as O9                # noqa: E402
import round3b as RB             # noqa: E402
import power_judge2 as PJ        # noqa: E402
import speak_words as W          # noqa: E402
import talk as T                 # noqa: E402
from easy_adapt import Easy      # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def cand_signals(text, wd, bigr, train3, cls, lm):
    """只引用训练流：可组合性分数、类模型分数、未见但可组合的 3-gram 占比。"""
    ids = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]
    g3 = [tuple(ids[i:i + 3]) for i in range(max(0, len(ids) - 2))]
    if not g3:
        return dict(comp3=0.0, cls=0.0, unseen_comp=0.0, n_g3=0)
    comp = [(a, b) in bigr and (b, c) in bigr for a, b, c in g3]
    cl = [np.log(max(lm['p3'](cls[a], cls[b], cls[c]), 1e-12))
          for a, b, c in g3]
    unseen = [g not in train3 for g in g3]
    uc = [u and cp for u, cp in zip(unseen, comp)]
    return dict(comp3=float(np.mean(comp)), cls=float(np.mean(cl)),
                unseen_comp=float(np.mean(uc)), n_g3=len(g3))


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
    bigr = set(zip(seq, seq[1:]))
    train3 = sets['train3']
    cm = json.load(open(os.path.join(EVID, 'class_map.json'),
                        encoding='utf-8'))
    cls = dict((int(k), v) for k, v in cm['cls'].items())
    cseq = [cls[w] for w in seq]
    lm = C.class_lm(cseq, cm['K'])
    print('[signals] K={} bigr={} train3={} class_state={}B'.format(
        cm['K'], len(bigr), len(train3), lm['state_bytes']), flush=True)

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
            c['sig'] = cand_signals(c['text'], wd, bigr, train3, cls, lm)
    print('[candidate signals annotated]', flush=True)

    def pick(w_cls, w_c3):
        rows = []
        for (ptxt, sd), cands in pool.items():
            scored = []
            for c in cands[:R.CFG['n_cands']]:
                f = c['f']
                sc = (f['score3']
                      - (R.CFG['w_unk'] - .25) * f['unk_ratio']
                      + R.CFG['w_end'] * f['ends']
                      - R.CFG['w_copy'] * f['copy']
                      + R.CFG['w_bi'] * f['bi']
                      + R.CFG['w_4'] * f['g4']
                      + R.CFG['w_len'] * f['length']
                      + w_cls * c['sig']['cls']
                      + w_c3 * c['sig']['comp3'])
                scored.append((sc, c))
            scored.sort(key=lambda x: -x[0])
            c = scored[0][1]
            txt = P.detok_thresh(W.tokenize(rep(c['text'])['text']),
                                 sr['rules'], 0.7)
            j = P.judge(wd, eval3, held4, bl_full, bl_pure, sets, tv, txt)
            j['comp3'] = c['sig']['comp3']
            j['cls'] = c['sig']['cls']
            j['unseen_comp'] = c['sig']['unseen_comp']
            rows.append(j)
        return rows

    grid = [(0.0, 0.0), (0.15, 0.0), (0.6, 0.0),
            (0.0, 0.05), (0.0, 0.15), (0.0, 0.3), (0.0, 0.6),
            (0.15, 0.15), (0.6, 0.3)]
    rows0 = None
    outrows = []
    for w_cls, w_c3 in grid:
        rows = pick(w_cls, w_c3)
        if w_cls == 0 and w_c3 == 0: rows0 = rows
        agg = P.summarize(rows, ['ALL', 'full', 'pure', 'unk', 'div',
                                 'comp3', 'cls', 'unseen_comp'],
                          boot, int(m.state_bytes), pool_s)
        agg.update(w_cls=w_cls, w_c3=w_c3,
                   ALL_exact=round(sum(r['ALL'] for r in rows) / len(rows), 4),
                   g4=round(sum(r['G4'] for r in rows) / len(rows), 4))
        rng = np.random.default_rng(20270101)
        for k in ('full', 'pure', 'unseen_comp'):
            dd_ = np.array([r[k] for r in rows]) - np.array([r[k] for r in rows0])
            bs = rng.choice(dd_, (10000, len(dd_)), replace=True).mean(1)
            agg['d_' + k] = round(float(dd_.mean()), 4)
            agg['d_' + k + '_ci'] = [round(float(np.percentile(bs, 2.5)), 4),
                                     round(float(np.percentile(bs, 97.5)), 4)]
        outrows.append(agg)
        print('  w_cls={:.2f} w_c3={:.2f} ALL={} g4={} full={:.4f}(d{:+.4f}) '
              'pure={:.4f} comp3={:.4f} unseen_comp={:.4f}(d{:+.4f}) U={:.4f}'.format(
                  w_cls, w_c3, agg['ALL_exact'], agg['g4'], agg['full'],
                  agg['d_full'], agg['pure'], agg['comp3'],
                  agg['unseen_comp'], agg['d_unseen_comp'], agg['U']), flush=True)

    base = outrows[0]
    passing = [r for r in outrows
               if r['ALL_exact'] >= base['ALL_exact']
               and r['g4'] >= base['g4']
               and (r['d_full_ci'][0] > 0 or r['d_pure_ci'][0] > 0)]
    print('\n[passing configs]',
          [(r['w_cls'], r['w_c3']) for r in passing], flush=True)

    out = dict(mode='rerank16', cfg_rerank=R.CFG,
               setup=dict(boot_s=round(boot, 2), pool_wall_s=round(pool_s, 1),
                          state_model=int(m.state_bytes),
                          class_K=cm['K'], class_state_bytes=lm['state_bytes'],
                          bigram_set_size=len(bigr)),
               grid=outrows,
               passing=[dict(w_cls=r['w_cls'], w_c3=r['w_c3'])
                        for r in passing],
               note='类分数与可组合性分数只由训练流导出；'
                    '主判据一字未改；配对 bootstrap 10000 次；'
                    'T1 胜出的 composable 信号在此做可用化检验')
    json.dump(out, open(os.path.join(EVID, 'rerank16.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] rerank16.json')
    return out


if __name__ == '__main__':
    main()
