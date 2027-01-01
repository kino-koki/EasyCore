#!/usr/bin/env python3
"""第十四轮确认实验：w4 细扫的配对稳健性 + T1b 阈值 0.7 的文本与落地校验。

    python confirm14.py
"""
import os
import sys
import json
import time
from math import erf, sqrt

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up13', '/data/workspace/power_up12',
           '/data/workspace/power_up11', '/data/workspace/power_up10',
           '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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


def paired(a, b, seed=20270101):
    d = np.asarray(b, np.float64) - np.asarray(a, np.float64)
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (10000, len(d)), replace=True).mean(1)
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    nz = pos + neg
    p = 1.0 if nz == 0 else max(1e-12, 1 - erf(abs(pos - nz / 2) / sqrt(nz / 4)))
    return dict(mean_diff=round(float(d.mean()), 4),
                ci95=[round(float(np.percentile(bs, 2.5)), 4),
                      round(float(np.percentile(bs, 97.5)), 4)],
                sign_pos=pos, sign_neg=neg, sign_tie=len(d) - nz,
                p_sign_approx=round(p, 6))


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
    pr = S.train_sym_rules(d['train_text'],
                           D.train_punct_rules(d['train_text']))
    seq = list(wd['train'])
    train4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))
    train5 = set(tuple(seq[i:i + 5]) for i in range(len(seq) - 4))

    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    pool_s = 0.0
    O9.annotate(pool, wd, bi, g4, ref6)
    for cands in pool.values():
        for c in cands:
            c['h4'], c['h5'] = P.ngram_hits(c['text'], wd, train4, train5)
    print('[boot {:.2f}s pool annotated]'.format(boot), flush=True)

    def pick(w4, thr=0.7):
        rows = []
        for (ptxt, sd), cands in pool.items():
            scored = []
            for c in cands[:P.CFG['n_cands']]:
                f = c['f']
                sc = (f['score3']
                      - (P.CFG['w_unk'] - .25) * f['unk_ratio']
                      + P.CFG['w_end'] * f['ends']
                      - P.CFG['w_copy'] * f['copy']
                      + P.CFG['w_bi'] * f['bi']
                      + P.CFG['w_4'] * f['g4']
                      + P.CFG['w_len'] * f['length']
                      + w4 * c['h4'])
                scored.append((sc, c))
            scored.sort(key=lambda x: -x[0])
            c = scored[0][1]
            txt = P.detok_thresh(W.tokenize(rep(c['text'])['text']),
                                 pr['rules'], thr)
            j = P.judge(wd, eval3, held4, bl_full, bl_pure, sets, tv, txt)
            j['h4'], j['h5'] = c['h4'], c['h5']
            j['sym_attach'] = S.sym_metrics(txt, pr['rules'])['sym_attach']
            rows.append(j)
        return rows

    grid = (0.0, 0.02, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15)
    allrows = {}
    print('\n=== w4 fine sweep (thr=0.7) ===', flush=True)
    for w in grid:
        r = pick(w)
        allrows[w] = r
        s = P.summarize(r, ['ALL', 'full', 'pure', 'unk', 'div',
                            'h4', 'h5', 'sym_attach'], boot,
                        int(m.state_bytes), pool_s)
        print('  w4={:.2f} ALL={} full={:.4f} pure={:.4f} '
              'h4={:.4f} sym={:.4f} U={:.4f}'.format(
                  w, round(sum(x['ALL'] for x in r) / len(r), 3),
                  s['full'], s['pure'], s['h4'], s['sym_attach'], s['U']),
              flush=True)

    r0 = allrows[0.0]
    stats = {}
    for w in grid:
        r = allrows[w]
        stats[str(w)] = dict(
            full=paired([x['full'] for x in r0], [x['full'] for x in r]),
            h4=paired([x['h4'] for x in r0], [x['h4'] for x in r]),
            ALL=round(sum(x['ALL'] for x in r) / len(r), 3),
            G1=round(sum(x['G1'] for x in r) / len(r), 3),
            G2=round(sum(x['G2'] for x in r) / len(r), 3),
            G3=round(sum(x['G3'] for x in r) / len(r), 3),
            G4=round(sum(x['G4'] for x in r) / len(r), 3))
    print('\n=== paired vs w4=0 ===', flush=True)
    for w in grid:
        s = stats[str(w)]
        print('  w4={:.2f} ALL={} d_full={:+.4f} CI={} sign {}/{}/{} '
              'p={:.4f} | d_h4={:+.4f} CI={}'.format(
                  w, s['ALL'], s['full']['mean_diff'],
                  s['full']['ci95'], s['full']['sign_pos'],
                  s['full']['sign_neg'], s['full']['sign_tie'],
                  s['full']['p_sign_approx'],
                  s['h4']['mean_diff'], s['h4']['ci95']), flush=True)

    # 文本样例：thr=0.7 vs punct13
    print('\n=== text samples (w4=0, thr=0.7) ===', flush=True)
    samples = []
    for (ptxt, sd), cands in list(pool.items())[:5]:
        scored = sorted(cands[:16], key=lambda c: -(
            c['f']['score3'] - (P.CFG['w_unk'] - .25) * c['f']['unk_ratio']
            + P.CFG['w_end'] * c['f']['ends'] - P.CFG['w_copy'] * c['f']['copy']
            + P.CFG['w_bi'] * c['f']['bi']))
        tok = W.tokenize(rep(scored[0]['text'])['text'])
        samples.append(dict(prompt=ptxt,
                            punct13=P.detok_thresh(tok, pr['rules'], None),
                            thr07=P.detok_thresh(tok, pr['rules'], 0.7)))
    for x in samples:
        print('  punct13:', x['punct13'])
        print('  thr0.7 :', x['thr07'])

    out = dict(mode='confirm14',
               setup=dict(boot_s=round(boot, 2),
                          state_model=int(m.state_bytes)),
               w4_grid=list(grid), stats=stats,
               text_samples=samples,
               note='thr=0.7 分级贴附用于展示；w4 细扫为可选解析增益的'
                    '稳健性确认；配对 bootstrap 10000 次 + 符号检验；'
                    '主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'confirm14.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] confirm14.json')
    return out


if __name__ == '__main__':
    main()
