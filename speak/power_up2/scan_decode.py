#!/usr/bin/env python3
"""解码参数扫描：一次生成候选池，多次重排评估（同尺子，不改判据）。

    python scan_decode.py
"""
import os
import sys
import json
import math
import time
import copy
import itertools

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power2 as B        # noqa: E402
import power_judge2 as PJ      # noqa: E402
import speak_words as W        # noqa: E402
import talk as T               # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def build_pool(d, m, wd, eval3, ps, n=12):
    """32 组 × n 候选，一次生成，缓存 (rank, text)。"""
    pool = {}
    for pr in ps:
        ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
        for sd in (0, 1, 2, 3):
            cands = []
            for c in range(n):
                mm = copy.deepcopy(m)
                B.prime(mm, d, ptxt)
                s = B.decode(mm, d, seed=51000 + sd * 131 + c * 7)
                r = B.rank(d, wd, s, eval3)
                cands.append(dict(rank=r, text=r['text']))
            pool[(ptxt, sd)] = cands
    return pool


def evaluate(pool, wd, eval3, held4, bl, min_words, n_cands):
    rows = []
    for (ptxt, sd), cands in pool.items():
        cs = cands[:n_cands]
        scored = []
        for c in cs:
            r = c['rank']
            sc = r['score'] - (0.5 if r['n_words'] < min_words else 0.0)
            scored.append((sc, r))
        scored.sort(key=lambda x: -x[0])
        r = scored[0][1]
        j = T.judge_one(wd, PJ.to_word_s(r['text'], wd), eval3, held4,
                        bl['unigram'])
        rows.append(dict(prompt=ptxt, seed=sd, text=r['text'], **j))
    n = len(rows)
    vals = np.array([r['G4_hit3'] for r in rows], np.float64)
    return dict(min_words=min_words, n_cands=n_cands,
                ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                g1=round(sum(r['G1'] for r in rows) / n, 3),
                g3=round(sum(r['G3'] for r in rows) / n, 3),
                g4=round(sum(r['G4'] for r in rows) / n, 3),
                mean_hit3=round(float(vals.mean()), 4),
                mean_words=round(float(np.mean([r['G1_len'] for r in rows])), 1),
                rows=rows)


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B.byte_corpus()
    t0 = time.time(); m = B.learn(d, verbose=False)
    print('[boot] {:.1f}s'.format(time.time() - t0))
    t1 = time.time(); pool = build_pool(d, m, wd, eval3, ps, n=12)
    print('[pool] {:.1f}s groups={} cands/group=12'.format(
        time.time() - t1, len(pool)))
    out = []
    for mw in (0, 3, 4, 5, 6, 8):
        for nc in (6, 12):
            r = evaluate(pool, wd, eval3, held4, bl, mw, nc)
            out.append({k: v for k, v in r.items() if k != 'rows'})
            print('min_words={} n_cands={} ALL={} g1={} hit3={} words={}'.format(
                mw, nc, r['ALL'], r['g1'], r['mean_hit3'], r['mean_words']))
    best = max(out, key=lambda x: (x['ALL'], x['mean_hit3']))
    print('[best]', {k: v for k, v in best.items()})
    json.dump(dict(mode='decode_scan', configs=out, best=best,
                   note='同尺子一次候选池多次重排；判据一字未改'),
              open(os.path.join(EVID, 'decode_scan.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    return out


if __name__ == '__main__':
    main()
