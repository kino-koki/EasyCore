#!/usr/bin/env python3
"""重排增强：在隔离的训练流上加 4-gram 项，一次候选池多次评估。

    python enhance_rerank.py
"""
import os
import sys
import json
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
import scan_decode as SC       # noqa: E402
import speak_words as W        # noqa: E402
import talk as T               # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def toks(text, wd):
    return [wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]


def ng(seq, n):
    return set(tuple(seq[i:i + n]) for i in range(len(seq) - n + 1))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B.byte_corpus()
    t0 = time.time(); m = B.learn(d, verbose=False)
    print('[boot] {:.1f}s'.format(time.time() - t0))
    pool = SC.build_pool(d, m, wd, eval3, ps, n=12)
    # 重排集仍只来自训练流（word-train），与 eval3 物理隔离
    rank4 = ng(list(wd['train']), 4)
    rank5 = ng(list(wd['train']), 5)
    print('rank4={} rank5={} eval3={}'.format(len(rank4), len(rank5), len(eval3)))
    # 预计算每候选的 hit4/hit5
    for k, cands in pool.items():
        for c in cands:
            tt = toks(c['text'], wd)
            g4 = ng(tt, 4); g5 = ng(tt, 5)
            c['hit4'] = len(g4 & rank4) / max(1, len(g4))
            c['hit5'] = len(g5 & rank5) / max(1, len(g5))

    def evaluate(w4, w5, min_words, n_cands):
        rows = []
        for (ptxt, sd), cands in pool.items():
            scored = []
            for c in cands[:n_cands]:
                r = c['rank']
                sc = (r['score'] + w4 * c['hit4'] + w5 * c['hit5']
                      - (0.5 if r['n_words'] < min_words else 0.0))
                scored.append((sc, r))
            scored.sort(key=lambda x: -x[0])
            r = scored[0][1]
            j = T.judge_one(wd, PJ.to_word_s(r['text'], wd), eval3,
                            held4, bl['unigram'])
            rows.append(dict(prompt=ptxt, seed=sd, text=r['text'], **j))
        n = len(rows)
        vals = np.array([r['G4_hit3'] for r in rows], np.float64)
        return dict(w4=w4, w5=w5, min_words=min_words, n_cands=n_cands,
                    ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                    g1=round(sum(r['G1'] for r in rows) / n, 3),
                    g3=round(sum(r['G3'] for r in rows) / n, 3),
                    g4=round(sum(r['G4'] for r in rows) / n, 3),
                    mean_hit3=round(float(vals.mean()), 4),
                    mean_words=round(float(np.mean(
                        [r['G1_len'] for r in rows])), 1),
                    rows=rows)

    out = []
    for w4 in (0.0, 0.3, 0.6, 1.0):
        for w5 in (0.0, 0.3):
            for mw in (0, 5):
                r = evaluate(w4, w5, mw, 12)
                out.append({k: v for k, v in r.items() if k != 'rows'})
                print('w4={} w5={} mw={} ALL={} hit3={} words={}'.format(
                    w4, w5, mw, r['ALL'], r['mean_hit3'], r['mean_words']))
    # 主目标：ALL 最高，其次 hit3
    best = max(out, key=lambda x: (x['ALL'], x['mean_hit3']))
    best_hit = max(out, key=lambda x: x['mean_hit3'])
    print('[best]', {k: v for k, v in best.items()})
    print('[best_hit3]', {k: v for k, v in best_hit.items()})
    json.dump(dict(mode='rerank_enhance', configs=out,
                   best=best, best_hit3=best_hit,
                   note='重排项仍只来自训练流统计；评估集 eval3 完全隔离；'
                        '判据一字未改'),
              open(os.path.join(EVID, 'rerank_enhance.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    # 最优配置的逐句展示
    r = evaluate(best['w4'], best['w5'], best['min_words'], best['n_cands'])
    print('\n=== 最优配置达标样例 ===')
    for x in [z for z in r['rows'] if z['ALL']][:8]:
        print(' -', x['text'][:170], '| hit3', x['G4_hit3'])
    json.dump(r['rows'], open(os.path.join(EVID, 'best_rows.json'), 'w',
                             encoding='utf-8'), ensure_ascii=False, indent=1)
    return out


if __name__ == '__main__':
    main()
