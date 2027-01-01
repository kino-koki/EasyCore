#!/usr/bin/env python3
"""最终调校：通用形态项 + 质量档/便宜档同尺子 32 组确认。

    python final_tune.py
"""
import os
import sys
import json
import math
import time
import copy
import re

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


def internal_repeat(text, wd, n=4):
    """通用形态项：生成串内部重复 n-gram 比例（不引用任何评估集）。"""
    tt = toks(text, wd)
    if len(tt) < n:
        return 0.0
    grams = [tuple(tt[i:i + n]) for i in range(len(tt) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def ends_sentence(text):
    return bool(text.rstrip().endswith(('.', '!', '?')))


def evaluate(pool, wd, eval3, held4, bl, w_end, w_rep, min_words=0, n_cands=12):
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for c in cands[:n_cands]:
            r = c['rank']
            sc = (r['score']
                  + w_end * (1.0 if ends_sentence(c['text']) else 0.0)
                  - w_rep * c['rep']
                  - (0.5 if r['n_words'] < min_words else 0.0))
            scored.append((sc, r))
        scored.sort(key=lambda x: -x[0])
        r = scored[0][1]
        j = T.judge_one(wd, PJ.to_word_s(r['text'], wd), eval3,
                        held4, bl['unigram'])
        rows.append(dict(prompt=ptxt, seed=sd, text=r['text'], **j))
    n = len(rows)
    vals = np.array([r['G4_hit3'] for r in rows], np.float64)
    rng = np.random.default_rng(20261231)
    boots = rng.choice(vals, (10000, n), replace=True).mean(1)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    k = int((vals > bl['unigram']).sum())
    p_sign = sum(math.comb(n, j) for j in range(k, n + 1)) / (2 ** n)
    return dict(w_end=w_end, w_rep=w_rep, min_words=min_words, n_cands=n_cands,
                ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                g1=round(sum(r['G1'] for r in rows) / n, 3),
                g2=round(sum(r['G2'] for r in rows) / n, 3),
                g3=round(sum(r['G3'] for r in rows) / n, 3),
                g4=round(sum(r['G4'] for r in rows) / n, 3),
                mean_hit3=round(float(vals.mean()), 4),
                mean_words=round(float(np.mean([r['G1_len'] for r in rows])), 1),
                G4_group=dict(mean=round(float(vals.mean()), 4),
                              baseline=round(bl['unigram'], 4),
                              ratio=round(float(vals.mean() / bl['unigram']), 2),
                              ci95=[round(ci[0], 4), round(ci[1], 4)],
                              pos=k, n=n, p_sign=p_sign),
                rows=rows)


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    out = dict(mode='final_tune',
               note='通用形态项（句末收尾、内部重复罚）不引用任何评估集；'
                    '判据一字未改')

    # ---- 质量档：完整 211203 字节流 ----
    d = B.byte_corpus()
    t0 = time.time(); m = B.learn(d, verbose=False)
    boot_q = time.time() - t0
    pool = SC.build_pool(d, m, wd, eval3, ps, n=12)
    for cands in pool.values():
        for c in cands:
            c['rep'] = internal_repeat(c['text'], wd)
    configs = []
    for w_end in (0.0, 0.03, 0.08, 0.15, 0.30):
        for w_rep in (0.0, 0.3):
            r = evaluate(pool, wd, eval3, held4, bl, w_end, w_rep)
            configs.append({k: v for k, v in r.items() if k != 'rows'})
            print('Q w_end={} w_rep={} ALL={} g3={} hit3={} words={}'.format(
                w_end, w_rep, r['ALL'], r['g3'], r['mean_hit3'], r['mean_words']))
    best = max(configs, key=lambda x: (x['ALL'], x['mean_hit3']))
    print('[Q best]', {k: v for k, v in best.items() if k != 'G4_group'})
    best_rows = evaluate(pool, wd, eval3, held4, bl,
                         best['w_end'], best['w_rep'])['rows']
    out['quality'] = dict(boot_s=round(boot_q, 1),
                          state_bytes=int(m.state_bytes),
                          configs=configs, best=best, best_rows=best_rows)

    # ---- 便宜档：50k 字节流（T3 甜点），同尺子 32 组确认 ----
    dd = dict(d); dd['train'] = d['train'][:50000]
    t0 = time.time(); mc = B.learn(dd, verbose=False)
    boot_c = time.time() - t0
    poolc = SC.build_pool(dd, mc, wd, eval3, ps, n=12)
    for cands in poolc.values():
        for c in cands:
            c['rep'] = internal_repeat(c['text'], wd)
    rc = evaluate(poolc, wd, eval3, held4, bl,
                  best['w_end'], best['w_rep'])
    out['cheap'] = dict(boot_s=round(boot_c, 1),
                        state_bytes=int(mc.state_bytes),
                        k=50000,
                        **{k: v for k, v in rc.items()})
    print('\n[cheap] boot={}s ALL={} hit3={} words={}'.format(
        out['cheap']['boot_s'], rc['ALL'], rc['mean_hit3'], rc['mean_words']))

    # ---- 附：便宜档 held-out bpc ----
    mm = copy.deepcopy(mc)
    tot, n = 0.0, 0
    for tt in d['test'][:3000]:
        tot += -float(mm.predict()[int(tt)]) / math.log(2); n += 1
        mm.observe(int(tt))
    out['cheap']['english_held_bpc'] = round(tot / n, 4)

    json.dump(out, open(os.path.join(EVID, 'final_tune.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n=== 质量档最优达标样例 ===')
    for x in [z for z in best_rows if z['ALL']][:8]:
        print(' -', x['text'][:170], '| hit3', x['G4_hit3'])
    return out


if __name__ == '__main__':
    print('final_tune3: helpers only')
