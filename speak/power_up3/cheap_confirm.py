#!/usr/bin/env python3
"""T3' 便宜档在隔离重排口径下的同尺子 32 组确认。

    python cheap_confirm.py
"""
import os
import sys
import json
import time
import copy

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power3 as B3        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import round3b as RB            # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B3.byte_corpus()
    dd = dict(d); dd['train'] = d['train'][:50000]
    t0 = time.time(); m = B3.learn(dd, verbose=False)
    boot = time.time() - t0
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=24)
    ref6 = RB.train_6grams(wd)
    rows = []
    for nc in (12, 16, 24):
        for wc in (0.0, 0.1, 0.3, 0.6):
            r = RB.evaluate2(pool, wd, eval3, held4, bl,
                             w_end=0.08, w_copy=wc, min_words=0,
                             n_cands=nc, ref6=ref6)
            rows.append({k: v for k, v in r.items() if k != 'rows'})
            print('nc={} wc={} ALL={} g3={} hit3={} words={}'.format(
                nc, wc, r['ALL'], r['g3'], r['mean_hit3'], r['mean_words']))
    best = max(rows, key=lambda x: (x['ALL'], x['mean_hit3']))
    out = dict(boot_s=round(boot, 1), k=50000,
               state_bytes=int(m.state_bytes),
               configs=rows, best=best,
               prev_cheap=dict(boot_s=14.2, ALL=0.969, mean_hit3=0.6905),
               note='隔离重排口径（rank3）；同尺子 32 组；判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'cheap_confirm.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[best]', {k: v for k, v in best.items() if k != 'G4_group'})
    print(' G4_group', best['G4_group'])
    return out


if __name__ == '__main__':
    main()
