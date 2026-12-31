#!/usr/bin/env python3
"""T3''' 便宜档：boot 不变（固定 50k 字节），只换流内容构成。

    python cheap_composition.py
"""
import os
import sys
import json
import math
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import round3b as RB            # noqa: E402
import data_axis as DA          # noqa: E402
import speak_words as W         # noqa: E402
from harness.real_text_eval import corpus   # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def compose(k=50000, eng_frac=1.0):
    """固定字节数 k；英文 train 文本占 eng_frac，其余填独立 Python 源码。

    英文 held-out 文本不参与（沿用 byte_corpus5 的隔离切分）。
    """
    d = DA.byte_corpus5(py_ratio=1 / 3)
    eng = d['train_text'].encode('utf-8')
    py = corpus('python_code').encode('utf-8')
    ne = int(k * eng_frac)
    body = eng[:ne]
    if len(body) < k:
        body += b'\n' + py[:k - len(body)]
    body = body[:k]
    vocab = sorted(set(body))
    idx = {b: i for i, b in enumerate(vocab)}
    inv = {i: b for b, i in idx.items()}
    seq = np.asarray([idx[b] for b in body], np.int64)
    hb = d['raw_test']
    hseq = np.asarray([idx.get(b, 0) for b in hb], np.int64)
    return dict(train=seq, test=hseq, idx=idx, inv=inv, V=len(vocab),
                train_text=d['train_text'], held_text=d['held_text'],
                eng_frac=eng_frac, n_bytes=k)


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    ref6 = RB.train_6grams(wd)
    rows = []
    for ef in (1.0, 0.75, 0.5, 0.25, 0.0):
        d = compose(eng_frac=ef)
        t0 = time.time(); m = B4.learn(d, verbose=False)
        boot = time.time() - t0
        pool = RB.build_pool_train(d, m, wd, rank3, ps, n=64)
        cfgs = []
        for nc in (48, 56, 64):
            for wc in (0.4, 0.5, 0.6):
                r = RB.evaluate2(pool, wd, eval3, held4, bl,
                                 w_end=0.08, w_copy=wc, min_words=0,
                                 n_cands=nc, ref6=ref6)
                cfgs.append({k: v for k, v in r.items() if k != 'rows'})
        best = max(cfgs, key=lambda x: (x['ALL'], x['mean_hit3']))
        mm = copy.deepcopy(m)
        tot, n = 0.0, 0
        for tt in d['test'][:3000]:
            tot += -float(mm.predict()[int(tt)]) / math.log(2); n += 1
            mm.observe(int(tt))
        row = dict(eng_frac=ef, V=d['V'], k=d['n_bytes'],
                   boot_s=round(boot, 1), state_bytes=int(m.state_bytes),
                   ALL=best['ALL'], mean_hit3=best['mean_hit3'],
                   g3=best['g3'], ci95=best['G4_group']['ci95'],
                   pos=best['G4_group']['pos'],
                   n_cands=best['n_cands'], w_copy=best['w_copy'],
                   held_bpc=round(tot / n, 4),
                   configs=cfgs)
        rows.append(row)
        print('eng_frac={:.2f} V={} boot={:>5.1f}s ALL={} hit3={} '
              'bpc={} (nc={} wc={})'.format(
                  ef, d['V'], boot, best['ALL'], best['mean_hit3'],
                  row['held_bpc'], best['n_cands'], best['w_copy']))
    best = max(rows, key=lambda x: (x['ALL'], x['mean_hit3']))
    target = [r for r in rows if r['ALL'] >= 1.0
              and r['mean_hit3'] >= 0.6916 and r['boot_s'] <= 15]
    out = dict(mode='cheap_composition', rows=rows, best=best,
               target_met=target,
               prev_cheap=dict(ALL=1.0, mean_hit3=0.6916, boot_s=13.7),
               quality_ref=dict(ALL=1.0, mean_hit3=0.7325),
               note='boot/流长度固定 50k，只换内容构成；同尺子 32 组、'
                    '隔离重排、判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'cheap_composition.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[best]', {k: v for k, v in best.items() if k != 'configs'})
    print('[target_met]', len(target))
    return out


if __name__ == '__main__':
    main()
