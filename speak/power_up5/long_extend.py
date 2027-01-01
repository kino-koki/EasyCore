#!/usr/bin/env python3
"""T1'''' 长程连贯延伸：12 → 20 → 24 句，检查是否只是窗口内偶然。

    python long_extend.py [--ratio R]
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
for _p in (HERE, '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import byte_power3 as B3        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import data_axis as DA          # noqa: E402
import speak_words as W         # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def one(d, m, wd, eval3, held4, bl, rank3, ps, sd, ns, n_cands=8):
    mm = copy.deepcopy(m)
    pr = ps[sd % len(ps)]
    ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
    chain = B4.sentence_chain_free(mm, d, wd, rank3, prompt=ptxt,
                                   n_sentences=ns, n_cands=n_cands,
                                   seed_base=130000 + sd * 211)
    met = B3.chain_metrics(chain, wd, eval3, held4)
    txt = chain['text']; words = txt.split()
    prun = max((len(x) for x in re.findall(r'([^\w\s]+)', txt)), default=0)
    cycle = bool(len(words) >= 12 and any(
        words[-12:] == words[-12:][:p] * (12 // p) for p in (1, 2, 3, 4, 6)))
    unk = B3.tokenize_unk(txt, wd)
    # 首尾分段 hit3：证明不是只靠开头撑起来
    per = met['per_sentence']
    k = max(1, len(per) // 4)
    head = float(np.mean([x['hit3'] for x in per[:k]])) if per else 0.0
    tail = float(np.mean([x['hit3'] for x in per[-k:]])) if per else 0.0
    return dict(seed=sd, n_sentences=chain['n_sentences'],
                n_words=len(words), unk=unk, punct_run=prun, cycle=cycle,
                hit3=met['hit3'], hit4=met['hit4'],
                mean_sentence_hit3=met['mean_sentence_hit3'],
                head_hit3=round(head, 4), tail_hit3=round(tail, 4),
                state_after=int(mm.state_bytes),
                shape_ok=bool(len(words) >= 100 and unk == 0
                              and prun <= 2 and not cycle),
                coherent=bool(met['hit3'] > 2 * bl['unigram']),
                per_sentence=per, text=txt[:900])


def summarize(rows, bl, ns):
    n = len(rows)
    return dict(n_sentences=ns, n=n,
                coherent_rate=round(sum(r['coherent'] for r in rows) / n, 3),
                shape_rate=round(sum(r['shape_ok'] for r in rows) / n, 3),
                mean_hit3=round(float(np.mean([r['hit3'] for r in rows])), 4),
                mean_hit4=round(float(np.mean([r['hit4'] for r in rows
                                               if r['hit4'] is not None])), 4),
                mean_words=round(float(np.mean([r['n_words'] for r in rows])), 1),
                mean_head_hit3=round(float(np.mean(
                    [r['head_hit3'] for r in rows])), 4),
                mean_tail_hit3=round(float(np.mean(
                    [r['tail_hit3'] for r in rows])), 4),
                state_constant=bool(len(set(r['state_after'] for r in rows)) == 1),
                state_bytes=rows[0]['state_after'],
                threshold_2x=round(2 * bl['unigram'], 4), baseline=bl['unigram'])


def main():
    ratio = 1 / 3
    if '--ratio' in sys.argv:
        ratio = float(sys.argv[sys.argv.index('--ratio') + 1])
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=ratio)
    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot = time.time() - t0
    print('[boot] ratio={} {:.1f}s V={} bytes={}'.format(
        ratio, boot, d['V'], len(d['train'])))
    out = []
    for ns in (12, 20, 24):
        rows = [one(d, m, wd, eval3, held4, bl, rank3, ps, sd, ns)
                for sd in range(6)]
        s = summarize(rows, bl, ns)
        s['rows'] = rows
        out.append(s)
        print('ns={:2d} words={:5.1f} hit3={:.4f} hit4={:.4f} head={:.4f} '
              'tail={:.4f} coh={:.2f} state_const={}'.format(
                  ns, s['mean_words'], s['mean_hit3'], s['mean_hit4'],
                  s['mean_head_hit3'], s['mean_tail_hit3'],
                  s['coherent_rate'], s['state_constant']))
        for r in rows:
            print('   words={} hit3={} hit4={} unk={} cycle={}'.format(
                r['n_words'], r['hit3'], r['hit4'], r['unk'], r['cycle']))
    res = dict(mode='long_extend', py_ratio=ratio, boot_s=round(boot, 1),
               V=d['V'], state_bytes=int(m.state_bytes),
               groups=out,
               prev=dict(n_sentences=12, mean_hit3=0.5292,
                         mean_hit4=0.2624, mean_words=90.7),
               note='同一分句续写机制、同连贯阈值 0.288；'
                    '只延长句数；模型/判据/评估集未动')
    json.dump(res, open(os.path.join(EVID, 'long_extend.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] long_extend.json')
    return res


if __name__ == '__main__':
    main()
