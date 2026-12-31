#!/usr/bin/env python3
"""第十轮 T2：100M 实例端到端可用性实测（冷启动/连续对话/长文/RSS）。

    python usability100m.py
"""
import os
import sys
import json
import time
import resource

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ready100m as R10          # noqa: E402
import power_judge2 as PJ        # noqa: E402
import talk as T                 # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def cold_start(n=3):
    rows = []
    for i in range(n):
        r = R10.Ready100M(verbose=False)
        t0 = time.time()
        s = r.sentence(prompt=R10.CHAT_PROMPTS[0], seed=51000 + i)
        ms = (time.time() - t0) * 1000
        rows.append(dict(run=i, boot_s=round(r.boot, 2),
                         first_ms=round(ms, 1),
                         total_s=round(r.boot + ms / 1000, 2),
                         text=s, state_bytes=int(r.m.state_bytes)))
        print('[cold {}] boot={:.2f}s first={:.1f}ms total={:.2f}s | {}'.format(
            i, r.boot, ms, r.boot + ms / 1000, s))
    return dict(rows=rows,
                mean_boot_s=round(float(np.mean([x['boot_s'] for x in rows])), 2),
                mean_first_ms=round(float(np.mean([x['first_ms'] for x in rows])), 1),
                mean_total_s=round(float(np.mean([x['total_s'] for x in rows])), 2),
                state_bytes=rows[0]['state_bytes'])


def chat_eval(wd, eval3, held4, bl, rows):
    out = []
    for x in rows:
        js = PJ.to_word_s(x['text'], wd)
        j = T.judge_one(wd, js, eval3, held4, bl['unigram'])
        out.append(dict(round=x['round'], prompt=x['prompt'],
                        text=x['text'], latency_ms=x['latency_ms'],
                        G1=j['G1'], G2=j['G2'], G3=j['G3'], G4=j['G4'],
                        ALL=j['ALL'], hit3=j['G4_hit3'],
                        n_words=len(x['text'].split())))
    n = len(out)
    return dict(rows=out, n=n,
                ALL=round(sum(r['ALL'] for r in out) / n, 3),
                g1=round(sum(r['G1'] for r in out) / n, 3),
                g2=round(sum(r['G2'] for r in out) / n, 3),
                g3=round(sum(r['G3'] for r in out) / n, 3),
                g4=round(sum(r['G4'] for r in out) / n, 3),
                mean_hit3=round(float(np.mean([r['hit3'] for r in out])), 4),
                mean_latency_ms=round(float(np.mean(
                    [r['latency_ms'] for r in out])), 1),
                mean_words=round(float(np.mean([r['n_words'] for r in out])), 1),
                note='连续 8 轮、状态不重置、不重新 boot；新口径，'
                     '不替代冻结主判据 32 组')


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    print('=== cold start x3 ===')
    cs = cold_start(n=3)

    print('\n=== continuous chat (8 rounds, no reset) ===')
    r = R10.Ready100M(verbose=True)
    ch = r.chat()
    ce = chat_eval(wd, eval3, held4, bl, ch)
    for x in ce['rows']:
        print('  [{:d}] {:7.1f}ms ALL={} hit3={:.3f} | {}'.format(
            x['round'], x['latency_ms'], x['ALL'], x['hit3'], x['text'][:100]))
    print('  chat ALL={} hit3={:.4f} latency={:.1f}ms words={}'.format(
        ce['ALL'], ce['mean_hit3'], ce['mean_latency_ms'], ce['mean_words']))

    print('\n=== long mode (24 sentences) ===')
    t0 = time.time()
    lg = r.long(n_sentences=24)
    wall = time.time() - t0
    print('  sentences={} words={} wall={:.1f}s'.format(
        lg['n_sentences'], lg['n_words'], wall))
    print('  head:', lg['text'][:220])

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = dict(mode='usability100m', cfg=R10.DEFAULT_CFG,
               model_cfg=R10.CFG100M,
               cold_start=cs, chat=ce,
               long_mode=dict(n_sentences=lg['n_sentences'],
                              n_words=lg['n_words'], wall_s=round(wall, 1),
                              text=lg['text'][:1000]),
               peak_rss_kb=rss,
               ref_5m=dict(cold_boot=14.17, first_ms=651.1, total=14.82,
                           chat_ALL=1.0, chat_hit3=0.5085,
                           chat_latency_ms=626.1, long_words=194,
                           long_wall_s=6.2, peak_rss_kb=87600),
               note='ready100m.py 不构造/不持有评估集；评估单向进行；'
                    'chat 为新口径，不替代冻结主判据 32 组')
    json.dump(out, open(os.path.join(EVID, 'usability100m.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[peak rss] {} KB'.format(rss))
    print('[saved] usability100m.json')
    return out


if __name__ == '__main__':
    main()
