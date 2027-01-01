#!/usr/bin/env python3
"""第九轮 T2：端到端可用性实测 + 推荐配置长程确认。

    python usability9.py
"""
import os
import sys
import json
import time
import copy
import resource

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ready as R               # noqa: E402
import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import data_axis as DA          # noqa: E402
import generalize as G          # noqa: E402
import long_extend as LE        # noqa: E402
import speak_words as W         # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def cold_start(n=3):
    rows = []
    for i in range(n):
        r = R.Ready(verbose=False)
        t0 = time.time()
        s = r.sentence(prompt=R.CHAT_PROMPTS[0], seed=51000 + i)
        ms = (time.time() - t0) * 1000
        rows.append(dict(run=i, boot_s=round(r.boot, 2),
                         first_ms=round(ms, 1),
                         total_s=round(r.boot + ms / 1000, 2),
                         text=s,
                         state_bytes=int(r.m.state_bytes)))
        print('[cold {}] boot={:.2f}s first={:.1f}ms total={:.2f}s | {}'.format(
            i, r.boot, ms, r.boot + ms / 1000, s))
    return dict(rows=rows,
                mean_boot_s=round(float(np.mean([x['boot_s'] for x in rows])), 2),
                mean_first_ms=round(float(np.mean([x['first_ms'] for x in rows])), 1),
                mean_total_s=round(float(np.mean([x['total_s'] for x in rows])), 2),
                state_bytes=rows[0]['state_bytes'])


def chat_eval(wd, eval3, held4, bl, rows):
    """评估单向：只用评估集给端到端输出打分，绝不回灌生成/重排。"""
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


def long_confirm(wd, eval3, held4, bl):
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    r = R.Ready(verbose=False)
    sets = G.build_sets(d, wd, eval3, held4)
    rows = [LE.one(dd, r.m, wd, eval3, held4, bl, r.rank3,
                   W.word_prompts(wd, k=8), sd, 24)
            for sd in range(6)]
    s = LE.summarize(rows, bl, 24)
    print('[long 6 trials] words={} hit3={} hit4={} head={} tail={} '
          'coh={} state_const={}'.format(
              s['mean_words'], s['mean_hit3'], s['mean_hit4'],
              s['mean_head_hit3'], s['mean_tail_hit3'],
              s['coherent_rate'], s['state_constant']))
    return dict(mean_words=s['mean_words'], mean_hit3=s['mean_hit3'],
                mean_hit4=s['mean_hit4'], head=s['mean_head_hit3'],
                tail=s['mean_tail_hit3'], coherent_rate=s['coherent_rate'],
                shape_rate=s['shape_rate'],
                state_constant=s['state_constant'])


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    print('=== cold start ===')
    cs = cold_start(n=3)

    print('\n=== continuous chat (8 rounds, no reset) ===')
    r = R.Ready(verbose=True)
    ch = r.chat()
    ce = chat_eval(wd, eval3, held4, bl, ch)
    for x in ce['rows']:
        print('  [{:d}] {:6.1f}ms ALL={} hit3={:.3f} | {}'.format(
            x['round'], x['latency_ms'], x['ALL'], x['hit3'], x['text'][:100]))
    print('  chat ALL={} hit3={:.4f} latency={:.1f}ms words={}'.format(
        ce['ALL'], ce['mean_hit3'], ce['mean_latency_ms'], ce['mean_words']))

    print('\n=== long mode (24 sentences) ===')
    t0 = time.time()
    lg = r.long(n_sentences=24)
    lg_s = time.time() - t0
    lgj = dict(n_sentences=lg['n_sentences'], n_words=lg['n_words'],
               wall_s=round(lg_s, 1), text=lg['text'][:1000])
    print('  sentences={} words={} wall={:.1f}s'.format(
        lgj['n_sentences'], lgj['n_words'], lgj['wall_s']))
    print('  head:', lgj['text'][:220])

    print('\n=== recommended config long confirmation (6 trials) ===')
    lc = long_confirm(wd, eval3, held4, bl)

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = dict(mode='usability9',
               cfg=R.DEFAULT_CFG,
               cold_start=cs, chat=ce, long_mode=lgj,
               long_confirm=lc,
               peak_rss_kb=rss,
               note='ready.py 不构造/不持有评估集；评估在测试脚本里单向进行；'
                    '主判据一字未改；长程与 chat 为补充口径')
    json.dump(out, open(os.path.join(EVID, 'usability9.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[peak rss] {} KB'.format(rss))
    print('[saved] usability9.json')
    return out


if __name__ == '__main__':
    main()
