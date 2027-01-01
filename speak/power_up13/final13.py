#!/usr/bin/env python3
"""第十三轮收口：最终排印版入口端到端验收。

    python final13.py
"""
import os
import sys
import json
import time
import resource

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up12', '/data/workspace/power_up11',
           '/data/workspace/power_up10', '/data/workspace/power_up9',
           '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ready_final2 as RF        # noqa: E402
import detok13 as D             # noqa: E402
import repair12 as R            # noqa: E402
import data_axis as DA          # noqa: E402
import power_judge2 as PJ       # noqa: E402
import talk as T                # noqa: E402
import speak_words as W         # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def cold(n=3):
    rows = []
    for i in range(n):
        r = RF.ReadyFinal2(verbose=False)
        t0 = time.time()
        s = r.sentence(prompt=RF.CHAT_PROMPTS[0], seed=51000 + i)
        ms = (time.time() - t0) * 1000
        rows.append(dict(run=i, boot_s=round(r.boot, 2),
                         first_ms=round(ms, 1),
                         total_s=round(r.boot + ms / 1000, 2),
                         text=s,
                         unk=R.unk_ratio(s, r.tv),
                         attach=D.punct_metrics(s, r.pr['rules'])['attach_consistency'],
                         state_bytes=int(r.m.state_bytes)))
        print('[cold {}] boot={:.2f}s first={:.1f}ms total={:.2f}s '
              'unk={:.4f} attach={:.4f} | {}'.format(
                  i, r.boot, ms, r.boot + ms / 1000,
                  rows[-1]['unk'], rows[-1]['attach'], s), flush=True)
    return dict(rows=rows,
                mean_boot_s=round(float(np.mean([x['boot_s'] for x in rows])), 2),
                mean_first_ms=round(float(np.mean([x['first_ms'] for x in rows])), 1),
                mean_total_s=round(float(np.mean([x['total_s'] for x in rows])), 2),
                mean_unk=round(float(np.mean([x['unk'] for x in rows])), 4),
                mean_attach=round(float(np.mean([x['attach'] for x in rows])), 4))


def chat_eval(wd, eval3, held4, bl, r, rows):
    out = []
    for x in rows:
        js = PJ.to_word_s(x['text'], wd)
        j = T.judge_one(wd, js, eval3, held4, bl['unigram'])
        out.append(dict(round=x['round'], text=x['text'],
                        latency_ms=x['latency_ms'], ALL=j['ALL'],
                        G1=j['G1'], G2=j['G2'], G3=j['G3'], G4=j['G4'],
                        hit3=j['G4_hit3'], unk=R.unk_ratio(x['text'], r.tv),
                        attach=D.punct_metrics(x['text'], r.pr['rules'])['attach_consistency']))
    n = len(out)
    return dict(rows=out, n=n,
                ALL=round(sum(x['ALL'] for x in out) / n, 3),
                g1=round(sum(x['G1'] for x in out) / n, 3),
                g2=round(sum(x['G2'] for x in out) / n, 3),
                g3=round(sum(x['G3'] for x in out) / n, 3),
                g4=round(sum(x['G4'] for x in out) / n, 3),
                mean_hit3=round(float(np.mean([x['hit3'] for x in out])), 4),
                mean_unk=round(float(np.mean([x['unk'] for x in out])), 4),
                mean_attach=round(float(np.mean([x['attach'] for x in out])), 4),
                unk_zero_rate=round(float(np.mean([x['unk'] == 0 for x in out])), 3),
                attach_one_rate=round(float(np.mean([x['attach'] == 1 for x in out])), 3),
                mean_latency_ms=round(float(np.mean(
                    [x['latency_ms'] for x in out])), 1))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    print('=== cold start x3 ===', flush=True)
    cs = cold(n=3)

    print('\n=== continuous chat (8 rounds, no reset) ===', flush=True)
    r = RF.ReadyFinal2(verbose=False)
    ce = chat_eval(wd, eval3, held4, bl, r, r.chat())
    print('  ALL={} hit3={:.4f} unk={:.4f} attach={:.4f} '
          'unk0={:.3f} attach1={:.3f} lat={:.1f}ms'.format(
              ce['ALL'], ce['mean_hit3'], ce['mean_unk'], ce['mean_attach'],
              ce['unk_zero_rate'], ce['attach_one_rate'],
              ce['mean_latency_ms']), flush=True)
    for x in ce['rows']:
        print('  [{:d}] {:6.1f}ms ALL={} hit3={:.3f} | {}'.format(
            x['round'], x['latency_ms'], x['ALL'], x['hit3'],
            x['text'][:110]), flush=True)

    print('\n=== long mode (24 sentences) ===', flush=True)
    t0 = time.time()
    lg = r.long(n_sentences=24)
    wall = time.time() - t0
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(lg['text'])]
    gl = [tuple(tt[i:i + 3]) for i in range(len(tt) - 2)]
    h3 = sum(1 for g in gl if g in eval3) / max(1, len(gl))
    gl4 = [tuple(tt[i:i + 4]) for i in range(len(tt) - 3)]
    h4 = sum(1 for g in gl4 if g in held4) / max(1, len(gl4))
    print('  sentences={} words={} wall={:.1f}s unk={:.4f} attach={:.4f} '
          'hit3={:.4f} hit4={:.4f}'.format(
              lg['n_sentences'], lg['n_words'], wall,
              R.unk_ratio(lg['text'], r.tv),
              D.punct_metrics(lg['text'], r.pr['rules'])['attach_consistency'],
              h3, h4), flush=True)
    print('  head:', lg['text'][:240], flush=True)

    out = dict(mode='final13', cfg=RF.DEFAULT_CFG,
               cold_start=cs, chat=ce,
               long=dict(n_sentences=lg['n_sentences'],
                         n_words=lg['n_words'], wall_s=round(wall, 1),
                         hit3=round(h3, 4), hit4=round(h4, 4),
                         unk=R.unk_ratio(lg['text'], r.tv),
                         attach=D.punct_metrics(lg['text'],
                                                r.pr['rules'])['attach_consistency'],
                         text=lg['text'][:1200]),
               peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               state_model=int(r.m.state_bytes),
               readonly_extra_bytes=r.tv['state_bytes'] + r.pr['state_bytes'],
               reference=dict(
                   round12=dict(cold_total=15.29, chat_ALL=1.0,
                                chat_hit3=0.5085, chat_unk=0.0,
                                long_hit3=0.5352, long_hit4=0.2454),
                   detok13=dict(raw_attach=0.0, train_attach=1.0,
                                bitexact=True, random_del_attach=0.0807),
                   replay13=dict(original_hit3=0.5721,
                                 repaired_hit3=0.5821,
                                 ci95=[-0.0112, 0.0331],
                                 go_repaired=False)),
               note='排印为展示层白得；状态回放仍用原始字节串；'
                    '主判据一字未改；chat/long 为补充口径')
    json.dump(out, open(os.path.join(EVID, 'final13.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[peak rss] {} KB'.format(out['peak_rss_kb']), flush=True)
    print('[saved] final13.json', flush=True)
    return out


if __name__ == '__main__':
    main()
