#!/usr/bin/env python3
"""第十四轮收口：ready_final3 端到端验收（含 sym_thr / w4 对照）。

    python final14.py
"""
import os
import sys
import json
import time
import resource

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

import ready_final3 as RF        # noqa: E402
import sym14 as S                # noqa: E402
import detok13 as D              # noqa: E402
import repair12 as R             # noqa: E402
import data_axis as DA           # noqa: E402
import power_judge2 as PJ        # noqa: E402
import talk as T                 # noqa: E402
import speak_words as W          # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def cold(n=3):
    rows = []
    for i in range(n):
        r = RF.ReadyFinal3(verbose=False)
        t0 = time.time()
        s = r.sentence(prompt=RF.CHAT_PROMPTS[0], seed=51000 + i)
        ms = (time.time() - t0) * 1000
        rows.append(dict(run=i, boot_s=round(r.boot, 2),
                         first_ms=round(ms, 1),
                         total_s=round(r.boot + ms / 1000, 2),
                         text=s, unk=R.unk_ratio(s, r.tv),
                         punct=D.punct_metrics(s, r.pr['rules'])['attach_consistency'],
                         sym=S.sym_metrics(s, r.pr['rules'])['sym_attach'],
                         state_bytes=int(r.m.state_bytes)))
        print('[cold {}] boot={:.2f}s first={:.1f}ms total={:.2f}s '
              'unk={:.4f} punct={:.4f} sym={:.4f} | {}'.format(
                  i, r.boot, ms, r.boot + ms / 1000, rows[-1]['unk'],
                  rows[-1]['punct'], rows[-1]['sym'], s), flush=True)
    return dict(rows=rows,
                mean_boot_s=round(float(np.mean([x['boot_s'] for x in rows])), 2),
                mean_first_ms=round(float(np.mean([x['first_ms'] for x in rows])), 1),
                mean_total_s=round(float(np.mean([x['total_s'] for x in rows])), 2),
                mean_unk=round(float(np.mean([x['unk'] for x in rows])), 4),
                mean_punct=round(float(np.mean([x['punct'] for x in rows])), 4),
                mean_sym=round(float(np.mean([x['sym'] for x in rows])), 4))


def chat_eval(wd, eval3, held4, bl, r, rows):
    out = []
    for x in rows:
        js = PJ.to_word_s(x['text'], wd)
        j = T.judge_one(wd, js, eval3, held4, bl['unigram'])
        out.append(dict(round=x['round'], text=x['text'],
                        latency_ms=x['latency_ms'], ALL=j['ALL'],
                        G1=j['G1'], G2=j['G2'], G3=j['G3'], G4=j['G4'],
                        hit3=j['G4_hit3'], unk=R.unk_ratio(x['text'], r.tv),
                        punct=D.punct_metrics(x['text'], r.pr['rules'])['attach_consistency'],
                        sym=S.sym_metrics(x['text'], r.pr['rules'])['sym_attach']))
    n = len(out)
    return dict(rows=out, n=n,
                ALL=round(sum(x['ALL'] for x in out) / n, 3),
                g1=round(sum(x['G1'] for x in out) / n, 3),
                g2=round(sum(x['G2'] for x in out) / n, 3),
                g3=round(sum(x['G3'] for x in out) / n, 3),
                g4=round(sum(x['G4'] for x in out) / n, 3),
                mean_hit3=round(float(np.mean([x['hit3'] for x in out])), 4),
                mean_unk=round(float(np.mean([x['unk'] for x in out])), 4),
                mean_punct=round(float(np.mean([x['punct'] for x in out])), 4),
                mean_sym=round(float(np.mean([x['sym'] for x in out])), 4),
                unk_zero_rate=round(float(np.mean([x['unk'] == 0 for x in out])), 3),
                mean_latency_ms=round(float(np.mean(
                    [x['latency_ms'] for x in out])), 1))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    print('=== cold start x3 ===', flush=True)
    cs = cold(n=3)

    print('\n=== chat 8 rounds: w4 control ===', flush=True)
    chats = {}
    for w4 in (0.0, 0.05):
        r = RF.ReadyFinal3(verbose=False, w4=w4)
        ce = chat_eval(wd, eval3, held4, bl, r, r.chat())
        ce['boot_s'] = round(r.boot, 2)
        chats[str(w4)] = ce
        print('  w4={:.2f} ALL={} hit3={:.4f} unk={:.4f} punct={:.4f} '
              'sym={:.4f} lat={:.1f}ms'.format(
                  w4, ce['ALL'], ce['mean_hit3'], ce['mean_unk'],
                  ce['mean_punct'], ce['mean_sym'],
                  ce['mean_latency_ms']), flush=True)

    print('\n=== default chat 明细 ===', flush=True)
    for x in chats['0.0']['rows']:
        print('  [{:d}] {:6.1f}ms ALL={} hit3={:.3f} sym={:.3f} | {}'.format(
            x['round'], x['latency_ms'], x['ALL'], x['hit3'], x['sym'],
            x['text'][:110]), flush=True)

    print('\n=== long mode (24 sentences) ===', flush=True)
    r = RF.ReadyFinal3(verbose=False)
    t0 = time.time()
    lg = r.long(n_sentences=24)
    wall = time.time() - t0
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(lg['text'])]
    gl = [tuple(tt[i:i + 3]) for i in range(len(tt) - 2)]
    h3 = sum(1 for g in gl if g in eval3) / max(1, len(gl))
    gl4 = [tuple(tt[i:i + 4]) for i in range(len(tt) - 3)]
    h4 = sum(1 for g in gl4 if g in held4) / max(1, len(gl4))
    print('  sentences={} words={} wall={:.1f}s unk={:.4f} punct={:.4f} '
          'sym={:.4f} hit3={:.4f} hit4={:.4f}'.format(
              lg['n_sentences'], lg['n_words'], wall,
              R.unk_ratio(lg['text'], r.tv),
              D.punct_metrics(lg['text'], r.pr['rules'])['attach_consistency'],
              S.sym_metrics(lg['text'], r.pr['rules'])['sym_attach'],
              h3, h4), flush=True)
    print('  head:', lg['text'][:240], flush=True)

    out = dict(mode='final14', cfg=RF.DEFAULT_CFG,
               cold_start=cs, chats=chats,
               long=dict(n_sentences=lg['n_sentences'],
                         n_words=lg['n_words'], wall_s=round(wall, 1),
                         hit3=round(h3, 4), hit4=round(h4, 4),
                         unk=R.unk_ratio(lg['text'], r.tv),
                         punct=D.punct_metrics(lg['text'],
                                               r.pr['rules'])['attach_consistency'],
                         sym=S.sym_metrics(lg['text'],
                                           r.pr['rules'])['sym_attach'],
                         text=lg['text'][:1200]),
               peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               state_model=int(r.m.state_bytes),
               readonly_extra_bytes=r.tv['state_bytes'] + r.pr['state_bytes'],
               reference=dict(
                   round13=dict(cold_attach=1.0, chat_ALL=1.0,
                                chat_hit3=0.5085, chat_unk=0.0),
                   power14=dict(sym_thr07=0.7033, sym_punct13=0.5863,
                                bitexact=True, w4_005_full=0.6213,
                                w4_0_full=0.5958, passing=[])),
               note='sym_thr=0.7 为展示层白得；w4=0.05 为弱证据可选配置、'
                    '不设默认；主判据一字未改；chat/long 为补充口径')
    json.dump(out, open(os.path.join(EVID, 'final14.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[peak rss] {} KB'.format(out['peak_rss_kb']), flush=True)
    print('[saved] final14.json', flush=True)
    return out


if __name__ == '__main__':
    main()
