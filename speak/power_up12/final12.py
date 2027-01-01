#!/usr/bin/env python3
"""第十二轮收口：最终入口的端到端验收 + replay 口径对照。

    python final12.py
"""
import os
import sys
import json
import time
import resource

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up11', '/data/workspace/power_up10',
           '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ready_final as RF         # noqa: E402
import repair12 as R             # noqa: E402
import power_judge2 as PJ        # noqa: E402
import talk as T                 # noqa: E402
import speak_words as W          # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def cold(n=3):
    rows = []
    for i in range(n):
        r = RF.ReadyFinal(verbose=False)
        t0 = time.time()
        s = r.sentence(prompt=RF.CHAT_PROMPTS[0], seed=51000 + i)
        ms = (time.time() - t0) * 1000
        rows.append(dict(run=i, boot_s=round(r.boot, 2),
                         first_ms=round(ms, 1),
                         total_s=round(r.boot + ms / 1000, 2),
                         text=s, unk_ratio=R.unk_ratio(s, r.tv),
                         state_bytes=int(r.m.state_bytes)))
        print('[cold {}] boot={:.2f}s first={:.1f}ms total={:.2f}s '
              'unk={:.4f} | {}'.format(
                  i, r.boot, ms, r.boot + ms / 1000,
                  rows[-1]['unk_ratio'], s), flush=True)
    return dict(rows=rows,
                mean_boot_s=round(float(np.mean([x['boot_s'] for x in rows])), 2),
                mean_first_ms=round(float(np.mean([x['first_ms'] for x in rows])), 1),
                mean_total_s=round(float(np.mean([x['total_s'] for x in rows])), 2),
                mean_unk=round(float(np.mean([x['unk_ratio'] for x in rows])), 4))


def chat_eval(wd, eval3, held4, bl, tv, rows):
    out = []
    for x in rows:
        js = PJ.to_word_s(x['text'], wd)
        j = T.judge_one(wd, js, eval3, held4, bl['unigram'])
        out.append(dict(round=x['round'], text=x['text'],
                        latency_ms=x['latency_ms'], ALL=j['ALL'],
                        G1=j['G1'], G2=j['G2'], G3=j['G3'], G4=j['G4'],
                        hit3=j['G4_hit3'],
                        unk=R.unk_ratio(x['text'], tv),
                        n_words=len(x['text'].split())))
    n = len(out)
    return dict(rows=out, n=n,
                ALL=round(sum(r['ALL'] for r in out) / n, 3),
                g1=round(sum(r['G1'] for r in out) / n, 3),
                g2=round(sum(r['G2'] for r in out) / n, 3),
                g3=round(sum(r['G3'] for r in out) / n, 3),
                g4=round(sum(r['G4'] for r in out) / n, 3),
                mean_hit3=round(float(np.mean([r['hit3'] for r in out])), 4),
                mean_unk=round(float(np.mean([r['unk'] for r in out])), 4),
                unk_zero_rate=round(float(np.mean([r['unk'] == 0 for r in out])), 3),
                mean_latency_ms=round(float(np.mean(
                    [r['latency_ms'] for r in out])), 1),
                mean_words=round(float(np.mean([r['n_words'] for r in out])), 1))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    print('=== cold start x3 ===', flush=True)
    cs = cold(n=3)

    print('\n=== replay 口径对照：连续 8 轮 chat ===', flush=True)
    chats = {}
    for mode in ('original', 'repaired'):
        r = RF.ReadyFinal(verbose=False, replay=mode)
        ce = chat_eval(wd, eval3, held4, bl, r.tv, r.chat())
        ce['boot_s'] = round(r.boot, 2)
        chats[mode] = ce
        print('  replay={:9s} ALL={} hit3={:.4f} unk={:.4f} unk0={:.3f} '
              'lat={:.1f}ms words={}'.format(
                  mode, ce['ALL'], ce['mean_hit3'], ce['mean_unk'],
                  ce['unk_zero_rate'], ce['mean_latency_ms'], ce['mean_words']),
              flush=True)

    print('\n=== 最终入口 chat 明细（replay=original）===', flush=True)
    for x in chats['original']['rows']:
        print('  [{:d}] {:6.1f}ms ALL={} hit3={:.3f} unk={:.3f} | {}'.format(
            x['round'], x['latency_ms'], x['ALL'], x['hit3'], x['unk'],
            x['text'][:110]), flush=True)

    print('\n=== long mode (24 sentences) ===', flush=True)
    r = RF.ReadyFinal(verbose=False)
    t0 = time.time()
    lg = r.long(n_sentences=24)
    wall = time.time() - t0
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(lg['text'])]
    gl = [tuple(tt[i:i + 3]) for i in range(len(tt) - 2)]
    h3 = sum(1 for g in gl if g in eval3) / max(1, len(gl))
    gl4 = [tuple(tt[i:i + 4]) for i in range(len(tt) - 3)]
    h4 = sum(1 for g in gl4 if g in held4) / max(1, len(gl4))
    print('  sentences={} words={} wall={:.1f}s unk={:.4f} hit3={:.4f} '
          'hit4={:.4f}'.format(lg['n_sentences'], lg['n_words'], wall,
                               R.unk_ratio(lg['text'], r.tv), h3, h4),
          flush=True)
    print('  head:', lg['text'][:220], flush=True)

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = dict(mode='final12', cfg=RF.DEFAULT_CFG,
               cold_start=cs, chats=chats,
               long=dict(n_sentences=lg['n_sentences'], n_words=lg['n_words'],
                         wall_s=round(wall, 1), hit3=round(h3, 4),
                         hit4=round(h4, 4),
                         unk_ratio=R.unk_ratio(lg['text'], r.tv),
                         text=lg['text'][:1000]),
               peak_rss_kb=rss,
               train_vocab_state_bytes=r.tv['state_bytes'],
               reference=dict(
                   round9=dict(cold_total=14.82, chat_ALL=1.0,
                               chat_hit3=0.5085, chat_unk=0.2021,
                               long_words=194, long_wall=6.2,
                               long_hit3=0.4441, peak_rss_kb=87600),
                   round12_32group=dict(ALL=1.0, full=0.5958,
                                        pure=0.0144, unk0=1.0, U=0.9029),
                   round12_long6=dict(hit3=0.5101, hit4=0.2206,
                                      words=219.3, unk=0.0)),
               note='修复只作用于展示串；replay=original 时状态回放与第九轮'
                    '逐位一致；主判据一字未改；chat/long 为补充口径')
    json.dump(out, open(os.path.join(EVID, 'final12.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[peak rss] {} KB'.format(rss), flush=True)
    print('[saved] final12.json', flush=True)
    return out


if __name__ == '__main__':
    main()
