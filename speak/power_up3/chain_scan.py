#!/usr/bin/env python3
"""T1 收口：unk 权重 × 句子数扫描，再对最优跑 6 trials 冻结口径确认。

    python chain_scan.py
"""
import os
import sys
import json
import time
import copy
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power3 as B3        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import speak_words as W         # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def one(d, m, wd, eval3, held4, bl, rank3, ps, sd, cfg):
    mm = copy.deepcopy(m)
    pr = ps[sd % len(ps)]
    ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
    chain = B3.sentence_chain_free(
        mm, d, wd, rank3, prompt=ptxt,
        n_sentences=cfg['n_sentences'], n_cands=cfg['n_cands'],
        seed_base=90000 + sd * 211, w_unk=cfg['w_unk'])
    met = B3.chain_metrics(chain, wd, eval3, held4)
    txt = chain['text']; words = txt.split()
    prun = max((len(x) for x in re.findall(r'([^\w\s]+)', txt)), default=0)
    cycle = bool(len(words) >= 12 and any(
        words[-12:] == words[-12:][:p] * (12 // p) for p in (1, 2, 3, 4, 6)))
    unk = B3.tokenize_unk(txt, wd)
    shape_ok = bool(len(words) >= 100 and unk == 0 and prun <= 2 and not cycle)
    coherent = bool(met['hit3'] > 2 * bl['unigram'])
    return dict(seed=sd, n_words=len(words), unk=unk, punct_run=prun,
                cycle=cycle, hit3=met['hit3'], hit4=met['hit4'],
                mean_sentence_hit3=met['mean_sentence_hit3'],
                shape_ok=shape_ok, coherent=coherent,
                ok=bool(shape_ok and coherent),
                n_sentences=chain['n_sentences'],
                per_sentence=met['per_sentence'], text=txt[:800])


def summarize(rows, bl, cfg):
    n = len(rows)
    return dict(cfg=cfg, n=n,
                shape_rate=round(sum(r['shape_ok'] for r in rows) / n, 3),
                coherent_rate=round(sum(r['coherent'] for r in rows) / n, 3),
                pass_rate=round(sum(r['ok'] for r in rows) / n, 3),
                mean_hit3=round(float(np.mean([r['hit3'] for r in rows])), 4),
                mean_hit4=round(float(np.mean([r['hit4'] for r in rows
                                               if r['hit4'] is not None])), 4),
                mean_words=round(float(np.mean([r['n_words'] for r in rows])), 1),
                mean_unk=round(float(np.mean([r['unk'] for r in rows])), 1),
                threshold_2x=round(2 * bl['unigram'], 4),
                baseline=bl['unigram'])


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B3.byte_corpus()
    t0 = time.time(); m = B3.learn(d, verbose=False)
    print('[boot] {:.1f}s'.format(time.time() - t0))

    # 探索：3 trials × 配置
    explore = []
    for ns in (12, 16):
        for wu in (0.25, 1.0, 2.5, 5.0):
            cfg = dict(n_sentences=ns, n_cands=8, w_unk=wu)
            rows = [one(d, m, wd, eval3, held4, bl, rank3, ps, sd, cfg)
                    for sd in range(3)]
            s = summarize(rows, bl, cfg)
            explore.append(s)
            print('ns={:2d} w_unk={:4.2f} shape={:.2f} coh={:.2f} pass={:.2f} '
                  'hit3={:.4f} words={:.0f} unk={:.1f}'.format(
                      ns, wu, s['shape_rate'], s['coherent_rate'],
                      s['pass_rate'], s['mean_hit3'], s['mean_words'],
                      s['mean_unk']))
    best = max(explore, key=lambda x: (x['pass_rate'], x['mean_hit3'],
                                       x['shape_rate']))
    print('[best explore]', best['cfg'], 'pass', best['pass_rate'],
          'hit3', best['mean_hit3'])

    # 最优配置 6 trials 冻结口径确认
    cfg = best['cfg']
    final_rows = [one(d, m, wd, eval3, held4, bl, rank3, ps, sd, cfg)
                  for sd in range(6)]
    final = summarize(final_rows, bl, cfg)
    final['rows'] = final_rows
    print('\n[FINAL 6 trials] shape={} coherent={} pass={} hit3={} hit4={} '
          'words={} unk={}'.format(final['shape_rate'], final['coherent_rate'],
                                   final['pass_rate'], final['mean_hit3'],
                                   final['mean_hit4'], final['mean_words'],
                                   final['mean_unk']))
    for r in final_rows:
        print('   words={} unk={} hit3={} hit4={} shape={} coh={}'.format(
            r['n_words'], r['unk'], r['hit3'], r['hit4'],
            r['shape_ok'], r['coherent']))

    out = dict(mode='chain_scan', explore=explore,
               best_explore_cfg=cfg, final=final,
               note='重排只用训练流 rank3；评估用 eval3/held4；'
                    '冻结形态口径与连贯阈值均未改')
    json.dump(out, open(os.path.join(EVID, 'chain_scan.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] chain_scan.json')
    return out


if __name__ == '__main__':
    main()
