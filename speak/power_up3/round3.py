#!/usr/bin/env python3
"""第三轮主实验：一次 boot 跑 T1' 长程连贯 + T2' 主判据 + T3' 便宜档。

    python round3.py --main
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
for _p in (HERE, '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power3 as B3          # noqa: E402
import byte_power2 as B2          # noqa: E402
import power_judge2 as PJ         # noqa: E402
import scan_decode as SC          # noqa: E402
import final_tune3 as FT           # noqa: E402
import speak_words as W           # noqa: E402
import talk as T                  # noqa: E402

EVID = os.path.join(HERE, 'evidence')


# ---------------- T1' 长程连贯 ----------------
def t1p(d, m, wd, eval3, held4, bl, ps, n_trials=6):
    tr = B3.build_trie(wd)
    rows = []
    for sd in range(n_trials):
        mm = copy.deepcopy(m)
        pr = ps[sd % len(ps)]
        ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
        chain = B3.sentence_chain(mm, d, wd, tr, prompt=ptxt,
                                  n_sentences=10,
                                  seed_base=70000 + sd * 211,
                                  per_sentence_max_words=30)
        met = B3.chain_metrics(chain, wd, eval3, held4)
        txt = chain['text']
        words = txt.split()
        prun = max((len(x) for x in re.findall(r'([^\w\s]+)', txt)), default=0)
        cycle = bool(len(words) >= 12 and any(
            words[-12:] == words[-12:][:p] * (12 // p) for p in (1, 2, 3, 4, 6)))
        unk = sum(1 for w in words if w.lower() not in wd['idx'])
        shape_ok = bool(len(words) >= 100 and unk == 0
                        and prun <= 2 and not cycle)
        coherent = bool(met['hit3'] > 2 * bl['unigram'])
        rows.append(dict(seed=sd, prompt=ptxt,
                         n_words=len(words), n_sentences=chain['n_sentences'],
                         unk=unk, punct_run=prun, cycle=cycle,
                         hit3=met['hit3'], hit4=met['hit4'],
                         mean_sentence_hit3=met['mean_sentence_hit3'],
                         n_3grams=met['n_3grams'],
                         shape_ok=shape_ok, coherent=coherent,
                         ok=bool(shape_ok and coherent),
                         per_sentence=met['per_sentence'],
                         text=txt[:600]))
    n = len(rows)
    return dict(
        title="T1' 分句续写长程连贯（状态连续、trie 保 unk=0）",
        note='形态口径与 FREEZE3 一致；coherent 判据 = hit3 > 2× unigram 基线',
        n_trials=n, rows=rows,
        shape_rate=round(sum(r['shape_ok'] for r in rows) / n, 3),
        coherent_rate=round(sum(r['coherent'] for r in rows) / n, 3),
        pass_rate=round(sum(r['ok'] for r in rows) / n, 3),
        mean_hit3=round(float(np.mean([r['hit3'] for r in rows])), 4),
        mean_hit4=round(float(np.mean([r['hit4'] for r in rows
                                       if r['hit4'] is not None])), 4),
        mean_words=round(float(np.mean([r['n_words'] for r in rows])), 1),
        baseline_unigram=bl['unigram'],
        threshold_2x=round(2 * bl['unigram'], 4),
        prev_long_hit3=0.0911)


# ---------------- T2' 主判据 ----------------
def t2p(d, m, wd, eval3, held4, bl, ps, n_pool=24):
    pool = SC.build_pool(d, m, wd, eval3, ps, n=n_pool)
    for cands in pool.values():
        for c in cands:
            c['rep'] = FT.internal_repeat(c['text'], wd)
    # 候选池规模 × 句末项 × 最短过滤
    configs = []
    for nc in (12, 16, 24):
        for we in (0.08, 0.15):
            for mw in (0, 5):
                r = FT.evaluate(pool, wd, eval3, held4, bl, we, 0.0,
                                min_words=mw, n_cands=nc)
                configs.append({k: v for k, v in r.items() if k != 'rows'})
    best = max(configs, key=lambda x: (x['ALL'], x['mean_hit3']))
    # 主目标：ALL=1.000 且 hit3 不低于上一轮 0.7166
    eligible = [c for c in configs
                if c['ALL'] >= 1.0 and c['mean_hit3'] >= 0.7166]
    return dict(note='同尺子一次候选池多次重排；判据一字未改',
                configs=configs,
                best=best,
                eligible_all1_keep_hit3=eligible,
                prev=dict(ALL=0.969, mean_hit3=0.7166))


# ---------------- T3' 便宜档 ----------------
def t3p(d, wd, eval3, held4, bl, ps, best_cfg, n_pool=24):
    dd = dict(d); dd['train'] = d['train'][:50000]
    t0 = time.time(); mc = B3.learn(dd, verbose=False)
    boot = time.time() - t0
    pool = SC.build_pool(dd, mc, wd, eval3, ps, n=n_pool)
    for cands in pool.values():
        for c in cands:
            c['rep'] = FT.internal_repeat(c['text'], wd)
    r = FT.evaluate(pool, wd, eval3, held4, bl,
                    best_cfg['w_end'], 0.0,
                    min_words=best_cfg.get('min_words', 0),
                    n_cands=best_cfg['n_cands'])
    out = {k: v for k, v in r.items() if k != 'rows'}
    out['boot_s'] = round(boot, 1)
    out['state_bytes'] = int(mc.state_bytes)
    out['k'] = 50000
    mm = copy.deepcopy(mc)
    tot, nn = 0.0, 0
    for tt in d['test'][:3000]:
        tot += -float(mm.predict()[int(tt)]) / math.log(2); nn += 1
        mm.observe(int(tt))
    out['english_held_bpc'] = round(tot / nn, 4)
    out['prev_cheap'] = dict(boot_s=14.2, ALL=0.969, mean_hit3=0.6905)
    return out


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B3.byte_corpus()
    t0 = time.time(); m = B3.learn(d, verbose=False)
    boot = time.time() - t0
    print('[boot] {:.1f}s state={}B V={}'.format(boot, m.state_bytes, d['V']))

    t1 = t1p(d, m, wd, eval3, held4, bl, ps)
    print("T1' shape={} coherent={} pass={} mean_hit3={} (prev 0.0911, thr {})".format(
        t1['shape_rate'], t1['coherent_rate'], t1['pass_rate'],
        t1['mean_hit3'], t1['threshold_2x']))
    for r in t1['rows']:
        print('   words={} hit3={} hit4={} sent_hit3={} shape={} coh={}'.format(
            r['n_words'], r['hit3'], r['hit4'], r['mean_sentence_hit3'],
            r['shape_ok'], r['coherent']))

    t2 = t2p(d, m, wd, eval3, held4, bl, ps)
    print("T2' best ALL={} hit3={} | ALL=1.0且hit3≥0.7166 的配置数={}".format(
        t2['best']['ALL'], t2['best']['mean_hit3'],
        len(t2['eligible_all1_keep_hit3'])))
    for c in t2['configs']:
        print('   nc={} we={} mw={} ALL={} g3={} hit3={}'.format(
            c['n_cands'], c['w_end'], c.get('min_words', 0),
            c['ALL'], c['g3'], c['mean_hit3']))

    t3 = t3p(d, wd, eval3, held4, bl, ps, t2['best'])
    print("T3' boot={}s ALL={} hit3={} bpc={}".format(
        t3['boot_s'], t3['ALL'], t3['mean_hit3'], t3['english_held_bpc']))

    out = dict(mode='round3',
               setup=dict(V=d['V'], state_bytes=int(m.state_bytes),
                          boot_s=round(boot, 1), baselines=bl,
                          prompts=len(ps)),
               T1p=t1, T2p=t2, T3p=t3)
    json.dump(out, open(os.path.join(EVID, 'round3_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] round3_main.json')
    return out


if __name__ == '__main__':
    main()
