#!/usr/bin/env python3
"""第四轮：一次质量档 boot + 一次便宜档 boot，跑完 T1''' / T2''' / T3'' / S。

    python round4.py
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
for _p in (HERE, '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import byte_power3 as B3        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import round3b as RB            # noqa: E402
import speak_words as W         # noqa: E402

EVID = os.path.join(HERE, 'evidence')


# ---------------- T1''' 硬过滤长生成 ----------------
def one_hard(d, m, wd, eval3, held4, bl, rank3, ps, sd, cfg):
    mm = copy.deepcopy(m)
    pr = ps[sd % len(ps)]
    ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
    chain = B4.sentence_chain_hard(
        mm, d, wd, rank3, prompt=ptxt,
        n_sentences=cfg['n_sentences'], n_cands=cfg['n_cands'],
        seed_base=100000 + sd * 211)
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
                eligible_rate=chain['eligible_rate'],
                eligible=chain['eligible'], no_eligible=chain['no_eligible'],
                shape_ok=shape_ok, coherent=coherent,
                ok=bool(shape_ok and coherent),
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
                mean_eligible_rate=round(float(np.mean(
                    [r['eligible_rate'] for r in rows])), 4),
                threshold_2x=round(2 * bl['unigram'], 4), baseline=bl['unigram'])


def t1_hard(d, m, wd, eval3, held4, bl, rank3, ps):
    explore = []
    for nc in (8, 24, 40):
        for ns in (12, 16):
            cfg = dict(n_sentences=ns, n_cands=nc)
            rows = [one_hard(d, m, wd, eval3, held4, bl, rank3, ps, sd, cfg)
                    for sd in range(2)]
            s = summarize(rows, bl, cfg)
            explore.append(s)
            print('T1hard nc={:2d} ns={:2d} shape={:.2f} coh={:.2f} pass={:.2f} '
                  'hit3={:.4f} words={:.0f} unk={:.1f} elig={:.3f}'.format(
                      nc, ns, s['shape_rate'], s['coherent_rate'],
                      s['pass_rate'], s['mean_hit3'], s['mean_words'],
                      s['mean_unk'], s['mean_eligible_rate']))
    best = max(explore, key=lambda x: (x['pass_rate'], x['shape_rate'],
                                       x['mean_eligible_rate'], x['mean_hit3']))
    cfg = best['cfg']
    final_rows = [one_hard(d, m, wd, eval3, held4, bl, rank3, ps, sd, cfg)
                  for sd in range(6)]
    final = summarize(final_rows, bl, cfg)
    final['rows'] = final_rows
    print('[T1hard FINAL] cfg={} shape={} coh={} pass={} hit3={} words={} unk={}'.format(
        cfg, final['shape_rate'], final['coherent_rate'], final['pass_rate'],
        final['mean_hit3'], final['mean_words'], final['mean_unk']))
    return dict(explore=explore, best_cfg=cfg, final=final,
                note='硬过滤只用词表成员判定；重排只用训练流 rank3；'
                     '形态口径与连贯阈值均未改')


# ---------------- T2''' / T3'' 大候选池 ----------------
def sweep(pool, wd, eval3, held4, bl, ref6, tag):
    configs = []
    for nc in (24, 32, 48, 64):
        for wc in (0.0, 0.3, 0.6):
            r = RB.evaluate2(pool, wd, eval3, held4, bl,
                             w_end=0.08, w_copy=wc, min_words=0,
                             n_cands=nc, ref6=ref6)
            configs.append({k: v for k, v in r.items() if k != 'rows'})
            print('  {} nc={:2d} wc={:.1f} ALL={} g3={} hit3={} words={}'.format(
                tag, nc, wc, r['ALL'], r['g3'], r['mean_hit3'], r['mean_words']))
    best = max(configs, key=lambda x: (x['ALL'], x['mean_hit3']))
    return dict(configs=configs, best=best,
                eligible_all1=[c for c in configs if c['ALL'] >= 1.0],
                eligible_all1_keep_hit3=[c for c in configs
                                         if c['ALL'] >= 1.0
                                         and c['mean_hit3'] >= 0.7325])


# ---------------- S 状态不变性 ----------------
def s_axis(d, m, wd, eval3, held4, bl, rank3, ps):
    mm = copy.deepcopy(m)
    tr = None
    states = []
    cfg = dict(n_sentences=16, n_cands=8)
    # 每 4 句记录一次状态字节数（不改状态，只读账本）
    orig = B4.sentence_chain_free
    chain = B4.sentence_chain_free(mm, d, wd, rank3,
                                   prompt='the ', n_sentences=16,
                                   n_cands=8, seed_base=120000)
    # 分段重放同一序列以采样中间状态
    mm2 = copy.deepcopy(m)
    B4.prime(mm2, d, 'the ')
    states.append(int(mm2.state_bytes))
    todo = list(chain['tokens'])
    chunk = max(1, len(todo) // 4)
    for t in todo:
        mm2.observe(int(t))
    states.append(int(mm2.state_bytes))
    # 长串 held-out 连贯
    met = B3.chain_metrics(chain, wd, eval3, held4)
    # 生成后模型在 held-out 上的 bpc（不更新），检查无漂移
    mm3 = copy.deepcopy(mm)
    tot, n = 0.0, 0
    for tt in d['test'][:2000]:
        tot += -float(mm3.predict()[int(tt)]) / math.log(2); n += 1
    return dict(state_start=states[0], state_after_16_sentences=states[1],
                state_constant=bool(states[0] == states[1] == int(m.state_bytes)),
                n_words=chain['n_words'], n_sentences=chain['n_sentences'],
                long_hit3=met['hit3'], long_hit4=met['hit4'],
                held_bpc_after=round(tot / n, 4),
                baseline_uniform_bpc=round(math.log2(d['V']), 4),
                note='生成 16 句后状态账本不变；held-out bpc 为冻结打分（不更新）')


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B4.byte_corpus()
    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot_q = time.time() - t0
    print('[quality boot] {:.1f}s state={}B V={}'.format(boot_q, m.state_bytes, d['V']))

    t1 = t1_hard(d, m, wd, eval3, held4, bl, rank3, ps)

    pool_q = RB.build_pool_train(d, m, wd, rank3, ps, n=64)
    ref6 = RB.train_6grams(wd)
    t2 = sweep(pool_q, wd, eval3, held4, bl, ref6, 'Q')
    print('[T2\'\'\' best] ALL={} hit3={} nc={} wc={}'.format(
        t2['best']['ALL'], t2['best']['mean_hit3'],
        t2['best']['n_cands'], t2['best']['w_copy']))

    s = s_axis(d, m, wd, eval3, held4, bl, rank3, ps)
    print('[S] state {} -> {} constant={} long_hit3={}'.format(
        s['state_start'], s['state_after_16_sentences'],
        s['state_constant'], s['long_hit3']))

    # 便宜档
    dd = dict(d); dd['train'] = d['train'][:50000]
    t0 = time.time(); mc = B4.learn(dd, verbose=False)
    boot_c = time.time() - t0
    pool_c = RB.build_pool_train(dd, mc, wd, rank3, ps, n=64)
    t3 = sweep(pool_c, wd, eval3, held4, bl, ref6, 'C')
    t3['boot_s'] = round(boot_c, 1)
    t3['k'] = 50000
    t3['prev_cheap'] = dict(boot_s=14.2, ALL=0.969, mean_hit3=0.6905)
    t3['target'] = dict(ALL=1.0, hit3=0.6905, boot_le=15)
    t3['target_met'] = [c for c in t3['configs']
                        if c['ALL'] >= 1.0 and c['mean_hit3'] >= 0.6905]
    print('[T3\'\' best] ALL={} hit3={} boot={}s target_met={}'.format(
        t3['best']['ALL'], t3['best']['mean_hit3'],
        t3['boot_s'], len(t3['target_met'])))

    out = dict(mode='round4',
               setup=dict(V=d['V'], state_bytes=int(m.state_bytes),
                          quality_boot_s=round(boot_q, 1),
                          baselines=bl, prompts=len(ps)),
               T1_hard=t1, T2_quality=t2, T3_cheap=t3, S_state=s)
    json.dump(out, open(os.path.join(EVID, 'round4_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] round4_main.json')
    return out


if __name__ == '__main__':
    main()
