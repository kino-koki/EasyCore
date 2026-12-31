#!/usr/bin/env python3
"""第三轮迭代 b：隔离重排 + 长程连贯 + 复读罚，一次 boot 跑完。

    python round3b.py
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
import final_tune3 as FT          # noqa: E402
import speak_words as W           # noqa: E402
import talk as T                  # noqa: E402

EVID = os.path.join(HERE, 'evidence')


# ---------------- T1'' 长程连贯（分句续写 v2） ----------------
def t1pp(d, m, wd, eval3, held4, bl, ps, rank3, n_trials=6):
    rows = []
    for sd in range(n_trials):
        mm = copy.deepcopy(m)
        pr = ps[sd % len(ps)]
        ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
        chain = B3.sentence_chain_free(mm, d, wd, rank3, prompt=ptxt,
                                       n_sentences=10, n_cands=8,
                                       seed_base=80000 + sd * 211)
        met = B3.chain_metrics(chain, wd, eval3, held4)
        txt = chain['text']; words = txt.split()
        prun = max((len(x) for x in re.findall(r'([^\w\s]+)', txt)), default=0)
        cycle = bool(len(words) >= 12 and any(
            words[-12:] == words[-12:][:p] * (12 // p) for p in (1, 2, 3, 4, 6)))
        unk = B3.tokenize_unk(txt, wd)
        shape_ok = bool(len(words) >= 100 and unk == 0
                        and prun <= 2 and not cycle)
        coherent = bool(met['hit3'] > 2 * bl['unigram'])
        rows.append(dict(seed=sd, prompt=ptxt,
                         n_words=len(words), n_sentences=chain['n_sentences'],
                         unk=unk, punct_run=prun, cycle=cycle,
                         hit3=met['hit3'], hit4=met['hit4'],
                         mean_sentence_hit3=met['mean_sentence_hit3'],
                         shape_ok=shape_ok, coherent=coherent,
                         ok=bool(shape_ok and coherent),
                         per_sentence=met['per_sentence'],
                         text=txt[:800]))
    n = len(rows)
    return dict(title="T1'' 分句续写 v2（字节自由成句 + 训练流重排，状态连续）",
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
                prev_long_hit3=0.0911,
                prev_chain_hit3=0.0847,
                note='重排只用训练流 rank3；评估只用 eval3/held4，物理隔离')


# ---------------- T2'' 候选池（隔离重排） ----------------
def build_pool_train(d, m, wd, rank3, ps, n=24):
    pool = {}
    for pr in ps:
        ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
        for sd in (0, 1, 2, 3):
            cands = []
            for c in range(n):
                mm = copy.deepcopy(m)
                B2.prime(mm, d, ptxt)
                s = B2.decode(mm, d, seed=51000 + sd * 131 + c * 7)
                r = B3.rank_on_train(d, wd, s, rank3)
                cands.append(dict(rank=r, text=r['text']))
            pool[(ptxt, sd)] = cands
    return pool


def train_6grams(wd, n=12000):
    seq = list(wd['train'][:n])
    return set(tuple(seq[i:i + 6]) for i in range(len(seq) - 5))


def copy_ratio(c, wd, ref6):
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(c['text'])]
    if len(tt) < 6:
        return 0.0
    g = [tuple(tt[i:i + 6]) for i in range(len(tt) - 5)]
    return sum(1 for x in g if x in ref6) / len(g)


def evaluate2(pool, wd, eval3, held4, bl, w_end=0.08, w_copy=0.0,
              min_words=0, n_cands=12, ref6=None):
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for c in cands[:n_cands]:
            r = c['rank']
            sc = (r['score']
                  + w_end * (1.0 if FT.ends_sentence(c['text']) else 0.0)
                  - w_copy * (copy_ratio(c, wd, ref6) if ref6 is not None else 0.0)
                  - (0.5 if r['n_words'] < min_words else 0.0))
            scored.append((sc, r))
        scored.sort(key=lambda x: -x[0])
        r = scored[0][1]
        j = T.judge_one(wd, PJ.to_word_s(r['text'], wd), eval3,
                        held4, bl['unigram'])
        rows.append(dict(prompt=ptxt, seed=sd, text=r['text'], **j))
    n = len(rows)
    vals = np.array([r['G4_hit3'] for r in rows], np.float64)
    rng = np.random.default_rng(20261231)
    boots = rng.choice(vals, (10000, n), replace=True).mean(1)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    k = int((vals > bl['unigram']).sum())
    p_sign = sum(math.comb(n, j) for j in range(k, n + 1)) / (2 ** n)
    return dict(w_end=w_end, w_copy=w_copy, min_words=min_words,
                n_cands=n_cands,
                ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                g1=round(sum(r['G1'] for r in rows) / n, 3),
                g2=round(sum(r['G2'] for r in rows) / n, 3),
                g3=round(sum(r['G3'] for r in rows) / n, 3),
                g4=round(sum(r['G4'] for r in rows) / n, 3),
                mean_hit3=round(float(vals.mean()), 4),
                mean_words=round(float(np.mean([r['G1_len'] for r in rows])), 1),
                G4_group=dict(mean=round(float(vals.mean()), 4),
                              baseline=round(bl['unigram'], 4),
                              ratio=round(float(vals.mean() / bl['unigram']), 2),
                              ci95=[round(ci[0], 4), round(ci[1], 4)],
                              pos=k, n=n, p_sign=p_sign),
                rows=rows)


def t2pp(d, m, wd, eval3, held4, rank3, bl, ps):
    pool = build_pool_train(d, m, wd, rank3, ps, n=24)
    ref6 = train_6grams(wd)
    configs = []
    for nc in (12, 16, 24):
        for wc in (0.0, 0.1, 0.3, 0.6):
            r = evaluate2(pool, wd, eval3, held4, bl,
                          w_end=0.08, w_copy=wc, min_words=0,
                          n_cands=nc, ref6=ref6)
            configs.append({k: v for k, v in r.items() if k != 'rows'})
            print('   nc={} w_copy={} ALL={} g3={} hit3={} words={}'.format(
                nc, wc, r['ALL'], r['g3'], r['mean_hit3'], r['mean_words']))
    best = max(configs, key=lambda x: (x['ALL'], x['mean_hit3']))
    eligible = [c for c in configs
                if c['ALL'] >= 1.0 and c['mean_hit3'] >= 0.7166]
    return dict(note='重排只用训练流 rank3 / 6-gram；判据一字未改',
                configs=configs, best=best,
                eligible_all1_keep_hit3=eligible,
                prev=dict(ALL=0.969, mean_hit3=0.7166),
                prev_n24_eval3_rerank=dict(ALL=0.906, mean_hit3=0.8066))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B3.byte_corpus()
    t0 = time.time(); m = B3.learn(d, verbose=False)
    boot = time.time() - t0
    print('[boot] {:.1f}s state={}B V={}'.format(boot, m.state_bytes, d['V']))

    t1 = t1pp(d, m, wd, eval3, held4, bl, ps, rank3)
    print("T1'' shape={} coherent={} pass={} hit3={} (prev 0.0911, thr {})".format(
        t1['shape_rate'], t1['coherent_rate'], t1['pass_rate'],
        t1['mean_hit3'], t1['threshold_2x']))
    for r in t1['rows']:
        print('   words={} unk={} hit3={} hit4={} sent_hit3={} shape={} coh={}'.format(
            r['n_words'], r['unk'], r['hit3'], r['hit4'],
            r['mean_sentence_hit3'], r['shape_ok'], r['coherent']))

    t2 = t2pp(d, m, wd, eval3, held4, rank3, bl, ps)
    print("T2'' best ALL={} hit3={} | ALL=1.0且hit3>=0.7166: {}".format(
        t2['best']['ALL'], t2['best']['mean_hit3'],
        len(t2['eligible_all1_keep_hit3'])))

    out = dict(mode='round3b',
               setup=dict(V=d['V'], state_bytes=int(m.state_bytes),
                          boot_s=round(boot, 1), baselines=bl, prompts=len(ps)),
               T1pp=t1, T2pp=t2)
    json.dump(out, open(os.path.join(EVID, 'round3b_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] round3b_main.json')
    return out


if __name__ == '__main__':
    main()
