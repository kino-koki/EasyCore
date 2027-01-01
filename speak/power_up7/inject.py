#!/usr/bin/env python3
"""第七轮 b：把 comp 用作生成分布的一部分（不只看重排）。

    python inject.py
"""
import os
import sys
import json
import math
import time
import copy
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import round3b as RB            # noqa: E402
import data_axis as DA          # noqa: E402
import generalize as G          # noqa: E402
import compose7 as C7           # noqa: E402
import final_tune3 as FT        # noqa: E402
import speak_words as W         # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def build_inject_pool(wd, cs, d, top_n=20000):
    """只引用训练流：comp 里按 bigram 频次加权、且字节全在 d['idx'] 的片段。"""
    seq = list(wd['train'])
    bi = Counter(tuple(seq[i:i + 2]) for i in range(len(seq) - 1))
    scored = []
    for g in cs['comp']:
        s = bi.get((g[0], g[1]), 0) + bi.get((g[1], g[2]), 0)
        if s <= 0:
            continue
        text = ' '.join(wd['inv'][t] for t in g)
        raw = text.encode('utf-8')
        if all(b in d['idx'] for b in raw) and all(c < 128 for c in raw):
            scored.append((s, raw))
    scored.sort(key=lambda x: -x[0])
    top = scored[:top_n]
    w = np.asarray([x[0] for x in top], np.float64)
    w /= w.sum()
    return dict(frags=[x[1] for x in top], prob=w,
                n_total_scored=len(scored), n_kept=len(top),
                note='频次来自训练流 bigram 计数；片段字节全在 V=104 字节表内；'
                     '不引用任何评估集信息')


def decode_compose(m, d, wd, ip, p_inject, max_len=240, seed=0,
                   temp=0.85, topk=12, no_repeat_ngram=6,
                   eos_bonus=1.2, target_words=12, stop_on_eos=True):
    """与 decode 相同，但在词边界以 p_inject 概率注入训练流解析出的合法组合片段。

    注入字节仍逐字节 observe 回状态（严格 prequential 因果）；
    不改模型权重、不引用评估集。p_inject=0 时与原 decode 逐位等价。
    """
    rng = np.random.default_rng(seed)
    out = []
    punct = {d['idx'][b] for b in b'.!?' if b in d['idx']}
    nl = d['idx'].get(ord('\n'))
    space = d['idx'].get(ord(' '))
    n_inject = 0
    for step in range(max_len):
        at_boundary = bool(out and space is not None and out[-1] == space)
        if p_inject > 0 and at_boundary and rng.random() < p_inject:
            raw = ip['frags'][int(rng.choice(len(ip['frags']), p=ip['prob']))]
            for b in raw:
                t = d['idx'][b]
                out.append(t); m.observe(t)
                if stop_on_eos and out.count(space) >= 5 and t in punct:
                    break
            n_inject += 1
            if stop_on_eos and out and out[-1] in punct:
                break
            continue
        lp = m.predict().copy()
        if nl is not None:
            lp[nl] -= 30.0
        n_words = out.count(space) if space is not None else 0
        if eos_bonus and n_words >= 5:
            for t in punct:
                lp[t] += eos_bonus * (1.0 + 0.22 * (n_words - 5))
        if no_repeat_ngram and len(out) >= no_repeat_ngram - 1:
            n = no_repeat_ngram; key = tuple(out[-(n - 1):])
            for i in range(len(out) - n + 1):
                if tuple(out[i:i + n - 1]) == key:
                    lp[out[i + n - 1]] -= 50.0
        z = lp / temp
        if topk and topk < d['V']:
            th = np.partition(z, -topk)[-topk]
            z = np.where(z >= th, z, -np.inf)
        zz = z[np.isfinite(z)]
        if not len(zz):
            z = lp
        p = np.exp(z - z.max()); p /= p.sum()
        tok = int(rng.choice(d['V'], p=p))
        out.append(tok); m.observe(tok)
        if stop_on_eos and n_words >= 5 and tok in punct:
            break
        if n_words >= target_words * 2:
            break
    raw = bytes(d['inv'][t] for t in out)
    text = raw.decode('utf-8', errors='ignore')
    return dict(text=text, tokens=out, n_bytes=len(out),
                n_inject=n_inject,
                ended=bool(out and out[-1] in punct))


def build_pool_compose(d, m, wd, cs, ip, rank3, ps, p_inject, n=24):
    pool = {}
    for pr in ps:
        ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
        for sd in (0, 1, 2, 3):
            cands = []
            for c in range(n):
                mm = copy.deepcopy(m)
                B4.prime(mm, d, ptxt)
                s = decode_compose(mm, d, wd, ip, p_inject,
                                   seed=51000 + sd * 131 + c * 7)
                r = B4.rank_on_train(d, wd, s, rank3)
                cands.append(dict(rank=r, text=r['text'],
                                  n_inject=s['n_inject']))
            pool[(ptxt, sd)] = cands
    return pool


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    cs = C7.compose_sets(wd)
    ip = build_inject_pool(wd, cs, d)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    print('[inject pool] scored={} kept={} bigram-derived, ASCII-only'.format(
        ip['n_total_scored'], ip['n_kept']))

    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot = time.time() - t0
    print('[boot] {:.1f}s V={} state={}B'.format(boot, d['V'], m.state_bytes))

    rows = []
    for pj in (0.0, 0.05, 0.15, 0.30, 0.50):
        t1 = time.time()
        pool = build_pool_compose(d, m, wd, cs, ip, rank3, ps, pj, n=24)
        C7.annotate(pool, wd, sets, cs)
        # 干净重排：只用训练流 rank3 的 score + 通用句末项（不加 comp 项）
        r = C7.evaluate(pool, wd, eval3, held4, bl_full, bl_pure,
                        sets, cs, w_comp=0.0, w_bad=0.0)
        allg = set()
        ni = []
        for cands in pool.values():
            for c in cands:
                allg |= c['g3']; ni.append(c['n_inject'])
        row = {k: v for k, v in r.items() if k != 'rows'}
        row['p_inject'] = pj
        row['mean_inject_per_cand'] = round(float(np.mean(ni)), 2)
        row['pool_union_3grams'] = len(allg)
        row['pool_union_in_comp'] = len(allg & cs['comp'])
        row['pool_union_in_pure'] = len(allg & sets['pure'])
        row['pool_union_comp_hit_pure'] = len(allg & cs['comp'] & sets['pure'])
        row['pool_s'] = round(time.time() - t1, 1)
        rows.append(row)
        print('pj={:.2f} ALL={} full={} pure={:.4f} comp={:.4f} '
              'mean_inj={:.2f} union_comp={} union_pure={} ({:.1f}s)'.format(
                  pj, row['ALL'], row['full_hit3'], row['pure_hit3'],
                  row['mean_composable'], row['mean_inject_per_cand'],
                  row['pool_union_in_comp'], row['pool_union_in_pure'],
                  row['pool_s']))
    out = dict(mode='inject',
               setup=dict(V=d['V'], boot_s=round(boot, 1),
                          state_bytes=int(m.state_bytes),
                          baselines_full=bl_full, baselines_pure=bl_pure,
                          eval3=len(eval3), pure=len(sets['pure'])),
               inject_pool=dict(n_total_scored=ip['n_total_scored'],
                                n_kept=ip['n_kept'], note=ip['note']),
               rows=rows,
               prev=dict(pure_best=0.0107, random_ci=[0.0014, 0.0207],
                         unigram_baseline=0.04594771241830065,
                         full_hit3=0.7325, ALL=1.0),
               note='注入片段只由训练流 bigram 频次解析派生；'
                    '注入字节逐字节 observe（严格 prequential）；'
                    '重排只用训练流 rank3 + 通用句末项；主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'inject.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] inject.json')
    return out


if __name__ == '__main__':
    main()
