#!/usr/bin/env python3
"""迭代搜索：一次学习、深拷贝多次解码，量化 G1–G4 达标率。

    python iterate.py --explore     # 探索轮：扫配置看趋势
    python iterate.py --final       # 冻结配置后跑 G1–G6 全判据矩阵
"""
import os
import sys
import json
import copy
import time
import itertools

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speak as S

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')


def held_setup(d, n=4):
    return S._ngrams(d['test'], n)


def prompt_set(d, k=6):
    """从 held-out 段里抽取句子/换行后的真实开头，作为续写 prompt。"""
    raw = d['raw_test']
    cands, out = [], []
    for line in raw.split('\n'):
        line = line.strip()
        if len(line) >= 24 and line[0].isalpha():
            cands.append(line)
    # 取前 k 个较长行的开头（截到词边界，20~36 字符）
    for line in cands:
        cut = line[:36]
        if ' ' in cut[12:]:
            cut = cut[:cut.rfind(' ') + 1]
        if len(cut) >= 14:
            out.append(cut)
        if len(out) >= k:
            break
    return out


def score_config(m, d, cfg, prompts, seeds=(1, 2, 3), held=None, fast=True):
    rows = []
    for pr, sd in itertools.product(prompts, seeds):
        mm = copy.deepcopy(m)
        S.prime(mm, d, pr)
        s = S.decode(mm, d, mode='sample', seed=sd, **cfg)
        j = S.judge_one(d, s, held_ngrams=held, fast=fast)
        rows.append(dict(prompt=pr, seed=sd, text=s['text'],
                         steps=s['steps'], **j))
    n = len(rows)
    return dict(cfg=cfg, n=n,
                g1=round(sum(r['G1'] for r in rows) / n, 3),
                g2=round(sum(r['G2'] for r in rows) / n, 3),
                g3=(round(sum(r['G3'] for r in rows) / n, 3)
                    if not fast else None),
                mean_len=round(float(np.mean([r['G1_len'] for r in rows])), 1),
                mean_hit4=(round(float(np.mean([r['G4_hit4'] for r in rows])), 4)
                           if held is not None else None),
                mean_readable=round(float(np.mean(
                    [r['G2_readable'] for r in rows])), 4),
                rows=rows)


def explore():
    out = dict(mode='explore', rounds=[])
    for L in (16384, 65536):
        d = S.load(L=L, held=8192)
        t0 = time.time()
        m = S.learn(d, verbose=False)
        print('=== L={} V={} learn {:.1f}s state={}B ==='.format(
            L, d['V'], time.time() - t0, m.state_bytes))
        held = held_setup(d)
        prompts = prompt_set(d, k=4)
        print('prompts:', [repr(p) for p in prompts])
        # 基线串在 held-out 上的 4-gram 命中
        bl = S.baselines(d, n=12)
        bl_hit = {k: float(np.mean(
            [len(S._ngrams(x, 4) & held) / max(1, len(S._ngrams(x, 4)))
             for x in v])) for k, v in bl.items()}
        print('baselines hit4:', bl_hit)
        cfgs = [
          dict(temp=0.8, topk=8), dict(temp=0.7, topk=5),
          dict(temp=0.9, topk=0, topp=0.9),
          dict(temp=0.8, topk=8, no_repeat_ngram=5),
          dict(temp=0.8, topk=8, rep_penalty=2.0),
          dict(temp=0.75, topk=8, no_repeat_ngram=5, rep_penalty=1.0),
        ]
        for cfg in cfgs:
            r = score_config(m, d, cfg, prompts, seeds=(1, 2, 3),
                             held=held, fast=True)
            r['L'] = L
            out['rounds'].append(r)
            print('  L={} {} g1={:.2f} g2={:.2f} len={:.0f} hit4={:.4f}'.format(
                L, cfg, r['g1'], r['g2'], r['mean_len'], r['mean_hit4']))
            # 展示每个配置最好的一句
            best = max(r['rows'], key=lambda x: (x.get('G4_hit4') or 0)
                       if x.get('G1') else -1)
            print('    best: {!r}'.format(best['text'][:140]))
        out['baselines_hit4'] = bl_hit
    json.dump(out, open(os.path.join(EVID, 'explore.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    return out


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--explore' in a:
        explore()
    else:
        print(__doc__)
