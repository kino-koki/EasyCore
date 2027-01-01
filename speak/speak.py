#!/usr/bin/env python3
"""让它开口：prequential 学习 + 自回归 decode + 可核查判据。

    python speak.py --round1      # 第一轮：看 baseline 第一句话长什么样
    python speak.py --judge       # 跑 G1–G6 判据矩阵
    python speak.py --iterate     # 迭代搜索（后续轮次）

学习：真实文本逐 token observe（严格 prequential，无梯度/优化器/checkpoint）。
生成：只从 Easy.predict() 的 log 概率自回归采样，再 observe 回去推进状态。
"""
import os
import sys
import json
import math
import re
import time
from collections import Counter

import numpy as np

UP = '/data/workspace/easy_land'
for _p in (UP, os.path.join(UP, 'easycore')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from harness.real_text_eval import corpus, encode      # noqa: E402
from easycore.easy_adapt import Easy                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')

CFG_FULL = dict(deep='max', cap_mult=1, narrow_idx='on',
                kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')


def load(L=16384, held=8192):
    text = corpus('english_prose')
    raw = text[:L + held]
    alpha = sorted(set(raw))
    idx = {c: i for i, c in enumerate(alpha)}
    inv = {i: c for c, i in idx.items()}
    train = np.asarray([idx[c] for c in raw[:L]], np.int64)
    test = np.asarray([idx[c] for c in raw[L:L + held]], np.int64)
    return dict(train=train, test=test, idx=idx, inv=inv, V=len(alpha),
                raw_train=raw[:L], raw_test=raw[L:L + held], alpha=alpha)


def eos_ids(d):
    return {d['idx'][c] for c in '.!?\n' if c in d['idx']}


def learn(d, cfg=None, verbose=True):
    """严格 prequential：逐 token observe 训练流。"""
    cfg = dict(CFG_FULL if cfg is None else cfg)
    m = Easy(V=d['V'], **cfg)
    t0 = time.time()
    for t in d['train']:
        m.observe(int(t))
    if verbose:
        print('learned {} tokens, V={}, state={} B, {:.1f}s'.format(
            len(d['train']), d['V'], m.state_bytes, time.time() - t0))
    return m


def prime(m, d, prompt):
    for c in prompt:
        if c in d['idx']:
            m.observe(d['idx'][c])
    return prompt


def decode(m, d, prompt='', max_len=200, mode='greedy', temp=1.0,
           topk=0, topp=0.0, seed=0, eos=None, min_len=20,
           rep_penalty=0.0, no_repeat_ngram=0):
    """只从 predict() 分布采样；采样结果 observe 回去推进状态（因果自回归）。"""
    rng = np.random.default_rng(seed)
    eos = eos_ids(d) if eos is None else eos
    out, lps = [], []
    recent = []
    for step in range(max_len):
        lp = m.predict()
        lps.append(float(lp.max()))
        lp = lp.copy()
        if rep_penalty:
            for t in set(recent[-8:]):
                lp[t] -= rep_penalty
        if no_repeat_ngram and len(out) >= no_repeat_ngram - 1:
            key = tuple(out[-(no_repeat_ngram - 1):])
            banned = set()
            for i in range(len(out) - no_repeat_ngram + 1):
                if tuple(out[i:i + no_repeat_ngram - 1]) == key:
                    banned.add(out[i + no_repeat_ngram - 1])
            for t in banned:
                lp[t] -= 50.0
        if mode == 'greedy':
            tok = int(np.argmax(lp))
        else:
            z = lp / max(temp, 1e-6)
            if topk and topk < d['V']:
                k = topk
                th = np.partition(z, -k)[-k]
                z = np.where(z >= th, z, -np.inf)
            if topp:
                zz = z[np.isfinite(z)]
                p0 = np.exp(zz - zz.max()); p0 /= p0.sum()
                order = np.argsort(-p0); cum = np.cumsum(p0[order])
                cut = order[cum <= topp]
                keep = np.zeros_like(z, bool)
                valid = np.where(np.isfinite(z))[0]
                keep[valid[cut]] = True
                z = np.where(keep, z, -np.inf)
            zz = z[np.isfinite(z)]
            if not len(zz):
                zz = lp
                z = lp
            p = np.exp(z - z.max()); p /= p.sum()
            tok = int(rng.choice(d['V'], p=p))
        out.append(tok); recent.append(tok)
        m.observe(tok)
        if tok in eos and len(out) >= min_len:
            break
        if len(out) >= 12:
            tail = out[-12:]
            if any(tail == tail[:q] * (12 // q) for q in (1, 2, 3, 4, 6)):
                break
    return dict(text=''.join(d['inv'][t] for t in out),
                tokens=out, steps=len(out),
                ended=bool(out and out[-1] in eos),
                mean_max_lp=float(np.mean(lps)) if lps else 0.0)


# ---------------- 判据 ----------------
def _lcs(a, b):
    """最长公共子串长度（DP，串长 ~16k，O(n*m) 用滚动数组；这里 b 截短使用）。"""
    if len(a) > len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    best = 0
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def _ngrams(seq, n=4):
    return set(tuple(seq[i:i + n]) for i in range(len(seq) - n + 1))


def judge_one(d, s, held_ngrams=None, fast=False):
    txt = s['text']
    r = {}
    r['G1_len'] = len(txt)
    r['G1_ended'] = bool(s['ended'])
    r['G1'] = bool(s['ended'] and 20 <= len(txt) <= 200)
    good = sum(1 for c in txt if c.isalnum() or c in ' .,;:!?\'"-()')
    r['G2_readable'] = round(good / max(1, len(txt)), 4)
    r['G2'] = bool(r['G2_readable'] >= 0.85)
    if fast:
        r['G3_lcs'] = None; r['G3'] = None
    else:
        lcs = _lcs(s['tokens'], d['train'][:8192])
        r['G3_lcs'] = lcs
        r['G3_cycle'] = bool(len(txt) >= 12 and any(
            txt[-12:] == txt[-12:][:p] * (12 // p) for p in (1, 2, 3, 4, 6)))
        r['G3'] = bool(lcs <= 12 and not r['G3_cycle'])
    if held_ngrams is not None:
        g = _ngrams(s['tokens'], 4)
        r['G4_hit4'] = round(len(g & held_ngrams) / max(1, len(g)), 4)
        r['G4_n_unique'] = len(g)
    return r


def baselines(d, n=12, seed=0):
    """G4 的两个对照：同词表均匀随机串、unigram 频次采样串。"""
    rng = np.random.default_rng(seed)
    cnt = np.bincount(d['train'], minlength=d['V']).astype(float)
    p = cnt / cnt.sum()
    out = {'uniform': [], 'unigram': []}
    for k in range(n):
        a = rng.integers(0, d['V'], 60)
        b = rng.choice(d['V'], 60, p=p)
        out['uniform'].append(a); out['unigram'].append(b)
    return out


def round1():
    d = load()
    print('V={} alpha={}'.format(d['V'], ''.join(d['alpha'])))
    print('train head: {!r}'.format(d['raw_train'][:120]))
    print('held  head: {!r}'.format(d['raw_test'][:120]))
    prompts = ['The ', 'In ', 'This ', 'For ', 'When ']
    rows = []
    for mode, temp, topk in (('greedy', 1.0, 0), ('sample', 0.8, 8),
                            ('sample', 1.0, 0), ('sample', 0.7, 5)):
        for pr in prompts:
            m = learn(d, verbose=False)
            prime(m, d, pr)
            s = decode(m, d, mode=mode, temp=temp, topk=topk, seed=1)
            j = judge_one(d, s, fast=True)
            rows.append(dict(mode=mode, temp=temp, topk=topk, prompt=pr,
                             text=s['text'], steps=s['steps'], ended=s['ended'],
                             G1=j['G1'], G2=j['G2'], readable=j['G2_readable']))
            print('[{:6s} T={} k={} {!r:8s}] len={:3d} end={} read={:.2f} | {}'.format(
                mode, temp, topk, pr, len(s['text']), s['ended'],
                j['G2_readable'], repr(s['text'][:150])))
    json.dump(rows, open(os.path.join(EVID, 'round1.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    return rows


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--round1' in a:
        round1()
    else:
        print(__doc__)
