#!/usr/bin/env python3
"""词级原型：把字符级回退升级成词级，让"第一句话"真正像一句话。

V<=256 是架构硬边界（P3 审计）；词表取 top-(V-3) 高频词 + <unk>/<eos>/<pad>。
学习仍是严格 prequential 逐 token observe；生成只从 predict() 采样。
"""
import os
import sys
import json
import math
import re
import time
import copy
from collections import Counter

import numpy as np

UP = '/data/workspace/easy_land'
for _p in (UP, os.path.join(UP, 'easycore')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from harness.real_text_eval import corpus          # noqa: E402
from easycore.easy_adapt import Easy               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')

CFG_FULL = dict(deep='max', cap_mult=1, narrow_idx='on',
                kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')

TOK_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z\d]")


def tokenize(text):
    return TOK_RE.findall(text)


def build_vocab(text, V=256):
    toks = tokenize(text)
    cnt = Counter(t.lower() for t in toks)
    specials = ['<unk>', '<eos>', '<pad>']
    words = [w for w, _ in cnt.most_common(V - len(specials))]
    vocab = specials + words
    idx = {w: i for i, w in enumerate(vocab)}
    assert len(vocab) <= V
    return vocab, idx


def encode_words(text, idx, eos='\n'):
    out = []
    for para in text.split('\n'):
        if not para.strip():
            continue
        seq = [idx.get(t.lower(), 0) for t in tokenize(para)]
        if not seq:
            continue
        out.extend(seq)
        out.append(1)            # <eos> 句子边界
    return np.asarray(out, np.int64)


def load_words(V=256, n_train=40000, n_held=20000):
    raw = corpus('english_prose')
    # 用同一来源、按段落切分训练/held-out
    all_toks = encode_words(raw, build_vocab(raw, V)[1])
    # 先建词表再切分：词表本身用全文（不含泄漏：只是符号表，不带序列统计）
    vocab, idx = build_vocab(raw, V)
    seq = encode_words(raw, idx)
    train, test = seq[:n_train], seq[n_train:n_train + n_held]
    return dict(vocab=vocab, idx=idx, inv={i: w for w, i in idx.items()},
                train=train, test=test, V=len(vocab),
                n_unused=V - len(vocab))


def learn(d, cfg=None, verbose=True):
    m = Easy(V=d['V'], **dict(CFG_FULL if cfg is None else cfg))
    t0 = time.time()
    for t in d['train']:
        m.observe(int(t))
    if verbose:
        print('word-learn {} tokens V={} state={}B {:.1f}s'.format(
            len(d['train']), d['V'], m.state_bytes, time.time() - t0))
    return m


def prime(m, prompt):
    for w in prompt:
        m.observe(w)
    return prompt


def allowed(d):
    """只允许真实字母词 + 句末标点参与采样；<unk>/<pad>/符号一律屏蔽。"""
    ban = {d['idx'][w] for w in ('<unk>', '<pad>') if w in d['idx']}
    for w, i in d['idx'].items():
        if w == '<eos>':
            continue                      # 句末符必须可采样，否则永远不成句
        if w.startswith('<') or (w and not (w[0].isalpha() or w[0].isdigit())):
            if w not in ('.', ',', ';', ':', '?', '!'):
                ban.add(i)
    return ban


def decode(m, d, prompt=(), max_len=60, temp=0.8, topk=8, topp=0.0,
           seed=0, eos=1, min_len=5, no_repeat_ngram=0, rep_penalty=0.0,
           ban_unk=True):
    rng = np.random.default_rng(seed)
    ban = allowed(d) if ban_unk else {d['idx']['<pad>']}
    out, lps = [], []
    for step in range(max_len):
        lp = m.predict().copy()
        if rep_penalty:
            for t in set(out[-8:]):
                lp[t] -= rep_penalty
        if no_repeat_ngram and len(out) >= no_repeat_ngram - 1:
            key = tuple(out[-(no_repeat_ngram - 1):])
            for i in range(len(out) - no_repeat_ngram + 1):
                if tuple(out[i:i + no_repeat_ngram - 1]) == key:
                    lp[out[i + no_repeat_ngram - 1]] -= 50.0
        for t in ban:
            lp[t] -= 50.0
        z = lp / temp
        if topk and topk < d['V']:
            th = np.partition(z, -topk)[-topk]
            z = np.where(z >= th, z, -np.inf)
        if topp:
            zz = z[np.isfinite(z)]
            p0 = np.exp(zz - zz.max()); p0 /= p0.sum()
            order = np.argsort(-p0); cum = np.cumsum(p0[order])
            keep = np.zeros_like(z, bool)
            valid = np.where(np.isfinite(z))[0]
            keep[valid[order[cum <= topp]]] = True
            z = np.where(keep, z, -np.inf)
        zz = z[np.isfinite(z)]
        if not len(zz):
            z = lp
        p = np.exp(z - z.max()); p /= p.sum()
        tok = int(rng.choice(d['V'], p=p))
        lps.append(float(lp[tok]))
        out.append(tok)
        m.observe(tok)
        if tok == eos and len(out) >= min_len:
            break
    words = [d['inv'][t] for t in out if d['inv'][t] != '<eos>']
    return dict(words=words, tokens=out,
                text=' '.join(words),
                ended=bool(out and out[-1] == eos),
                mean_lp=float(np.mean(lps)) if lps else 0.0)


def word_prompts(d, k=6):
    """从 held-out 段里取真实句首 2~4 个词作为续写 prompt。"""
    seq = d['test']
    starts, cur = [], []
    for t in seq:
        if t == 1:
            if len(cur) >= 8:
                starts.append(cur[:4])
            cur = []
        else:
            cur.append(int(t))
    out = []
    for s in starts:
        if all(d['inv'][t] not in ('<unk>', '<pad>') for t in s):
            out.append(tuple(s))
        if len(out) >= k:
            break
    return out


if __name__ == '__main__':
    d = load_words()
    print('V={} vocab head {}'.format(d['V'], d['vocab'][:12]))
    print('train {} tokens, held {}'.format(len(d['train']), len(d['test'])))
    m = learn(d)
    ps = word_prompts(d)
    print('prompts:', [tuple(d['inv'][t] for t in p) for p in ps])
    for cfg in (dict(temp=0.8, topk=8), dict(temp=0.7, topk=5),
                dict(temp=0.9, topp=0.92),
                dict(temp=0.8, topk=8, no_repeat_ngram=3)):
        print('---', cfg)
        for pr in ps[:3]:
            mm = copy.deepcopy(m)
            prime(mm, pr)
            s = decode(mm, d, seed=1, **cfg)
            print('  [{}] -> {}'.format(
                ' '.join(d['inv'][t] for t in pr), s['text'][:160]))
