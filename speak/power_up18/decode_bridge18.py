#!/usr/bin/env python3
"""第十八轮：bridge 引导解码（真正改采样路径，不改 Easy 架构）。

复制 B4.decode 结构，唯一新增：在每次**新词首字节**采样前，
用训练流 C1/C2 的 bridge(a,b,c) 按首字节 max 聚合，加 λ·bias 到 lp。
λ=0 与原 B4.decode 逐位等价（同 seed、同 rng 调用顺序）。

    python decode_bridge18.py
"""
import os
import sys
import json
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up17', '/data/workspace/power_up16',
           '/data/workspace/power_up15', '/data/workspace/power_up14',
           '/data/workspace/power_up13', '/data/workspace/power_up12',
           '/data/workspace/power_up11', '/data/workspace/power_up10',
           '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4         # noqa: E402
import power_judge2 as PJ        # noqa: E402
import speak_words as W          # noqa: E402
import round3b as RB             # noqa: E402

EVID = os.path.join(HERE, 'evidence')
SPECIAL = {0, 1, 2}


class BridgeBias:
    """训练流 C1/C2 闭式计数；提供词首字节偏置向量。"""

    def __init__(self, wd, d):
        seq = list(map(int, wd['train']))
        self.C1 = Counter(seq)
        self.C2 = Counter(zip(seq, seq[1:]))
        # 注意：bias 是加在**字节级** lp 上的，维度必须是字节表 V（104），
        # 而 vocab 是词表候选（0..255），两者不同。
        self.V = d['V']
        self.vocab = [v for v in range(wd['V'])
                      if v not in SPECIAL and self.C1[v] > 0]
        self.inv = wd['inv']
        self.idx = d['idx']
        # 每个候选词的首字节 token id（预计算）
        self.fb = {}
        for c in self.vocab:
            raw = str(self.inv[c]).encode('utf-8')
            if raw and raw[0] in self.idx:
                self.fb[c] = self.idx[raw[0]]
        # 按中间词 b 预分组 C2，向量化第二项
        self.by_b = defaultdict(dict)
        for (a, b), v in self.C2.items():
            self.by_b[b][a] = v
        self.state_bytes = 4 * (len(self.C1) + len(self.C2))
        self.cache = {}

    def bias(self, a, b):
        k = (a, b)
        if k in self.cache:
            return self.cache[k]
        nb = self.C1[b] + 1
        const = float(np.log1p(self.C2[(a, b)] / nb))
        bb = self.by_b.get(b, {})
        out = np.zeros(self.V, np.float64)   # 按首字节取 max
        for c in self.vocab:
            t = self.fb.get(c)
            if t is None:
                continue
            val = const + float(np.log1p(bb.get(c, 0) / nb))
            if val > out[t]:
                out[t] = val
        self.cache[k] = out
        return out


def decode_bridge(m, d, B, prompt_words, lam=0.0, seed=0,
                  cfg=None):
    """与 B4.decode 同结构；只多一个词首字节偏置。"""
    c = cfg or dict(max_len=240, temp=0.85, topk=12,
                    no_repeat_ngram=6, eos_bonus=1.2,
                    target_words=12, stop_on_eos=True)
    rng = np.random.default_rng(seed)
    out = []
    punct = {d['idx'][b] for b in b'.!?' if b in d['idx']}
    nl = d['idx'].get(ord('\n'))
    space = d['idx'].get(ord(' '))
    done = list(prompt_words)
    cur = []
    n_bias = 0
    for step in range(c['max_len']):
        lp = m.predict().copy()
        if nl is not None:
            lp[nl] -= 30.0
        n_words = out.count(space) if space is not None else 0
        if c['eos_bonus'] and n_words >= 5:
            for t in punct:
                lp[t] += c['eos_bonus'] * (1.0 + 0.22 * (n_words - 5))
        if c['no_repeat_ngram'] and len(out) >= c['no_repeat_ngram'] - 1:
            n = c['no_repeat_ngram']; key = tuple(out[-(n - 1):])
            for i in range(len(out) - n + 1):
                if tuple(out[i:i + n - 1]) == key:
                    lp[out[i + n - 1]] -= 50.0
        # === 唯一新增：词首字节 bridge 偏置 ===
        if lam and len(done) >= 2 and len(cur) == 0:
            a, b = done[-2], done[-1]
            if a not in SPECIAL and b not in SPECIAL:
                lp += lam * B.bias(a, b)
                n_bias += 1
        z = lp / c['temp']
        if c['topk'] and c['topk'] < d['V']:
            th = np.partition(z, -c['topk'])[-c['topk']]
            z = np.where(z >= th, z, -np.inf)
        zz = z[np.isfinite(z)]
        if not len(zz):
            z = lp
        p = np.exp(z - z.max()); p /= p.sum()
        tok = int(rng.choice(d['V'], p=p))
        out.append(tok); m.observe(tok)
        # 词状态更新（只引用训练流词表）
        if tok == space:
            if cur:
                w = bytes(d['inv'][t] for t in cur).decode('utf-8', 'ignore')
                done.append(W_token_id(w))
                cur = []
        else:
            cur.append(tok)
        if c['stop_on_eos'] and n_words >= 5 and tok in punct:
            break
        if n_words >= c['target_words'] * 2:
            break
    raw = bytes(d['inv'][t] for t in out)
    text = raw.decode('utf-8', errors='ignore')
    return dict(text=text, tokens=out, n_bytes=len(out),
                ended=bool(out and out[-1] in punct),
                n_bias=n_bias)


# 词 → id 的惰性映射（与 wd['idx'] 同源）
_WID = None
def W_token_id(w):
    global _WID
    if _WID is None:
        wd = W.load_words()
        _WID = wd['idx']
    return _WID.get(w.lower(), 0)


def verify_bitexact(d, B, n=24):
    """λ=0 必须与 B4.decode 逐位等价（正确性闸门）。"""
    import copy
    from easy_adapt import Easy
    m0 = Easy(V=d['V'], **dict(B4.CFG))
    for t in d['train']:
        m0.observe(int(t))
    bad = 0
    for i in range(n):
        mm1 = copy.deepcopy(m0); mm2 = copy.deepcopy(m0)
        B4.prime(mm1, d, 'the namespace for a ')
        B4.prime(mm2, d, 'the namespace for a ')
        s1 = B4.decode(mm1, d, seed=51000 + i * 7)
        s2 = decode_bridge(mm2, d, B, [0], lam=0.0, seed=51000 + i * 7)
        if s1['tokens'] != s2['tokens']:
            bad += 1
    return dict(n=n, mismatches=bad, bitexact=(bad == 0))


if __name__ == '__main__':
    import data_axis as DA
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    B = BridgeBias(wd, dd)
    print('[BridgeBias] vocab={} fb={} state={}B'.format(
        len(B.vocab), len(B.fb), B.state_bytes), flush=True)
    r = verify_bitexact(dd, B)
    print('[bitexact gate]', r, flush=True)
    json.dump(dict(mode='decode_bridge18_gate', bridge_state_bytes=B.state_bytes,
                   n_vocab=len(B.vocab), n_firstbyte=len(B.fb),
                   bitexact=r),
              open(os.path.join(EVID, 'gate18.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
