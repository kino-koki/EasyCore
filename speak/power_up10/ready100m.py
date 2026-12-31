#!/usr/bin/env python3
"""ready100m.py —— 100M 级免预训练 EasyCore 实例的端到端可运行入口。

常驻状态 ≈ 98.76 MB（deep='ultra', cap_mult=3.0, V=104 字节表），
是 Easy 架构解析账本内距 1e8 B 最近的合法档位。
无梯度 / 优化器 / checkpoint / 预训练语料 / 外部 LLM / 硬编码句；
权重由 PRNG 展开后冻结，学习 = prequential 闭式统计写入。

不调用任何评估集构造函数：只取词表 W.load_words() 与训练流 rank3，
eval3/held4 从不构造、从不持有。重排只用训练流统计与候选形态。

用法（在 speak/power_up10/ 下）：
    python ready100m.py --mode first
    python ready100m.py --mode sentence --prompt "the namespace for a "
    python ready100m.py --mode chat
    python ready100m.py --mode long --sentences 24
"""
import os
import sys
import time
import copy
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import round3b as RB            # noqa: E402
import data_axis as DA          # noqa: E402
import final_tune3 as FT        # noqa: E402
import speak_words as W         # noqa: E402
from easy_adapt import Easy     # noqa: E402

CFG100M = dict(deep='ultra', cap_mult=3.0, narrow_idx='on',
               kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')

# 第九轮支配配置，一字不改
DEFAULT_CFG = dict(n_cands=16, w_copy=0.6, w_end=0.08, w_unk=0.25,
                   w_bi=0.2, w_4=0.0, w_len=0.0)

CHAT_PROMPTS = [
    'the namespace for a ',
    'the class name is ',
    'if an object ',
    'when the function ',
    'a string literal ',
    'the return value ',
    'in the current ',
    'an exception is ',
]


def learn100m(d):
    m = Easy(V=d['V'], **CFG100M)
    for t in d['train']:
        m.observe(int(t))
    return m


class Ready100M:
    def __init__(self, k=50000, cfg=None, verbose=True):
        self.cfg = dict(DEFAULT_CFG if cfg is None else cfg)
        t0 = time.time()
        self.wd = W.load_words()
        self.rank3 = set(tuple(self.wd['train'][i:i + 3])
                         for i in range(len(self.wd['train']) - 2))
        d = DA.byte_corpus5(py_ratio=1 / 3)
        self.d = dict(d); self.d['train'] = d['train'][:k]
        self.m = learn100m(self.d)
        self.boot = time.time() - t0
        seq = list(self.wd['train'])
        self.bi = set(tuple(seq[i:i + 2]) for i in range(len(seq) - 1))
        self.g4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))
        self.ref6 = RB.train_6grams(self.wd)
        if verbose:
            print('[ready100m] boot {:.2f}s | V={} | state={:,} B | '
                  'K={} | cfg={}'.format(
                      self.boot, self.d['V'], self.m.state_bytes,
                      self.m.K, self.cfg), file=sys.stderr)

    def _score(self, text, r):
        tt = [self.wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]
        g2 = set(tuple(tt[i:i + 2]) for i in range(len(tt) - 1))
        g44 = set(tuple(tt[i:i + 4]) for i in range(len(tt) - 3))
        f = dict(score3=r['score'],
                 unk_ratio=r['unk'] / max(1, r['n_words']),
                 ends=1.0 if FT.ends_sentence(text) else 0.0,
                 copy=RB.copy_ratio(dict(text=text), self.wd, self.ref6),
                 bi=len(g2 & self.bi) / max(1, len(g2)),
                 g4=len(g44 & self.g4) / max(1, len(g44)),
                 length=min(r['n_words'], 20) / 20.0)
        c = self.cfg
        return (f['score3']
                - (c['w_unk'] - 0.25) * f['unk_ratio']
                + c['w_end'] * f['ends']
                - c['w_copy'] * f['copy']
                + c['w_bi'] * f['bi']
                + c['w_4'] * f['g4']
                + c['w_len'] * f['length'])

    def sentence(self, prompt='', seed=51000, n_cands=None, replay=True):
        n = n_cands or self.cfg['n_cands']
        cands = []
        for c in range(n):
            mm = copy.deepcopy(self.m)
            B4.prime(mm, self.d, prompt)
            s = B4.decode(mm, self.d, seed=seed + c * 7)
            r = B4.rank_on_train(self.d, self.wd, s, self.rank3)
            if not r['text']:
                continue
            cands.append((self._score(r['text'], r), r['text']))
        if not cands:
            return ''
        cands.sort(key=lambda x: -x[0])
        out = cands[0][1]
        if replay:
            B4.prime(self.m, self.d, out + ' ')
        return out

    def chat(self, prompts=None, seed_base=51000):
        ps = prompts or CHAT_PROMPTS
        out = []
        for j, p in enumerate(ps):
            t0 = time.time()
            s = self.sentence(prompt=p, seed=seed_base + j * 131)
            out.append(dict(round=j, prompt=p, text=s,
                            latency_ms=round((time.time() - t0) * 1000, 1)))
        return out

    def long(self, n_sentences=24, prompt='the ', seed_base=130000):
        chain = B4.sentence_chain_free(
            self.m, self.d, self.wd, self.rank3,
            prompt=prompt, n_sentences=n_sentences, n_cands=8,
            seed_base=seed_base)
        return dict(text=chain['text'], n_words=chain['n_words'],
                    n_sentences=chain['n_sentences'])


def main():
    ap = argparse.ArgumentParser(description='100M 级免预训练说话系统入口')
    ap.add_argument('--mode', choices=['first', 'sentence', 'chat', 'long'],
                    default='first')
    ap.add_argument('--prompt', default='the namespace for a ')
    ap.add_argument('--sentences', type=int, default=24)
    ap.add_argument('--seed', type=int, default=51000)
    a = ap.parse_args()

    r = Ready100M()
    if a.mode == 'first':
        t0 = time.time()
        s = r.sentence(prompt=a.prompt, seed=a.seed)
        print('boot_s={:.2f} first_sentence_ms={:.1f} total_s={:.2f} '
              'state_bytes={}'.format(
                  r.boot, (time.time() - t0) * 1000,
                  r.boot + time.time() - t0, r.m.state_bytes))
        print(s)
    elif a.mode == 'sentence':
        print(r.sentence(prompt=a.prompt, seed=a.seed))
    elif a.mode == 'chat':
        for x in r.chat():
            print('[{:d}] {:.1f}ms | {}'.format(
                x['round'], x['latency_ms'], x['text']))
    elif a.mode == 'long':
        x = r.long(n_sentences=a.sentences)
        print('n_sentences={} n_words={}'.format(x['n_sentences'], x['n_words']))
        print(x['text'])


if __name__ == '__main__':
    main()
