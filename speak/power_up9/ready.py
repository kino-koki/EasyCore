#!/usr/bin/env python3
"""ready.py —— 免预训练说话系统的端到端可运行入口。

不引用任何评估集信息；只用训练流统计（rank3 / bigram / 6-gram）、
词表与候选自身形态做重排。无梯度、无优化器、无 checkpoint、
无预训练语料、无外部 LLM。默认配置为第九轮 Pareto 支配配置。

用法（在 speak/power_up9/ 或把本文件加入 sys.path 的任意位置）：

    python ready.py --mode first
    python ready.py --mode sentence --prompt "the namespace for a"
    python ready.py --mode chat
    python ready.py --mode long --sentences 24

依赖：同仓库 speak/ 与 easycore/（见 sys.path 段）。
"""
import os
import sys
import time
import copy
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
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
import final_tune3 as FT        # noqa: E402
import speak_words as W         # noqa: E402

# 第九轮 Pareto 支配配置（相对第八轮全面档只多一个训练流 bigram 项）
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


class Ready:
    def __init__(self, k=50000, cfg=None, verbose=True):
        self.cfg = dict(DEFAULT_CFG if cfg is None else cfg)
        self.verbose = verbose
        t0 = time.time()
        # 只取词表与训练流统计；不构造、不持有任何 held-out 评估集合
        self.wd = W.load_words()
        self.rank3 = set(tuple(self.wd['train'][i:i + 3])
                         for i in range(len(self.wd['train']) - 2))
        d = DA.byte_corpus5(py_ratio=1 / 3)
        self.d = dict(d); self.d['train'] = d['train'][:k]
        self.m = B4.learn(self.d, verbose=False)
        self.boot = time.time() - t0
        seq = list(self.wd['train'])
        self.bi = set(tuple(seq[i:i + 2]) for i in range(len(seq) - 1))
        self.g4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))
        self.ref6 = RB.train_6grams(self.wd)
        if verbose:
            print('[ready] boot {:.2f}s | V={} | state={} B | cfg={}'.format(
                self.boot, self.d['V'], self.m.state_bytes, self.cfg),
                file=sys.stderr)

    def _score(self, text, r):
        """重排分数：只用训练流统计与候选形态。"""
        tt = [self.wd['idx'].get(t.lower(), 0)
              for t in W.tokenize(text)]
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
        """生成一句；replay=True 时把输出逐字节 observe 回状态（输出即状态）。"""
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
        """连续多轮：同一个状态，不重置、不重新 boot。"""
        ps = prompts or CHAT_PROMPTS
        out = []
        for j, p in enumerate(ps):
            t0 = time.time()
            s = self.sentence(prompt=p, seed=seed_base + j * 131)
            out.append(dict(round=j, prompt=p, text=s,
                            latency_ms=round((time.time() - t0) * 1000, 1)))
        return out

    def long(self, n_sentences=24, prompt='the ', seed_base=130000):
        """长文模式：分句续写、状态连续、训练流重排。"""
        chain = B4.sentence_chain_free(
            self.m, self.d, self.wd, self.rank3,
            prompt=prompt, n_sentences=n_sentences, n_cands=8,
            seed_base=seed_base)
        return dict(text=chain['text'], n_words=chain['n_words'],
                    n_sentences=chain['n_sentences'])


def main():
    ap = argparse.ArgumentParser(description='免预训练说话系统入口')
    ap.add_argument('--mode', choices=['first', 'sentence', 'chat', 'long'],
                    default='first')
    ap.add_argument('--prompt', default='the namespace for a ')
    ap.add_argument('--sentences', type=int, default=24)
    ap.add_argument('--seed', type=int, default=51000)
    a = ap.parse_args()

    r = Ready()
    if a.mode == 'first':
        t0 = time.time()
        s = r.sentence(prompt=a.prompt, seed=a.seed)
        print('boot_s={:.2f} first_sentence_ms={:.1f} total_s={:.2f}'.format(
            r.boot, (time.time() - t0) * 1000, r.boot + time.time() - t0))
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
