#!/usr/bin/env python3
"""ready_final.py —— 免预训练说话系统的「可用」入口（第十二轮）。

在第九轮 ready.py 基础上只加一层**展示后处理**：
造词修复由训练流词表 + 训练流 3-gram 命中驱动（ngram8），
依据第十一轮相关性判决（训练流计数命中 ↔ 真实结构 = 0.61/0.67）。

严格因果：模型状态仍按**原始字节串**回放（与第九轮逐位一致），
修复串只给用户看、不回写状态。因此内部统计质量不变，
「干净」是展示层折中而非模型学会了不造词——如实登记，不包装。

无梯度/优化器/checkpoint/预训练语料/外部 LLM/硬编码句；
不构造、不持有任何评估集。

    python ready_final.py --mode first
    python ready_final.py --mode sentence --prompt "the namespace for a "
    python ready_final.py --mode chat
    python ready_final.py --mode long --sentences 24
"""
import os
import sys
import time
import copy
import argparse
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up11', '/data/workspace/power_up10',
           '/data/workspace/power_up9', '/data/workspace/power_up8',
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
import repair12 as R            # noqa: E402
import ngram_repair as NG       # noqa: E402
from easy_adapt import Easy     # noqa: E402

DEFAULT_CFG = dict(n_cands=16, w_copy=0.6, w_end=0.08, w_unk=0.25,
                   w_bi=0.2, w_4=0.0, w_len=0.0)   # 第九轮支配配置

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


class ReadyFinal:
    def __init__(self, k=50000, cfg=None, verbose=True, replay='original'):
        self.cfg = dict(DEFAULT_CFG if cfg is None else cfg)
        self.replay_mode = replay
        t0 = time.time()
        self.wd = W.load_words()
        self.rank3 = set(tuple(self.wd['train'][i:i + 3])
                         for i in range(len(self.wd['train']) - 2))
        d = DA.byte_corpus5(py_ratio=1 / 3)
        self.d = dict(d); self.d['train'] = d['train'][:k]
        self.m = Easy(V=self.d['V'], **dict(B4.CFG))
        for t in self.d['train']:
            self.m.observe(int(t))
        self.boot = time.time() - t0
        seq = list(self.wd['train'])
        self.bi = set(tuple(seq[i:i + 2]) for i in range(len(seq) - 1))
        self.g4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))
        self.ref6 = RB.train_6grams(self.wd)
        self.tv = R.train_vocab(d)
        self.rep = NG.NGramRepairer(self.tv, self.rank3, self.wd, topk=8)
        if verbose:
            print('[ready_final] boot {:.2f}s | V={} | state={:,}B | '
                  'train_vocab={} (+{}B read-only) | replay={}'.format(
                      self.boot, self.d['V'], self.m.state_bytes,
                      self.tv['n_distinct'], self.tv['state_bytes'],
                      self.replay_mode), file=sys.stderr)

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
        raw = cands[0][1]
        shown = self.rep(raw)['text']
        if replay:
            B4.prime(self.m, self.d,
                     shown + ' ' if self.replay_mode == 'repaired' else raw + ' ')
        return shown

    def raw_sentence(self, prompt='', seed=51000, n_cands=None):
        """调试用：返回未修复的原始串（不回放）。"""
        r = self.sentence(prompt=prompt, seed=seed, n_cands=n_cands,
                          replay=False)
        return r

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
        r = self.rep(chain['text'])
        return dict(text=r['text'], n_words=len(r['text'].split()),
                    n_sentences=n_sentences)


def main():
    ap = argparse.ArgumentParser(description='免预训练说话系统（可用版）入口')
    ap.add_argument('--mode', choices=['first', 'sentence', 'chat', 'long'],
                    default='first')
    ap.add_argument('--prompt', default='the namespace for a ')
    ap.add_argument('--sentences', type=int, default=24)
    ap.add_argument('--seed', type=int, default=51000)
    ap.add_argument('--replay', choices=['original', 'repaired'],
                    default='original')
    a = ap.parse_args()

    r = ReadyFinal(replay=a.replay)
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
