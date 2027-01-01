#!/usr/bin/env python3
"""ready_final3.py —— 第十四轮入口：分级符号贴附（展示层白得）+ 可选小权重高阶项。

相对第十三轮 ready_final2.py 的两处变化：
1. detok 规则升级为**训练流一致率 ≥0.7 的分级贴附**（T1b 胜出档）：
   sym_attach 0.5863 → 0.7033，主判据逐位等价（bitexact=True），
   规则表 831 B（含第十三轮标点规则），纯展示层白得。
2. 可选 `--w4`：训练流 4-gram 命中项作为重排小权重（第十四轮弱证据
   可选配置，默认 0.0，不设默认、不宣称能力提升）。

状态回放仍用**原始字节串**（replay=original 默认，与第九轮逐位一致）。
无梯度/优化器/checkpoint/预训练语料/外部 LLM/硬编码句；
不构造、不持有任何评估集。

    python ready_final3.py --mode first
    python ready_final3.py --mode chat
    python ready_final3.py --mode long --sentences 24
"""
import os
import sys
import time
import copy
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up13', '/data/workspace/power_up12',
           '/data/workspace/power_up11', '/data/workspace/power_up10',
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
import detok13 as D             # noqa: E402
import sym14 as S                # noqa: E402
import power14 as P              # noqa: E402
from easy_adapt import Easy     # noqa: E402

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


class ReadyFinal3:
    def __init__(self, k=50000, cfg=None, verbose=True, replay='original',
                 sym_thr=0.7, w4=0.0):
        self.cfg = dict(DEFAULT_CFG if cfg is None else cfg)
        self.replay_mode = replay
        self.sym_thr = sym_thr
        self.w4 = float(w4)
        t0 = time.time()
        self.wd = W.load_words()
        self.rank3 = set(tuple(self.wd['train'][i:i + 3])
                         for i in range(len(self.wd['train']) - 2))
        seq = list(self.wd['train'])
        self.train4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))
        d = DA.byte_corpus5(py_ratio=1 / 3)
        self.d = dict(d); self.d['train'] = d['train'][:k]
        self.m = Easy(V=self.d['V'], **dict(B4.CFG))
        for t in self.d['train']:
            self.m.observe(int(t))
        self.boot = time.time() - t0
        self.bi = set(tuple(seq[i:i + 2]) for i in range(len(seq) - 1))
        self.g4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))
        self.ref6 = RB.train_6grams(self.wd)
        self.tv = R.train_vocab(d)
        self.rep = NG.NGramRepairer(self.tv, self.rank3, self.wd, topk=8)
        self.pr = S.train_sym_rules(d['train_text'],
                                    D.train_punct_rules(d['train_text']))
        if verbose:
            extra = self.tv['state_bytes'] + self.pr['state_bytes']
            print('[ready_final3] boot {:.2f}s | V={} | state={:,}B | '
                  'read-only +{}B | sym_thr={} w4={} replay={}'.format(
                      self.boot, self.d['V'], self.m.state_bytes,
                      extra, self.sym_thr, self.w4, self.replay_mode),
                  file=sys.stderr)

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

    def _h4(self, text):
        tt = [self.wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]
        gg = [tuple(tt[i:i + 4]) for i in range(max(0, len(tt) - 3))]
        return sum(1 for g in gg if g in self.train4) / max(1, len(gg))

    def _display(self, repaired_text):
        return P.detok_thresh(W.tokenize(repaired_text), self.pr['rules'],
                              self.sym_thr)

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
            sc = self._score(r['text'], r)
            if self.w4:
                sc += self.w4 * self._h4(r['text'])
            cands.append((sc, r['text']))
        if not cands:
            return ''
        cands.sort(key=lambda x: -x[0])
        raw = cands[0][1]
        repaired = self.rep(raw)['text']
        shown = self._display(repaired)
        if replay:
            B4.prime(self.m, self.d,
                     repaired + ' ' if self.replay_mode == 'repaired' else raw + ' ')
        return shown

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
        shown = self._display(self.rep(chain['text'])['text'])
        return dict(text=shown, n_words=len(shown.split()),
                    n_sentences=n_sentences)


def main():
    ap = argparse.ArgumentParser(description='免预训练说话系统（第十四轮）入口')
    ap.add_argument('--mode', choices=['first', 'sentence', 'chat', 'long'],
                    default='first')
    ap.add_argument('--prompt', default='the namespace for a ')
    ap.add_argument('--sentences', type=int, default=24)
    ap.add_argument('--seed', type=int, default=51000)
    ap.add_argument('--replay', choices=['original', 'repaired'],
                    default='original')
    ap.add_argument('--sym-thr', type=float, default=0.7)
    ap.add_argument('--w4', type=float, default=0.0)
    a = ap.parse_args()

    r = ReadyFinal3(replay=a.replay, sym_thr=a.sym_thr, w4=a.w4)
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
