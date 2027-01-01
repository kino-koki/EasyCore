#!/usr/bin/env python3
"""正式 32 组对比：同一把尺子（talk.judge_one 原函数、同一阈值）。

    python power_judge.py --compare   # A(before) / B(byte) / C(trie) 三方案
    python power_judge.py --axes      # 附加强度轴：长生成、跨语料 bpc、状态
"""
import os
import sys
import json
import math
import time
import copy
import itertools
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/data/workspace/makes_it_speak')
sys.path.insert(0, '/data/workspace/easy_land')
sys.path.insert(0, '/data/workspace/easy_land/easycore')

import byte_power as B                 # noqa: E402
import speak_words as W                # noqa: E402
import talk as T                       # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def to_word_s(text, wd):
    """把生成文本映射回词级 token 序列，喂给原判据函数（尺子不变）。"""
    words = W.tokenize(text)
    toks = [wd['idx'].get(w.lower(), 0) for w in words]
    return dict(text=text, words=words, tokens=toks,
                ended=text.rstrip().endswith('.'),
                mean_lp=0.0)


def judge_rows(rows, d, eval3, held4, bl, tag):
    n = len(rows)
    vals = np.array([r['G4_hit3'] for r in rows], np.float64)
    rng = np.random.default_rng(20261231)
    boots = rng.choice(vals, (10000, n), replace=True).mean(1)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    k = int((vals > bl['unigram']).sum())
    p_sign = sum(math.comb(n, j) for j in range(k, n + 1)) / (2 ** n)
    out = dict(tag=tag, n=n,
               g1=round(sum(r['G1'] for r in rows) / n, 3),
               g2=round(sum(r['G2'] for r in rows) / n, 3),
               g3=round(sum(r['G3'] for r in rows) / n, 3),
               g4=round(sum(r['G4'] for r in rows) / n, 3),
               ALL=round(sum(r['ALL'] for r in rows) / n, 3),
               mean_hit3=round(float(vals.mean()), 4),
               mean_words=round(float(np.mean([r['G1_len'] for r in rows])), 1),
               G4_group=dict(mean=round(float(vals.mean()), 4),
                             baseline_unigram=round(bl['unigram'], 4),
                             ratio=round(float(vals.mean() / bl['unigram']), 2),
                             ci95=[round(ci[0], 4), round(ci[1], 4)],
                             pos=k, n=n, p_sign=p_sign,
                             pass_=bool(ci[0] > bl['unigram']
                                        and vals.mean() > 2 * bl['unigram'])),
               rows=rows)
    out['G5'] = bool(out['ALL'] >= 0.5)
    out['PASS'] = bool(out['G5'] and out['G4_group']['pass_']
                       and out['g1'] >= 0.5 and out['g2'] >= 0.8
                       and out['g3'] >= 0.8 and out['g4'] >= 0.5)
    return out


def eval_setup():
    wd = W.load_words()
    cut = len(wd['test']) // 2
    eval3 = set(tuple(wd['test'][i:i + 3])
                for i in range(cut, len(wd['test']) - 2))
    held4 = set(tuple(wd['test'][i:i + 4])
                for i in range(len(wd['test']) - 3))
    rank3 = set(tuple(wd['train'][i:i + 3])
                for i in range(len(wd['train']) - 2))
    bl = T.baselines_eval(wd, eval3, n=50)
    ps = W.word_prompts(wd, k=8)
    return wd, eval3, held4, rank3, bl, ps


def scheme_A(before=True):
    """before 基准：直接读已落盘的 32 组证据（不重跑，省算力且杜绝漂移）。"""
    d = json.load(open('/data/workspace/makes_it_speak/evidence/judge.json',
                       encoding='utf-8'))
    return dict(tag='A_before_wordV256', **{k: d[k] for k in
                ('g1', 'g2', 'g3', 'g4', 'ALL', 'mean_hit3', 'mean_words',
                 'G4_group', 'G5', 'PASS', 'n', 'rows')})


def scheme_B(d, wd, eval3, held4, rank3, bl, ps, **kw):
    """字节级无约束 + _clean 后处理。"""
    rows = []
    for pr in ps:
        ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
        for sd in (0, 1, 2, 3):
            s, r, _ = B.say(d, d['m'], wd, eval3, prompt=ptxt, n=6,
                            seed_base=11000 + sd * 97, **kw)
            j = T.judge_one(wd, to_word_s(r['text'], wd), eval3, held4,
                            bl['unigram'])
            rows.append(dict(prompt=ptxt, seed=sd, text=r['text'], n_cands=6, **j))
    return judge_rows(rows, wd, eval3, held4, bl, 'B_byte_unconstrained')


def scheme_C(d, wd, eval3, held4, rank3, bl, ps, **kw):
    """字节级 trie 约束。"""
    tr = B.build_trie(wd)
    rows = []
    for pr in ps:
        ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
        for sd in (0, 1, 2, 3):
            s, r, _ = B.say_trie(d, d['m'], wd, eval3, tr, prompt=ptxt, n=6,
                                 seed_base=21000 + sd * 97, **kw)
            j = T.judge_one(wd, to_word_s(r['text'], wd), eval3, held4,
                            bl['unigram'])
            rows.append(dict(prompt=ptxt, seed=sd, text=r['text'], n_cands=6, **j))
    return judge_rows(rows, wd, eval3, held4, bl, 'C_byte_trie')


def compare():
    wd, eval3, held4, rank3, bl, ps = eval_setup()
    d = B.byte_corpus()
    d['m'] = B.learn(d)
    print('[setup] byte V={} state={}B | word尺子 eval3={} prompts={} baseline={}'.format(
        d['V'], d['m'].state_bytes, len(eval3), len(ps), bl))
    A = scheme_A()
    print('A(before) ALL={} hit3={}'.format(A['ALL'], A['mean_hit3']))
    B_ = scheme_B(d, wd, eval3, held4, rank3, bl, ps)
    print('B(byte)   G1={} G2={} G3={} G4={} ALL={} hit3={} words={}'.format(
        B_['g1'], B_['g2'], B_['g3'], B_['g4'], B_['ALL'],
        B_['mean_hit3'], B_['mean_words']))
    C = scheme_C(d, wd, eval3, held4, rank3, bl, ps)
    print('C(trie)   G1={} G2={} G3={} G4={} ALL={} hit3={} words={}'.format(
        C['g1'], C['g2'], C['g3'], C['g4'], C['ALL'],
        C['mean_hit3'], C['mean_words']))
    out = dict(mode='power_compare',
               note='同一把尺子：talk.judge_one 原函数、同 32 组、同阈值、同基线；'
                    '字节方案生成串经 _clean 后映射回词级 token 再评估',
               setup=dict(byte_V=d['V'], byte_state_bytes=int(d['m'].state_bytes),
                          word_V=wd['V'], eval3=len(eval3),
                          baselines=bl, prompts=len(ps)),
               A=A, B=B_, C=C)
    json.dump(out, open(os.path.join(EVID, 'compare.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] compare.json')
    return out


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--compare' in a:
        compare()
    else:
        print(__doc__)
