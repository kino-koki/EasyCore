#!/usr/bin/env python3
"""第二轮：一次学习，跑 T1 长生成轴 + T2 同尺子 32 组 + T3 训练流甜点。

    python round2.py --main
    python round2.py --t3
"""
import os
import sys
import json
import math
import time
import copy
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/data/workspace/power_up')
sys.path.insert(0, '/data/workspace/makes_it_speak')
sys.path.insert(0, '/data/workspace/easy_land')
sys.path.insert(0, '/data/workspace/easy_land/easycore')

import byte_power2 as B                  # noqa: E402
import power_judge2 as PJ                # noqa: E402
import speak_words as W                  # noqa: E402
import talk as T                         # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def t1_long(d, m, wd, eval3, n=6):
    """T1：修 trie 长生成提前停止 bug 后，按冻结口径重测 axis_B。"""
    tr = B.build_trie(wd)
    rows = []
    for sd in range(n):
        mm = copy.deepcopy(m)
        B.prime(mm, d, 'the ')
        s = B.decode_trie(mm, d, wd, tr, seed=6000 + sd,
                          max_len=5000, eos_bonus=0.0,
                          min_words=5, max_words=250,
                          stop_on_eos=False)
        r = B.rank(d, wd, s, eval3)
        txt = r['text']; words = txt.split()
        prun = max((len(x) for x in re.findall(r'([^\w\s]+)', txt)), default=0)
        cycle = bool(len(words) >= 12 and any(
            words[-12:] == words[-12:][:p] * (12 // p) for p in (1, 2, 3, 4, 6)))
        rows.append(dict(seed=sd, n_words=len(words), hit3=r['hit3'],
                         unk=r['unk'], punct_run=prun, cycle=cycle,
                         ok=bool(len(words) >= 100 and prun <= 2
                                 and not cycle and r['unk'] == 0),
                         text=txt[:400]))
    return dict(n_trials=n, rows=rows,
                pass_rate=round(sum(r['ok'] for r in rows) / n, 3),
                max_words=max(r['n_words'] for r in rows),
                mean_hit3=round(float(np.mean([r['hit3'] for r in rows])), 4),
                note='修 decode_trie 的 stop_on_eos 分离后重测；口径未改')


def t2_judge(d, m, wd, eval3, held4, rank3, bl, ps):
    """T2：同尺子 32 组，A=上一轮默认，B=本轮最短过滤，C=trie 成句。"""
    A = PJ.scheme_A()
    B_ = PJ.scheme_B(d, wd, eval3, held4, rank3, bl, ps)
    # scheme_B 用的是 byte_power2 的 say（已含最短过滤）
    C = PJ.scheme_C(d, wd, eval3, held4, rank3, bl, ps)
    return dict(A=A, B=B_, C=C)


def t3_sweep(d, wd, eval3, held4, rank3, bl, ps, ks=(50000, 100000, 211203)):
    """T3：训练流长度甜点——短流能否保住主判据，从而降 boot。"""
    out = []
    full = d['train']
    for k in ks:
        dd = dict(d)
        dd['train'] = full[:k]
        t0 = time.time()
        m = B.learn(dd, verbose=False)
        boot = time.time() - t0
        # 轻量同尺子：8 prompt × 2 seed = 16 组（登记为探索口径，非替代 32 组主判）
        rows = []
        for pr in ps:
            ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
            for sd in (0, 1):
                s, r, _ = B.say(dd, m, wd, eval3, prompt=ptxt, n=6,
                                seed_base=41000 + sd * 97)
                j = T.judge_one(wd, PJ.to_word_s(r['text'], wd), eval3,
                                held4, bl['unigram'])
                rows.append(j)
        n = len(rows)
        vals = np.array([r['G4_hit3'] for r in rows], np.float64)
        # 英文 held-out bpc（同表示，可横向比）
        mm = copy.deepcopy(m)
        tot, nn = 0.0, 0
        for tt in d['test'][:3000]:
            tot += -float(mm.predict()[int(tt)]) / math.log(2); nn += 1
            mm.observe(int(tt))
        row = dict(k=k, boot_s=round(boot, 1),
                   state_bytes=int(m.state_bytes),
                   ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                   mean_hit3=round(float(vals.mean()), 4),
                   mean_words=round(float(np.mean(
                       [r['G1_len'] for r in rows])), 1),
                   english_held_bpc=round(tot / nn, 4),
                   note='16 组探索口径，非替代 32 组主判')
        out.append(row)
        print('T3 k={} boot={}s ALL={} hit3={} bpc={}'.format(
            k, row['boot_s'], row['ALL'], row['mean_hit3'], row['english_held_bpc']))
    return out


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = B.byte_corpus()
    t0 = time.time()
    m = B.learn(d, verbose=False)
    d['m'] = m
    print('[boot] {:.1f}s state={}B V={}'.format(
        time.time() - t0, m.state_bytes, d['V']))
    t1 = t1_long(d, m, wd, eval3)
    print('T1 long pass_rate={} max_words={} mean_hit3={}'.format(
        t1['pass_rate'], t1['max_words'], t1['mean_hit3']))
    t2 = t2_judge(d, m, wd, eval3, held4, rank3, bl, ps)
    for k in ('A', 'B', 'C'):
        x = t2[k]
        print('T2 {} ALL={} g1={} g3={} g4={} hit3={} words={}'.format(
            k, x['ALL'], x['g1'], x['g3'], x['g4'],
            x['mean_hit3'], x['mean_words']))
    out = dict(mode='round2', T1_long=t1, T2_judge=t2,
               setup=dict(V=d['V'], state_bytes=int(m.state_bytes),
                          boot_s=round(time.time() - t0, 1),
                          baselines=bl, prompts=len(ps)))
    json.dump(out, open(os.path.join(EVID, 'round2_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    return out


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--t3' in a:
        wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
        d = B.byte_corpus()
        r = t3_sweep(d, wd, eval3, held4, rank3, bl, ps)
        json.dump(r, open(os.path.join(EVID, 't3_sweep.json'), 'w',
                          encoding='utf-8'), ensure_ascii=False, indent=1)
    else:
        main()
