#!/usr/bin/env python3
"""附加强度轴（FREEZE.md 冻结，不替代原判据）。

    python axes.py --all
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
sys.path.insert(0, '/data/workspace/makes_it_speak')
sys.path.insert(0, '/data/workspace/easy_land')
sys.path.insert(0, '/data/workspace/easy_land/easycore')

import byte_power as B                  # noqa: E402
import speak_words as W                 # noqa: E402
import talk as T                        # noqa: E402
from harness.real_text_eval import corpus   # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def axis_A(d, m):
    """跨语料 held-out bpc：英文 held-out + 纯 Python 新语料。"""
    out = {}
    # A1 英文 held-out（严格隔离，未进训练流）
    mm = copy.deepcopy(m)
    tot, n = 0.0, 0
    for tt in d['test'][:8000]:
        tot += -float(mm.predict()[int(tt)]) / math.log(2); n += 1
        mm.observe(int(tt))
    out['english_held_bpc'] = round(tot / n, 4)
    # A2 纯 Python 新语料（训练流只混入 1/3 量的 py 行，此处用 py 全文后半）
    py = corpus('python_code')
    lines = [l for l in py.split('\n') if l.strip()]
    fresh = '\n'.join(lines[len(lines) // 2:])
    fb = fresh.encode('utf-8')[:8000]
    fseq = [d['idx'].get(b, 0) for b in fb]
    mm2 = copy.deepcopy(m)
    tot2, n2 = 0.0, 0
    for tt in fseq:
        tot2 += -float(mm2.predict()[int(tt)]) / math.log(2); n2 += 1
        mm2.observe(int(tt))
    out['python_fresh_bpc'] = round(tot2 / n2, 4)
    out['n_english'] = n; out['n_python'] = n2
    # A3 均匀基线
    out['uniform_bpc'] = round(math.log2(d['V']), 4)
    # A4 离线 oracle 在同一英文 held-out 上（词级尺子，来自 E4）
    e4 = json.load(open('/data/workspace/disruptive_evidence/evidence/'
                        'E4_online_vs_offline_oracle.json', encoding='utf-8'))
    out['e4_reference'] = dict(
        online_bpc=e4['regime_B_adaptive']['online_bpc'],
        offline_oracle_bpc=e4['regime_B_adaptive']['offline_bpc'])
    return out


def axis_B(d, m, wd, eval3):
    """长生成：连续 ≥100 词不崩坏（无 unk、无标点连串、无周期循环）。"""
    tr = None
    rows = []
    for sd in range(6):
        mm = copy.deepcopy(m)
        B.prime(mm, d, 'the ')
        s = B.decode(mm, d, seed=4000 + sd, max_len=4000,
                     eos_bonus=0.0, target_words=200,
                     no_repeat_ngram=8, stop_on_eos=False)
        r = B.rank(d, wd, s, eval3)
        txt = r['text']
        words = txt.split()
        prun = max((len(x) for x in re.findall(r'([^\w\s]+)', txt)), default=0)
        cycle = bool(len(words) >= 12 and any(
            words[-12:] == words[-12:][:p] * (12 // p) for p in (1, 2, 3, 4, 6)))
        rows.append(dict(seed=sd, n_words=len(words),
                         hit3=r['hit3'], unk=r['unk'], punct_run=prun,
                         cycle=cycle,
                         ok=bool(len(words) >= 100 and prun <= 2
                                 and not cycle and r['unk'] == 0),
                         text=txt[:400]))
    return dict(n_trials=len(rows), rows=rows,
                pass_rate=round(sum(r['ok'] for r in rows) / len(rows), 3),
                max_words=max(r['n_words'] for r in rows),
                mean_hit3=round(float(np.mean([r['hit3'] for r in rows])), 4))


def axis_D(d, m):
    t0 = time.time()
    mm = copy.deepcopy(m)
    for i in range(2000):
        lp = mm.predict()
        mm.observe(int(np.argmax(lp)))
    dt = time.time() - t0
    return dict(state_bytes=int(m.state_bytes),
                V=d['V'],
                tokens_per_sec=round(2000 / dt, 1),
                p99_ms_note='单步 predict+observe 均值 {:.3f} ms'.format(dt * 1000 / 2000),
                before_state_bytes=7616456,
                before_V=256,
                state_change=round((m.state_bytes / 7616456 - 1) * 100, 1),
                boot_seconds_note='211203 字节 prequential 学习约 61s')


def show_best(d, m, wd, eval3, ps, k=8):
    out = []
    for pr in ps[:k]:
        ptxt = ' '.join(wd['inv'][t] for t in pr) + ' '
        s, r, _ = B.say(d, m, wd, eval3, prompt=ptxt, n=8, seed_base=33000)
        out.append(dict(prompt=ptxt, text=r['text'],
                        hit3=r['hit3'], n_words=r['n_words']))
    return out


def main():
    d = B.byte_corpus()
    m = B.learn(d)
    wd, eval3, fe, rank3, ps = B.word_eval_setups()
    out = dict(mode='power_axes',
               note='附加强度轴，不替代原 32 组判据',
               A_cross_corpus=axis_A(d, m),
               B_long_generation=axis_B(d, m, wd, eval3),
               D_state_speed=axis_D(d, m),
               showcase=show_best(d, m, wd, eval3, ps))
    json.dump(out, open(os.path.join(EVID, 'axes.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('A 跨语料:', out['A_cross_corpus'])
    print('B 长生成:', out['B_long_generation']['pass_rate'],
          'max_words', out['B_long_generation']['max_words'],
          'mean_hit3', out['B_long_generation']['mean_hit3'])
    print('D 状态/速度:', out['D_state_speed'])
    print('\n=== 它现在说的话 ===')
    for r in out['showcase']:
        print('[{}] -> {}'.format(r['prompt'], r['text'][:200]))
        print('   hit3={} words={}'.format(r['hit3'], r['n_words']))
    return out


if __name__ == '__main__':
    main()
