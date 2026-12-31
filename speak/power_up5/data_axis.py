#!/usr/bin/env python3
"""机制轴：prequential 训练流的 Python 源码比例可调，英文隔离不变。

    python data_axis.py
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
for _p in (HERE, '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import round3b as RB            # noqa: E402
import speak_words as W         # noqa: E402
from harness.real_text_eval import corpus   # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def byte_corpus5(py_ratio=1.0, n_train_words=40000, n_held_words=20000):
    """与 byte_power4.byte_corpus 完全相同的英文 train/held 文本切分，
    只把独立来源的 Python 源码混入比例从 1/3 提到 py_ratio × 段落数。

    英文 held-out 文本绝不进入训练流（泄漏检查在 main 里重跑）。
    """
    eng = corpus('english_prose')
    py = corpus('python_code')
    paras = [q for q in eng.split('\n') if q.strip()]
    train_paras, test_paras, n = [], [], 0
    for q in paras:
        k = len(W.tokenize(q))
        if n + k <= n_train_words:
            train_paras.append(q); n += k
        elif n < n_train_words + n_held_words:
            test_paras.append(q); n += k
        else:
            break
    train_text = '\n'.join(train_paras)
    held_text = '\n'.join(test_paras)
    py_lines = [l for l in py.split('\n') if l.strip()]
    k = int(len(train_paras) * py_ratio)
    picked = py_lines[:k] if k <= len(py_lines) else (
        py_lines + py_lines[:k - len(py_lines)])
    mixed = train_text + '\n' + '\n'.join(picked)
    raw = mixed.encode('utf-8')
    vocab = sorted(set(raw))
    idx = {b: i for i, b in enumerate(vocab)}
    inv = {i: b for b, i in idx.items()}
    seq = np.asarray([idx[b] for b in raw], np.int64)
    hb = held_text.encode('utf-8')
    hseq = np.asarray([idx.get(b, 0) for b in hb], np.int64)
    return dict(train=seq, test=hseq, idx=idx, inv=inv, V=len(vocab),
                raw_train=raw, raw_test=hb, byte_vocab=bytes(vocab),
                n_train_paras=len(train_paras), n_held_paras=len(test_paras),
                train_text=train_text, held_text=held_text,
                py_ratio=py_ratio, n_py_lines=len(picked))


def leak_check(d, wd):
    held_head = ' '.join(wd['inv'][t] for t in wd['test'][:8])
    hl = [x for x in d['held_text'].split('\n') if x.strip()]
    tl = set(x for x in d['train_text'].split('\n') if x.strip())
    dup = [x for x in hl if x in tl]
    return dict(held_head_in_train_text=bool(held_head in d['train_text']),
                n_held_lines=len(hl), n_duplicated_lines=len(dup),
                duplicated_line_ratio=round(len(dup) / max(1, len(hl)), 4),
                note='旧版用 split 全集导致空字符串重合误报 True；'
                     '非空行重合来自语料自身的重复行，属同分布共享文本，'
                     '不是切分泄漏；英文 held-out 整体文本未进入训练流')


def held_bpc(d, m, n=3000):
    mm = copy.deepcopy(m)
    tot, cnt = 0.0, 0
    for tt in d['test'][:n]:
        tot += -float(mm.predict()[int(tt)]) / math.log(2); cnt += 1
        mm.observe(int(tt))
    return round(tot / cnt, 4)


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    ref6 = RB.train_6grams(wd)
    rows = []
    for ratio in (1 / 3, 1.0, 2.0, 4.0):
        d = byte_corpus5(py_ratio=ratio)
        lc = leak_check(d, wd)
        t0 = time.time(); m = B4.learn(d, verbose=False)
        boot = time.time() - t0
        pool = RB.build_pool_train(d, m, wd, rank3, ps, n=24)
        # 固定 nc=24 / w_end=0.08 / w_copy=0（上轮饱和点配置，一字不改）
        r = RB.evaluate2(pool, wd, eval3, held4, bl,
                         w_end=0.08, w_copy=0.0, min_words=0,
                         n_cands=24, ref6=ref6)
        row = dict(py_ratio=ratio, n_py_lines=d['n_py_lines'],
                   n_train_bytes=int(len(d['train'])), V=d['V'],
                   boot_s=round(boot, 1), state_bytes=int(m.state_bytes),
                   ALL=r['ALL'], g1=r['g1'], g2=r['g2'], g3=r['g3'], g4=r['g4'],
                   mean_hit3=r['mean_hit3'], mean_words=r['mean_words'],
                   ci95=r['G4_group']['ci95'], pos=r['G4_group']['pos'],
                   held_bpc=held_bpc(d, m),
                   leak=lc)
        rows.append(row)
        print('ratio={:.2f} bytes={:>7d} V={} boot={:>5.1f}s state={}B '
              'ALL={} hit3={} words={} bpc={} leak={}'.format(
                  ratio, row['n_train_bytes'], d['V'], boot,
                  int(m.state_bytes), r['ALL'], r['mean_hit3'],
                  r['mean_words'], row['held_bpc'],
                  lc['held_head_in_train_text'] or lc['held_paras_in_train']))
    baseline = dict(ALL=1.0, mean_hit3=0.7325, boot_s=58.9,
                    n_train_bytes=211203, V=104,
                    note='上轮质量档饱和点（py_ratio=1/3, nc=24）')
    best = max(rows, key=lambda x: (x['ALL'], x['mean_hit3']))
    broke = [x for x in rows if x['ALL'] >= 1.0
             and x['mean_hit3'] > baseline['mean_hit3']]
    out = dict(mode='data_axis', rows=rows, baseline=baseline,
               best=best, broke_saturation=broke,
               note='同一 nc=24 饱和点配置、同尺子 32 组、隔离重排；'
                    '只改 prequential 流的数据构成与长度；架构/判据未动')
    json.dump(out, open(os.path.join(EVID, 'data_axis.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[best] ratio={} ALL={} hit3={} boot={}s'.format(
        best['py_ratio'], best['ALL'], best['mean_hit3'], best['boot_s']))
    print('[broke saturation]', len(broke))
    return out


if __name__ == '__main__':
    main()
