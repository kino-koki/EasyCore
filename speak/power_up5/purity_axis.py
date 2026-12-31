#!/usr/bin/env python3
"""附加轴：把"同分布共享短语"与"真泛化"分开。

发现：eval3 的 53.56% 出现在训练流的词级 3-gram 中。这本身不是切分泄漏
（同分布语料本来就共享短语），但"零泄漏"的旧声明过强，且 hit3 高不能
直接读成"泛化"。本脚本构造 pure_eval3 = eval3 ∖ train3（训练流里从未
出现过的 held-out 3-gram），在**完全相同的 32 组候选**上重算命中，
作为补充轴（**不替代冻结主判据**）。

    python purity_axis.py
"""
import os
import sys
import json
import math
import time
import copy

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
import data_axis as DA          # noqa: E402
import speak_words as W         # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot = time.time() - t0

    # 训练流词级 3-gram（用同一词表）
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(d['train_text'])]
    train3 = set(tuple(tt[i:i + 3]) for i in range(len(tt) - 2))
    pure = eval3 - train3
    pure4 = set(x for x in held4 if x[:3] not in train3 and x[1:] not in train3)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, pure, n=50)
    print('eval3={} train3={} shared={} ({:.4f}) pure={}'.format(
        len(eval3), len(train3), len(eval3 & train3),
        len(eval3 & train3) / len(eval3), len(pure)))
    print('baselines full={} pure={}'.format(bl_full, bl_pure))

    pool = RB.build_pool_train(d, m, wd, rank3, ps, n=24)
    ref6 = RB.train_6grams(wd)
    # 固定上轮饱和点配置，逐组取同一个选中候选，仅换评估集合
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for c in cands[:24]:
            r = c['rank']
            # 与 evaluate2 完全一致的打分（w_end=0.08, w_copy=0）
            sc = r['score'] + 0.08 * (1.0 if c['text'].rstrip().endswith(
                ('.', '!', '?')) else 0.0)
            scored.append((sc, r))
        scored.sort(key=lambda x: -x[0])
        r = scored[0][1]
        js = PJ.to_word_s(r['text'], wd)
        jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
        jp = T.judge_one(wd, js, pure, pure4, bl_pure['unigram'])
        rows.append(dict(prompt=ptxt, seed=sd, text=r['text'],
                         full_hit3=jf['G4_hit3'], pure_hit3=jp['G4_hit3'],
                         full_ALL=jf['ALL'], pure_ALL=jp['ALL'],
                         G1=jf['G1'], G2=jf['G2'], G3=jf['G3'], G4=jf['G4'],
                         pure_G4=jp['G4']))
    n = len(rows)
    fv = np.array([r['full_hit3'] for r in rows], np.float64)
    pv = np.array([r['pure_hit3'] for r in rows], np.float64)
    rng = np.random.default_rng(20261231)
    bf = rng.choice(fv, (10000, n), replace=True).mean(1)
    bp = rng.choice(pv, (10000, n), replace=True).mean(1)
    out = dict(
        title='纯净评估集附加轴：同分布共享短语 vs 训练流未见的 held-out 3-gram',
        note='**补充轴，不替代冻结主判据**；主判据 eval3/held4/阈值全未动',
        V=d['V'], boot_s=round(boot, 1), state_bytes=int(m.state_bytes),
        eval3=len(eval3), train3=len(train3),
        shared=len(eval3 & train3),
        shared_ratio=round(len(eval3 & train3) / len(eval3), 4),
        pure=len(pure), pure4=len(pure4),
        baselines_full=bl_full, baselines_pure=bl_pure,
        full=dict(mean_hit3=round(float(fv.mean()), 4),
                  ci95=[round(float(np.percentile(bf, 2.5)), 4),
                        round(float(np.percentile(bf, 97.5)), 4)],
                  pos=int((fv > bl_full['unigram']).sum()),
                  ALL=round(sum(r['full_ALL'] for r in rows) / n, 3)),
        pure_axis=dict(mean_hit3=round(float(pv.mean()), 4),
                       ci95=[round(float(np.percentile(bp, 2.5)), 4),
                             round(float(np.percentile(bp, 97.5)), 4)],
                       pos=int((pv > bl_pure['unigram']).sum()),
                       ALL=round(sum(r['pure_ALL'] for r in rows) / n, 3),
                       ratio_vs_unigram=round(float(pv.mean() /
                                                    max(1e-9, bl_pure['unigram'])), 2),
                       G4=round(sum(r['pure_G4'] for r in rows) / n, 3)),
        rows=rows,
        interpretation='若 pure_axis 的 hit3 仍显著高于其随机/unigram 基线，'
                       '说明命中不只是复述训练流里出现过的 3-gram，'
                       '而是组合出了训练流未见的真实英文局部结构。')
    json.dump(out, open(os.path.join(EVID, 'purity_axis.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('full  hit3={} CI={} pos={}'.format(out['full']['mean_hit3'],
                                              out['full']['ci95'], out['full']['pos']))
    print('pure  hit3={} CI={} pos={} ratio={} G4={}'.format(
        out['pure_axis']['mean_hit3'], out['pure_axis']['ci95'],
        out['pure_axis']['pos'], out['pure_axis']['ratio_vs_unigram'],
        out['pure_axis']['G4']))
    return out


if __name__ == '__main__':
    main()
