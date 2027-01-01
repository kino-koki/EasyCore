#!/usr/bin/env python3
"""第十三轮 T1：训练流驱动的排印规范化 + 三对照 + 逐位一致性校验。

    python detok13.py
"""
import os
import sys
import json
import time
import copy
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up12', '/data/workspace/power_up11',
           '/data/workspace/power_up10', '/data/workspace/power_up9',
           '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import repair12 as R             # noqa: E402
import ngram_repair as NG        # noqa: E402
import byte_power4 as B4         # noqa: E402
import data_axis as DA           # noqa: E402
import generalize as G           # noqa: E402
import opt9 as O9                # noqa: E402
import round3b as RB             # noqa: E402
import power_judge2 as PJ        # noqa: E402
import speak_words as W          # noqa: E402
import talk as T                 # noqa: E402
from easy_adapt import Easy      # noqa: E402

EVID = os.path.join(HERE, 'evidence')

CLOSE = ',.!?;:)]}'
OPEN = '([{'


def train_punct_rules(txt):
    """只引用训练流：每个标点的前驱/后继是否空格，多数投票得解析规则。"""
    rules = {}
    for ch in CLOSE:
        sp = non = 0
        for i, c in enumerate(txt):
            if c == ch and i > 0:
                if txt[i - 1].isspace():
                    sp += 1
                else:
                    non += 1
        rules['close:' + ch] = dict(space=sp, nonspace=non,
                                    rule='no_space_before' if non > sp
                                    else 'space_before',
                                    agree=round(non / max(1, sp + non), 4))
    for ch in OPEN:
        sp = non = 0
        for i, c in enumerate(txt):
            if c == ch and i + 1 < len(txt):
                if txt[i + 1].isspace():
                    sp += 1
                else:
                    non += 1
        rules['open:' + ch] = dict(space=sp, nonspace=non,
                                   rule='no_space_after' if non > sp
                                   else 'space_after',
                                   agree=round(non / max(1, sp + non), 4))
    state_bytes = sum(len(k) + 24 for k in rules)
    return dict(rules=rules, state_bytes=int(state_bytes),
                note='只由训练流原文多数投票给出；不引用评估集、不硬编码文案')


def detok(tokens, rules, mode='train'):
    """把 token 序列拼成展示串；mode=raw / random_del / train。"""
    if mode == 'raw':
        return ' '.join(tokens)
    no_before = {ch for ch in CLOSE
                 if rules['close:' + ch]['rule'] == 'no_space_before'}
    no_after = {ch for ch in OPEN
                if rules['open:' + ch]['rule'] == 'no_space_after'}
    # 训练流规则下会被去掉的"词间空格"位置
    drop = set()
    for i, t in enumerate(tokens):
        if i > 0 and t in no_before:
            drop.add(i)
        if i > 0 and tokens[i - 1] in no_after:
            drop.add(i)
    if mode == 'random_del':
        # 删掉同样数量的空格但随机位置（排除首 token）
        rng = np.random.default_rng(20270101)
        cand = np.arange(1, len(tokens))
        rng.shuffle(cand)
        drop = set(int(x) for x in cand[:len(drop)])
    out = ''
    for i, t in enumerate(tokens):
        if i == 0:
            out = t
        else:
            out += ('' if i in drop else ' ') + t
    return out


def punct_metrics(text, rules):
    """只引用训练流规则的可读性指标。"""
    toks = W.tokenize(text)
    err = tot = 0
    no_before = {ch for ch in CLOSE
                 if rules['close:' + ch]['rule'] == 'no_space_before'}
    no_after = {ch for ch in OPEN
                if rules['open:' + ch]['rule'] == 'no_space_after'}
    # 逐字符判定标点前是否有空格
    for i, c in enumerate(text):
        if c in no_before and i > 0:
            tot += 1
            if text[i - 1].isspace():
                err += 1
        if c in no_after and i + 1 < len(text):
            tot += 1
            if text[i + 1].isspace():
                err += 1
    return dict(n_punct=tot, n_errors=err,
                error_rate=round(err / max(1, tot), 4),
                attach_consistency=round(1 - err / max(1, tot), 4),
                n_tokens=len(toks), n_spaces=text.count(' '),
                n_chars=len(text))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    bi, g4 = O9.train_grams(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    tv = R.train_vocab(d)
    rep = NG.NGramRepairer(tv, rank3, wd, topk=8)
    pr = train_punct_rules(d['train_text'])
    print('[punct rules] state={}B'.format(pr['state_bytes']))
    for k, v in pr['rules'].items():
        print('  {:9s} space={} nonspace={} -> {} agree={}'.format(
            k, v['space'], v['nonspace'], v['rule'], v['agree']))

    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    t1 = time.time()
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    pool_s = time.time() - t1
    O9.annotate(pool, wd, bi, g4, ref6)
    print('[boot {:.2f}s pool {:.1f}s]'.format(boot, pool_s), flush=True)

    # 32 组选中串（修复后 token 序列），再按三种排印模式展示
    selected = []
    for (ptxt, sd), cands in pool.items():
        scored = sorted(cands[:16], key=lambda c: -(
            c['f']['score3'] - (R.CFG['w_unk'] - .25) * c['f']['unk_ratio']
            + R.CFG['w_end'] * c['f']['ends'] - R.CFG['w_copy'] * c['f']['copy']
            + R.CFG['w_bi'] * c['f']['bi']))
        raw = scored[0]['text']
        repaired = rep(raw)['text']
        selected.append(dict(prompt=ptxt, seed=sd,
                             tokens=W.tokenize(repaired)))
    print('[selected] {} groups'.format(len(selected)), flush=True)

    results = {}
    for mode in ('raw', 'random_del', 'train'):
        rows = []
        for s in selected:
            txt = detok(s['tokens'], pr['rules'], mode)
            js = PJ.to_word_s(txt, wd)
            jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
            jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                             bl_pure['unigram'])
            pm = punct_metrics(txt, pr['rules'])
            rows.append(dict(ALL=jf['ALL'], G1=jf['G1'], G2=jf['G2'],
                             G3=jf['G3'], G4=jf['G4'],
                             full=jf['G4_hit3'], pure=jp['G4_hit3'],
                             unk=R.unk_ratio(txt, tv),
                             retok_same=(W.tokenize(txt) == s['tokens']),
                             **pm))
        n = len(rows)
        agg = dict(mode=mode, n=n,
                   ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                   g1=round(sum(r['G1'] for r in rows) / n, 3),
                   g2=round(sum(r['G2'] for r in rows) / n, 3),
                   g3=round(sum(r['G3'] for r in rows) / n, 3),
                   g4=round(sum(r['G4'] for r in rows) / n, 3),
                   full_hit3=round(float(np.mean([r['full'] for r in rows])), 4),
                   pure_hit3=round(float(np.mean([r['pure'] for r in rows])), 4),
                   mean_unk=round(float(np.mean([r['unk'] for r in rows])), 4),
                   mean_error_rate=round(float(np.mean(
                       [r['error_rate'] for r in rows])), 4),
                   mean_attach=round(float(np.mean(
                       [r['attach_consistency'] for r in rows])), 4),
                   mean_spaces=round(float(np.mean(
                       [r['n_spaces'] for r in rows])), 1),
                   mean_chars=round(float(np.mean(
                       [r['n_chars'] for r in rows])), 1),
                   retok_same_rate=round(float(np.mean(
                       [r['retok_same'] for r in rows])), 4))
        results[mode] = dict(agg=agg, rows=rows)
        print('  {:10s} ALL={} full={:.4f} pure={:.4f} unk={:.4f} '
              'err={:.4f} attach={:.4f} spaces={:.1f} retok={:.3f}'.format(
                  mode, agg['ALL'], agg['full_hit3'], agg['pure_hit3'],
                  agg['mean_unk'], agg['mean_error_rate'],
                  agg['mean_attach'], agg['mean_spaces'],
                  agg['retok_same_rate']), flush=True)

    # 逐位一致性：train 与 raw 的判据逐项相同？
    a, b = results['raw']['rows'], results['train']['rows']
    bitexact = all(x['ALL'] == y['ALL'] and x['G1'] == y['G1']
                   and x['G2'] == y['G2'] and x['G3'] == y['G3']
                   and x['G4'] == y['G4'] and x['full'] == y['full']
                   and x['pure'] == y['pure'] and x['unk'] == y['unk']
                   for x, y in zip(a, b))
    print('\n[bitexact frozen metric: train vs raw]', bitexact, flush=True)

    samples = []
    for s in selected[:4]:
        samples.append(dict(prompt=s['prompt'],
                            raw=detok(s['tokens'], pr['rules'], 'raw'),
                            random_del=detok(s['tokens'], pr['rules'], 'random_del'),
                            train=detok(s['tokens'], pr['rules'], 'train')))
    print('\n[text samples]')
    for x in samples:
        print('  raw      :', x['raw'])
        print('  train    :', x['train'])

    out = dict(mode='detok13',
               punct_rules=pr, cfg_rerank=R.CFG,
               setup=dict(boot_s=round(boot, 2), pool_wall_s=round(pool_s, 1),
                          state_model=int(m.state_bytes),
                          baselines_full=bl_full, baselines_pure=bl_pure),
               results={k: v['agg'] for k, v in results.items()},
               bitexact_metric_train_vs_raw=bitexact,
               text_samples=samples,
               reference_round12=dict(ALL=1.0, full=0.5958, pure=0.0144,
                                      unk0=1.0, U=0.9029),
               note='排印规则只由训练流多数投票给出；'
                    'W.tokenize 应还原同一 token 序列 → 判据逐位等价；'
                    '引号配对排印本轮不做；主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'detok13.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] detok13.json')
    return out


if __name__ == '__main__':
    main()
