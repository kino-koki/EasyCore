#!/usr/bin/env python3
"""第十四轮 T1：训练流符号附着规则（展示层） + 三对照 + 逐位一致性。

    python sym14.py
"""
import os
import sys
import json
import time
from collections import Counter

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

import repair12 as R             # noqa: E402
import ngram_repair as NG        # noqa: E402
import detok13 as D              # noqa: E402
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

SYMS = '*_-=/"'


def train_sym_rules(txt, punct_rules):
    """只引用训练流：每个符号前驱/后继是否空格，多数投票。

    合并第十三轮标点规则；规则表按解析字节计量。
    """
    rules = dict(punct_rules['rules'])
    for ch in SYMS:
        for side, key in (('prev', 'space'), ('next', 'space')):
            pass
        ps = ns = 0
        for i, c in enumerate(txt):
            if c == ch and i > 0:
                if txt[i - 1].isspace(): ps += 1
                else: ns += 1
        qs = qn = 0
        for i, c in enumerate(txt):
            if c == ch and i + 1 < len(txt):
                if txt[i + 1].isspace(): qs += 1
                else: qn += 1
        rules['sym:' + ch] = dict(
            prev_space=ps, prev_nonspace=ns,
            rule_before='no_space_before' if ns > ps else 'space_before',
            agree_before=round(ns / max(1, ps + ns), 4),
            next_space=qs, next_nonspace=qn,
            rule_after='no_space_after' if qn > qs else 'space_after',
            agree_after=round(qn / max(1, qs + qn), 4))
    state = sum(len(k) + 40 for k in rules)
    return dict(rules=rules, state_bytes=int(state),
                note='训练流原文多数投票；标点规则继承第十三轮；'
                     '不引用评估集、不硬编码文案；引号配对未做')


def detok_sym(tokens, rules, mode='train'):
    """推广 detok：所有训练流判为不加空格的标点/符号都贴附。"""
    if mode == 'raw':
        return ' '.join(tokens)
    no_before = set()
    no_after = set()
    for ch in D.CLOSE:
        if rules['close:' + ch]['rule'] == 'no_space_before':
            no_before.add(ch)
    for ch in D.OPEN:
        if rules['open:' + ch]['rule'] == 'no_space_after':
            no_after.add(ch)
    for ch in SYMS:
        r = rules['sym:' + ch]
        if r['rule_before'] == 'no_space_before':
            no_before.add(ch)
        if r['rule_after'] == 'no_space_after':
            no_after.add(ch)
    drop = set()
    for i, t in enumerate(tokens):
        if i > 0 and t in no_before:
            drop.add(i)
        if i > 0 and tokens[i - 1] in no_after:
            drop.add(i)
    if mode == 'random_del':
        rng = np.random.default_rng(20270101)
        cand = np.arange(1, len(tokens))
        rng.shuffle(cand)
        drop = set(int(x) for x in cand[:len(drop)])
    out = ''
    for i, t in enumerate(tokens):
        if i == 0: out = t
        else: out += ('' if i in drop else ' ') + t
    return out


def sym_metrics(text, rules):
    """sym_attach：符号空格附着与训练流多数规则的一致率。"""
    nb, na = set(), set()
    for ch in SYMS:
        r = rules['sym:' + ch]
        if r['rule_before'] == 'no_space_before': nb.add(ch)
        if r['rule_after'] == 'no_space_after': na.add(ch)
    tot = err = 0
    for i, c in enumerate(text):
        if c in nb and i > 0:
            tot += 1
            if text[i - 1].isspace(): err += 1
        if c in na and i + 1 < len(text):
            tot += 1
            if text[i + 1].isspace(): err += 1
    return dict(n_sym=tot, n_errors=err,
                error_rate=round(err / max(1, tot), 4),
                sym_attach=round(1 - err / max(1, tot), 4),
                n_tokens=len(W.tokenize(text)),
                n_spaces=text.count(' '), n_chars=len(text))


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
    pr = train_sym_rules(d['train_text'], D.train_punct_rules(d['train_text']))
    print('[sym rules] state={}B'.format(pr['state_bytes']))
    for ch in SYMS:
        r = pr['rules']['sym:' + ch]
        print('  {:3s} prev {}/{} -> {} ({}) | next {}/{} -> {} ({})'.format(
            repr(ch), r['prev_space'], r['prev_nonspace'],
            r['rule_before'], r['agree_before'],
            r['next_space'], r['next_nonspace'],
            r['rule_after'], r['agree_after']))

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

    selected = []
    for (ptxt, sd), cands in pool.items():
        scored = sorted(cands[:16], key=lambda c: -(
            c['f']['score3'] - (R.CFG['w_unk'] - .25) * c['f']['unk_ratio']
            + R.CFG['w_end'] * c['f']['ends'] - R.CFG['w_copy'] * c['f']['copy']
            + R.CFG['w_bi'] * c['f']['bi']))
        selected.append(dict(prompt=ptxt, seed=sd,
                             tokens=W.tokenize(rep(scored[0]['text'])['text'])))
    print('[selected] {} groups'.format(len(selected)), flush=True)

    results = {}
    for mode in ('raw', 'punct13', 'random_del', 'sym'):
        rows = []
        for s in selected:
            if mode == 'punct13':
                txt = D.detok(s['tokens'], pr['rules'], 'train')
            elif mode in ('random_del', 'sym'):
                txt = detok_sym(s['tokens'], pr['rules'],
                                'random_del' if mode == 'random_del' else 'train')
            else:
                txt = ' '.join(s['tokens'])
            js = PJ.to_word_s(txt, wd)
            jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
            jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                             bl_pure['unigram'])
            pm = D.punct_metrics(txt, pr['rules'])
            sm = sym_metrics(txt, pr['rules'])
            rows.append(dict(ALL=jf['ALL'], G1=jf['G1'], G2=jf['G2'],
                             G3=jf['G3'], G4=jf['G4'],
                             full=jf['G4_hit3'], pure=jp['G4_hit3'],
                             unk=R.unk_ratio(txt, tv),
                             retok_same=(W.tokenize(txt) == s['tokens']),
                             punct_attach=pm['attach_consistency'],
                             sym_attach=sm['sym_attach'],
                             n_spaces=sm['n_spaces'], n_chars=sm['n_chars']))
        n = len(rows)
        agg = dict(mode=mode, n=n,
                   ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                   g4=round(sum(r['G4'] for r in rows) / n, 3),
                   full_hit3=round(float(np.mean([r['full'] for r in rows])), 4),
                   pure_hit3=round(float(np.mean([r['pure'] for r in rows])), 4),
                   mean_unk=round(float(np.mean([r['unk'] for r in rows])), 4),
                   mean_punct_attach=round(float(np.mean(
                       [r['punct_attach'] for r in rows])), 4),
                   mean_sym_attach=round(float(np.mean(
                       [r['sym_attach'] for r in rows])), 4),
                   mean_spaces=round(float(np.mean(
                       [r['n_spaces'] for r in rows])), 1),
                   mean_chars=round(float(np.mean(
                       [r['n_chars'] for r in rows])), 1),
                   retok_same_rate=round(float(np.mean(
                       [r['retok_same'] for r in rows])), 4))
        results[mode] = dict(agg=agg, rows=rows)
        print('  {:10s} ALL={} full={:.4f} unk={:.4f} punct={:.4f} '
              'sym={:.4f} spaces={:.1f} retok={:.3f}'.format(
                  mode, agg['ALL'], agg['full_hit3'], agg['mean_unk'],
                  agg['mean_punct_attach'], agg['mean_sym_attach'],
                  agg['mean_spaces'], agg['retok_same_rate']), flush=True)

    a, b = results['raw']['rows'], results['sym']['rows']
    bitexact = all(x['ALL'] == y['ALL'] and x['G1'] == y['G1']
                   and x['G2'] == y['G2'] and x['G3'] == y['G3']
                   and x['G4'] == y['G4'] and x['full'] == y['full']
                   and x['pure'] == y['pure'] and x['unk'] == y['unk']
                   for x, y in zip(a, b))
    print('\n[bitexact frozen metric: sym vs raw]', bitexact, flush=True)

    samples = []
    for s in selected[:5]:
        samples.append(dict(prompt=s['prompt'],
                            raw=' '.join(s['tokens']),
                            punct13=D.detok(s['tokens'], pr['rules'], 'train'),
                            sym=detok_sym(s['tokens'], pr['rules'], 'train')))
    print('\n[text samples]')
    for x in samples:
        print('  raw    :', x['raw'])
        print('  punct13:', x['punct13'])
        print('  sym    :', x['sym'])

    out = dict(mode='sym14', sym_rules=pr, cfg_rerank=R.CFG,
               setup=dict(boot_s=round(boot, 2), pool_wall_s=round(pool_s, 1),
                          state_model=int(m.state_bytes)),
               results={k: v['agg'] for k, v in results.items()},
               bitexact_metric_sym_vs_raw=bitexact,
               text_samples=samples,
               reference_round13=dict(ALL=1.0, full=0.5958, pure=0.0144,
                                      unk=0, punct_attach=1.0),
               note='符号规则只由训练流多数投票给出；W.tokenize 还原同一 '
                    'token 序列 → 判据逐位等价；引号配对未做；主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'sym14.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] sym14.json')
    return out


if __name__ == '__main__':
    main()
