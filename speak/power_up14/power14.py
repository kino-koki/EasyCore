#!/usr/bin/env python3
"""第十四轮主实验：T1b 符号分级贴附前沿 + T2 高阶局部结构命中重排检验。

共享一次 boot + 32x32 候选池，避免重复消耗。
    python power14.py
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
import sym14 as S                # noqa: E402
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
CFG = R.CFG

W_U = dict(ALL=0.30, full=0.20, long=0.15, div=0.10, pure=0.05,
           boot=0.10, state=0.10)
DIV_BASE = 0.9976


def detok_thresh(tokens, rules, thr):
    """按训练流一致率阈值分级贴附符号；thr=None 表示第十三轮 punct13。"""
    no_before, no_after = set(), set()
    for ch in D.CLOSE:
        if rules['close:' + ch]['rule'] == 'no_space_before':
            no_before.add(ch)
    for ch in D.OPEN:
        if rules['open:' + ch]['rule'] == 'no_space_after':
            no_after.add(ch)
    if thr is not None:
        for ch in S.SYMS:
            r = rules['sym:' + ch]
            if (r['rule_before'] == 'no_space_before'
                    and r['agree_before'] >= thr):
                no_before.add(ch)
            if (r['rule_after'] == 'no_space_after'
                    and r['agree_after'] >= thr):
                no_after.add(ch)
    drop = set()
    for i, t in enumerate(tokens):
        if i > 0 and t in no_before: drop.add(i)
        if i > 0 and tokens[i - 1] in no_after: drop.add(i)
    out = ''
    for i, t in enumerate(tokens):
        if i == 0: out = t
        else: out += ('' if i in drop else ' ') + t
    return out


def ngram_hits(text, wd, train4, train5):
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]
    g4 = [tuple(tt[i:i + 4]) for i in range(max(0, len(tt) - 3))]
    g5 = [tuple(tt[i:i + 5]) for i in range(max(0, len(tt) - 4))]
    return (sum(1 for g in g4 if g in train4) / max(1, len(g4)),
            sum(1 for g in g5 if g in train5) / max(1, len(g5)))


def judge(wd, eval3, held4, bl_full, bl_pure, sets, tv, txt):
    js = PJ.to_word_s(txt, wd)
    jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
    jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                     bl_pure['unigram'])
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(txt)]
    gl = [tuple(tt[i:i + 3]) for i in range(len(tt) - 2)]
    return dict(ALL=jf['ALL'], G1=jf['G1'], G2=jf['G2'], G3=jf['G3'],
                G4=jf['G4'], full=jf['G4_hit3'], pure=jp['G4_hit3'],
                unk=R.unk_ratio(txt, tv),
                div=len(set(gl)) / max(1, len(gl)), g3=set(gl))


def summarize(rows, keys, boot, state, pool_s, long_hit3=0.4441):
    n = len(rows)
    out = dict(n=n)
    for k in keys:
        out[k] = round(float(np.mean([r[k] for r in rows])), 4)
    fv = np.array([r['full'] for r in rows], np.float64)
    rng = np.random.default_rng(20270101)
    bf = rng.choice(fv, (10000, n), replace=True).mean(1)
    out['full_ci'] = [round(float(np.percentile(bf, 2.5)), 4),
                      round(float(np.percentile(bf, 97.5)), 4)]
    union = set()
    for r in rows: union |= r['g3']
    out['union'] = len(union)
    terms = dict(ALL=min(1.0, sum(r['ALL'] for r in rows) / n),
                 full=min(1.0, fv.mean() / 0.7325),
                 long=min(1.0, long_hit3 / 0.5292),
                 div=min(1.0, out['div'] / DIV_BASE),
                 pure=min(1.0, out['pure'] / 0.04594771241830065),
                 boot=min(1.0, 14.0 / boot),
                 state=min(1.0, 5505544 / state))
    out['U'] = round(sum(W_U[k] * terms[k] for k in W_U), 4)
    return out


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
    pr = S.train_sym_rules(d['train_text'],
                           D.train_punct_rules(d['train_text']))
    seq = list(wd['train'])
    train4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))
    train5 = set(tuple(seq[i:i + 5]) for i in range(len(seq) - 4))
    print('[train ngram] 4={} 5={}'.format(len(train4), len(train5)), flush=True)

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

    # 每个候选补算训练流 4/5-gram 命中（只引用训练流）
    for (ptxt, sd), cands in pool.items():
        for c in cands:
            h4, h5 = ngram_hits(c['text'], wd, train4, train5)
            c['h4'], c['h5'] = h4, h5
    print('[h4/h5 annotated]', flush=True)

    # 选中串（修复后 token 序列），供 T1b 用
    selected = []
    for (ptxt, sd), cands in pool.items():
        scored = sorted(cands[:16], key=lambda c: -(
            c['f']['score3'] - (CFG['w_unk'] - .25) * c['f']['unk_ratio']
            + CFG['w_end'] * c['f']['ends'] - CFG['w_copy'] * c['f']['copy']
            + CFG['w_bi'] * c['f']['bi']))
        selected.append(dict(prompt=ptxt, seed=sd,
                             tokens=W.tokenize(rep(scored[0]['text'])['text'])))

    # ---------- T1b 分级贴附前沿 ----------
    print('\n=== T1b: confidence-thresholded symbol attachment ===', flush=True)
    t1rows = []
    base_rows = None
    for thr in (None, 0.0, 0.7, 0.8, 0.9, 0.95, 1.0):
        rows = []
        for s in selected:
            txt = detok_thresh(s['tokens'], pr['rules'], thr)
            j = judge(wd, eval3, held4, bl_full, bl_pure, sets, tv, txt)
            j['sym_attach'] = S.sym_metrics(txt, pr['rules'])['sym_attach']
            j['punct_attach'] = D.punct_metrics(txt, pr['rules'])['attach_consistency']
            j['retok'] = (W.tokenize(txt) == s['tokens'])
            rows.append(j)
        if thr is None: base_rows = rows
        agg = summarize(rows, ['ALL', 'full', 'pure', 'unk', 'div',
                               'sym_attach', 'punct_attach'],
                        boot, int(m.state_bytes), pool_s)
        agg['thr'] = 'punct13' if thr is None else thr
        agg['retok_rate'] = round(float(np.mean([r['retok'] for r in rows])), 4)
        bitex = all(x['ALL'] == y['ALL'] and x['G1'] == y['G1']
                    and x['G2'] == y['G2'] and x['G3'] == y['G3']
                    and x['G4'] == y['G4'] and x['full'] == y['full']
                    and x['pure'] == y['pure'] and x['unk'] == y['unk']
                    for x, y in zip(base_rows, rows))
        agg['bitexact_vs_punct13'] = bitex
        t1rows.append(agg)
        print('  thr={:8s} ALL={} full={:.4f} unk={:.4f} sym={:.4f} '
              'punct={:.4f} retok={:.3f} bitexact={}'.format(
                  str(agg['thr']), agg['ALL'], agg['full'], agg['unk'],
                  agg['sym_attach'], agg['punct_attach'],
                  agg['retok_rate'], bitex), flush=True)

    # ---------- T2 高阶命中重排 ----------
    print('\n=== T2: training-stream 4/5-gram rerank ===', flush=True)
    def pick(w4, w5):
        chosen = []
        for (ptxt, sd), cands in pool.items():
            scored = []
            for c in cands[:CFG['n_cands']]:
                f = c['f']
                sc = (f['score3']
                      - (CFG['w_unk'] - .25) * f['unk_ratio']
                      + CFG['w_end'] * f['ends']
                      - CFG['w_copy'] * f['copy']
                      + CFG['w_bi'] * f['bi']
                      + CFG['w_4'] * f['g4']
                      + CFG['w_len'] * f['length']
                      + w4 * c['h4'] + w5 * c['h5'])
                scored.append((sc, c))
            scored.sort(key=lambda x: -x[0])
            c = scored[0][1]
            txt = detok_thresh(W.tokenize(rep(c['text'])['text']),
                               pr['rules'], None)
            j = judge(wd, eval3, held4, bl_full, bl_pure, sets, tv, txt)
            j['h4'], j['h5'] = c['h4'], c['h5']
            chosen.append(j)
        return chosen

    grid = [(0.0, 0.0), (0.05, 0.0), (0.15, 0.0), (0.3, 0.0), (0.6, 0.0),
            (0.0, 0.05), (0.0, 0.15), (0.0, 0.3), (0.0, 0.6),
            (0.15, 0.15), (0.3, 0.3), (0.6, 0.6)]
    t2rows = []
    rows0 = None
    for w4, w5 in grid:
        rows = pick(w4, w5)
        if w4 == 0.0 and w5 == 0.0: rows0 = rows
        agg = summarize(rows, ['ALL', 'full', 'pure', 'unk', 'div',
                               'h4', 'h5'], boot, int(m.state_bytes), pool_s)
        agg['w4'], agg['w5'] = w4, w5
        agg['ALL_exact'] = round(sum(r['ALL'] for r in rows) / len(rows), 3)
        # 配对 bootstrap vs 基线
        d4 = np.array([r['h4'] for r in rows]) - np.array([r['h4'] for r in rows0])
        d5 = np.array([r['h5'] for r in rows]) - np.array([r['h5'] for r in rows0])
        rng = np.random.default_rng(20270101)
        b4 = rng.choice(d4, (10000, len(d4)), replace=True).mean(1)
        b5 = rng.choice(d5, (10000, len(d5)), replace=True).mean(1)
        agg['d_h4'], agg['d_h4_ci'] = round(float(d4.mean()), 4), [
            round(float(np.percentile(b4, 2.5)), 4),
            round(float(np.percentile(b4, 97.5)), 4)]
        agg['d_h5'], agg['d_h5_ci'] = round(float(d5.mean()), 4), [
            round(float(np.percentile(b5, 2.5)), 4),
            round(float(np.percentile(b5, 97.5)), 4)]
        t2rows.append(agg)
        print('  w4={:.2f} w5={:.2f} ALL={} full={:.4f} h4={:.4f}(d{:+.4f}) '
              'h5={:.4f}(d{:+.4f}) pure={:.4f} U={:.4f}'.format(
                  w4, w5, agg['ALL_exact'], agg['full'], agg['h4'],
                  agg['d_h4'], agg['h5'], agg['d_h5'], agg['pure'],
                  agg['U']), flush=True)

    base = t2rows[0]
    passing = [r for r in t2rows
               if r['ALL_exact'] >= base['ALL_exact']
               and r['full'] >= base['full'] - 0.01
               and (r['d_h4_ci'][0] > 0 or r['d_h5_ci'][0] > 0)]
    print('\n[passing configs]', [(r['w4'], r['w5']) for r in passing],
          flush=True)

    out = dict(mode='power14', cfg_rerank=CFG,
               setup=dict(boot_s=round(boot, 2), pool_wall_s=round(pool_s, 1),
                          state_model=int(m.state_bytes),
                          train4=len(train4), train5=len(train5),
                          baselines_full=bl_full, baselines_pure=bl_pure),
               sym_rules=pr, t1_threshold_rows=t1rows, t2_grid_rows=t2rows,
               t2_passing=[dict(w4=r['w4'], w5=r['w5']) for r in passing],
               reference=dict(round13=dict(ALL=1.0, full=0.5958,
                                           pure=0.0144, unk=0,
                                           punct_attach=1.0),
                              sym14=dict(ALL=0.969, sym_attach=1.0,
                                         bitexact=False)),
               note='T1b 分级贴附按训练流一致率阈值；T2 高阶命中只用训练流 '
                    '4/5-gram；判据一字未改；配对 bootstrap 10000 次')
    json.dump(out, open(os.path.join(EVID, 'power14.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] power14.json')
    return out


if __name__ == '__main__':
    main()
