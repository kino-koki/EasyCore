#!/usr/bin/env python3
"""第十五轮 T1：配对感知的引号排印（训练流统计驱动）+ 三档对照 + 逐位校验。

    python pair15.py
"""
import os
import sys
import json
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up14', '/data/workspace/power_up13',
           '/data/workspace/power_up12', '/data/workspace/power_up11',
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
import detok13 as D              # noqa: E402
import sym14 as S                # noqa: E402
import power14 as P              # noqa: E402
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


def train_quote_rules(txt):
    """只引用训练流：把引号按出现顺序配对，分别统计开/闭引号边界。"""
    pos = [i for i, c in enumerate(txt) if c == '"']
    pairs = [(pos[i], pos[i + 1]) for i in range(0, len(pos) - 1, 2)]
    c = Counter()
    for a, b in pairs:
        inner = txt[a + 1:b]
        if a > 0:
            c['open_prev_space' if txt[a - 1].isspace() else 'open_prev_non'] += 1
        if inner:
            c['open_next_space' if inner[0].isspace() else 'open_next_non'] += 1
            c['close_prev_space' if inner[-1].isspace() else 'close_prev_non'] += 1
        if b + 1 < len(txt):
            c['close_next_space' if txt[b + 1].isspace() else 'close_next_non'] += 1
    rules = dict(
        n_quotes=len(pos), n_pairs=len(pairs), isolated=len(pos) % 2,
        open_prev='space_before' if c['open_prev_space'] > c['open_prev_non'] else 'no_space_before',
        open_next='no_space_after' if c['open_next_non'] > c['open_next_space'] else 'space_after',
        close_prev='no_space_before' if c['close_prev_non'] > c['close_prev_space'] else 'space_before',
        close_next='space_after' if c['close_next_space'] > c['close_next_non'] else 'no_space_after')
    for k in ('open_prev', 'open_next', 'close_prev', 'close_next'):
        sp, no = c[k.replace('open_prev', 'open_prev_space').replace(
            'open_next', 'open_next_space').replace(
            'close_prev', 'close_prev_space').replace(
            'close_next', 'close_next_space')], None
        # 直接取计数
        key_sp = {'open_prev': 'open_prev_space', 'open_next': 'open_next_space',
                  'close_prev': 'close_prev_space', 'close_next': 'close_next_space'}[k]
        key_no = key_sp.replace('_space', '_non')
        # no_space_* 规则的一致率取 non 占比；space_* 规则取 space 占比
        rules[k + '_agree'] = round(c[key_no] / max(1, c[key_sp] + c[key_no]), 4) \
            if rules[k].startswith('no_') else \
            round(c[key_sp] / max(1, c[key_sp] + c[key_no]), 4)
        rules[k + '_counts'] = [c[key_sp], c[key_no]]
    state = 24 + 4 * 40
    return dict(rules=rules, state_bytes=int(state),
                note='训练流按出现顺序配对引号，分别统计开/闭边界；'
                     '纠正单符号多数投票把开/闭混在一起的错误；不引用评估集')


def detok_pair(tokens, rules, sym_rules, thr=0.7):
    """配对感知 detok：高置信符号贴附 + 引号按开/闭分别处理。

    决策集 drop[i] = 第 i 个 token 前是否不加空格。
    """
    qr = rules['rules']
    no_before, no_after = set(), set()
    for ch in D.CLOSE:
        if sym_rules['rules']['close:' + ch]['rule'] == 'no_space_before':
            no_before.add(ch)
    for ch in D.OPEN:
        if sym_rules['rules']['open:' + ch]['rule'] == 'no_space_after':
            no_after.add(ch)
    for ch in S.SYMS:
        r = sym_rules['rules']['sym:' + ch]
        if ch == '"':
            continue  # 引号单独处理
        if r['rule_before'] == 'no_space_before' and r['agree_before'] >= thr:
            no_before.add(ch)
        if r['rule_after'] == 'no_space_after' and r['agree_after'] >= thr:
            no_after.add(ch)
    # 引号位置（按 token 序列中的出现顺序）
    qidx = [i for i, t in enumerate(tokens) if t == '"']
    qrole = {}
    for k, i in enumerate(qidx):
        qrole[i] = 'open' if k % 2 == 0 else 'close'
    # 孤立末引号保守：前后留空格
    if len(qidx) % 2 == 1:
        qrole[qidx[-1]] = 'isolated'
    drop = set()
    for i, t in enumerate(tokens):
        if i == 0:
            continue
        if t in no_before:
            drop.add(i)
        if tokens[i - 1] in no_after:
            drop.add(i)
        # 引号规则覆盖默认
        if t == '"' and qrole.get(i) in ('open', 'close', 'isolated'):
            role = qrole[i]
            if role == 'open':
                if qr['open_prev'] == 'no_space_before': drop.add(i)
                else: drop.discard(i)
            elif role == 'close':
                if qr['close_prev'] == 'no_space_before': drop.add(i)
                else: drop.discard(i)
            else:
                drop.discard(i)
        # 前一个 token 是引号 → 决定当前 token 前的空格
        prev = tokens[i - 1]
        if prev == '"':
            role = qrole.get(i - 1)
            if role == 'open':
                if qr['open_next'] == 'no_space_after': drop.add(i)
                else: drop.discard(i)
            elif role == 'close':
                if qr['close_next'] == 'no_space_after': drop.add(i)
                else: drop.discard(i)
            else:
                drop.discard(i)
    out = ''
    for i, t in enumerate(tokens):
        if i == 0: out = t
        else: out += ('' if i in drop else ' ') + t
    return out


def quote_attach(text, rules):
    """引号边界与训练流配对规则的一致率（只引用训练流规则）。"""
    qr = rules['rules']
    toks = W.tokenize(text)
    qidx = [i for i, t in enumerate(toks) if t == '"']
    tot = err = 0
    for k, i in enumerate(qidx):
        role = 'open' if k % 2 == 0 else 'close'
        if len(qidx) % 2 == 1 and k == len(qidx) - 1:
            continue
        # 前边界：看文本中该引号前一个字符
        p = text.find('"')
        # 简化：用 token 序列的空格决策（与 detok 同源）
        # 直接检查展示串中第 k 个引号前是否有空格
        cnt = 0
        seen = -1
        for j, c in enumerate(text):
            if c == '"':
                cnt += 1
                if cnt == k + 1:
                    seen = j; break
        want = (qr['open_prev'] == 'no_space_before') if role == 'open' \
            else (qr['close_prev'] == 'no_space_before')
        has_space = seen > 0 and text[seen - 1].isspace()
        tot += 1
        if (not want and has_space) or (want and not has_space):
            err += 1
    return dict(n_quotes=len(qidx), n_checked=tot, n_errors=err,
                quote_attach=round(1 - err / max(1, tot), 4))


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
    sr = S.train_sym_rules(d['train_text'],
                           D.train_punct_rules(d['train_text']))
    qr = train_quote_rules(d['train_text'])
    print('[quote rules] state={}B'.format(qr['state_bytes']))
    for k, v in qr['rules'].items():
        print('  {}: {}'.format(k, v))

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

    modes = ('punct13', 'thr07', 'pair', 'full')
    results = {}
    base_rows = None
    for mode in modes:
        rows = []
        for s in selected:
            if mode == 'punct13':
                txt = D.detok(s['tokens'], sr['rules'], 'train')
            elif mode == 'thr07':
                txt = P.detok_thresh(s['tokens'], sr['rules'], 0.7)
            elif mode == 'pair':
                txt = detok_pair(s['tokens'], qr, sr, thr=0.7)
            else:
                txt = S.detok_sym(s['tokens'], sr['rules'], 'train')
            js = PJ.to_word_s(txt, wd)
            jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
            jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                             bl_pure['unigram'])
            rows.append(dict(ALL=jf['ALL'], G1=jf['G1'], G2=jf['G2'],
                             G3=jf['G3'], G4=jf['G4'],
                             full=jf['G4_hit3'], pure=jp['G4_hit3'],
                             unk=R.unk_ratio(txt, tv),
                             retok=(W.tokenize(txt) == s['tokens']),
                             punct=D.punct_metrics(txt, sr['rules'])['attach_consistency'],
                             sym=S.sym_metrics(txt, sr['rules'])['sym_attach'],
                             quote=quote_attach(txt, qr)['quote_attach'],
                             n_spaces=txt.count(' ')))
        if mode == 'thr07': base_rows = rows
        n = len(rows)
        agg = dict(mode=mode, n=n,
                   ALL=round(sum(r['ALL'] for r in rows) / n, 4),
                   g1=round(sum(r['G1'] for r in rows) / n, 4),
                   g4=round(sum(r['G4'] for r in rows) / n, 4),
                   full=round(float(np.mean([r['full'] for r in rows])), 4),
                   pure=round(float(np.mean([r['pure'] for r in rows])), 4),
                   unk=round(float(np.mean([r['unk'] for r in rows])), 4),
                   punct=round(float(np.mean([r['punct'] for r in rows])), 4),
                   sym=round(float(np.mean([r['sym'] for r in rows])), 4),
                   quote=round(float(np.mean([r['quote'] for r in rows])), 4),
                   spaces=round(float(np.mean([r['n_spaces'] for r in rows])), 2),
                   retok=round(float(np.mean([r['retok'] for r in rows])), 4))
        results[mode] = dict(agg=agg, rows=rows)
        print('  {:8s} ALL={} full={:.4f} unk={:.4f} punct={:.4f} '
              'sym={:.4f} quote={:.4f} retok={:.3f}'.format(
                  mode, agg['ALL'], agg['full'], agg['unk'], agg['punct'],
                  agg['sym'], agg['quote'], agg['retok']), flush=True)

    bitex = all(x['ALL'] == y['ALL'] and x['G1'] == y['G1']
                and x['G2'] == y['G2'] and x['G3'] == y['G3']
                and x['G4'] == y['G4'] and x['full'] == y['full']
                and x['pure'] == y['pure'] and x['unk'] == y['unk']
                for x, y in zip(base_rows, results['pair']['rows']))
    print('\n[bitexact frozen metric: pair vs thr07]', bitex, flush=True)

    samples = []
    for s in selected[:6]:
        samples.append(dict(prompt=s['prompt'],
                            thr07=P.detok_thresh(s['tokens'], sr['rules'], 0.7),
                            pair=detok_pair(s['tokens'], qr, sr, 0.7),
                            full=S.detok_sym(s['tokens'], sr['rules'], 'train')))
    print('\n[text samples]')
    for x in samples:
        print('  thr07:', x['thr07'])
        print('  pair :', x['pair'])

    out = dict(mode='pair15', quote_rules=qr, sym_rules=sr, cfg_rerank=R.CFG,
               setup=dict(boot_s=round(boot, 2), pool_wall_s=round(pool_s, 1),
                          state_model=int(m.state_bytes)),
               results={k: v['agg'] for k, v in results.items()},
               bitexact_pair_vs_thr07=bitex, text_samples=samples,
               reference_round14=dict(thr07=dict(ALL=1.0, full=0.5958,
                                                 sym=0.7033, bitexact=True),
                                      full=dict(ALL=0.9688, sym=1.0,
                                                bitexact=False)),
               note='引号规则只由训练流配对统计给出；判据一字未改；'
                    '引号配对不做开闭语义匹配，只按顺序奇偶；'
                    '孤立末引号保守前后留空格')
    json.dump(out, open(os.path.join(EVID, 'pair15.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] pair15.json')
    return out


if __name__ == '__main__':
    main()
