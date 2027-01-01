#!/usr/bin/env python3
"""第十三轮 T2：replay 口径正式裁决（4 seed × 8 轮 = 32 组同尺子）。

    python replay13.py
"""
import os
import sys
import json
import time
import copy
import resource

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

import ready_final as RF         # noqa: E402
import detok13 as D             # noqa: E402
import repair12 as R            # noqa: E402
import data_axis as DA          # noqa: E402
import power_judge2 as PJ       # noqa: E402
import talk as T                # noqa: E402
import speak_words as W         # noqa: E402

EVID = os.path.join(HERE, 'evidence')
SEEDS = [51000 + sd * 997 for sd in range(4)]


def chat_rows(r, wd, eval3, held4, bl, tv, pr, sd):
    rr = copy.deepcopy(r)
    ch = rr.chat(seed_base=SEEDS[sd])
    out = []
    for x in ch:
        js = PJ.to_word_s(x['text'], wd)
        j = T.judge_one(wd, js, eval3, held4, bl['unigram'])
        toks = W.tokenize(x['text'])
        shown = D.detok(toks, pr['rules'], 'train')
        out.append(dict(seed=sd, round=x['round'], text=x['text'],
                        shown=shown, latency_ms=x['latency_ms'],
                        ALL=j['ALL'], G1=j['G1'], G2=j['G2'],
                        G3=j['G3'], G4=j['G4'], hit3=j['G4_hit3'],
                        unk=R.unk_ratio(x['text'], tv),
                        attach=D.punct_metrics(shown, pr['rules'])['attach_consistency'],
                        state_bytes=int(rr.m.state_bytes)))
    return out


def summarize(rows):
    n = len(rows)
    return dict(n=n,
                ALL=round(sum(x['ALL'] for x in rows) / n, 3),
                g1=round(sum(x['G1'] for x in rows) / n, 3),
                g2=round(sum(x['G2'] for x in rows) / n, 3),
                g3=round(sum(x['G3'] for x in rows) / n, 3),
                g4=round(sum(x['G4'] for x in rows) / n, 3),
                mean_hit3=round(float(np.mean([x['hit3'] for x in rows])), 4),
                mean_unk=round(float(np.mean([x['unk'] for x in rows])), 4),
                unk_zero_rate=round(float(np.mean([x['unk'] == 0 for x in rows])), 3),
                mean_attach=round(float(np.mean([x['attach'] for x in rows])), 4),
                mean_latency_ms=round(float(np.mean(
                    [x['latency_ms'] for x in rows])), 1),
                state_constant=len(set(x['state_bytes'] for x in rows)) == 1,
                state_bytes=rows[0]['state_bytes'])


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    tv = R.train_vocab(d)
    pr = D.train_punct_rules(d['train_text'])
    print('[replay verdict] 4 seeds x 8 rounds = 32 groups', flush=True)

    all_rows = {}
    for mode in ('original', 'repaired'):
        t0 = time.time()
        r = RF.ReadyFinal(verbose=False, replay=mode)
        boot = time.time() - t0
        rows = []
        for sd in range(4):
            rows += chat_rows(r, wd, eval3, held4, bl, tv, pr, sd)
            print('  {} seed {} done ({:.1f}s)'.format(
                mode, sd, time.time() - t0), flush=True)
        all_rows[mode] = rows
        s = summarize(rows)
        s['boot_s'] = round(boot, 2)
        all_rows[mode + '_summary'] = s
        print('  [{}] ALL={} hit3={:.4f} unk0={:.3f} lat={:.1f}ms '
              'state_const={}'.format(
                  mode, s['ALL'], s['mean_hit3'], s['unk_zero_rate'],
                  s['mean_latency_ms'], s['state_constant']), flush=True)

    a = all_rows['original']; b = all_rows['repaired']
    da = np.array([x['hit3'] for x in a], np.float64)
    db = np.array([x['hit3'] for x in b], np.float64)
    diff = db - da
    rng = np.random.default_rng(20270101)
    bs = rng.choice(diff, (10000, len(diff)), replace=True).mean(1)
    ci = [round(float(np.percentile(bs, 2.5)), 4),
          round(float(np.percentile(bs, 97.5)), 4)]
    pos = int((diff > 0).sum()); neg = int((diff < 0).sum())
    nz = pos + neg
    # 双侧符号检验（正态近似，仅作辅助）
    from math import erf, sqrt
    p_sign = 1.0 if nz == 0 else max(1e-12,
                                     (1 - erf(abs(pos - nz / 2) /
                                              sqrt(nz / 4))) if nz > 0 else 1.0)
    la = np.array([x['latency_ms'] for x in a]); lb = np.array([x['latency_ms'] for x in b])
    ldiff = lb - la
    lbs = rng.choice(ldiff, (10000, len(ldiff)), replace=True).mean(1)
    lci = [round(float(np.percentile(lbs, 2.5)), 1),
           round(float(np.percentile(lbs, 97.5)), 1)]
    stat = dict(n_pairs=len(diff),
                mean_diff_hit3=round(float(diff.mean()), 4),
                ci95_hit3=ci, sign_pos=pos, sign_neg=neg, sign_tie=len(diff) - nz,
                p_sign_approx=round(p_sign, 6),
                mean_diff_latency_ms=round(float(ldiff.mean()), 1),
                ci95_latency=lci,
                note='配对 bootstrap 10000 次 + 符号检验；'
                     '4 seed 从同一初始状态 deepcopy 出发，独立干净')
    print('\n[paired stats]', stat, flush=True)

    # 判定（按 FREEZE13）
    sa, sb = all_rows['original_summary'], all_rows['repaired_summary']
    go = bool(sb['ALL'] >= sa['ALL'] and sb['unk_zero_rate'] >= sa['unk_zero_rate']
              and sb['state_constant'] and ci[0] > 0)
    print('[go for repaired as optional new session regime?]', go, flush=True)

    # 逐 seed 稳健性
    per_seed = []
    for sd in range(4):
        x = [r for r in a if r['seed'] == sd]
        y = [r for r in b if r['seed'] == sd]
        per_seed.append(dict(seed=sd,
                             hit3_original=round(float(np.mean(
                                 [q['hit3'] for q in x])), 4),
                             hit3_repaired=round(float(np.mean(
                                 [q['hit3'] for q in y])), 4),
                             lat_original=round(float(np.mean(
                                 [q['latency_ms'] for q in x])), 1),
                             lat_repaired=round(float(np.mean(
                                 [q['latency_ms'] for q in y])), 1)))
    print('\n[per seed]')
    for x in per_seed:
        print('  ', x)

    out = dict(mode='replay13', seeds=SEEDS,
               setup=dict(prompts=len(RF.CHAT_PROMPTS), n_rounds=8),
               summaries=dict(original=sa, repaired=sb),
               paired=stat, go_repaired_optional=go, per_seed=per_seed,
               rows_original=a, rows_repaired=b,
               peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               note='repaired 改变状态回放串、与第九轮不再逐位等价；'
                    '即便 go 也只作可选会话口径，不改冻结主入口默认；'
                    '排印 detok 只作用于展示串；主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'replay13.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] replay13.json')
    return out


if __name__ == '__main__':
    main()
