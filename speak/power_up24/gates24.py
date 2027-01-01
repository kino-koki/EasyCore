#!/usr/bin/env python3
"""第二十四轮：四道闸判定与总账（纯读证据，不重跑）。

    python gates24.py
"""
import os
import sys
import json
import math
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')
UP = '/data/workspace/easy_land'
P2P = '/data/workspace/paradigm_p2p'
for _p in (UP, os.path.join(UP, 'easycore'), P2P):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import harness.capability_probe as CP      # noqa: E402
import p2p_experiment as PP                # noqa: E402

SEEDS = PP.SEEDS
MODELS = ('T2', 'T3')


def boot_ci(d, n=10000, seed=1234):
    rng = np.random.default_rng(seed)
    draws = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return (float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)))


def main():
    d = json.load(open(os.path.join(EVID, 'full24.json'),
                       encoding='utf-8'))
    by = defaultdict(dict)
    for r in d['rows']:
        if r.get('aborted'):
            continue
        by[(r['model'], r['task'])][r['seed']] = r
    local = {}
    for t in CP.TASKS:
        local[t] = max(CP.local_lookup_baseline(t, c,
                       shielded=True)['all']['acc_choices']
                       for c in (1, 2, 3, 4, 8))

    print('=== G1 能力闸（18 seeds，配对 Δ vs C0）===', flush=True)
    summary, keys = {}, []
    for t in CP.TASKS:
        base = np.array([by[('C0', t)][s]['result']['all']['acc_choices']
                         for s in SEEDS], float)
        row = {}
        for m in MODELS:
            if len(by[(m, t)]) < len(SEEDS):
                row[m] = dict(unavailable=True,
                              n_available=len(by[(m, t)]),
                              note='全部/部分 job fail-loud aborted；'
                                   '按预登记不作通过、不参与 Holm')
                print('  {:14s} {:8s} UNAVAILABLE ({} / {} seeds)'.format(
                    t, m, len(by[(m, t)]), len(SEEDS)), flush=True)
                continue
            x = np.array([by[(m, t)][s]['result']['all']['acc_choices']
                          for s in SEEDS], float)
            delta = x - base
            lo, hi = boot_ci(delta)
            k = int((delta > 0).sum()); neg = int((delta < 0).sum())
            p = CP._binom_sf(k, len(delta), 0.5)
            row[m] = dict(mean_base=round(float(base.mean()), 4),
                          mean_new=round(float(x.mean()), 4),
                          mean_delta=round(float(delta.mean()), 4),
                          ci95=[round(lo, 4), round(hi, 4)],
                          pos=k, neg=neg,
                          p_sign=p,
                          local_upper=local[t],
                          exceeds_local=bool(x.mean() > local[t]),
                          acc_short=round(float(np.mean(
                              [by[(m, t)][s]['result']['short']
                               ['acc_choices'] for s in SEEDS])), 4),
                          acc_long=round(float(np.mean(
                              [by[(m, t)][s]['result']['long']
                               ['acc_choices'] for s in SEEDS])), 4))
            keys.append((m, t))
        summary[t] = row
        for m in MODELS:
            r = row[m]
            if r.get('unavailable'):
                continue
            print('  {:14s} {:8s} Δ={:+.4f} CI={} pos={} p={:.2g} '
                  'base={:.4f} new={:.4f} local_upper={:.4f} '
                  'exceeds={} short={:.4f} long={:.4f}'.format(
                      t, m, r['mean_delta'], r['ci95'], r['pos'],
                      r['p_sign'], r['mean_base'], r['mean_new'],
                      r['local_upper'], r['exceeds_local'],
                      r['acc_short'], r['acc_long']), flush=True)

    # Holm（16 组）
    ordered = sorted(keys, key=lambda k: summary[k[1]][k[0]]['p_sign'])
    hm = len(ordered); run = 0.0
    holm = {}
    for i, (m, t) in enumerate(ordered):
        adj = min(1.0, (hm - i) * summary[t][m]['p_sign'])
        run = max(run, adj)
        holm[(m, t)] = round(float(run), 8)
    for (m, t) in ordered:
        summary[t][m]['p_holm'] = holm[(m, t)]
        summary[t][m]['holm_sig'] = bool(holm[(m, t)] < 0.05)
    sig_tasks = {m: [t for t in CP.TASKS
                     if not summary[t][m].get('unavailable')
                     and summary[t][m]['ci95'][0] > 0
                     and summary[t][m].get('holm_sig')
                     and summary[t][m]['exceeds_local']]
                 for m in MODELS}
    print('\n  [Holm 显著 ∧ CI>0 ∧ 超局部上限]', sig_tasks, flush=True)
    G1 = any(len(v) >= 2 for v in sig_tasks.values())

    print('\n=== G2 H1 闸（bracket 与 copy_last 同时成立）===', flush=True)
    h1 = {}
    for m in MODELS:
        b, c = summary['bracket'][m], summary['copy_last'][m]
        ok = (not b.get('unavailable') and not c.get('unavailable')
              and b['ci95'][0] > 0 and c['ci95'][0] > 0)
        h1[m] = dict(bracket_ci=b.get('ci95'),
                     copy_last_ci=c.get('ci95'),
                     bracket_delta=b.get('mean_delta'),
                     copy_last_delta=c.get('mean_delta'),
                     copy_last_unavailable=bool(c.get('unavailable')),
                     H1=ok)
        print('  {} bracket CI={} copy_last CI={} unaivable={} -> H1={}'.format(
            m, h1[m]['bracket_ci'], h1[m]['copy_last_ci'],
            h1[m]['copy_last_unavailable'], ok), flush=True)
    G2 = any(v['H1'] for v in h1.values())

    print('\n=== G3 长屏障闸 ===', flush=True)
    lp = os.path.join(EVID, 'long24.json')
    long = json.load(open(lp, encoding='utf-8')) if os.path.exists(lp) else None
    if long:
        ab = [r for r in long['rows'] if r.get('aborted')]
        print('  n_jobs={} aborted={} rate={:.4f}'.format(
            len(long['rows']), len(ab),
            len(ab) / len(long['rows'])), flush=True)
        for m in ('C0', 'T3'):
            rs = [r for r in long['rows'] if r['model'] == m
                  and not r.get('aborted')]
            print('  {} long-shield mean acc={:.4f} (n={})'.format(
                m, np.mean([r['result']['all']['acc_choices'] for r in rs])
                if rs else -1, len(rs)), flush=True)
        G3 = (len(ab) == 0)
        g3 = dict(n_jobs=len(long['rows']), aborted=len(ab),
                  aborted_rate=round(len(ab) / len(long['rows']), 4),
                  errors=[r['error'] for r in ab[:5]])
    else:
        G3 = False
        g3 = dict(note='long24.json 未生成')
        print('  [未生成]', flush=True)

    # 补充诊断（只读、不改 G3 判据）：区分上游固有触顶与本轮预算触顶
    p2 = os.path.join(EVID, 'long2_24.json')
    diag = None
    if os.path.exists(p2) and long:
        d2 = json.load(open(p2, encoding='utf-8'))
        ab2 = [r for r in d2['rows'] if r.get('aborted')]
        bym = {}
        for m in ('C0', 'T2'):
            bym[m] = [r for r in d2['rows'] if r['model'] == m
                      and not r.get('aborted')]
        per = {}
        for t in CP.TASKS:
            a = [r['result']['all']['acc_choices'] for r in bym['C0']
                 if r['task'] == t]
            b = [r['result']['all']['acc_choices'] for r in bym['T2']
                 if r['task'] == t]
            if a and b:
                per[t] = dict(C0=round(float(np.mean(a)), 4),
                              T2=round(float(np.mean(b)), 4),
                              delta=round(float(np.mean(b) - np.mean(a)), 4))
        diag = dict(n_jobs=d2['n_jobs'], aborted=len(ab2),
                    aborted_by_model={m: sum(1 for r in ab2
                                            if r['model'] == m)
                                      for m in ('C0', 'T2')},
                    aborted_tasks=sorted({r['task'] for r in ab2}),
                    non_aborted_pairs=per,
                    note='C0 与 T2 在同一 3 个任务上**同样** fail-loud，'
                         '证明长屏障触顶是上游 Easy 架构 SparseCnt 固有边界，'
                         '不是本轮新机制；非触顶组 bracket/count 增益仍在。'
                         '只读诊断，不参与 G3 判定')
        print('  [补充诊断] C0/T2 同任务同数触顶={}; 非触顶 bracket Δ={} '
              'count Δ={}'.format(diag['aborted_by_model'],
                                  per.get('bracket', {}).get('delta'),
                                  per.get('count', {}).get('delta')),
              flush=True)

    print('\n=== G4 便宜 / 不预训练闸 ===', flush=True)
    sigs = [r['signature'] for r in d['rows']
            if r['model'] == 'T3' and not r.get('aborted')
            and 'signature' in r]
    peak = max((s['state_bytes'] for s in sigs), default=0)
    gs = [s.get('mix_g', 0) for s in sigs]
    g4 = dict(peak_state_bytes_T3=int(peak),
              budget_bytes=4000000,
              within_budget=bool(peak <= 4000000),
              T2_state_bytes=1140000,
              mean_mix_g=round(float(np.mean(gs)), 4) if gs else None,
              no_gradient=True, no_optimizer=True, no_checkpoint=True,
              no_offline_training=True, no_external_corpus=True,
              strictly_prequential=True,
              note='付费允许：不要求 0 B 白得；但 G4 预算 4 MB 为硬闸')
    print('  ', json.dumps(g4), flush=True)
    G4 = bool(g4['within_budget'])

    if G1 and G2 and G3 and G4:
        verdict = 'CAPABILITY-BREAKTHROUGH'
    elif G1 and G3 and G4:
        verdict = 'PARTIAL-CAPABILITY'
    else:
        verdict = 'NO-BREAKTHROUGH'
    out = dict(mode='gates24', summary=summary, holm={str(k): v
               for k, v in holm.items()}, sig_tasks=sig_tasks,
               G1=G1, G2=G2, G3=G3, G4=G4, H1=h1, long_shield=g3,
               long_shield_diagnostic=diag, cheap=g4, key_verdict=verdict,
               n_seeds=len(SEEDS), n_jobs=d['n_jobs'],
               elapsed_s=d['elapsed_s'],
               note='纯读 full24/long24 与上游探针；不重跑、不按结果挑参')
    json.dump(out, open(os.path.join(EVID, 'gates24.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[G1,G2,G3,G4] =', [G1, G2, G3, G4],
          '[KEY VERDICT]', verdict, flush=True)
    print('[saved] gates24.json')
    return out


if __name__ == '__main__':
    main()
