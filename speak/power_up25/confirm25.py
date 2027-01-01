#!/usr/bin/env python3
"""第二十五轮：18-seed 确认分析（纯读，不重跑）。

6-seed Holm 功效不足（24 组校正下符号检验最小 p=0.375），
故用 r24 同口径 18 seeds 复核 B415，并给 B415−B231、B599−B231
的配对差与 CI。评估集单向、不按结果挑参。

    python confirm25.py
"""
import os
import sys
import json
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


def ci(d, n=10000, seed=1234):
    rng = np.random.default_rng(seed)
    b = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return [round(float(np.percentile(b, 2.5)), 4),
            round(float(np.percentile(b, 97.5)), 4)]


def collect(path):
    d = json.load(open(path, encoding='utf-8'))
    by = defaultdict(dict)
    for r in d['rows']:
        if not r.get('aborted'):
            by[(r['model'], r['task'])][r['seed']] = \
                r['result']['all']['acc_choices']
    return d, by


def main():
    d, by = collect(os.path.join(EVID, 'confirm25.json'))
    r24 = json.load(open('/data/workspace/power_up24/evidence/full24.json',
                         encoding='utf-8'))
    t2 = defaultdict(dict)
    for r in r24['rows']:
        if r['model'] == 'T2' and r['shield'] == 'short' \
                and not r.get('aborted'):
            t2[r['task']][r['seed']] = r['result']['all']['acc_choices']
    c0 = defaultdict(dict)
    for r in r24['rows']:
        if r['model'] == 'C0' and r['shield'] == 'short' \
                and not r.get('aborted'):
            c0[r['task']][r['seed']] = r['result']['all']['acc_choices']

    local = {t: max(CP.local_lookup_baseline(t, c,
             shielded=True)['all']['acc_choices']
             for c in (1, 2, 3, 4, 8)) for t in CP.TASKS}
    print('=== 18-seed 确认：B415 vs C0（{} jobs, {}s）==='.format(
        d['n_jobs'], d['elapsed_s']), flush=True)
    rows, keys = {}, []
    for t in CP.TASKS:
        base = np.array([by[('C0', t)][s] for s in SEEDS], float)
        x = np.array([by[('B415', t)][s] for s in SEEDS], float)
        delta = x - base
        k = int((delta > 0).sum())
        p = CP._binom_sf(k, len(delta), 0.5)
        r = dict(mean_base=round(float(base.mean()), 4),
                 mean_new=round(float(x.mean()), 4),
                 mean_delta=round(float(delta.mean()), 4),
                 ci95=ci(delta), pos=k, p_sign=p,
                 local_upper=local[t],
                 exceeds_local=bool(x.mean() > local[t]))
        rows[t] = r; keys.append(t)
        print('  {:14s} Δ={:+.4f} CI={} pos={}/18 p={:.2g} new={:.4f} '
              'local={:.4f} exceed={}'.format(
                  t, r['mean_delta'], r['ci95'], k, p, r['mean_new'],
                  r['local_upper'], r['exceeds_local']), flush=True)
    ordered = sorted(keys, key=lambda t: rows[t]['p_sign'])
    hm = len(ordered); run = 0.0
    for i, t in enumerate(ordered):
        run = max(run, min(1.0, (hm - i) * rows[t]['p_sign']))
        rows[t]['p_holm'] = round(float(run), 8)
        rows[t]['holm_sig'] = bool(rows[t]['p_holm'] < 0.05)
    sig = [t for t in CP.TASKS if rows[t]['ci95'][0] > 0
           and rows[t]['holm_sig'] and rows[t]['exceeds_local']]
    print('  [Holm ∧ CI>0 ∧ 超局部上限]', sig, flush=True)

    print('\n=== B415 − B231（同 seed 配对，18 seeds）===', flush=True)
    diff = {}
    for t in CP.TASKS:
        a = np.array([by[('B415', t)][s] for s in SEEDS], float)
        b = np.array([t2[t][s] for s in SEEDS], float)
        dd = a - b
        diff[t] = dict(B231=round(float(b.mean()), 4),
                       B415=round(float(a.mean()), 4),
                       delta=round(float(dd.mean()), 4),
                       ci95=ci(dd),
                       pos=int((dd > 0).sum()))
        print('  {:14s} {:8.4f}→{:8.4f} Δ={:+.4f} CI={} pos={}/18'.format(
            t, diff[t]['B231'], diff[t]['B415'], diff[t]['delta'],
            diff[t]['ci95'], diff[t]['pos']), flush=True)

    print('\n=== B599 − B231 拐点全量（18 seeds × 3 tasks）===', flush=True)
    ep = os.path.join(EVID, 'edge1825.json')
    edge = None
    if os.path.exists(ep):
        e, eb = collect(ep)
        ed = {}
        for t in e['tasks']:
            a = np.array([eb[('B599', t)][s] for s in SEEDS], float)
            b = np.array([eb[('B231', t)][s] for s in SEEDS], float)
            dd = a - b
            ed[t] = dict(B231=round(float(b.mean()), 4),
                         B599=round(float(a.mean()), 4),
                         delta=round(float(dd.mean()), 4),
                         ci95=ci(dd), pos=int((dd > 0).sum()))
            print('  {:14s} {:8.4f}→{:8.4f} Δ={:+.4f} CI={} pos={}/18'.format(
                t, ed[t]['B231'], ed[t]['B599'], ed[t]['delta'],
                ed[t]['ci95'], ed[t]['pos']), flush=True)
        edge = dict(n_jobs=e['n_jobs'], elapsed_s=e['elapsed_s'],
                    comparison=ed,
                    aborted=sum(1 for r in e['rows'] if r.get('aborted')))

    out = dict(mode='confirm25', n_seeds=len(SEEDS),
               confirm_jobs=d['n_jobs'], confirm_elapsed_s=d['elapsed_s'],
               B415_vs_C0=rows, sig_tasks=sig,
               B415_minus_B231=diff, B599_edge=edge,
               note='纯读 confirm25/edge1825 与 r24 full24；'
                    '18-seed 同口径复核，不重跑、不按结果挑参')
    json.dump(out, open(os.path.join(EVID, 'confirm_analysis25.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] confirm_analysis25.json', flush=True)
    return out


if __name__ == '__main__':
    main()
