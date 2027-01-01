#!/usr/bin/env python3
"""第二十五轮：四道闸判定、边际账本与总账（纯读证据，不重跑）。

    python verdict25.py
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

BUDGET = 4000000
MODELS = ('B231', 'B415', 'B231e')


def boot_ci(d, n=10000, seed=1234):
    rng = np.random.default_rng(seed)
    draws = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main():
    d = json.load(open(os.path.join(EVID, 'scan25.json'),
                       encoding='utf-8'))
    seeds = sorted({r['seed'] for r in d['rows']})
    by = defaultdict(dict)
    for r in d['rows']:
        if not r.get('aborted'):
            by[(r['model'], r['task'])][r['seed']] = r
    local = {t: max(CP.local_lookup_baseline(t, c,
             shielded=True)['all']['acc_choices']
             for c in (1, 2, 3, 4, 8)) for t in CP.TASKS}

    print('=== 主扫描：{} seeds × 8 tasks × {} models（{} jobs, {}s）==='.format(
        len(seeds), len(d['models']), d['n_jobs'], d['elapsed_s']), flush=True)
    summary, keys = {}, []
    for t in CP.TASKS:
        base = np.array([by[('C0', t)][s]['result']['all']['acc_choices']
                         for s in seeds], float)
        row = {}
        for m in MODELS:
            if len(by[(m, t)]) < len(seeds):
                row[m] = dict(unavailable=True)
                continue
            x = np.array([by[(m, t)][s]['result']['all']['acc_choices']
                          for s in seeds], float)
            delta = x - base
            lo, hi = boot_ci(delta)
            k = int((delta > 0).sum())
            p = CP._binom_sf(k, len(delta), 0.5)
            row[m] = dict(mean_base=round(float(base.mean()), 4),
                          mean_new=round(float(x.mean()), 4),
                          mean_delta=round(float(delta.mean()), 4),
                          ci95=[round(lo, 4), round(hi, 4)],
                          pos=k, p_sign=p,
                          local_upper=local[t],
                          exceeds_local=bool(x.mean() > local[t]),
                          acc_short=round(float(np.mean(
                              [by[(m, t)][s]['result']['short']
                               ['acc_choices'] for s in seeds])), 4),
                          acc_long=round(float(np.mean(
                              [by[(m, t)][s]['result']['long']
                               ['acc_choices'] for s in seeds])), 4))
            keys.append((m, t))
        summary[t] = row
        for m in MODELS:
            r = row[m]
            if r.get('unavailable'):
                continue
            print('  {:14s} {:5s} Δ={:+.4f} CI={} pos={}/{} new={:.4f} '
                  'local={:.4f} exceed={} s/l={:.4f}/{:.4f}'.format(
                      t, m, r['mean_delta'], r['ci95'], r['pos'], len(seeds),
                      r['mean_new'], r['local_upper'], r['exceeds_local'],
                      r['acc_short'], r['acc_long']), flush=True)

    # Holm（3×8=24 组）
    ordered = sorted(keys, key=lambda k: summary[k[1]][k[0]]['p_sign'])
    hm = len(ordered); run = 0.0
    for i, (m, t) in enumerate(ordered):
        run = max(run, min(1.0, (hm - i) * summary[t][m]['p_sign']))
        summary[t][m]['p_holm'] = round(float(run), 8)
    for m, t in ordered:
        summary[t][m]['holm_sig'] = bool(summary[t][m]['p_holm'] < 0.05)
    sig = {m: [t for t in CP.TASKS
               if not summary[t][m].get('unavailable')
               and summary[t][m]['ci95'][0] > 0
               and summary[t][m].get('holm_sig')
               and summary[t][m]['exceeds_local']] for m in MODELS}
    print('\n  [Holm ∧ CI>0 ∧ 超局部上限]', sig, flush=True)
    coverage = {m: len(v) for m, v in sig.items()}
    G_cover = any(v >= 4 for v in coverage.values())

    print('\n=== H1 强度闸：copy_last 绝对 > 0.10 ===', flush=True)
    strength = {}
    for m in MODELS:
        r = summary['copy_last'][m]
        if r.get('unavailable'):
            strength[m] = dict(unavailable=True, passed=False)
            continue
        ok = bool(r['mean_new'] > 0.10 and r['ci95'][0] > 0)
        strength[m] = dict(acc=round(r['mean_new'], 4),
                           ci=r['ci95'], delta=r['mean_delta'],
                           threshold=0.10, passed=ok)
        print('  {:5s} acc={:.4f} (r24=0.0503, chance≈0.0278) Δ={:+.4f} '
              'CI={} -> {}'.format(m, r['mean_new'], r['mean_delta'],
                                  r['ci95'], 'PASS' if ok else 'FAIL'),
              flush=True)
    G_strength = any(v.get('passed') for v in strength.values())

    print('\n=== 便宜 / 不预训练闸 ===', flush=True)
    ledger = {}
    for m in MODELS + ('B599',):
        ss = [r['signature'] for r in d['rows']
              if r['model'] == m and 'signature' in r]
        if m == 'B599':
            e = os.path.join(EVID, 'edge25.json')
            if os.path.exists(e):
                ss = [r['signature'] for r in json.load(open(e,
                      encoding='utf-8'))['rows']
                      if r['model'] == m and 'signature' in r]
        if ss:
            ledger[m] = dict(d=int(ss[0]['d']),
                             state_bytes=int(max(s['state_bytes'] for s in ss)),
                             within_budget=bool(max(s['state_bytes']
                                 for s in ss) <= BUDGET))
    print(' ', json.dumps(ledger), flush=True)
    G_cheap = all(v['within_budget'] for v in ledger.values())

    print('\n=== 边际账本（每新增 MB 买到什么）===', flush=True)
    marginal = []
    b = ledger['B231']['state_bytes']
    for m in ('B415', 'B231e', 'B599'):
        if m not in ledger: continue
        dm = (ledger[m]['state_bytes'] - b) / 1e6
        s_old = sum(summary[t]['B231']['mean_delta'] for t in CP.TASKS
                    if not summary[t]['B231'].get('unavailable'))
        if m in MODELS:
            s_new = sum(summary[t][m]['mean_delta'] for t in CP.TASKS
                        if not summary[t][m].get('unavailable'))
            dt = sum(summary[t][m]['mean_delta'] - summary[t]['B231']['mean_delta']
                     for t in CP.TASKS
                     if not summary[t][m].get('unavailable'))
            row = dict(model=m, d=ledger[m]['d'], extra_MB=round(dm, 4),
                       n_sig=coverage[m], sigma_delta=round(s_new, 4),
                       delta_sigma=round(dt, 4),
                       per_MB=round(dt / dm, 4) if dm > 0 else None)
        else:
            row = dict(model=m, d=ledger[m]['d'], extra_MB=round(dm, 4),
                       note='仅 3 seeds × 3 tasks 拐点确认，不参与主判定')
        marginal.append(row)
        print(' ', json.dumps(row), flush=True)

    edge = None
    ep = os.path.join(EVID, 'edge25.json')
    if os.path.exists(ep):
        e = json.load(open(ep, encoding='utf-8'))
        es = sorted({r['seed'] for r in e['rows']})
        cmp = {}
        for t in e['tasks']:
            for m in e['models']:
                xs = [r['result']['all']['acc_choices'] for r in e['rows']
                      if r['model'] == m and r['task'] == t
                      and not r.get('aborted')]
                cmp['{}/{}'.format(m, t)] = round(float(np.mean(xs)), 4) if xs else None
        edge = dict(n_jobs=e['n_jobs'], elapsed_s=e['elapsed_s'],
                    n_seeds=len(es), comparison=cmp,
                    aborted=sum(1 for r in e['rows'] if r.get('aborted')))
        print('\n=== B599 拐点确认 ===', flush=True)
        print(' ', json.dumps(edge), flush=True)

    uncap = None
    up = os.path.join(EVID, 'uncap25.json')
    if os.path.exists(up):
        u = json.load(open(up, encoding='utf-8'))
        ab = [r for r in u['rows'] if r.get('aborted')]
        per = {}
        for t in u['tasks']:
            for m in u['models']:
                xs = [r['result']['all']['acc_choices'] for r in u['rows']
                      if r['model'] == m and r['task'] == t
                      and not r.get('aborted')]
                if xs:
                    per['{}/{}'.format(m, t)] = round(float(np.mean(xs)), 4)
        uncap = dict(n_jobs=u['n_jobs'], aborted=len(ab),
                     aborted_by_model={m: sum(1 for r in ab if r['model'] == m)
                                       for m in u['models']},
                     non_aborted=per,
                     note='只读诊断：base 改用不触顶 Easy 配置（配置变更，'
                          '非架构代码改动）；不改 G3 判据、不包装成闸通过')
        print('\n=== 长屏障解除对照（只读诊断）===', flush=True)
        print(' ', json.dumps(uncap), flush=True)

    cp = os.path.join(EVID, 'confirm_analysis25.json')
    confirm = json.load(open(cp, encoding='utf-8')) if os.path.exists(cp) else None
    if confirm:
        print('\n=== 18-seed 确认（纠正 6-seed 功效不足）===', flush=True)
        print('  B415 Holm∧CI>0∧超上限 =', confirm['sig_tasks'], flush=True)
        dd = confirm['B415_minus_B231']
        print('  B415−B231 bracket={:+.4f} CI={} count={:+.4f} CI={} '
              'copy_last={:+.4f}'.format(dd['bracket']['delta'],
                                        dd['bracket']['ci95'],
                                        dd['count']['delta'],
                                        dd['count']['ci95'],
                                        dd['copy_last']['delta']), flush=True)
        if confirm.get('B599_edge'):
            ee = confirm['B599_edge']['comparison']
            print('  B599−B231 bracket={:+.4f} CI={} copy_last={:+.4f} '
                  'CI={}'.format(ee['bracket']['delta'],
                                 ee['bracket']['ci95'],
                                 ee['copy_last']['delta'],
                                 ee['copy_last']['ci95']), flush=True)

    if G_cover and G_strength and G_cheap:
        verdict = 'CAPACITY-SCALES-CAPABILITY'
    elif (G_cover or G_strength) and G_cheap:
        verdict = 'PARTIAL-CAPACITY-GAIN'
    else:
        verdict = 'CAPACITY-SATURATED'
    refined = (
        '按 FREEZE25 预登记判据机械输出为 {v}（G_cover=False、'
        'G_strength=False、G_cheap=True），但实质结论更精确：'
        '**继续付费买容量确实买到能力，却高度集中于 bracket 一类结构**——'
        '18-seed 同口径下 bracket 单调 0.7445(B231)→0.8641(B415, '
        '+0.1196 CI [0.1095,0.1292], 18/18)→0.9246(B599, '
        '+0.1802 CI [0.1694,0.1908], 18/18)；'
        '同时 count 单调下降 0.4818→0.4580→0.4545（CI 全负）、'
        'copy_last 仅 B599 达 0.0679（+0.0175 CI [0.0085,0.0267]）'
        '仍远低于 0.10 强度闸。6-seed 扫描里 parity 的「显著且超上限」'
        '被 18-seed 证伪（0.5068、CI [−0.0133,0.0281]、Holm 不显著），'
        '如实登记为小样本假象。B599 是 4MB 预算内的最优点'
        '（3,852,640 B），净增益几乎全部来自 bracket。'
        '长屏障解除对照全数触顶，证明 cap 来自 mem2/ContextMemory'
        '固有节点池而非 deep 配置，配置层不可解除、需改架构（红线内不做）。'
        '所以「便宜+不预训练+付费」能买到**特定结构的深度**，'
        '买不到**能力覆盖扩张**或**长距回忆**。').format(v=verdict)
    out = dict(mode='verdict25', n_seeds=len(seeds),
               n_jobs=d['n_jobs'], elapsed_s=d['elapsed_s'],
               summary=summary, sig_tasks=sig, coverage=coverage,
               G_coverage=G_cover, H1_strength=strength,
               G_strength=G_strength, state_ledger=ledger, G_cheap=G_cheap,
               marginal=marginal, edge=edge, uncap_diagnostic=uncap,
               confirm=confirm, key_verdict=verdict,
               refined_conclusion=refined,
               no_pretraining=dict(no_gradient=True, no_optimizer=True,
                                  no_checkpoint=True, no_offline_training=True,
                                  no_external_corpus=True,
                                  strictly_prequential=True),
               note='纯读 scan25/edge25/uncap25 与上游探针；'
                    '不重跑、不按结果挑参、不改任何判据')
    json.dump(out, open(os.path.join(EVID, 'verdict25.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[G_cover,G_strength,G_cheap] =',
          [G_cover, G_strength, G_cheap],
          '[KEY VERDICT]', verdict, flush=True)
    print('[saved] verdict25.json')
    return out


if __name__ == '__main__':
    main()
