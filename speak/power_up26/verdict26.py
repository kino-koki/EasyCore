#!/usr/bin/env python3
"""第二十六轮：三道闸判定、换机制对照与总账（纯读证据，不重跑）。

    python verdict26.py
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
MODELS = ('B599', 'F415', 'F599')
BUDGET = 4000000


def ci(d, n=10000, seed=1234):
    rng = np.random.default_rng(seed)
    b = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return [round(float(np.percentile(b, 2.5)), 4),
            round(float(np.percentile(b, 97.5)), 4)]


def main():
    d = json.load(open(os.path.join(EVID, 'full26.json'),
                       encoding='utf-8'))
    by = defaultdict(dict)
    for r in d['rows']:
        if not r.get('aborted'):
            by[(r['model'], r['task'])][r['seed']] = \
                r['result']['all']['acc_choices']
    local = {t: max(CP.local_lookup_baseline(t, c,
             shielded=True)['all']['acc_choices']
             for c in (1, 2, 3, 4, 8)) for t in CP.TASKS}

    print('=== 全量：{} seeds × 8 tasks × 4 models（{} jobs, {}s，'
          'aborted={}）==='.format(len(SEEDS), d['n_jobs'],
                                  d['elapsed_s'],
                                  sum(1 for r in d['rows']
                                      if r.get('aborted'))), flush=True)
    summary, keys = {}, []
    for t in CP.TASKS:
        base = np.array([by[('C0', t)][s] for s in SEEDS], float)
        row = {}
        for m in MODELS:
            if len(by[(m, t)]) < len(SEEDS):
                row[m] = dict(unavailable=True)
                continue
            x = np.array([by[(m, t)][s] for s in SEEDS], float)
            delta = x - base
            k = int((delta > 0).sum())
            p = CP._binom_sf(k, len(delta), 0.5)
            row[m] = dict(mean_base=round(float(base.mean()), 4),
                          mean_new=round(float(x.mean()), 4),
                          mean_delta=round(float(delta.mean()), 4),
                          ci95=ci(delta), pos=k, p_sign=p,
                          local_upper=local[t],
                          exceeds_local=bool(x.mean() > local[t]))
            keys.append((m, t))
        summary[t] = row
        for m in MODELS:
            r = row[m]
            if r.get('unavailable'):
                print('  {:14s} {:5s} UNAVAILABLE'.format(t, m), flush=True)
                continue
            print('  {:14s} {:5s} Δ={:+.4f} CI={} pos={}/18 new={:.4f} '
                  'local={:.4f} exceed={}'.format(
                      t, m, r['mean_delta'], r['ci95'], r['pos'],
                      r['mean_new'], r['local_upper'],
                      r['exceeds_local']), flush=True)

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
    G_cover = any(len(v) >= 4 for v in sig.values())

    print('\n=== H1 强度闸：copy_last > 0.10 ===', flush=True)
    strength = {}
    for m in MODELS:
        r = summary['copy_last'][m]
        if r.get('unavailable'):
            strength[m] = dict(unavailable=True, passed=False)
            continue
        ok = bool(r['mean_new'] > 0.10 and r['ci95'][0] > 0)
        strength[m] = dict(acc=r['mean_new'], ci=r['ci95'],
                           delta=r['mean_delta'], passed=ok)
        print('  {:5s} acc={:.4f} Δ={:+.4f} CI={} -> {}'.format(
            m, r['mean_new'], r['mean_delta'], r['ci95'],
            'PASS' if ok else 'FAIL'), flush=True)
    G_strength = any(v.get('passed') for v in strength.values())

    print('\n=== 便宜 / 不预训练闸 ===', flush=True)
    led = {}
    for m in MODELS:
        ss = [r['signature'] for r in d['rows']
              if r['model'] == m and r.get('signature')]
        if ss:
            led[m] = dict(d=int(ss[0]['d']),
                          extras=list(ss[0]['extras']),
                          state_bytes=int(max(s['state_bytes'] for s in ss)),
                          addr_bytes=int(ss[0]['addr_bytes']),
                          within_budget=bool(max(s['state_bytes']
                                                 for s in ss) <= BUDGET))
    print(' ', json.dumps(led, ensure_ascii=False), flush=True)
    G_cheap = bool(led) and all(v['within_budget'] for v in led.values())

    print('\n=== 换机制对照：F − B599 同 seed 配对 ===', flush=True)
    cross = {}
    for m in ('F415', 'F599'):
        per = {}
        for t in CP.TASKS:
            if summary[t][m].get('unavailable'):
                continue
            a = np.array([by[(m, t)][s] for s in SEEDS], float)
            b = np.array([by[('B599', t)][s] for s in SEEDS], float)
            dd = a - b
            per[t] = dict(B599=round(float(b.mean()), 4),
                          F=round(float(a.mean()), 4),
                          delta=round(float(dd.mean()), 4),
                          ci95=ci(dd), pos=int((dd > 0).sum()))
        cross[m] = per
        print('  --- {} ---'.format(m), flush=True)
        for t, r in per.items():
            print('    {:14s} {:.4f}→{:.4f} Δ={:+.4f} CI={} pos={}/18'
                  .format(t, r['B599'], r['F'], r['delta'],
                          r['ci95'], r['pos']), flush=True)

    if G_cover and G_strength and G_cheap:
        verdict = 'MECHANISM-EXPANDS-COVERAGE'
    elif (G_cover or G_strength) and G_cheap:
        verdict = 'PARTIAL-MECHANISM-GAIN'
    else:
        verdict = 'MECHANISM-ALSO-BOUNDED'
    refined = (
        '按 FREEZE26 冻结判据机械输出 {v}（cover={g1}, strength={g2}, '
        'cheap={g3}）。**换机制假设被证伪**：把 12 个 lag 桶换成 8 个'
        '解析累加器/固定槽内容寻址统计（F599，与 B599 同 d=599、'
        '同 3,946,848 B 状态），没有买到第 4 个任务；'
        'F599−B599 除 add +0.0071（CI [0.0009,0.0135]，但 0.1094 仍低于'
        '局部上限 0.1187）外，bracket −0.0201、count −0.0679、'
        'copy_last −0.0372 三项 CI 全负，其余跨 0；'
        'F415（同 4 lag + 4 extras）退化更重（bracket −0.2356、'
        'count −0.0628、copy_last −0.0373）。'
        '**本轮首次跑完 B599 全八任务基线**：'
        'Holm∧CI>0∧超局部上限 = [copy_last, count, bracket] 共 3 个'
        '（r25 B415 为 2），bracket 0.9246 与 copy_last 0.0679 均为历史最高，'
        '但仍未过 0.10 强度闸、未达 4 任务覆盖闸。'
        '合并 r24/r25/r26：容量买到的是 bracket 深度，换特征族买不到覆盖；'
        '两者共同指向同一边界——**天花板不在特征工程，而在'
        '「在线闭式 RLS 读出 + 衰减计数特征」这一求解范式本身**；'
        'lag 桶恰是该求解器唯一能吃下的有效特征族。'
        '要拿到第 4 个任务或长距回忆，需要另一种求解/学习范式或架构改动，'
        '而不是继续换特征或加容量。').format(
        v=verdict, g1=G_cover, g2=G_strength, g3=G_cheap, sig=sig)
    out = dict(mode='verdict26', n_seeds=len(SEEDS),
               n_jobs=d['n_jobs'], elapsed_s=d['elapsed_s'],
               aborted=sum(1 for r in d['rows'] if r.get('aborted')),
               summary=summary, sig_tasks=sig,
               G_coverage=G_cover, H1_strength=strength,
               G_strength=G_strength, state_ledger=led, G_cheap=G_cheap,
               mechanism_cross=cross, key_verdict=verdict,
               refined_conclusion=refined,
               no_pretraining=dict(no_gradient=True, no_optimizer=True,
                                  no_checkpoint=True, no_offline_training=True,
                                  no_external_corpus=True,
                                  strictly_prequential=True),
               note='纯读 full26/align26 与上游探针；不重跑、'
                    '不按结果挑参、不改任何判据')
    json.dump(out, open(os.path.join(EVID, 'verdict26.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[G_cover,G_strength,G_cheap] =',
          [G_cover, G_strength, G_cheap],
          '[KEY VERDICT]', verdict, flush=True)
    print('[saved] verdict26.json')
    return out


if __name__ == '__main__':
    main()
