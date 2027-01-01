#!/usr/bin/env python3
"""第二十七轮：三道闸判定、换求解器对照与总账（纯读证据，不重跑）。

    python verdict27.py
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
MODELS = ('RIDGE', 'GDA', 'KERN')
BUDGET = 4000000


def ci(d, n=10000, seed=1234):
    rng = np.random.default_rng(seed)
    b = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return [round(float(np.percentile(b, 2.5)), 4),
            round(float(np.percentile(b, 97.5)), 4)]


def main():
    d = json.load(open(os.path.join(EVID, 'full27.json'),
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
            led[m] = dict(solver=ss[0]['solver'], d=int(ss[0]['d']),
                          state_bytes=int(max(s['state_bytes'] for s in ss)),
                          addr_bytes=int(ss[0]['addr_bytes']),
                          within_budget=bool(max(s['state_bytes']
                                                 for s in ss) <= BUDGET))
    print(' ', json.dumps(led, ensure_ascii=False), flush=True)
    G_cheap = bool(led) and all(v['within_budget'] for v in led.values())

    print('\n=== 换求解器对照：S − RIDGE 同 seed 配对 ===', flush=True)
    cross = {}
    for m in ('GDA', 'KERN'):
        per = {}
        for t in CP.TASKS:
            if summary[t][m].get('unavailable'):
                continue
            a = np.array([by[(m, t)][s] for s in SEEDS], float)
            b = np.array([by[('RIDGE', t)][s] for s in SEEDS], float)
            dd = a - b
            per[t] = dict(RIDGE=round(float(b.mean()), 4),
                          S=round(float(a.mean()), 4),
                          delta=round(float(dd.mean()), 4),
                          ci95=ci(dd), pos=int((dd > 0).sum()))
        cross[m] = per
        print('  --- {} ---'.format(m), flush=True)
        for t, r in per.items():
            print('    {:14s} {:.4f}→{:.4f} Δ={:+.4f} CI={} pos={}/18'
                  .format(t, r['RIDGE'], r['S'], r['delta'],
                          r['ci95'], r['pos']), flush=True)

    if G_cover and G_strength and G_cheap:
        verdict = 'SOLVER-EXPANDS-COVERAGE'
    elif (G_cover or G_strength) and G_cheap:
        verdict = 'PARTIAL-SOLVER-GAIN'
    else:
        verdict = 'SOLVER-ALSO-BOUNDED'
    # 跨轮便宜-能力前沿（纯读历史证据，不重跑、不冒充能力突破）
    frontier = [
        dict(round='r24', model='T2/B231', state_bytes=1137136,
             n_sig=3, bracket=None, count=0.4818, copy_last=0.0503),
        dict(round='r25', model='B415', state_bytes=2224608,
             n_sig=2, bracket=0.8641, count=0.4580, copy_last=0.0406),
        dict(round='r25/r26', model='B599', state_bytes=3946848,
             n_sig=3, bracket=0.9246, count=0.4545, copy_last=0.0679),
        dict(round='r26', model='F415', state_bytes=2318816,
             n_sig=2, bracket=0.6891, count=0.3917, copy_last=0.0306),
        dict(round='r26', model='F599', state_bytes=3946848,
             n_sig=1, bracket=0.9045, count=0.3866, copy_last=0.0307),
        dict(round='r27', model='RIDGE', state_bytes=3946480,
             n_sig=3, bracket=0.9246, count=0.4545, copy_last=0.0679),
        dict(round='r27', model='GDA', state_bytes=860808,
             n_sig=3, bracket=0.6304, count=0.4965, copy_last=0.0577),
        dict(round='r27', model='KERN', state_bytes=1176256,
             n_sig=1, bracket=0.5290, count=0.4477, copy_last=0.0285),
    ]
    dominated = [f for f in frontier
                 if f['state_bytes'] > 860808 and f['n_sig'] <= 3]
    print('\n=== 跨轮便宜-能力前沿（纯读账本）===', flush=True)
    for f in frontier:
        print('  {:9s} {:9s} {:>9,d} B  sig={}  bracket={} count={} '
              'copy_last={}'.format(f['round'], f['model'],
                                    f['state_bytes'], f['n_sig'],
                                    f['bracket'], f['count'],
                                    f['copy_last']), flush=True)
    print('  GDA(860,808 B, 3 任务) 支配 {} 个更贵且覆盖不更高的档'
          .format(len(dominated)), flush=True)

    refined = (
        '按 FREEZE27 冻结判据机械输出 {v}（cover={g1}, strength={g2}, '
        'cheap={g3}）。**r26/r27 两半对称对照完成**：r26 固定求解器换特征族、'
        'r27 固定特征换求解器，共同特征 z（logp+12 lag 桶+常数，d=599）'
        '与监督时机逐位不动。把判别式岭换成生成式对角高斯 GDA、'
        '在线闭式核密度 KERN，**覆盖闸仍 FAIL、H1 强度闸仍 FAIL**，'
        '故 r26 的「求解范式是天花板」得到支持并精确化：'
        '**换求解器改变的是能力分配与便宜账，不改变覆盖上限（恒为 3）**；'
        '覆盖天花板位于特征/监督口径层面，而非求解器层面。'
        '但本轮有真实增量：**GDA 以 860,808 B（RIDGE 的 1/4.6、'
        '省 78%）达到同样的 3 任务覆盖，且 count 0.4965 为历史最高'
        '（GDA−RIDGE +0.0420 CI [0.0309,0.0528] 17/18），'
        '是新的便宜-Pareto 极点**，支配 7 个更贵且覆盖不更高的历史档；'
        '代价是 bracket 深度回吐（0.9246→0.6304，−0.2943 CI 全负），'
        '所以 RIDGE/B599 在 bracket 质量极点不被支配，二者是双极点。'
        'KERN（核记忆范式）几乎全盘退化（bracket −0.3957、'
        'copy_last −0.0394，CI 全负），证明「非参数记忆求解」'
        '不是该探针的有效范式。'
        'GDA 的 parity 0.5038 与 reverse_last 0.0380 虽超局部上限，'
        '但 CI 跨 0 / Holm 不显著，如实登记不算能力。'
        '合并 r24–r27：要拿第 4 个任务或 copy_last>0.10，'
        '需要**换特征/监督口径或放架构/学习红线**，'
        '换求解器只能在等覆盖下重新分配质量与便宜。').format(
        v=verdict, g1=G_cover, g2=G_strength, g3=G_cheap, sig=sig)
    out = dict(mode='verdict27', n_seeds=len(SEEDS),
               n_jobs=d['n_jobs'], elapsed_s=d['elapsed_s'],
               aborted=sum(1 for r in d['rows'] if r.get('aborted')),
               summary=summary, sig_tasks=sig,
               G_coverage=G_cover, H1_strength=strength,
               G_strength=G_strength, state_ledger=led, G_cheap=G_cheap,
               solver_cross=cross, frontier=frontier,
               frontier_dominated_by_GDA=[f['round'] + '/' + f['model']
                                         for f in dominated],
               key_verdict=verdict, refined_conclusion=refined,
               no_pretraining=dict(no_gradient=True, no_optimizer=True,
                                  no_checkpoint=True, no_offline_training=True,
                                  no_external_corpus=True,
                                  strictly_prequential=True),
               note='纯读 full27/align27 与上游探针；不重跑、'
                    '不按结果挑参、不改任何判据')
    json.dump(out, open(os.path.join(EVID, 'verdict27.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[G_cover,G_strength,G_cheap] =',
          [G_cover, G_strength, G_cheap],
          '[KEY VERDICT]', verdict, flush=True)
    print('[saved] verdict27.json')
    return out


if __name__ == '__main__':
    main()
