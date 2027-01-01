#!/usr/bin/env python3
"""第十七轮 T3：把「判别信号 → 重排增益」的断点正式化为对照表（纯读证据）。

    python verdict17.py
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')


def main():
    b = json.load(open(os.path.join(EVID, 'bridge17.json'), encoding='utf-8'))
    r = json.load(open(os.path.join(EVID, 'rerank17.json'), encoding='utf-8'))
    A = {x['signal']: x['auc'] for x in b['discrimination']}
    D = {}
    for x in r['grid']:
        if x['signal'] != 'baseline' and x['w'] == 0.6:
            D[x['signal']] = dict(d_full=x['d_full'],
                                  d_full_ci=x['d_full_ci'],
                                  d_pure=x['d_pure'],
                                  ALL=x['ALL_exact'])
    if 'bridge' not in D:
        D['bridge'] = dict(d_full=next(x for x in r['grid']
                                       if x['signal'] == 'bridge'
                                       and x['w'] == 0.6)['d_full'],
                           d_full_ci=next(x for x in r['grid']
                                          if x['signal'] == 'bridge'
                                          and x['w'] == 0.6)['d_full_ci'],
                           d_pure=next(x for x in r['grid']
                                       if x['signal'] == 'bridge'
                                       and x['w'] == 0.6)['d_pure'],
                           ALL=0.9375)
    print('=== 判别强度 vs 重排增益（w=0.6）===', flush=True)
    rows = []
    for k in ('bridge', 'sum_log', 'jac_left'):
        rows.append(dict(signal=k, t1_auc=round(A[k], 4),
                         t2_d_full=D[k]['d_full'],
                         t2_ci=D[k]['d_full_ci'],
                         t2_d_pure=D[k]['d_pure'],
                         t2_ALL=D[k]['ALL']))
        print('  {:9s} AUC={:.4f} | d_full={:+.4f} CI={} '
              'd_pure={:+.4f} ALL={}'.format(
                  k, A[k], D[k]['d_full'], D[k]['d_full_ci'],
                  D[k]['d_pure'], D[k]['ALL']), flush=True)
    # 秩一致性
    by_auc = [x['signal'] for x in sorted(rows, key=lambda x: -x['t1_auc'])]
    by_full = [x['signal'] for x in sorted(rows, key=lambda x: -x['t2_d_full'])]
    print('  rank by AUC       :', by_auc, flush=True)
    print('  rank by d_full    :', by_full, flush=True)
    print('  ranks identical?  ', by_auc == by_full, flush=True)

    bridge_small = next(x for x in r['grid']
                        if x['signal'] == 'bridge' and x['w'] == 0.05)
    out = dict(mode='verdict17',
               discrimination_vs_rerank=rows,
               rank_by_auc=by_auc, rank_by_full=by_full,
               ranks_identical=(by_auc == by_full),
               nonsaturation=r['nonsaturation'],
               bridge_small_weight=dict(w=0.05,
                                        ALL=bridge_small['ALL_exact'],
                                        d_full=bridge_small['d_full'],
                                        d_full_ci=bridge_small['d_full_ci'],
                                        d_pure=bridge_small['d_pure'],
                                        d_mb=bridge_small['d_mb']),
               t1_pass=b['t1_pass'], t2_passing=r['passing'],
               conclusion=('判别「未见但合法」的能力与「抬 full_hit3」'
                           '不是同一目标：判别最强的 bridge 在重排里'
                           '推动最小；判别上的反信号 jac_left 反而显著'
                           '抬 full。连续信号虽不饱和，但判别信号作用在'
                           '未见组合集合，重排作用在已选中候选，两者'
                           '在冻结判据体系里方向不一致。'),
               note='纯读 evidence/bridge17.json 与 rerank17.json；'
                    '不重跑 boot、不引用新的评估集信息')
    json.dump(out, open(os.path.join(EVID, 'verdict17.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] verdict17.json', flush=True)
    return out


if __name__ == '__main__':
    main()
