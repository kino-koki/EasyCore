#!/usr/bin/env python3
"""收口验证：把全部验证入口与已落盘的全量证据汇总成一份可复核账本。

    python -m harness.final_check           # 人读
    python -m harness.final_check --json    # 机器可读

不重跑 18-seed 全量 stat / 38x2 全量 matrix（本会话已落盘且提交），
只做证据一致性核对 + 其余入口的实跑，避免重复消耗。
"""
import os
import sys
import json
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CORE = os.path.join(_ROOT, 'easycore')
for _p in (_ROOT, _CORE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import verify_easy as VY          # noqa: E402
import verify_cap as VC           # noqa: E402
from harness import (stat_validation as SV, capability_probe as CP,  # noqa: E402
                     boundary_audit as BA, ledger_matrix as LM)


def _load(name):
    with open(os.path.join(_ROOT, 'evidence', name), encoding='utf-8') as f:
        return json.load(f)


def run(verbose=True):
    out = dict(mode='final_check', entries={}, evidence_consistency={},
               checks={}, limitations=[
                   '18-seed 全量 stat / p5 与 38x2 全量 matrix 沿用本会话已提交证据，未重跑',
                   'P4 之后未改动 easycore/easy_adapt.py 数值路径',
                   'toy 机制层对照，不宣称规模化质量、不宣称超越任何预训练模型'])
    t0 = time.time()
    e = out['entries']

    ve = VY.run(verbose=False)
    e['verify_easy'] = dict(total=len(ve['checks']),
                            passed=sum(v['PASS'] for v in ve['checks'].values()),
                            all_pass=ve['ALL_PASS'])
    vc = VC.run(verbose=False)
    e['verify_cap'] = dict(total=len(vc['checks']),
                           passed=sum(v['PASS'] for v in vc['checks'].values()),
                           all_pass=vc['ALL_PASS'])

    st = SV.run(quick=True, verbose=False)
    e['verify_stat_quick'] = dict(pairs=st['n_pairs'], all_pass=st['ALL_PASS'])

    pr = CP.run(quick=False, verbose=False)
    e['capability_probe_full'] = dict(tasks=len(pr['results']['easy_full']),
                                      models=len(pr['results']),
                                      n_samples=pr['n_samples_effective'])
    sh = CP.run_shielded(verbose=False)
    e['capability_probe_shielded'] = dict(
        tasks=len(sh['results']['easy_full']),
        local_upper_max={
            t: round(max(sh['local_upper'][t]['local_c{}'.format(c)]['all']['acc_choices']
                         for c in (1, 2, 3, 4, 8)), 4)
            for t in sh['results']['easy_full']})

    bd = BA.run(verbose=False)
    e['boundary_audit'] = dict(all_pass=bd['ALL_PASS'],
                               checks=bd['checks'],
                               vocabularies=list(bd['results']['state'].keys()))

    lq = LM.run(verbose=False, full=False)
    e['ledger_matrix_quick'] = dict(all_pass=lq['ALL_PASS'],
                                    checks=lq['checks'])

    # ---- 已落盘全量证据的一致性核对 ----
    ec = out['evidence_consistency']
    p0 = _load('stat_validation.json')
    ec['p0_18seed'] = dict(
        pairs=p0['n_pairs'], groups=len(p0['groups']),
        all_pass=p0['ALL_PASS'],
        min_ci_lower=min(g['ci95'][0] for g in p0['groups'].values()),
        max_holm_p=max(g['p_sign_holm'] for g in p0['groups'].values()),
        any_reversal=any(g['neg'] > 0 for g in p0['groups'].values()))
    p5 = _load('p5_low_order.json')['预登记判据_18seed']
    ec['p5_18seed'] = dict(
        pairs=p5['n_pairs'], groups=len(p5['groups']),
        all_pass=p5['ALL_PASS'],
        min_ci_lower=min(g['ci95'][0] for g in p5['groups'].values()),
        max_holm_p=max(g['p_sign_holm'] for g in p5['groups'].values()),
        any_reversal=any(g['neg'] > 0 for g in p5['groups'].values()))
    lm = _load('ledger_matrix.json')
    ec['p4_matrix'] = dict(axis_totals=lm['axis_totals'],
                           n_invariant=lm['n_invariant'],
                           n_fails_optin=lm['n_fails_optin'],
                           checks=lm['checks'])
    p1 = _load('p1_reuse.json')
    ec['p1_perf'] = dict(
        kn_overhead_B=round(100 * (p1['性能']['B_KN_unoptimized']['elapsed_med_s']
                                   / p1['性能']['A_base']['elapsed_med_s'] - 1), 2),
        kn_overhead_D=round(100 * (p1['性能']['D_plus_p_low_reuse']['elapsed_med_s']
                                   / p1['性能']['A_base']['elapsed_med_s'] - 1), 2),
        bitexact_pairs=len(p1['逐位等价']),
        worst_dloss=max(x['max_dloss'] for x in p1['逐位等价']))

    c = out['checks']
    c['VERIFY_EASY_38_38'] = bool(e['verify_easy']['all_pass']
                                  and e['verify_easy']['total'] == 38)
    c['VERIFY_CAP_11_11'] = bool(e['verify_cap']['all_pass']
                                 and e['verify_cap']['total'] == 11)
    c['STAT_QUICK'] = bool(st['ALL_PASS'])
    c['PROBE_FULL_AND_SHIELDED'] = bool(
        e['capability_probe_full']['tasks'] == 8
        and e['capability_probe_shielded']['tasks'] == 8
        and e['capability_probe_shielded']['local_upper_max']['bracket'] < 0.6)
    c['BOUNDARY_AUDIT'] = bool(bd['ALL_PASS'])
    c['LEDGER_SUBSTITUTES'] = bool(lq['ALL_PASS'])
    c['P0_EVIDENCE_INTACT'] = bool(
        ec['p0_18seed']['all_pass'] and ec['p0_18seed']['pairs'] == 144
        and ec['p0_18seed']['min_ci_lower'] > 0.001
        and not ec['p0_18seed']['any_reversal'])
    c['P5_EVIDENCE_INTACT'] = bool(
        ec['p5_18seed']['all_pass'] and ec['p5_18seed']['pairs'] == 144
        and ec['p5_18seed']['min_ci_lower'] > 0.001
        and not ec['p5_18seed']['any_reversal'])
    c['P4_MATRIX_INTACT'] = bool(all(ec['p4_matrix']['checks'].values()))
    c['P1_BITEXACT_AND_SPEEDUP'] = bool(
        ec['p1_perf']['worst_dloss'] == 0
        and ec['p1_perf']['kn_overhead_D'] < ec['p1_perf']['kn_overhead_B'])
    out['ALL_PASS'] = all(c.values())
    out['elapsed_s'] = round(time.time() - t0, 1)
    if verbose:
        for k, v in c.items():
            print('[{}] {}'.format('PASS' if v else 'FAIL', k))
        print('entries:', json.dumps(e, ensure_ascii=False)[:600])
        print('ALL_PASS={} elapsed={}s'.format(out['ALL_PASS'], out['elapsed_s']))
    return out


if __name__ == '__main__':
    r = run(verbose='--json' not in sys.argv)
    if '--json' in sys.argv:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r['ALL_PASS'] else 1)
