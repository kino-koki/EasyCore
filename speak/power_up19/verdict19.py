#!/usr/bin/env python3
"""第十九轮 T2/T3：三条下游路径对照 + 验收分诊断 + 十九轮总账。

纯读证据，不重跑 boot、不引用新的评估集信息。
    python verdict19.py
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')


def main():
    p19 = json.load(open(os.path.join(EVID, 'power19.json'), encoding='utf-8'))
    g19 = json.load(open(os.path.join(EVID, 'gate19.json'), encoding='utf-8'))
    r17 = json.load(open('/data/workspace/power_up17/evidence/rerank17.json',
                         encoding='utf-8'))
    p18 = json.load(open('/data/workspace/power_up18/evidence/power18.json',
                         encoding='utf-8'))
    v18 = json.load(open('/data/workspace/power_up18/evidence/verdict18.json',
                         encoding='utf-8'))
    b17 = json.load(open('/data/workspace/power_up17/evidence/bridge17.json',
                         encoding='utf-8'))
    b16 = json.load(open('/data/workspace/power_up16/evidence/boundary16.json',
                         encoding='utf-8'))

    print('=== 机制性 vs 质量（本轮核心）===', flush=True)
    rows = []
    for r in p19['grid']:
        rows.append(dict(p_prop=r['p_prop'],
                         novel_comp=r['novel_comp'],
                         d_novel_comp=r['d_novel_comp'],
                         d_novel_ci=r['d_novel_comp_ci'],
                         ALL=r['ALL_exact'], full=r['full'],
                         d_full=r['d_full'], d_full_ci=r['d_full_ci'],
                         pure=r['pure'], U=r['U'],
                         n_prop=r['mech']['n_prop'],
                         n_accept=r['mech']['n_accept'],
                         verify_lp=r['mech']['mean_verify_logp']))
        print('  p={:.2f} novel_comp={:.4f}(d{:+.4f} CI={}) | ALL={} '
              'full={:.4f}(d{:+.4f}) pure={:.4f} U={:.4f} | '
              'prop={:.2f} acc={:.2f} verify_lp={}'.format(
                  r['p_prop'], r['novel_comp'], r['d_novel_comp'],
                  r['d_novel_comp_ci'], r['ALL_exact'], r['full'],
                  r['d_full'], r['pure'], r['U'],
                  r['mech']['n_prop'], r['mech']['n_accept'],
                  r['mech']['mean_verify_logp']), flush=True)
    # 机制最显著档
    best_mech = max(p19['grid'][1:], key=lambda r: r['d_novel_comp_ci'][0])
    print('  [mechanism-strongest] p_prop={} Δnovel_comp={:+.4f} '
          'CI={} (下界>0={})'.format(
              best_mech['p_prop'], best_mech['d_novel_comp'],
              best_mech['d_novel_comp_ci'],
              best_mech['d_novel_comp_ci'][0] > 0), flush=True)

    # 验收分诊断：跨 p_prop 档的相关（只读，5 点）
    print('\n=== 验收分（model predict logP）诊断（跨档相关，只读）===', flush=True)
    x = np.array([r['mech']['mean_verify_logp'] for r in p19['grid'][1:]],
                 np.float64)
    diag = {}
    for k in ('ALL_exact', 'full', 'pure', 'novel_comp', 'U'):
        y = np.array([r[k] for r in p19['grid'][1:]], np.float64)
        diag[k] = round(float(np.corrcoef(x, y)[0, 1]), 4)
        print('  corr(verify_logP, {}) = {}'.format(k, diag[k]), flush=True)
    print('  (n=4 档，仅方向性诊断，不作显著性宣称)', flush=True)

    print('\n=== 三条下游路径 + 显式构造（全失败，方式各异）===', flush=True)
    r17s = next(z for z in r17['grid']
                if z['signal'] == 'bridge' and z['w'] == 0.05)
    r17b = next(z for z in r17['grid']
                if z['signal'] == 'bridge' and z['w'] == 0.6)
    p18s = next(z for z in p18['grid'] if z['lam'] == 4.0)
    paths = dict(
        r17_rerank=dict(note='判别信号作重排项 w_br',
                        breakpoint='判别强度 ↔ 增益秩反转',
                        weak=dict(param='w=0.05', ALL=r17s['ALL_exact'],
                                  d_full=r17s['d_full'],
                                  d_full_ci=r17s['d_full_ci']),
                        strong=dict(param='w=0.6', ALL=r17b['ALL_exact'],
                                    d_full=r17b['d_full']),
                        passing=r17['passing']),
        r18_sampler_bias=dict(note='判别信号作词首字节加法偏置 λ',
                              breakpoint='训练似然准则 ↔ 生成质量方向反转（完全镜像）',
                              strong=dict(param='λ=4.0 (内部最优)',
                                          ALL=p18s['ALL_exact'],
                                          d_full=p18s['d_full']),
                              passing=p18['passing']),
        r19_compose=dict(note='显式构造未见合法组合（提议-验收）',
                         breakpoint='机制成立 ↔ 质量全退化',
                         mechanism=dict(param='p=0.50',
                                        d_novel_comp=best_mech['d_novel_comp'],
                                        d_novel_ci=best_mech['d_novel_comp_ci']),
                         quality=dict(ALL=best_mech['ALL_exact'],
                                      d_full=best_mech['d_full'],
                                      pure=best_mech['pure'],
                                      U=best_mech['U']),
                         passing=p19['passing']))
    for k, v in paths.items():
        print('  {:18s} passing={} | {}'.format(k, v['passing'],
                                                v['breakpoint']), flush=True)

    print('\n=== 换范式路线四块拼图 ===', flush=True)
    tri = dict(
        r16=dict(space=b16['summary']['novel_composable'],
                 real=b16['summary']['pure_covered_by_composable'],
                 density=b16['summary']['real_density_in_space'],
                 class_auc=0.5219, t1_pass=False),
        r17=dict(bridge_auc=round(b17['discrimination'][1]['auc'], 4),
                 bridge_ci=b17['discrimination'][1]['ci95'],
                 t1_pass=b17['t1_pass'], t2_passing=r17['passing']),
        r18=dict(bitexact=(p18['t1_criteria']['bitexact_gate']['bitexact']
                           if isinstance(p18['t1_criteria']['bitexact_gate'],
                                         dict)
                           else bool(p18['t1_criteria']['bitexact_gate'])),
                 bitexact_field_note='r18 原字段为 gate dict，此处规范化为 bool，未回改上轮文件',
                 internal_lambda=p18['selected_lambda'],
                 mirrored=v18['internal_optimal_is_generation_worst'],
                 t1_pass=p18['t1_pass']),
        r19=dict(bitexact=g19['bitexact']['bitexact'] if isinstance(
                     g19['bitexact'], dict) else g19['bitexact'],
                 mechanism_established=p19['t1_criteria']['mechanism_established'],
                 generation_pass=p19['t1_criteria']['generation_pass'],
                 key_verdict=p19['key_verdict'],
                 t1_pass=p19['t1_pass']))
    for k, v in tri.items():
        print(' ', k, json.dumps(v, ensure_ascii=False), flush=True)

    out = dict(mode='verdict19',
               mechanism_vs_quality=rows,
               mechanism_strongest=dict(p_prop=best_mech['p_prop'],
                                        d_novel_comp=best_mech['d_novel_comp'],
                                        ci=best_mech['d_novel_comp_ci']),
               verify_logp_correlations=diag,
               verify_note='跨 p_prop 档 n=4 的方向性诊断，不作显著性宣称',
               downstream_paths=paths,
               paradigm_route=tri,
               conclusion=(
                   '预登记关键判决命中 MECHANISM-WORKS-QUALITY-FAILS：'
                   '显式构造未见但合法组合确实成立（p=0.50 时 '
                   'Δnovel_comp +0.0464，CI 下界 > 0，相对基线 +54%），'
                   '但冻结判据下 ALL 1.000→0.875、full 0.5958→0.5012、'
                   'pure 从未超基线、U 0.8356→0.7718，passing=[]。'
                   '验收 logP 随构造强度变负，说明模型自身分布不认可'
                   '这些"结构合法"的组合。连同 r17 重排、r18 采样偏置，'
                   '判别信号的三条下游路径与显式构造全部失败：'
                   '合法空间内判别 ≠ 生成质量，构造出未见组合 ≠ 语言质量。'
                   '边界精确化为：缺少的是把"结构合法"与"语言概率"'
                   '统一起来的表示，而不是任何单一判别、偏置或构造机制。'),
               note='纯读第十九轮与各前序证据；不重跑、'
                    '不引用新的评估集信息')
    json.dump(out, open(os.path.join(EVID, 'verdict19.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[saved] verdict19.json', flush=True)
    return out


if __name__ == '__main__':
    main()
