#!/usr/bin/env python3
"""第二十轮 T2/T3：零和前沿、五路径对照、二十轮总账（纯读证据）。

    python verdict20.py
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')


def main():
    p = json.load(open(os.path.join(EVID, 'power20.json'),
                       encoding='utf-8'))
    g = json.load(open(os.path.join(EVID, 'gate20.json'),
                       encoding='utf-8'))
    r17 = json.load(open('/data/workspace/power_up17/evidence/rerank17.json',
                         encoding='utf-8'))
    p18 = json.load(open('/data/workspace/power_up18/evidence/power18.json',
                         encoding='utf-8'))
    p19 = json.load(open('/data/workspace/power_up19/evidence/power19.json',
                         encoding='utf-8'))
    v19 = json.load(open('/data/workspace/power_up19/evidence/verdict19.json',
                         encoding='utf-8'))
    b17 = json.load(open('/data/workspace/power_up17/evidence/bridge17.json',
                         encoding='utf-8'))
    b16 = json.load(open('/data/workspace/power_up16/evidence/boundary16.json',
                         encoding='utf-8'))

    print('=== 干净单变量：门控严格度 → 构造 / 质量前沿 ===', flush=True)
    rows = []
    for r in p['grid']:
        rows.append(dict(name=r['name'], tau=r['tau'],
                         n_accept=r['mech']['n_accept'],
                         verify_lp=r['mech']['mean_verify_logp'],
                         novel_comp=r['novel_comp'],
                         d_novel=r['d_novel_comp'],
                         d_novel_ci=r['d_novel_comp_ci'],
                         ALL=r['ALL_exact'], full=r['full'],
                         d_full=r['d_full'], d_full_ci=r['d_full_ci'],
                         pure=r['pure'], U=r['U']))
        print('  {:13s} τ={!s:>5} acc={:.2f} | novel={:.4f} '
              '(d{:+.4f} CI={}) | ALL={} full={:.4f} (d{:+.4f}) '
              'pure={:.4f} U={:.4f} vlp={}'.format(
                  r['name'], str(r['tau']), r['mech']['n_accept'],
                  r['novel_comp'], r['d_novel_comp'],
                  r['d_novel_comp_ci'], r['ALL_exact'], r['full'],
                  r['d_full'], r['pure'], r['U'],
                  r['mech']['mean_verify_logp']), flush=True)

    # 接受率 vs 质量 / 构造的相关（只读，6 档方向性诊断）
    x = np.array([r['mech']['n_accept'] for r in p['grid'][1:]], float)
    diag = {}
    print('\n=== 接受率相关（n=5 档，方向性诊断，不作显著性宣称）===', flush=True)
    for k, key in (('full', 'full'), ('U', 'U'), ('novel_comp', 'novel_comp'),
                   ('pure', 'pure')):
        y = np.array([r[key] for r in p['grid'][1:]], float)
        diag[k] = round(float(np.corrcoef(x, y)[0, 1]), 4)
        print('  corr(n_accept, {}) = {}'.format(k, diag[k]), flush=True)

    star = next(r for r in p['grid'] if r['name'] == 'tau_m25')
    exact = next(r for r in p['grid'] if r['name'] == 'tau_m15')
    base = p['grid'][0]
    print('\n[τ* = {}] novel d={:+.4f} CI={} | full d={:+.4f} CI={}'.format(
        p['tau_star'], star['d_novel_comp'], star['d_novel_comp_ci'],
        star['d_full'], star['d_full_ci']), flush=True)
    print('[ZERO-SUM TANGENCY] novel CI lower = {} (恰好 0) / '
          'full CI upper = {} (恰好 0)'.format(
              star['d_novel_comp_ci'][0], star['d_full_ci'][1]), flush=True)
    print('[τ=-1.5 与 baseline 逐位相同]',
          all(exact[k] == base[k] for k in
              ('ALL_exact', 'g4', 'full', 'pure', 'novel_comp', 'U')),
          flush=True)

    print('\n=== 五条路径（含统一门控）===' , flush=True)
    r17s = next(z for z in r17['grid']
                if z['signal'] == 'bridge' and z['w'] == 0.05)
    p18s = next(z for z in p18['grid'] if z['lam'] == 4.0)
    p19s = next(z for z in p19['grid'] if z['p_prop'] == 0.5)
    paths = dict(
        r17_rerank=dict(note='判别信号作重排项 w_br',
                        breakpoint='判别强度 ↔ 增益秩反转',
                        passing=r17['passing']),
        r18_sampler_bias=dict(note='判别信号作词首字节加法偏置 λ',
                              breakpoint='内部似然 ↔ 生成质量完全镜像反转',
                              passing=p18['passing'],
                              star_ALL=p18s['ALL_exact']),
        r19_compose=dict(note='显式构造未见合法组合',
                         breakpoint='机制成立 ↔ 质量全退化',
                         passing=p19['passing'],
                         d_novel=p19s['d_novel_comp'],
                         ALL=p19s['ALL_exact']),
        r20_joint_gate=dict(note='结构闸 × 模型概率门控（接受决策上统一）',
                            breakpoint='构造 ↔ 质量零和前沿，无甜点',
                            passing=p['passing'],
                            star_d_novel=star['d_novel_comp'],
                            star_d_full=star['d_full'],
                            ALL_star=star['ALL_exact']))
    for k, v in paths.items():
        print('  {:20s} passing={} | {}'.format(k, v['passing'],
                                                v['breakpoint']), flush=True)

    print('\n=== 换范式路线五块拼图 ===', flush=True)
    tri = dict(
        r16=dict(space=b16['summary']['novel_composable'],
                 real=b16['summary']['pure_covered_by_composable'],
                 density=b16['summary']['real_density_in_space'],
                 class_auc=0.5219, t1_pass=False),
        r17=dict(bridge_auc=round(b17['discrimination'][1]['auc'], 4),
                 t1_pass=b17['t1_pass'], t2_passing=r17['passing']),
        r18=dict(internal_lambda=p18['selected_lambda'],
                 t1_pass=p18['t1_pass']),
        r19=dict(key_verdict=p19['key_verdict'],
                 mechanism=p19['t1_criteria']['mechanism_established'],
                 t1_pass=p19['t1_pass']),
        r20=dict(key_verdict=p['key_verdict'],
                 tau_star=p['tau_star'], rng_mode=p['rng_mode'],
                 star_mechanism=p['t1_criteria']['star_mechanism'],
                 star_gain=p['t1_criteria']['star_gain'],
                 t1_pass=p['t1_pass']))
    for k, v in tri.items():
        print(' ', k, json.dumps(v, ensure_ascii=False), flush=True)

    out = dict(mode='verdict20', frontier=rows,
               acceptance_correlations=diag,
               correlation_note='n=5 档方向性诊断，不作显著性宣称',
               zero_sum_tangency=dict(
                   novel_ci_lower=star['d_novel_comp_ci'][0],
                   full_ci_upper=star['d_full_ci'][1],
                   note='τ* 处 novel 的 CI 下界与 full 的 CI 上界恰好都为 0，'
                        '前沿相切而非有甜点'),
               tau_m15_equals_baseline=bool(
                   all(exact[k] == base[k] for k in
                       ('ALL_exact', 'g4', 'full', 'pure',
                        'novel_comp', 'U'))),
               downstream_paths=paths, paradigm_route=tri,
               conclusion=(
                   '把"结构合法"与"语言概率"在**接受决策**上统一，'
                   '在干净单变量（split_rng）下仍无甜点：'
                   'τ 从 None 收紧到 -1.5，接受率 0.24→0.01/decode，'
                   '质量单调回升到与基线逐位相同，'
                   '而 novel_comp 从未显著超过基线；'
                   'τ*=-2.5 处 novel 的 CI 下界与 full 的 CI 上界'
                   '恰好同为 0，是零和前沿相切。'
                   '另发现重排本身已是隐式语言概率门：split_no_gate 每 decode '
                   '强制 emit 0.24 次，选中串 novel_comp 却不升反微降'
                   '（-0.0011），构造出的未见组合被冻结重排自动筛掉。'
                   '五条路径全失败，边界最终精确化为：'
                   '结构合法性与语言概率在这套 toy 机制层系统里是零和的，'
                   '统一二者需要**可学习的分布式表示**（即放预训练红线），'
                   '而不是任何解析门控、判别、偏置或构造机制。'),
               note='纯读第二十轮与各前序证据；不重跑、'
                    '不引用新的评估集信息')
    json.dump(out, open(os.path.join(EVID, 'verdict20.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[saved] verdict20.json', flush=True)
    return out


if __name__ == '__main__':
    main()
