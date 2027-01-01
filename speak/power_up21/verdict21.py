#!/usr/bin/env python3
"""第二十一轮 T3：判别对照、零和前沿、六路径/六块拼图总账（纯读证据）。

    python verdict21.py
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')


def main():
    s = json.load(open(os.path.join(EVID, 'select21.json'), encoding='utf-8'))
    d = json.load(open(os.path.join(EVID, 'discriminate21.json'),
                       encoding='utf-8'))
    p = json.load(open(os.path.join(EVID, 'power21.json'),
                       encoding='utf-8'))
    g = json.load(open(os.path.join(EVID, 'gate21.json'),
                       encoding='utf-8'))
    r17 = json.load(open('/data/workspace/power_up17/evidence/rerank17.json',
                         encoding='utf-8'))
    p18 = json.load(open('/data/workspace/power_up18/evidence/power18.json',
                         encoding='utf-8'))
    p19 = json.load(open('/data/workspace/power_up19/evidence/power19.json',
                         encoding='utf-8'))
    p20 = json.load(open('/data/workspace/power_up20/evidence/power20.json',
                         encoding='utf-8'))
    b17 = json.load(open('/data/workspace/power_up17/evidence/bridge17.json',
                         encoding='utf-8'))
    b16 = json.load(open('/data/workspace/power_up16/evidence/boundary16.json',
                         encoding='utf-8'))

    print('=== T1 判别：可学习分布式表示 vs 解析信号 ===', flush=True)
    disc = []
    for r in d['discrimination']:
        disc.append(dict(signal=r['signal'], auc=r['auc'], ci=r['ci95']))
        print('  {:8s} AUC={:.4f} CI={}'.format(r['signal'], r['auc'],
                                                r['ci95']), flush=True)
    print('  ridge - bridge = {:+.4f} CI={} → ridge 显著更弱'.format(
        d['auc_deltas']['bridge']['mean_diff'],
        d['auc_deltas']['bridge']['ci95']), flush=True)

    print('\n=== T2 前沿：ridge 提议 + 门控 ===', flush=True)
    frontier = []
    for r in p['grid']:
        frontier.append(dict(name=r['name'], tau=r['tau'],
                             n_accept=r['mech']['n_accept'],
                             novel=r['novel_comp'],
                             d_novel=r['d_novel_comp'],
                             d_novel_ci=r['d_novel_comp_ci'],
                             ALL=r['ALL_exact'], full=r['full'],
                             d_full=r['d_full'], d_full_ci=r['d_full_ci'],
                             pure=r['pure'], d_pure=r['d_pure'],
                             U=r['U'], vlp=r['mech']['mean_verify_logp']))
        print('  {:18s} τ={!s:>5} acc={:.2f} | novel={:.4f} '
              '(d{:+.4f} CI={}) | ALL={} full={:.4f} (d{:+.4f} CI={}) | '
              'U={:.4f} vlp={}'.format(
                  r['name'], str(r['tau']), r['mech']['n_accept'],
                  r['novel_comp'], r['d_novel_comp'],
                  r['d_novel_comp_ci'], r['ALL_exact'], r['full'],
                  r['d_full'], r['d_full_ci'], r['U'],
                  r['mech']['mean_verify_logp']), flush=True)

    # 与 r20 bridge 对应档对照（只读）
    p20_no = next(x for x in p20['grid'] if x['name'] == 'split_no_gate')
    p20_star = next(x for x in p20['grid'] if x['name'] == 'tau_m25')
    r21_no = next(x for x in p['grid'] if x['name'] == 'ridge_no_gate')
    r21_star = next(x for x in p['grid'] if x['name'] == 'ridge_gate')
    cmp = dict(
        no_gate=dict(bridge_acc=p20_no['mech']['n_accept'],
                     bridge_novel=p20_no['novel_comp'],
                     bridge_d_novel=p20_no['d_novel_comp'],
                     bridge_full=p20_no['full'],
                     ridge_acc=r21_no['mech']['n_accept'],
                     ridge_novel=r21_no['novel_comp'],
                     ridge_d_novel=r21_no['d_novel_comp'],
                     ridge_full=r21_no['full']),
        tau_star=dict(bridge_acc=p20_star['mech']['n_accept'],
                      bridge_novel=p20_star['novel_comp'],
                      bridge_d_full=p20_star['d_full'],
                      ridge_acc=r21_star['mech']['n_accept'],
                      ridge_novel=r21_star['novel_comp'],
                      ridge_d_full=r21_star['d_full']))
    print('\n=== ridge vs bridge（同 τ 档，只读对照）===', flush=True)
    for k, v in cmp.items():
        print(' ', k, json.dumps(v), flush=True)
    strict = next(x for x in p['grid']
                  if x['name'] == 'ridge_gate_strict')
    base = p['grid'][0]
    strict_same = all(strict[k] == base[k] for k in
                      ('ALL_exact', 'g4', 'full', 'pure',
                       'novel_comp', 'U'))
    print('  τ=-1.5 与基线逐位相同 =', strict_same, flush=True)

    print('\n=== 六条路径 ===', flush=True)
    paths = dict(
        r17_rerank=dict(note='判别信号作重排项 w_br',
                        breakpoint='判别强度 ↔ 增益秩反转',
                        passing=r17['passing']),
        r18_sampler_bias=dict(note='判别信号作词首字节加法偏置 λ',
                              breakpoint='内部似然 ↔ 生成质量完全镜像反转',
                              passing=p18['passing']),
        r19_compose=dict(note='显式构造未见合法组合',
                         breakpoint='机制成立 ↔ 质量全退化',
                         passing=p19['passing']),
        r20_joint_gate=dict(note='结构闸 × 模型概率门控（接受决策统一）',
                            breakpoint='构造 ↔ 质量零和前沿相切',
                            passing=p20['passing']),
        r21_learnable_repr=dict(note='E1 同构闭式岭读出（可学习分布式表示）作提议',
                                breakpoint='判别已弱于解析 bridge；'
                                           '构造被重排隐式筛掉；无增益',
                                passing=p['passing'],
                                t1_auc=disc[0]['auc'],
                                t1_vs_bridge=d['auc_deltas']['bridge']['ci95'],
                                key_verdict=p['key_verdict']))
    for k, v in paths.items():
        print('  {:22s} passing={} | {}'.format(k, v['passing'],
                                                v['breakpoint']), flush=True)

    print('\n=== 换范式路线六块拼图 ===', flush=True)
    tri = dict(
        r16=dict(space=b16['summary']['novel_composable'],
                 real=b16['summary']['pure_covered_by_composable'],
                 density=b16['summary']['real_density_in_space'],
                 class_auc=0.5219),
        r17=dict(bridge_auc=round(b17['discrimination'][1]['auc'], 4),
                 t1_pass=b17['t1_pass']),
        r18=dict(internal_lambda=p18['selected_lambda'],
                 t1_pass=p18['t1_pass']),
        r19=dict(key_verdict=p19['key_verdict']),
        r20=dict(key_verdict=p20['key_verdict'],
                 zero_sum_tangency=True),
        r21=dict(lam=s['lam_selected'], beta=s['beta_selected'],
                 ridge_auc=disc[0]['auc'],
                 ridge_vs_bridge=d['auc_deltas']['bridge']['mean_diff'],
                 W_bytes=s['W_bytes'],
                 key_verdict=p['key_verdict'], t2_pass=p['t2_pass']))
    for k, v in tri.items():
        print(' ', k, json.dumps(v, ensure_ascii=False), flush=True)

    out = dict(mode='verdict21',
               discrimination=disc,
               ridge_vs_bridge=d['auc_deltas']['bridge'],
               frontier=frontier, ridge_vs_bridge_grid=cmp,
               tau_strict_equals_baseline=bool(strict_same),
               downstream_paths=paths, paradigm_route=tri,
               cheap_ledger=dict(
                   ridge_W_bytes=s['W_bytes'],
                   composer_bytes=p['setup']['composer_bytes'],
                   model_state_bytes=p['setup']['state_model'],
                   boot_s=p['setup']['boot_s'],
                   note='本轮首次**新增常驻状态 1,048,576 B**（W 矩阵），'
                        '不是 0 B 白得；composer 20,544 B 复用 r17 只读'),
               regime_note=('本轮 boot 15.22s / 每档池 20.4~22.9s 明显快于'
                            'r17~r20 的 43s/55s，属机器负载波动；'
                            'U baseline 0.8951 与 0.835x 系列不可连线比；'
                            'freeze8 的 boot 惩罚项随负载变化'),
               conclusion=(
                   '把 E1 同构的**闭式可学习分布式读出**'
                   '（W=solve(ΦᵀΦ+λI, ΦᵀY)，无梯度/优化器/checkpoint/'
                   '预训练语料，可折叠进推理流）用作未见合法组合的提议分布，'
                   '仍未打破零和前沿。T1 判别 ridge AUC 0.6420（CI 下界>0.5，'
                   '通过）却**显著输给解析 bridge 0.6984**（−0.0568，CI 全负）；'
                   '内部验证 λ=1000/β=20 也没能把它抬起来。'
                   'T2 四档 `passing=[]`、机制性亦不成立：'
                   'ridge_no_gate 接受 0.29/decode（比 bridge 0.24 更多），'
                   'novel_comp 仅 +0.0045 且 CI 跨 0；τ=-2.5 的 full +0.0017 '
                   'CI 跨 0、novel −0.0038；τ=-1.5 与基线逐位相同。'
                   '根因与 r20 一致：冻结重排是隐式语言概率门，'
                   '构造出的未见组合被自动筛掉，且 ridge 判别本身更弱。'
                   '至此六条路径全失败，边界最终闭环：'
                   '连 E1 同构的闭式可学习表示也不够，'
                   '统一结构合法与语言概率需要真正放预训练红线'
                   '（大规模语料 / 梯度训练 / 层次化分布式表示 / 算力），'
                   '而不是任何解析门控、判别、偏置、构造或小规模闭式读出。'),
               note='纯读第二十一轮与各前序证据；不重跑、'
                    '不引用新的评估集信息')
    json.dump(out, open(os.path.join(EVID, 'verdict21.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[saved] verdict21.json', flush=True)
    return out


if __name__ == '__main__':
    main()
