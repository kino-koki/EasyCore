#!/usr/bin/env python3
"""第十八轮 T2/T3：采样路径 vs 重排路径对照 + 内部准则反转 + 十八轮总账。

纯读证据，不重跑 boot、不引用新的评估集信息。
    python verdict18.py
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')


def main():
    p18 = json.load(open(os.path.join(EVID, 'power18.json'), encoding='utf-8'))
    s18 = json.load(open(os.path.join(EVID, 'select18.json'), encoding='utf-8'))
    g18 = json.load(open(os.path.join(EVID, 'gate18.json'), encoding='utf-8'))
    r17 = json.load(open('/data/workspace/power_up17/evidence/rerank17.json',
                         encoding='utf-8'))
    b17 = json.load(open('/data/workspace/power_up17/evidence/bridge17.json',
                         encoding='utf-8'))
    b16 = json.load(open('/data/workspace/power_up16/evidence/boundary16.json',
                         encoding='utf-8'))

    print('=== 内部 λ 准则 vs 生成判定（方向反转）===', flush=True)
    internal = {x['lam']: x['mean_logprob'] for x in s18['rows']}
    rows = []
    for r in p18['grid']:
        lam = r['lam']
        rows.append(dict(lam=lam,
                         internal_logP=round(internal[lam], 6),
                         gen_ALL=r['ALL_exact'],
                         gen_full=round(r['full'], 4),
                         gen_pure=round(r['pure'], 4),
                         gen_U=r['U'],
                         d_full=r['d_full'], d_full_ci=r['d_full_ci']))
        print('  λ={:.1f} internal={:.6f} | ALL={} full={:.4f} '
              'pure={:.4f} U={:.4f}'.format(
                  lam, internal[lam], r['ALL_exact'], r['full'],
                  r['pure'], r['U']), flush=True)
    int_rank = [x['lam'] for x in sorted(s18['rows'],
                                         key=lambda x: -x['mean_logprob'])]
    gen_rank = [r['lam'] for r in sorted(p18['grid'],
                                         key=lambda r: -r['ALL_exact'])]
    print('  internal best→worst λ:', int_rank, flush=True)
    print('  generation best→worst λ (by ALL):', gen_rank, flush=True)
    print('  INTERNAL-OPTIMAL λ* = {} is GENERATION-WORST = {}'.format(
        p18['selected_lambda'],
        p18['grid'][-1]['lam'] == p18['selected_lambda']
        and p18['grid'][-1]['ALL_exact'] == min(
            r['ALL_exact'] for r in p18['grid'])), flush=True)

    print('\n=== 改采样（本轮） vs 改重排（第十七轮）===', flush=True)
    r17_small = next(x for x in r17['grid']
                     if x['signal'] == 'bridge' and x['w'] == 0.05)
    r17_max = next(x for x in r17['grid']
                   if x['signal'] == 'bridge' and x['w'] == 0.6)
    p18_small = next(r for r in p18['grid'] if r['lam'] == 0.5)
    p18_star = next(r for r in p18['grid']
                    if r['lam'] == p18['selected_lambda'])
    compare = dict(
        rerank_path=dict(note='第十七轮：bridge 作重排项 w_br',
                         weak_platform=dict(w=0.05,
                                            ALL=r17_small['ALL_exact'],
                                            d_full=r17_small['d_full'],
                                            d_full_ci=r17_small['d_full_ci'],
                                            d_pure=r17_small['d_pure']),
                         strong=dict(w=0.6, ALL=r17_max['ALL_exact'],
                                     d_full=r17_max['d_full'],
                                     d_full_ci=r17_max['d_full_ci']),
                         passing=r17['passing']),
        sampler_path=dict(note='第十八轮：bridge 作词首字节解码偏置 λ',
                          weak=dict(lam=0.5, ALL=p18_small['ALL_exact'],
                                    d_full=p18_small['d_full'],
                                    d_full_ci=p18_small['d_full_ci'],
                                    d_pure=p18_small['d_pure']),
                          internal_selected=dict(lam=p18_star['lam'],
                                                 ALL=p18_star['ALL_exact'],
                                                 d_full=p18_star['d_full'],
                                                 d_full_ci=p18_star['d_full_ci'],
                                                 d_pure=p18_star['d_pure']),
                          passing=p18['passing']))
    for k, v in compare.items():
        print(' ', k, '-> passing =', v['passing'], flush=True)

    print('\n=== 换范式路线三块拼图 ===', flush=True)
    tri = dict(
        round16=dict(space=b16['summary']['novel_composable'],
                     real_phrases=b16['summary']['pure_covered_by_composable'],
                     density=b16['summary']['real_density_in_space'],
                     class_auc=0.5219, t1_pass=False),
        round17=dict(bridge_auc=b17['discrimination'][1]['auc'],
                     bridge_ci=b17['discrimination'][1]['ci95'],
                     bridge_vs_comp=b17['auc_deltas']['comp']['mean_diff'],
                     t1_pass=b17['t1_pass'], t2_passing=r17['passing']),
        round18=dict(bitexact_gate=g18['bitexact']['bitexact'] if isinstance(
                         g18['bitexact'], dict) else g18['bitexact'],
                     selected_lambda=p18['selected_lambda'],
                     t1_pass=p18['t1_pass'], passing=p18['passing'],
                     star_ALL=p18_star['ALL_exact'],
                     star_d_full=p18_star['d_full']))
    for k, v in tri.items():
        print(' ', k, json.dumps(v, ensure_ascii=False), flush=True)

    out = dict(mode='verdict18',
               internal_vs_generation=rows,
               internal_rank=int_rank, generation_rank=gen_rank,
               internal_optimal_is_generation_worst=bool(
                   p18['selected_lambda'] == p18['grid'][-1]['lam']
                   and p18['grid'][-1]['ALL_exact'] == min(
                       r['ALL_exact'] for r in p18['grid'])),
               sampler_vs_rerank=compare,
               paradigm_route=tri,
               conclusion=(
                   '改采样路径与改重排路径都失败，但失败方式不同：'
                   '重排是判别/增益秩反转，采样是**训练流内部似然最优的 λ'
                   '恰是生成判定最差档**（单调反转）。bridge 作为判别信号'
                   '（AUC 0.6984）成立，但把它注入任何下游路径都会把分布'
                   '拉向「与已见局部统计相容」，牺牲形态与 pure。'
                   '三块拼图合起来把「换范式」精确化为：'
                   '需要的是能生成未见合法组合的表示/采样机制，'
                   '而不是更强的判别信号或更强的偏置幅度。'),
               note='纯读 power18/select18/gate18 与第十七、十六轮证据；'
                    '不重跑、不引用新的评估集信息')
    json.dump(out, open(os.path.join(EVID, 'verdict18.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[saved] verdict18.json', flush=True)
    return out


if __name__ == '__main__':
    main()
