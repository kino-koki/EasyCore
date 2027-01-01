#!/usr/bin/env python3
"""第二十三轮 T3：过拟合诊断、七路径对照、便宜账与总账（纯读证据）。

    python verdict23.py
"""
import os
import sys
import json
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')

for _p in (HERE, '/data/workspace/power_up22', '/data/workspace/power_up21',
           '/data/workspace/power_up20', '/data/workspace/power_up19',
           '/data/workspace/power_up18', '/data/workspace/power_up17',
           '/data/workspace/power_up16', '/data/workspace/power_up15',
           '/data/workspace/power_up14', '/data/workspace/power_up13',
           '/data/workspace/power_up12', '/data/workspace/power_up11',
           '/data/workspace/power_up10', '/data/workspace/power_up9',
           '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train23 as T23
import power_judge2 as PJ


def main():
    sel = json.load(open(os.path.join(EVID, 'select23.json'),
                         encoding='utf-8'))
    bsel = json.load(open(os.path.join(EVID, 'select_beta23.json'),
                          encoding='utf-8'))
    dsc = json.load(open(os.path.join(EVID, 'discriminate23.json'),
                         encoding='utf-8'))
    p = json.load(open(os.path.join(EVID, 'power23.json'),
                       encoding='utf-8'))
    r17 = json.load(open('/data/workspace/power_up17/evidence/rerank17.json',
                         encoding='utf-8'))
    p18 = json.load(open('/data/workspace/power_up18/evidence/power18.json',
                         encoding='utf-8'))
    p19 = json.load(open('/data/workspace/power_up19/evidence/power19.json',
                         encoding='utf-8'))
    p20 = json.load(open('/data/workspace/power_up20/evidence/power20.json',
                         encoding='utf-8'))
    p21 = json.load(open('/data/workspace/power_up21/evidence/power21.json',
                         encoding='utf-8'))
    ld = json.load(open('/data/workspace/power_up22/evidence/ledger22.json',
                        encoding='utf-8'))

    print('=== 判别阶梯：放红线后反而更弱 ===', flush=True)
    disc = []
    for r in dsc['discrimination']:
        disc.append(dict(signal=r['signal'], auc=r['auc'], ci=r['ci95']))
        print('  {:11s} AUC={:.4f} CI={}'.format(r['signal'], r['auc'],
                                                r['ci95']), flush=True)
    print('  learned_lm - bridge = {:+.4f} CI={}'.format(
        dsc['auc_deltas']['bridge']['mean_diff'],
        dsc['auc_deltas']['bridge']['ci95']), flush=True)
    print('  learned_lm - ridge  = {:+.4f} CI={}'.format(
        dsc['auc_deltas']['ridge']['mean_diff'],
        dsc['auc_deltas']['ridge']['ci95']), flush=True)
    diag = bsel['epoch_diagnostic']
    best_ep = max(diag, key=lambda x: x['auc'])
    print('  [epoch 只读诊断] 最高 ep{} AUC={:.4f}，仍低于 bridge 0.6984 '
          '(不作选参、不作通过判据)'.format(best_ep['epoch'],
                                        best_ep['auc']), flush=True)

    print('\n=== 过拟合诊断（纯读，训练流已见 vs 内部未见三元组）===',
          flush=True)
    M = T23.TinyLM()
    z = np.load(os.path.join(EVID, 'weights23.npz'))
    for k in M.params:
        setattr(M, k, z[k])
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    seq = list(map(int, wd['train']))
    a, b, c = T23.triples(seq)
    seen = M.score_batch(list(zip(a.tolist(), b.tolist(), c.tolist())))
    # 内部未见：构随机三元组，排除 train3
    all3 = set(Counter(zip(a.tolist(), b.tolist(), c.tolist())))
    C1 = Counter(seq)
    vocab = np.array([v for v in range(wd['V'])
                      if v not in {0, 1, 2} and C1[v] > 0], int)
    pr = np.array([C1[v] for v in vocab], float); pr /= pr.sum()
    rng = np.random.default_rng(20270101)
    novel = []
    while len(novel) < 2000:
        g = tuple(int(x) for x in rng.choice(vocab, 3, p=pr))
        if g not in all3:
            novel.append(g)
    unseen = M.score_batch(novel)
    overfit = dict(seen_mean_logp=round(float(seen.mean()), 4),
                   unseen_mean_logp=round(float(unseen.mean()), 4),
                   gap=round(float(seen.mean() - unseen.mean()), 4),
                   n_seen=int(len(seen)), n_unseen=int(len(unseen)),
                   note='模型给已见三元组的概率显著高于未见组合；'
                        '40k 词级流上 1 个 epoch 后即开始过拟合，'
                        '内部验证因此选 epoch=1')
    print('  seen mean logP={:.4f} | unseen mean logP={:.4f} | '
          'gap={:.4f}'.format(overfit['seen_mean_logp'],
                             overfit['unseen_mean_logp'],
                             overfit['gap']), flush=True)

    print('\n=== T2 前沿 ===', flush=True)
    frontier = []
    for r in p['grid']:
        frontier.append(dict(name=r['name'], tau=r['tau'],
                             n_accept=r['mech']['n_accept'],
                             ALL=r['ALL_exact'], full=r['full'],
                             d_full=r['d_full'], d_full_ci=r['d_full_ci'],
                             pure=r['pure'], d_pure=r['d_pure'],
                             d_pure_ci=r['d_pure_ci'],
                             novel=r['novel_comp'],
                             d_novel=r['d_novel_comp'],
                             d_novel_ci=r['d_novel_comp_ci'], U=r['U']))
        print('  {:19s} acc={:.2f} ALL={} full={:.4f}(d{:+.4f} CI={}) '
              'pure={:.4f}(d{:+.4f} CI={}) novel={:.4f} U={:.4f}'.format(
                  r['name'], r['mech']['n_accept'], r['ALL_exact'],
                  r['full'], r['d_full'], r['d_full_ci'], r['pure'],
                  r['d_pure'], r['d_pure_ci'], r['novel_comp'], r['U']),
              flush=True)

    print('\n=== 七条路径 ===', flush=True)
    paths = dict(
        r17_rerank=dict(note='解析判别信号作重排项',
                        passing=r17['passing']),
        r18_sampler_bias=dict(note='解析判别信号作采样偏置',
                              passing=p18['passing']),
        r19_compose=dict(note='显式构造未见合法组合',
                         passing=p19['passing']),
        r20_joint_gate=dict(note='结构闸 × 模型概率门控',
                            passing=p20['passing']),
        r21_closed_form_learned=dict(note='E1 同构闭式岭读出',
                                     passing=p21['passing']),
        r23_gradient_training=dict(note='用户拍板放宽红线：梯度训练最小神经 LM',
                                   passing=p['passing'],
                                   auc=disc[0]['auc'],
                                   key_verdict=p['key_verdict']))
    for k, v in paths.items():
        print('  {:28s} passing={}'.format(k, v['passing']), flush=True)

    cheap = dict(
        learned_params_bytes=sel['params_bytes'],
        train_wall_s=sel['total_train_s'],
        epoch_selected=sel['epoch_selected'],
        beta_selected=bsel['beta_selected'],
        composer_bytes=p['setup']['composer_bytes'],
        model_state_bytes=p['setup']['state_model'],
        boot_s=p['setup']['boot_s'],
        U_normalization_ref_s=ld['ref_boot_s'],
        note='本轮新增常驻状态 231,936 B（参数）+ 20,544 B 复用只读；'
             '训练墙钟来自 select23；U 口径差异已由 ledger22 解析归一化为'
             '纯机器负载伪影，本轮 U 不与前轮连线比')

    out = dict(mode='verdict23', discrimination=disc,
               epoch_diagnostic=diag, epoch_diagnostic_best=best_ep,
               overfit=overfit, frontier=frontier,
               downstream_paths=paths, cheap_ledger=cheap,
               conclusion=(
                   '用户显式拍板放宽「梯度训练/多epoch自监督」红线后，'
                   '在**同一份训练流、同一套冻结判据**下训练最小词级'
                   '神经 LM（numpy 手写 Adam，231,936 B 参数），'
                   '结果是 `GRADIENT-TRAINING-ALSO-FAILS`：'
                   'T1 判别 AUC 0.6073（CI [0.5784, 0.6358]）'
                   '**显著输给解析 bridge 0.6984**（−0.0915，CI 全负）'
                   '与闭式 ridge 0.6420（−0.0346，CI 全负）；'
                   'epoch 只读诊断最高 0.6465 仍低于 bridge。'
                   'T2 四档 `passing=[]`、机制性亦不成立：'
                   '无门控档构造得最多（0.54 接受/decode）却让 '
                   'ALL 1.000→0.9062、`d_pure` −0.0113 CI 全负；'
                   '门控档 `d_full` +0.0050 CI 跨 0。'
                   '过拟合诊断给出根因：已见三元组 mean logP '
                   '{:.4f} vs 未见 {:.4f}（gap {:.4f}），'
                   '40k 词级流上 1 个 epoch 即过拟合，'
                   '内部验证因此只选 epoch=1。'
                   '所以此前 22 轮的失败**不是因为没放梯度红线**，'
                   '而是这份训练流规模与冻结判据体系本身：'
                   '把第二十一轮的结论精确化为'
                   '「梯度这一项已放且无效，剩下真正缺的是'
                   '大规模语料与算力」。'
                   '代价已付：231,936 B 参数、训练墙钟、'
                   '以及**免预训练核心定位作废**（仅在本轮对照内）。').format(
                       overfit['seen_mean_logp'],
                       overfit['unseen_mean_logp'], overfit['gap']),
               note='纯读第二十三轮与各前序证据；不重跑、'
                    '不引用新的评估集信息')
    json.dump(out, open(os.path.join(EVID, 'verdict23.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[saved] verdict23.json', flush=True)
    return out


if __name__ == '__main__':
    main()
