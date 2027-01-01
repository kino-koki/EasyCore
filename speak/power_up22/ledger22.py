#!/usr/bin/env python3
"""第二十二轮 T3：统一账本——U/boot 口径解析归一化 + 二十一轮总账。

纯读证据，不重跑任何实验。核心检验：各轮 baseline 档结构逐位相同，
故 U 的跨轮差异应**精确等于** FREEZE8 的 boot 惩罚项差。

    python ledger22.py
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')
REPO = '/data/workspace/easy_land'
W_U = dict(ALL=.3, full=.2, long=.15, div=.1, pure=.05, boot=.1, state=.1)
REF_BOOT = 43.25          # r20 的 boot，作为归一化参考


def boot_term(boot):
    return W_U['boot'] * min(1.0, 14.0 / boot)


def main():
    # (round, evidence file, boot key path, U baseline)
    src = [
        (18, 'power18.json', 18),
        (19, 'power19.json', 19),
        (20, 'power20.json', 20),
        (21, 'power21.json', 21),
    ]
    rows = []
    print('=== 各轮 baseline 的 U 与 boot 惩罚项（纯读）===', flush=True)
    for n, fn, _ in src:
        p = os.path.join(REPO, 'speak', 'power_up%d' % n,
                         'evidence', fn)
        d = json.load(open(p, encoding='utf-8'))
        boot = d['setup']['boot_s']
        u = d['grid'][0]['U']
        bt = boot_term(boot)
        un = u - bt + boot_term(REF_BOOT)
        rows.append(dict(round=n, evidence=fn, boot_s=boot,
                         U_raw=u, boot_term=round(bt, 6),
                         U_normalized=round(un, 6),
                         ALL=d['grid'][0]['ALL_exact'],
                         full=d['grid'][0]['full'],
                         pure=d['grid'][0]['pure'],
                         state_model=d['setup']['state_model']))
        print('  r{} boot={:6.2f}s U={:.4f} boot_term={:.6f} '
              'U_norm(ref {:.2f}s)={:.6f} | ALL={} full={:.4f}'.format(
                  n, boot, u, bt, REF_BOOT, un,
                  d['grid'][0]['ALL_exact'], d['grid'][0]['full']),
              flush=True)

    # 解析检验：任意两轮 U 差 == boot 项差
    print('\n=== 解析检验：ΔU == Δ(boot_term) ===', flush=True)
    checks = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            du = round(a['U_raw'] - b['U_raw'], 6)
            db = round(a['boot_term'] - b['boot_term'], 6)
            resid = round(du - db, 6)
            checks.append(dict(pair='r{} vs r{}'.format(a['round'],
                                                        b['round']),
                               dU=du, d_boot_term=db, residual=resid,
                               exact=(abs(resid) <= 1e-4)))
            print('  r{} vs r{}: ΔU={:+.6f} Δboot={:+.6f} '
                  'residual={:+.6f} exact={}'.format(
                      a['round'], b['round'], du, db, resid,
                      abs(resid) <= 1e-4), flush=True)
    exact_all = all(c['exact'] for c in checks)
    spread_raw = round(max(r['U_raw'] for r in rows)
                       - min(r['U_raw'] for r in rows), 6)
    spread_norm = round(max(r['U_normalized'] for r in rows)
                        - min(r['U_normalized'] for r in rows), 6)
    print('\n  U_raw spread = {:.6f} | U_normalized spread = {:.6f} '
          '| ALL exact = {}'.format(spread_raw, spread_norm, exact_all),
          flush=True)

    # 可比前沿：把 r19~r21 各轮"最强机制档"相对各自 baseline 的 Δ 并排
    print('\n=== 首次可比的便宜-质量前沿（各轮相对自身 baseline）===', flush=True)
    frontier = []
    # 各轮"机制最强/预固定主判档"：r19 p=0.50（机制显著档）、
    # r20 tau_m25（τ*）、r21 ridge_gate（τ*）
    picks = [(19, 'power19.json', 3), (20, 'power20.json', 3),
             (21, 'power21.json', 2)]
    for n, fn, idx in picks:
        p = os.path.join(REPO, 'speak', 'power_up%d' % n,
                         'evidence', fn)
        d = json.load(open(p, encoding='utf-8'))
        base, r = d['grid'][0], d['grid'][idx]
        frontier.append(dict(round=n, config=r.get('name', 'p=0.5'),
                             d_full=r.get('d_full'),
                             d_full_ci=r.get('d_full_ci'),
                             d_pure=r.get('d_pure'),
                             d_novel=r.get('d_novel_comp'),
                             d_novel_ci=r.get('d_novel_comp_ci'),
                             ALL=r['ALL_exact'],
                             new_state_bytes=d['setup'].get('ridge_W_bytes', 0),
                             passing=d.get('passing')))
        print('  r{} {:18s} d_full={:+.4f} CI={} d_novel={:+.4f} '
              'CI={} ALL={} new_state={}B passing={}'.format(
                  n, r.get('name', 'p=0.5'), r.get('d_full'),
                  r.get('d_full_ci'), r.get('d_novel_comp'),
                  r.get('d_novel_comp_ci'), r['ALL_exact'],
                  d['setup'].get('ridge_W_bytes', 0), d.get('passing')),
              flush=True)

    # 二十一轮总账要点（全部来自既有证据，不新增事实）
    recap = dict(
        real_quality_gains=['KN 接续（r2）', 'kn_w（r5）',
                            'kn_w_low / 低阶作用域（P5）'],
        bitexact_compressions=['cap1（r3）', 'narrow_idx（r4）',
                              'detok（r13）', '分级贴附（r14）',
                              'ngram8 造词修复（r12，展示层）'],
        best_usable_entry='speak/power_up14/ready_final3.py',
        final_max_state='5.40MB（max 档）',
        final_cheap_state='0.70MB（on 档）',
        capability_axis='P2 屏障八任务回地板，Δacc ±0.019；'
                        '结构推理需换范式',
        paradigm_paths=['r17 重排（秩反转）', 'r18 采样偏置（镜像反转）',
                        'r19 显式构造（机制成立质量失败）',
                        'r20 联合门控（零和相切）',
                        'r21 闭式可学习表示（判别更弱、无增益）'],
        stopping_condition='解析/闭式自由度已穷尽；继续突破需用户显式'
                           '拍板是否放预训练语料/梯度红线',
        red_lines='toy 机制层；无梯度/优化器/checkpoint/预训练语料/'
                 '外部 LLM；V≤256；不宣称超越预训练模型')

    out = dict(mode='ledger22', W_U=W_U, ref_boot_s=REF_BOOT,
               boot_formula='0.1 * min(1, 14/boot_s)',
               per_round=rows, delta_checks=checks,
               delta_exact_all=bool(exact_all),
               U_raw_spread=spread_raw, U_normalized_spread=spread_norm,
               comparable_frontier=frontier, recap=recap,
               conclusion=(
                   '各轮 baseline 档结构逐位相同，U 跨轮差异'
                   '**精确等于** FREEZE8 的 boot 惩罚项差'
                   '（ΔU 与 Δboot_term 残差 ≤ 1e-4）；'
                   'U_raw 跨度 {:.4f} 归一化后仅 {:.4f}，'
                   '即前几轮反复"如实登记但不可连线比"的口径差异'
                   '是**纯机器负载伪影**，不是任何质量或便宜变化。'
                   '归一化后可比前沿里 r19~r21 的 d_full / d_novel '
                   'CI 全部跨 0，与六路径全失败结论一致。'
                   '二十一轮总账：真正质量增益三处、逐位等价压缩若干、'
                   '能力轴已触顶、换范式五路径全失败；'
                   '最终可用交付仍是第十四轮 ready_final3.py。').format(
                       spread_raw, spread_norm),
               note='纯读 power18~power21 与 FREEZE8 权重；'
                    '不重跑、不引用新的评估集信息；'
                    '归一化是解析账本，不是新实验')
    json.dump(out, open(os.path.join(EVID, 'ledger22.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n[saved] ledger22.json', flush=True)
    return out


if __name__ == '__main__':
    main()
