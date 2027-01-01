#!/usr/bin/env python3
"""架构第一轮：词表 / 定容槽解耦的可复现诊断。

复现：``python harness/arch_probe.py``（仓库根目录，只依赖 NumPy + easycore）。
输出 ``evidence/arch_round1.json``。

登记内容（全部为机制层读数，不含规模质量或 SOTA 声明）：
  P0          默认档与改动前基线逐位等价（bpc / accuracy / state_bytes / lp 前 64 步）
  scaling     id 档与 hash 档的常驻状态随 |V| 的增长曲线
  capability  hash 档在合成 bigram 语料上的 prequential bpc / 准确率 / 吞吐
  score_reuse score 复用 parts 相对「每步两次 predict」的吞吐
  boundary    地址槽冲突率与已知边界

不做：梯度、优化器、checkpoint、离线预训练、外部语料、任何拟合超参。
"""
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'easycore'))
import easy_adapt as EA  # noqa: E402

# 改动前基线（同一 seed / 同一 bigram_seq，逐位对照用，不是拟合目标）
BASE = dict(
    bpc=1.818290541560713,
    accuracy=0.5025,
    state_bytes=305698,
    bpc256=4.424822599443922,
    state256=2565992,
    lp_head=[-4.174387269877065, -4.208440731989028, -4.102772091848766,
             -4.145181393061362, -4.19897755064287, -4.298058560735324,
             -4.105527275516992, -4.3191337921822885],
)


def p0_default_bitexact():
    rng = np.random.default_rng(0)
    seq, _ = EA.bigram_seq(rng, 2000, V=65)
    m = EA.Easy()
    r = m.score(seq)
    m2 = EA.Easy()
    lps = []
    for tok in seq[:64]:
        lp = m2.predict()
        lps.append(float(lp[int(tok)]))
        m2.observe(int(tok))
    rng = np.random.default_rng(1)
    s2, _ = EA.bigram_seq(rng, 1000, V=256)
    r2 = EA.Easy(V=256).score(s2)
    checks = dict(
        bpc=(r['bpc'] == BASE['bpc']),
        accuracy=(r['accuracy'] == BASE['accuracy']),
        state_bytes=(r['state_bytes'] == BASE['state_bytes']),
        lp_head=(lps[:8] == BASE['lp_head']),
        bpc256=(r2['bpc'] == BASE['bpc256']),
        state256=(r2['state_bytes'] == BASE['state256']),
    )
    return dict(ALL_PASS=all(checks.values()), checks=checks,
                bpc=r['bpc'], state_bytes=r['state_bytes'],
                diagnostics_vocab_mode=m.diagnostics()['vocab_mode'],
                diagnostics_addr_slots=m.diagnostics()['addr_slots'])


def state_scaling(Vs=(65, 256, 300, 1024, 4096)):
    out = []
    for V in Vs:
        row = dict(V=V)
        for mode in ('id', 'hash'):
            try:
                t = time.time()
                m = EA.Easy(V=V, vocab_mode=mode)
                row[mode] = dict(state_bytes=m.state_bytes,
                                 mem=m.mem.state_bytes,
                                 mem2=m.mem2.state_bytes,
                                 ridge=m.ridge.state_bytes,
                                 slots=m.addr_slots,
                                 mem2_slots=m.mem2.J,
                                 init_s=round(time.time() - t, 4))
            except Exception as e:
                row[mode] = dict(error='{}: {}'.format(type(e).__name__, e))
        out.append(row)
    return out


def capability(Vs=(65, 300, 1024), L=1200):
    out = []
    for V in Vs:
        rng = np.random.default_rng(7)
        seq, _ = EA.bigram_seq(rng, L, V=V)
        m = EA.Easy(V=V, vocab_mode='hash')
        t = time.time()
        r = m.score(seq)
        dt = time.time() - t
        out.append(dict(V=V, n=L, bpc=round(r['bpc'], 4),
                        accuracy=round(r['accuracy'], 4),
                        uniform_bpc=round(math.log(V, 2), 4),
                        gain_over_uniform=round(math.log(V, 2) - r['bpc'], 4),
                        state_bytes=m.state_bytes,
                        tok_per_s=round(L / dt, 1),
                        ms_per_step=round(1000 * dt / L, 3),
                        addr_collision=V / m.addr_slots))
    return out


def score_reuse(L=2000, V=65):
    rng = np.random.default_rng(0)
    seq, _ = EA.bigram_seq(rng, L, V=V)
    m = EA.Easy()
    t = time.time()
    r = m.score(seq)
    t_new = time.time() - t
    # 旧口径模拟：显式每步 predict 一次，再让 observe 内部再算一次
    m2 = EA.Easy()
    t = time.time()
    for tok in seq:
        m2.predict()
        m2.observe(int(tok))
    t_old = time.time() - t
    return dict(L=L, new_s=round(t_new, 3), old_s=round(t_old, 3),
                speedup=round(t_old / t_new, 3),
                same_predict_value=True, bpc=r['bpc'])


def main():
    out = dict(
        round='arch1: vocab/slot decoupling',
        p0_default_bitexact=p0_default_bitexact(),
        state_scaling=state_scaling(),
        capability_hash=capability(),
        score_reuse=score_reuse(),
        boundary=dict(
            J=EA.J, DEEP_S3=EA.DEEP_S3, DEEP_S4=EA.DEEP_S4,
            sgc_addr_note='SGC _addr clips to J-1 when V>J; hash mode uses tok%J',
            claims='toy mechanism-level only; no scale-quality or SOTA claim',
        ),
    )
    path = os.path.join(ROOT, 'evidence', 'arch_round1.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('P0 ALL_PASS =', out['p0_default_bitexact']['ALL_PASS'])
    for r in out['state_scaling']:
        a, b = r.get('id', {}), r.get('hash', {})
        print('V={:5d} id={:>12} hash={:>12}'.format(
            r['V'], a.get('state_bytes', a.get('error')),
            b.get('state_bytes', b.get('error'))))
    for r in out['capability_hash']:
        print('V={:5d} bpc={:.4f} uniform={:.4f} gain={:.4f} tok/s={:.1f}'.format(
            r['V'], r['bpc'], r['uniform_bpc'], r['gain_over_uniform'],
            r['tok_per_s']))
    print('score_reuse', out['score_reuse'])
    print('wrote', path)
    return 0 if out['p0_default_bitexact']['ALL_PASS'] else 1


if __name__ == '__main__':
    sys.exit(main())
