#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""被埋没机制的**真复活验证**（第二十四轮，feat/sgc-revival 分支开发）。

上一轮只做到"登记 + 可导入"：66 项清单、compat 让 20/20 模块可加载。
但那 6 个 ``compat_required`` 模块从未被真正运行过 —— 它们自
``d5479e0`` 落盘起就因为缺会话数据底座而沉睡，连两处漏
``import os`` 都没人发现。

本模块把它们**真跑一遍**：调用各自的机制函数，对 O(1) 流式对偶、
FFT/IIR 双形式、直达 logits 通路、字典构造做数值断言，证明这些
不是死代码，机制在合成口径下仍逐位成立。

⚠️ **口径红线**：compat 的 ``run_psi2`` 是 ``numpy.default_rng`` 合成替身，
与 Tiny Shakespeare / bigram 真词表无关。本模块产出的一切数字**只证明
机制恒等式与结构属性**，不是实验复现，不得写入 evidence 作为能力结论，
不得用来判定契约的赢/平/输，也不宣称任何 bpc 或规模化质量。

    python -m easycore.revive             # 摘要
    python -m easycore.revive --json      # 机器可读
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from easycore import compat

SYNTHETIC = True
DISCLAIMER = ('Synthetic stand-in corpus via numpy.default_rng; these '
              'readings certify mechanism identities and structural '
              'properties ONLY, not experimental reproduction, not '
              'capability numbers, not contract verdicts.')

__all__ = ['SYNTHETIC', 'DISCLAIMER', 'run', 'CHECKS']


def run(verbose=True):
    """真跑被埋没机制，返回结构化读数。"""
    compat.install()
    import run_psi2 as T
    import core_sgc_lm3 as S3
    import core_sgc_lm6 as S6
    import sgc_stream_dual as SD
    import sgc_fft_dual as FD
    import sgcv6_verify as V6
    import core_forever13 as C13
    import sgc_numpy_test as SN
    import sgc_property_audit as PA
    import sgcv6_property_audit as VPA
    import sgcv6_real_cost as VRC

    t0 = time.perf_counter()
    out = dict(title='EasyCore 被埋没机制真复活验证',
               branch='feat/sgc-revival', synthetic=SYNTHETIC,
               disclaimer=DISCLAIMER,
               modules_verified=[], readings={}, checks={})
    C = out['checks']
    R = out['readings']

    COR = T.make_corpus(65)
    rg = np.random.default_rng(7000)
    arm = S3.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=128,
                        read_mode='qgate', beta=6.0)
    p = S3.init_params(rg, 65, 128)
    S3.proj(p)

    def seq(L):
        return COR['tr'][:L].reshape(1, L)

    # --- 1. O(1) 流式对偶（原本 NameError: os） -------------------------
    sd = []
    states = set()
    for L in (128, 256, 512):
        x = seq(L)
        o = arm.forward(p, x, np.zeros_like(x), train=False)
        st, state = SD.stream(arm, p, x)
        dl = float(np.abs(o['logits'] - st).max())
        dz = float(np.abs(state['Z'] - o['Z'][0, -1]).max())
        states.add(arm.state_bytes + 1)
        sd.append(dict(L=L, logits_max_abs=dl, Z_max_abs=dz,
                       state_bytes=arm.state_bytes + 1,
                       Z_shape=list(state['Z'].shape),
                       y1_shape=list(state['y1'].shape),
                       buf_shape=list(state['buf'].shape)))
    R['stream_dual'] = sd
    out['modules_verified'].append('easycore/sgc_stream_dual.py')
    C['stream_dual_bitexact'] = (
        all(r['logits_max_abs'] < 1e-10 and r['Z_max_abs'] < 1e-10
            for r in sd))
    C['stream_state_constant'] = len(states) == 1 and states == {6529}

    # --- 2. FFT 训练形式 ↔ IIR 递推（原本 ModuleNotFoundError） ---------
    fd = []
    for L in (128, 256):
        x = seq(L)
        o = arm.forward(p, x, np.zeros_like(x), train=False)
        for dt in (np.float64, np.float32):
            f = FD.fft_forward(arm, p, x, dtype=dt)
            fd.append(dict(L=L, dtype=np.dtype(dt).name,
                           logits_max_abs=float(
                               np.abs(o['logits'] - f['logits']).max()),
                           YN_max_abs=float(np.abs(o['YN'] - f['YN']).max())))
    R['fft_dual'] = fd
    out['modules_verified'].append('easycore/sgc_fft_dual.py')
    C['fft_dual_1e4'] = all(r['logits_max_abs'] < 1e-4 for r in fd)

    # FFT 卷积与二阶 IIR 递推逐位等价（独立重算，不借用 verify.py）
    u = rg.normal(size=(1, 128, 32))
    h = FD.impulse_response(arm.rho, arm.theta, 128)
    YN = FD.fft_yn(u, h)
    y1 = np.zeros((1, 16, 32)); y2 = np.zeros_like(y1)
    Yi = np.empty((1, 128, 16, 32))
    for t in range(128):
        yn = (arm.a[None, :, None] * y1 + arm.b[None, :, None] * y2
              + arm.c[None, :, None] * u[:, t:t + 1, :])
        y2, y1 = y1, yn
        Yi[:, t] = yn
    err = float(np.abs(YN - Yi).max())
    R['fft_yn_vs_iir'] = dict(max_abs=err, causal_kernel_head=float(h[0].max()))
    C['fft_yn_vs_iir'] = err < 1e-10

    # --- 3. v6 最终便宜配置的双形式复核入口 ------------------------------
    arm6 = S6.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=64, beta=6.0)
    p6 = S6.init_params(rg, 65, 64)
    S6.proj(p6)
    x6 = seq(128)
    o6 = arm6.forward(p6, x6, np.zeros_like(x6), train=False)
    f6 = V6.fft_forward(arm6, p6, x6)
    s6, st6 = V6.stream(arm6, p6, x6)
    d6 = dict(fft_logits=float(np.abs(o6['logits'] - f6['logits']).max()),
              stream_logits=float(np.abs(o6['logits'] - s6).max()),
              state_bytes=arm6.state_bytes + 1)
    R['v6_dual'] = d6
    out['modules_verified'].append('easycore/sgcv6_verify.py')
    C['v6_dual_bitexact'] = (d6['fft_logits'] < 1e-10
                             and d6['stream_logits'] < 1e-10)

    # --- 4. 零参数零状态直达 logits 检索通路 -----------------------------
    c13 = C13.DirectReadBlock(dbeta=4.0, keyids=COR['kp'])
    p13 = C13.init_params(np.random.default_rng(0), 65)
    C13.proj(p13)
    x13, y13 = seq(128), np.roll(seq(128), -1, axis=1)
    o13 = c13.forward(p13, x13, y13, train=False)
    R['direct_read'] = dict(
        extra_params=int(c13.extra_params),
        state_bytes=int(c13.state_bytes),
        logits_shape=list(o13['logits'].shape),
        finite=bool(np.isfinite(o13['logits']).all()),
        has_direct='direct' in o13, has_uk='uk' in o13,
        uk_max=float(np.max(o13['uk'])) if 'uk' in o13 else None)
    out['modules_verified'].append('easycore/core_forever13.py')
    C['direct_read_zero_extra'] = (c13.extra_params == 0
                                   and c13.state_bytes == 4096
                                   and R['direct_read']['has_direct']
                                   and R['direct_read']['finite'])

    # --- 5. 阻尼振荡基字典构造 -------------------------------------------
    sn = SN.SGCLayerNumpy(D=32, M=16)
    psi = SN.psi_matrix(64, sn.rho, sn.theta)
    K = SN.build_kernel(64, sn.rho, sn.theta, np.ones(16))
    st = sn.init_state(1)
    y = sn.step(np.zeros((1, 32)), st)
    R['dictionary'] = dict(psi_shape=list(psi.shape),
                           psi_rank=int(np.linalg.matrix_rank(psi)),
                           kernel_shape=list(np.shape(K)),
                           kernel_head=float(np.abs(np.ravel(K)[0])),
                           state_bytes=int(sn.state_bytes()),
                           step_finite=bool(np.isfinite(np.ravel(y)).all()))
    out['modules_verified'].append('easycore/sgc_numpy_test.py')
    C['dictionary_constructible'] = (
        psi.shape == (16, 64) and np.linalg.matrix_rank(psi) >= 12
        and R['dictionary']['step_finite']
        and sn.state_bytes() > 0)

    # --- 6. 三个审计/成本模块：关键函数可调用（不全量重跑） --------------
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        PA.check('revival_smoke', True, 'synthetic structural check')
    pa_ok = PA.res['revival_smoke']['status'] == 'PASS'
    vrc = VRC.make(V=65, L=128)
    vrc_ok = len(vrc) == 4 and hasattr(vrc[0], 'state_bytes')
    vpa_ok = callable(VPA.main) and callable(VPA.check)
    R['audit_modules'] = dict(
        sgc_property_audit_check=pa_ok,
        sgcv6_real_cost_make=vrc_ok,
        sgcv6_property_audit_callable=vpa_ok)
    out['modules_verified'].extend([
        'easycore/sgc_property_audit.py',
        'easycore/sgcv6_property_audit.py',
        'easycore/sgcv6_real_cost.py'])
    C['audit_modules_live'] = pa_ok and vrc_ok and vpa_ok

    # --- 7. v7 双区写入：唯一 NEEDS_REVIEW 孤儿的真机制复活 ---------------
    # core_forever7 是谱主干历代实现里最后一个既无消费者、也没有
    # CLI/external/audit 理由的模块。它把 4096 B 状态沿 DV 维切成
    # 精确区（硬覆盖）与统计区（λ 衰减软散射），解耦 v6 的写入冲突。
    # 这里用合成替身真跑，验的是机制恒等式，不是训练结果。
    import core_forever7 as F7
    blk = F7.SplitWriteBlock()
    rg7 = np.random.default_rng(1107)
    p7 = F7.init_params(rg7, 65)
    F7.proj(p7)
    L7 = 96
    x7 = seq(L7)
    Hn7, _ = F7._rms(p7['E'][x7])
    vn7 = Hn7 @ p7['Wv']
    jC7 = np.clip(F7._shift(x7, 1), 0, F7.B - 1)
    z0_7 = Hn7 @ p7['Wa']
    zt7 = blk.gA * (z0_7 + blk.qctx * F7._shift(z0_7, 1))
    zt7 = zt7 - zt7.max(-1, keepdims=True)
    ew7 = np.exp(zt7)
    pw7 = ew7 / ew7.sum(-1, keepdims=True)

    def _fwd7(block):
        return block.forward(p7, x7, np.zeros_like(x7), train=False)

    def _steps7(block):
        S = np.zeros((F7.B, F7.DV), dtype=vn7.dtype)
        acc = [S.copy()]
        for t in range(L7):
            S = block.step(S, int(jC7[0, t]), vn7[0, t], pw7[0, t])
            acc.append(S.copy())
        return np.stack(acc, axis=0)          # (L+1, B, DV)

    o7 = _fwd7(blk)
    S7 = _steps7(blk)
    d_step = float(np.abs(S7[None] - o7['S']).max())
    # 双区解耦的因果对照：改统计区超参 / 散射分布不动精确区，反之亦然
    o_lam = _fwd7(F7.SplitWriteBlock(lam=0.5))
    o_q = _fwd7(F7.SplitWriteBlock(qctx=0.0))
    d_ex_lam = float(np.abs(o7['S'][..., :F7.H]
                            - o_lam['S'][..., :F7.H]).max())
    d_ex_q = float(np.abs(o7['S'][..., :F7.H]
                          - o_q['S'][..., :F7.H]).max())
    d_st_lam = float(np.abs(o7['S'][..., F7.H:]
                            - o_lam['S'][..., F7.H:]).max())
    # 精确区每个槽 = 该槽最后一次硬覆盖写入的 vt[:H]，不被散射污染
    exact_ok = True
    for j in range(F7.B):
        hits = [t for t in range(L7) if int(jC7[0, t]) == j]
        want = (vn7[0, hits[-1], :F7.H] if hits
                else np.zeros(F7.H, dtype=vn7.dtype))
        exact_ok = exact_ok and bool(np.array_equal(S7[-1, j, :F7.H], want))
    # step 层：改 vt[:H] 不动统计区，改 vt[H:] 不动精确区
    S0 = np.zeros((F7.B, F7.DV), dtype=vn7.dtype)
    v_exact, v_stat = vn7[0, 0].copy(), vn7[0, 0].copy()
    v_exact[:F7.H] += 0.37
    v_stat[F7.H:] += 0.37
    s_a = blk.step(S0, 3, vn7[0, 0], pw7[0, 0])
    s_b = blk.step(S0, 3, v_exact, pw7[0, 0])
    s_c = blk.step(S0, 3, v_stat, pw7[0, 0])
    st_decouple = (
        float(np.abs(s_a[:, F7.H:] - s_b[:, F7.H:]).max()) == 0.0
        and float(np.abs(s_a[:, :F7.H] - s_c[:, :F7.H]).max()) == 0.0)
    # _shift / _shift_bwd 互为转置；_rms_bw 有限差分梯度检验
    A = rg7.normal(size=(1, 7, 4))
    Dd = rg7.normal(size=(1, 7, 4))
    tr = (float((A * F7._shift(Dd, 1)).sum()),
          float((F7._shift_bwd(A, 1) * Dd).sum()))
    d_transpose = abs(tr[0] - tr[1])
    a = rg7.normal(size=(2, 5))
    dl = rg7.normal(size=(2, 5))
    _, r = F7._rms(a)
    g = F7._rms_bw(a, r, dl)
    da = rg7.normal(size=a.shape)
    eps = 1e-6
    f = lambda z: float((F7._rms(z)[0] * dl).sum())
    fd7 = (f(a + eps * da) - f(a - eps * da)) / (2 * eps)
    an = float((g * da).sum())
    d_grad = abs(fd7 - an) / max(1.0, abs(fd7), abs(an))
    R['split_write'] = dict(
        L=L7, state_bytes=int(blk.state_bytes),
        S_actual_bytes=int(S7[0].nbytes),
        S_shape=list(S7.shape),
        step_vs_forward_max_abs=d_step,
        exact_vs_lam=d_ex_lam, exact_vs_qctx=d_ex_q,
        stat_vs_lam=d_st_lam,
        exact_last_write_matches=exact_ok,
        step_region_decoupled=bool(st_decouple),
        transpose_dot=list(tr), transpose_err=d_transpose,
        rms_bw_fd=fd7, rms_bw_analytic=an, rms_bw_rel_err=d_grad,
        dtype_note='state_bytes=4096 is the fp32 declaration; S dtype here '
                   'is float64, actual bytes registered separately')
    out['modules_verified'].append('easycore/core_forever7.py')
    C['split_write_step_vs_forward'] = d_step < 1e-12
    C['split_write_region_decoupled'] = (
        d_ex_lam < 1e-12 and d_ex_q < 1e-12 and d_st_lam > 1e-6
        and exact_ok and bool(st_decouple))
    C['split_write_operator_gradcheck'] = (
        d_transpose < 1e-10 and d_grad < 1e-6)
    C['split_write_state_constant'] = blk.state_bytes == 4096

    # --- 8. 汇总 ---------------------------------------------------------
    out['ALL_PASS'] = all(C.values())
    out['n_checks'] = len(C)
    out['n_modules_verified'] = len(set(out['modules_verified']))
    out['elapsed_s'] = round(time.perf_counter() - t0, 2)
    if verbose:
        print('EasyCore 被埋没机制真复活验证  (SYNTHETIC 口径)')
        for k, v in C.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        for r in sd:
            print('  stream L={:<4d} logitsΔ={:.2e} ZΔ={:.2e} state={} B'.format(
                r['L'], r['logits_max_abs'], r['Z_max_abs'], r['state_bytes']))
        print('  fft_dual 组 {} 最差 {:.2e}; fft_yn↔IIR {:.2e}'.format(
            len(fd), max(r['logits_max_abs'] for r in fd), err))
        print('  direct_read extra={} state={} B; 字典 rank={}/{}'.format(
            c13.extra_params, c13.state_bytes,
            R['dictionary']['psi_rank'], psi.shape[0]))
        print('  split_write Δ(step↔fwd)={:.2e}, 精确区解耦={:.1e}/{:.1e}, '
              '统计区随 lam Δ={:.2e}, rms_bw 相对误差={:.2e}'.format(
            d_step, d_ex_lam, d_ex_q, d_st_lam, d_grad))
        print('  {} 模块复活, {} 断言, {}s'.format(
            out['n_modules_verified'], len(C), out['elapsed_s']))
        print('ALL_PASS =', out['ALL_PASS'])
    return out


CHECKS = ('stream_dual_bitexact', 'stream_state_constant', 'fft_dual_1e4',
          'fft_yn_vs_iir', 'v6_dual_bitexact', 'direct_read_zero_extra',
          'dictionary_constructible', 'audit_modules_live',
          'split_write_step_vs_forward', 'split_write_region_decoupled',
          'split_write_operator_gradcheck', 'split_write_state_constant')


def main():
    ap = argparse.ArgumentParser(description='被埋没机制真复活验证')
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
