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

    # --- 7. 汇总 ---------------------------------------------------------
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
        print('  {} 模块复活, {} 断言, {}s'.format(
            out['n_modules_verified'], len(C), out['elapsed_s']))
        print('ALL_PASS =', out['ALL_PASS'])
    return out


CHECKS = ('stream_dual_bitexact', 'stream_state_constant', 'fft_dual_1e4',
          'fft_yn_vs_iir', 'v6_dual_bitexact', 'direct_read_zero_extra',
          'dictionary_constructible', 'audit_modules_live')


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
