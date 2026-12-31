#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可移植兼容层：把"会话内存档"模块变成 clone 环境可导入（第二十三轮）。

**它不是复现实验、不是数据底座、不产出任何实验数字。**

翻 main 历史时发现 ``easycore/`` 下 20 个模块有 6 个在 clone 环境
直接 import 会失败，两类原因：

1. ``import run_psi2 as T`` —— 会话数据底座。仓库里虽有
   ``harness/run_psi2.py``，但它又依赖 ``live_test``、
   ``core_forever14..22``、``core_sgc_lm4/5`` 等**仓库内不存在**的模块，
   以及 ``vocab.json`` / ``corpus.txt``。因此不可能靠加 sys.path 解决。
2. ``sgc_stream_dual.py`` 与 ``sgcv6_real_cost.py`` 用了 ``os`` 却漏了
   ``import os``（长期无人运行，bug 一直埋着）。

本模块提供 ``install()``：

  * 向 ``sys.modules`` 注册一个**合成替身** ``run_psi2``，接口与
    ``harness/run_psi2.py`` 一致（``make_corpus`` / ``build_std`` /
    ``probe_set`` / ``L`` / ``GAP`` / ``BSZ`` / ``LR`` / ``STEPS``），
    但语料来自 ``numpy.default_rng`` 合成 token 流；
  * 向 ``builtins`` 注入 ``os``，补齐两个模块的漏导入。

效果：``registry.doctor_all(compat=True)`` 可达 20/20 导入。
局限必须说清：替身的语料分布与 Tiny Shakespeare 无关，用它跑出的
任何 bpc / 判定 / 账本数字**一律不得**写进 evidence 或当作结论；
它只用于"模块结构可加载、符号可查询、机制代码可被检视"。

用法::

    import easycore.compat as C
    C.install()
    import sgc_stream_dual       # 现在可用
"""
from __future__ import annotations

import builtins
import os
import sys
import types

import numpy as np

SYNTHETIC = True
__all__ = ['SYNTHETIC', 'install', 'is_installed', 'stub']

_L, _GAP, _BSZ, _LR, _STEPS = 128, 96, 4, 0.02, 800
_INSTALLED = False


def _make_corpus(V):
    """合成语料：形状/接口对齐 harness/run_psi2.py，分布无关。"""
    rg = np.random.default_rng(9000 + int(V))
    ids = rg.integers(0, V, size=8192, dtype=np.int64)
    tr, va = ids[:7372], ids[7372:]
    cnt = np.bincount(tr, minlength=V)
    kp = np.argsort(cnt)[:min(32, V)].astype(np.int64)
    return dict(V=V, ids=ids, tr=tr, va=va, kp=kp,
                n_unique=int(len(np.unique(va))))


def _build_std(COR, rng, bsz=_BSZ, L=_L, min_gap=_GAP):
    V, ids, kp = COR['V'], COR['tr'], COR['kp']
    nn = ids.size
    xs = np.empty((bsz, L), np.int64)
    ys = np.empty((bsz, L), np.int64)
    mask = np.zeros((bsz, L), bool)
    for b in range(bsz):
        k = int(kp[rng.integers(0, len(kp))])
        v = int(rng.integers(0, V))
        while v == k:
            v = int(rng.integers(0, V))
        st = int(rng.integers(0, nn - L - 2))
        seg = ids[st:st + L + 1].copy()
        repl = (k + 7) % V
        while repl in kp:
            repl = (repl + 1) % V
        seg[np.isin(seg, kp)] = repl
        p = int(rng.integers(2, max(3, L - min_gap - 8)))
        seg[p] = k
        seg[p + 1] = v
        qlo = p + 2 + min_gap
        if qlo >= L:
            qlo = max(p + 2, L - 2)
        q = int(rng.integers(qlo, L)) if qlo < L else L - 1
        seg[q] = k
        if q + 1 <= L:
            seg[q + 1] = v
        xs[b], ys[b] = seg[:-1], seg[1:]
        if q < L:
            mask[b, q] = True
    return xs, ys, mask


def _probe_set(COR, seed, n_probe=64, key_source='pool', leak=False):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_probe):
        if key_source == 'pool':
            x, y, m = _build_std(COR, rng, bsz=1)
        else:
            V, va = COR['V'], COR['va']
            L = _L
            k = int(rng.integers(0, V))
            v = int(rng.integers(0, V))
            while v == k:
                v = int(rng.integers(0, V))
            st = int(rng.integers(0, va.size - L - 2))
            seg = va[st:st + L + 1].copy()
            p = int(rng.integers(2, max(3, L - _GAP - 8)))
            seg[p], seg[p + 1] = k, v
            qlo = p + 2 + _GAP
            q = int(rng.integers(qlo, L)) if qlo < L else L - 1
            seg[q] = k
            if q + 1 <= L:
                seg[q + 1] = v
            x, y, m = seg[:-1][None], seg[1:][None], np.zeros((1, L), bool)
            if q < L:
                m[0, q] = True
        if leak:
            rl = np.random.default_rng(31337)
            y = np.where(m, rl.integers(0, COR['V'], size=y.shape), y)
        out.append((x, y, m))
    return out


def stub():
    """构造合成替身模块（不注册到 sys.modules）。"""
    m = types.ModuleType('run_psi2')
    m.__doc__ = ('SYNTHETIC stand-in for the session data harness; '
                 'NOT a reproduction of the original corpus.')
    m.SYNTHETIC = True
    m.L, m.GAP, m.BSZ, m.LR, m.STEPS = _L, _GAP, _BSZ, _LR, _STEPS
    m.LN2 = float(np.log(2.0))
    m.make_corpus = _make_corpus
    m.build_std = _build_std
    m.probe_set = _probe_set
    return m


def install():
    """安装兼容层；幂等。返回本次是否首次安装。"""
    global _INSTALLED
    if not hasattr(builtins, 'os'):
        builtins.os = os
    if 'run_psi2' not in sys.modules:
        sys.modules['run_psi2'] = stub()
    first = not _INSTALLED
    _INSTALLED = True
    return first


def is_installed():
    return _INSTALLED


if __name__ == '__main__':
    install()
    print('compat installed; synthetic =', SYNTHETIC,
          '; run_psi2 =', sys.modules['run_psi2'].__doc__)
