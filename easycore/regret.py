#!/usr/bin/env python3
"""架构第五轮：把聚合层的遗憾界写成可运行断言（而非文档里的一句话）。

背景：``_gates()`` 一直返回 ``regret_bound=log K``，但第四轮启用
``gate_mode='slot'`` 后，η=1 聚合用的 loss 向量不再是真实累积损失
``acc``，而是收缩估计 ``L_hat``。旧界**不再直接覆盖**真实聚合损失，
此前也从未被运行验证过。

本模块给出严密且可逐步重算的界。记 ``Z_t = Σ_k exp(−Lhat_t,k)``、
``w_t = exp(−Lhat_{t−1})/Z_{t−1}``、真实专家损失 ``l_t``、
代理账本差分 ``lhat_t = Lhat_t − Lhat_{t−1}``，定义

    Lhat_mix_t = −log Σ_k w_{t,k}·exp(−lhat_t,k) = log Z_{t−1} − log Z_t
    L_mix_t    = −log Σ_k w_{t,k}·exp(−l_t,k)    （真实聚合损失）
    B          = Σ_t ||lhat_t − l_t||_∞           （可测收缩偏差）

1. **望远镜恒等式**（无需 loss 非负、无需 mixability）：
   ``Σ_t Lhat_mix_t = log K − log Z_T``，
   从而 ``Σ Lhat_mix ≤ min_k Lhat_T,k + log K``。可逐位验证。

2. log-sum-exp 对 ∞-范数是 1-Lipschitz ⇒ ``|L_mix − Σ Lhat_mix| ≤ B``；
   又 ``min_k Lhat_T,k ≤ min_k L_T,k + B``，合并得

       **L_mix ≤ min_k L_k + log K + 2B**

3. 全局档 ``lhat_t == l_t`` 逐位 ⇒ B=0，退化为标准 1-mixable
   Hedge 界 ``log K``；slot 档的额外 ``2B`` 是**实测**收缩偏差代价。

诚实登记：slot 档实测 B 很大（见 evidence），所以 ``logK + 2B`` 是
平凡上界 —— 局部聚合以**失去紧遗憾保证**换取了经验能力增益。
本模块把这个代价显式化，不宣称 slot 档仍有 ``log K`` 遗憾界。

零梯度、无拟合、无新增状态；仅逐步读取既有账本，不改模型行为。
"""
import math

import numpy as np

import easy_adapt as EA

EPS = 1e-5     # 浮点累积容差（2500 步 log/exp 往返）


def _lse(a):
    """数值稳定 log Σ exp(a)。"""
    a = np.asarray(a, np.float64)
    m = float(a.max())
    return m + np.log(float(np.exp(a - m).sum()))


def _softmax_neg(Lhat):
    a = -np.asarray(Lhat, np.float64)
    return np.exp(a - _lse(a))


def guard(seq, cfg, verbose=False):
    """逐步跑 prequential 并验证 7 条断言；返回全部可复现读数。

    要求（守护强制覆盖）``share=0, evidence='off'``，使
    ``w_t = softmax(-Lhat_{t-1})`` 精确成立、无 sleeping 专家与兜底份额。
    """
    c = dict(cfg)
    c['share'] = 0.0
    c['evidence'] = 'off'
    m = EA.Easy(**c)
    K = m.K
    logK = math.log(K)
    Lhat_prev = m._loss_ledger().copy()
    lz_prev = _lse(-Lhat_prev)
    B = 0.0
    sum_wl = 0.0          # Σ w·l（专家混合期望损失，仅登记）
    sum_wlhat = 0.0       # Σ w·lhat（代理序列，仅登记）
    sum_lmix = 0.0        # 真实聚合预测器损失
    sum_lhatmix = 0.0     # 代理聚合损失（望远镜）
    max_w_dev = 0.0
    max_dev = 0.0
    n = 0
    for tok in np.asarray(seq, np.int64).ravel():
        t = int(tok)
        lp, (comps, w) = m.predict(return_parts=True)
        max_w_dev = max(max_w_dev,
                        float(np.max(np.abs(w - _softmax_neg(Lhat_prev)))))
        losses = -np.array([cc[t] for cc in comps], np.float64)
        sum_wl += float(w @ losses)
        sum_lmix += -float(EA._lognorm(lp)[t])
        m.observe(t, parts=(lp, (comps, w)))
        lhat = m._loss_ledger().copy()
        d = lhat - Lhat_prev
        dev = float(np.max(np.abs(d - losses)))
        B += dev
        max_dev = max(max_dev, dev)
        sum_wlhat += float(w @ d)
        lz = _lse(-lhat)
        sum_lhatmix += lz_prev - lz
        Lhat_prev, lz_prev = lhat, lz
        n += 1
    Lhat = Lhat_prev
    L = m.acc.copy()
    telescope = logK - lz_prev
    hedge_proxy = sum_lhatmix - float(Lhat.min())
    mix_regret = sum_lmix - float(L.min())
    bound = logK + 2.0 * B + EPS
    checks = {
        'W_IS_SOFTMAX': bool(max_w_dev <= 1e-10),
        'TELESCOPE_EXACT': bool(abs(sum_lhatmix - telescope) <= 1e-6),
        'HEDGE_PROXY': bool(hedge_proxy <= logK + EPS),
        'LIPSCHITZ': bool(abs(sum_lmix - sum_lhatmix) <= B + EPS),
        'MIX_BOUND': bool(mix_regret <= bound),
        'GLOBAL_IS_EXACT': bool((m.gate_mode == 'global') == (B <= 1e-8)),
        'MIX_LE_WL': bool(sum_lmix <= sum_wl + EPS),
    }
    out = dict(
        ALL_PASS=all(checks.values()), checks=checks, n=n, K=K,
        gate_mode=m.gate_mode, logK=round(logK, 6),
        B=round(B, 6), max_dev=round(max_dev, 6),
        max_w_dev=round(max_w_dev, 12),
        sum_lhatmix=round(sum_lhatmix, 6),
        telescope_rhs=round(telescope, 6),
        hedge_proxy_regret=round(hedge_proxy, 6),
        mix_regret=round(mix_regret, 6),
        bound_logK_2B=round(bound, 6),
        sum_wl=round(sum_wl, 6), sum_wlhat=round(sum_wlhat, 6),
        sum_lmix=round(sum_lmix, 6),
        best_expert_loss=round(float(L.min()), 6),
        best_expert=m.EXPERTS[int(np.argmin(L))],
        bound_tightness=('tight (standard Hedge logK)' if B <= 1e-8
                         else 'trivial: 2B >> logK, no tight regret guarantee'),
        note='global: B=0 -> standard Hedge logK; slot: 2B is the MEASURED '
             'shrinkage-bias cost, i.e. conditional aggregation trades the '
             'tight regret guarantee for empirical gain')
    if verbose:
        print('[regret] gate={:6s} n={} K={} B={:.3f} bound={:.3f} '
              'proxy={:.4f} mix_regret={:.4f} {}'.format(
                  out['gate_mode'], n, K, B, bound, hedge_proxy,
                  mix_regret, 'PASS' if out['ALL_PASS'] else 'FAIL'))
    return out


def suite(seq, cfg, verbose=True):
    """global 与 slot 两档对照；global 必须复现标准 log K 界。"""
    out = {}
    for gm in ('global', 'slot'):
        out[gm] = guard(seq, dict(cfg, gate_mode=gm), verbose=verbose)
    out['ALL_PASS'] = all(v['ALL_PASS'] for v in out.values()
                          if isinstance(v, dict))
    return out
