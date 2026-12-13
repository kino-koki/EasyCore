#!/usr/bin/env python3
"""SGC v8：FFN 权重绑定 W2 = W1ᵀ，保留 content-gated dictionary readout。

v7 同时做「绑 W2 + 删 qgate」被证伪（1-seed 质量轴输 TF 0.06 bpc）。
本版只做绑定，保留 v3 的 Wq/qgate（内容依赖字典读出），
并让 dff 可压到 112 以把静态权重压到 TF 之下。

独立参数 = 14528 − dff·D + (128−dff)·2·D ... 精确：
  v3(dff) 独立 = 8320 + 64·dff   （E/Win/Wgate/coef/Wout/wloc/Wq/Wg = 8320，FFN=64·dff）
  绑定后      = 8320 + 32·dff
  dff=128 → 12416? 见下方实测账本（以 init_params 实际计数为准）
"""
import numpy as np
import core_sgc_lm3 as S3
import core_sgc_lm2 as S2
import core_forever12 as B12

D, M, KLOCAL = S3.D, S3.M, S3.KLOCAL
J, H = S3.J, S3.H


def init_params(rng, V, dff=128):
    p = S2.init_params(rng, V, dff)      # 含 Wq
    del p['W2']
    p['Wg'] = rng.normal(0, 0.08, (D,)).astype(np.float64)
    return p


def proj(p):
    p['O'] = p['E'].T.copy()


def gradfix(g):
    if 'W2' in g:
        g['W1'] += g['W2'].T
        g['W2'][:] = 0.0
    g['E'] = g['E'] + g['O'].T
    g['O'][:] = 0.0
    return g


class SGCLMBlock(S3.SGCLMBlock):
    def forward(self, p, x, y, train=True):
        q = dict(p)
        q['W2'] = p['W1'].T
        o = super().forward(q, x, y, train=train)
        if train:
            o['grads'] = gradfix(o['grads'])
        return o
