#!/usr/bin/env python3
"""SGC v7：FFN 权重绑定 W2 = W1ᵀ + 原版时不变字典读出。

攻击上一轮交出的不利总账：V=65 时主臂独立静态权重 116,224 B，
比完整 TF 的 82,440 B 贵 1.41×（params 资源轴 12/12 全输）。

思路：FFN 不是 SGC 本体特性（README 的本体是 in_proj/content_gate/
振荡字典/IIR/local/out_proj/残差），而是外层通用件 ⇒ 可动。
把 W2 绑成 W1ᵀ（与 O=Eᵀ 同类的权重绑定），FFN 参数直接减半：
  W1:(D,dff), W2=W1.T:(dff,D)  ⇒ 独立参数省 dff·D。
配合 v6 的「删掉非原版的 qgate / Wq」与 dff=128 容量不变：

  独立参数 = 9,920（fp64 79,360 B） < 完整 TF 10,305（82,440 B）

其余成分与达成 72/72 的 v3 完全一致：
  阻尼振荡字典 (linear + analytic_l2) / 二阶 IIR / content_gate /
  local / feed / out_proj / 残差 / 选择性寻址器 Z / 显式查询标记直通路 /
  RMSNorm / O=Eᵀ。
"""
import numpy as np
import core_sgc_lm6 as S6
import core_sgc_lm as S1
import core_forever12 as B12

D, M, KLOCAL = S6.D, S6.M, S6.KLOCAL
J, H = S6.J, S6.H
_ce, _rms, _rms_bw, _sigmoid = B12._ce, B12._rms, B12._rms_bw, B12._sigmoid
_shift = B12._shift


def init_params(rng, V, dff=128):
    """无 Wq（原版时不变读出）、无独立 W2（绑定）。"""
    p = S1.init_params(rng, V, dff)
    del p['W2']
    p['Wg'] = rng.normal(0, 0.08, (D,)).astype(np.float64)
    return p


def proj(p):
    p['O'] = p['E'].T.copy()


def gradfix(g):
    """W2 的梯度并回 W1（W2 = W1ᵀ ⇒ dW1 += dW2ᵀ）；O 的梯度并回 E。"""
    if 'W2' in g:
        g['W1'] += g['W2'].T
        g['W2'][:] = 0.0
    g['E'] = g['E'] + g['O'].T
    g['O'][:] = 0.0
    return g


class SGCLMBlock(S6.SGCLMBlock):
    def forward(self, p, x, y, train=True):
        # 注入绑定的 W2，让父类 forward 无需改动
        q = dict(p)
        q['W2'] = p['W1'].T
        o = super().forward(q, x, y, train=train)
        if train:
            o['grads'] = gradfix(o['grads'])
        return o
