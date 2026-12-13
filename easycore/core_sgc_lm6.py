#!/usr/bin/env python3
"""SGC v6：回归「原本 SGC」的时不变字典读出 + 更窄 FFN，把静态权重压下去。

上一轮交出的不利总账：V=65 时主臂独立静态权重 116,224 B，
比完整 TF 的 82,440 B **贵 1.41×**（params 资源轴 12/12 全输）。
大头是 FFN W1/W2 = 8,192 参数（占独立参数 56%），其次是 v2 加的
readout 门控 Wq (32,16)=512。

而 v2 的 qgate **不是原本 SGC 的特性**：原版 readout 是时不变
`long = sum_m ce[m,d]·YN[t,m,d]`。删掉它既省 512 参数，
又让实现更贴近 sgc.py 本体。

本模块保留 v3 的全部其余成分：
  阻尼振荡字典 (linear + analytic_l2) / 二阶 IIR / content_gate /
  local 卷积 / feed / out_proj / 残差 / 选择性寻址器 Z(J,H)
  + 显式查询标记直通路 / RMSNorm / FFN / O=Eᵀ。
只做两件事：
  1. long 回到时不变字典读出（无 Wq、无逐位置 qgate）
  2. dff 由 harness 注入，可窄到 64
"""
import numpy as np
import core_sgc_lm3 as S3
import core_sgc_lm as S1
import core_forever12 as B12

D, M, KLOCAL = S3.D, S3.M, S3.KLOCAL
J, H = S3.J, S3.H
_ce, _rms, _rms_bw, _sigmoid = B12._ce, B12._rms, B12._rms_bw, B12._sigmoid
_shift = B12._shift


def init_params(rng, V, dff=128):
    """= S1.init_params + Wg（sidecar 门），**无 Wq**。"""
    p = S1.init_params(rng, V, dff)
    p['Wg'] = rng.normal(0, 0.08, (D,)).astype(np.float64)
    return p


proj = S1.proj
gradfix = S1.gradfix


class SGCLMBlock(S3.SGCLMBlock):
    def __init__(self, *a, **kw):
        # 强制时不变读出；不调用 S2 的 qgate 初始化逻辑之外的东西
        super().__init__(*a, **kw)
        self.read_mode = 'fixed'

    def forward(self, p, x, y, train=True):
        b, L = x.shape
        (E, Win, Wgate, coef, Wout, wloc, W1, W2, O, Wg) = (
            p['E'], p['Win'], p['Wgate'], p['coef'], p['Wout'],
            p['wloc'], p['W1'], p['W2'], p['O'], p['Wg'])
        X0 = E[x]
        Hn, rn = _rms(X0)
        A = Hn @ Win
        gg = _sigmoid(Hn @ Wgate)
        u = A * gg

        ce = coef * self.l2inv[:, None]
        a, bb, c = self.a, self.b, self.c
        y1 = np.zeros((b, M, D)); y2 = np.zeros((b, M, D))
        YN = np.empty((b, L, M, D))
        for t in range(L):
            yn = (a[None, :, None] * y1 + bb[None, :, None] * y2
                  + c[None, :, None] * u[:, t:t + 1, :])
            y2, y1 = y1, yn
            YN[:, t] = yn
        long = np.einsum('btmd,md->btd', YN, ce)     # 原版时不变字典读出

        up = np.pad(u, ((0, 0), (KLOCAL - 1, 0), (0, 0)))
        UP = np.stack([up[:, k:k + L, :] for k in range(KLOCAL)], axis=2)
        loc = np.einsum('btkd,dk->btd', UP, wloc)

        xp = _shift(x, 1)
        ZC = np.eye(J, dtype=u.dtype)[self._addr(xp)]
        Z = np.zeros((b, L + 1, J, H), u.dtype)
        for t in range(L):
            Z[:, t + 1] = (Z[:, t] * (1 - ZC[:, t, :, None])
                           + ZC[:, t, :, None] * u[:, t, None, :H])
        ZQ = np.eye(J, dtype=u.dtype)[self._addr(x)]
        orr = np.einsum('blj,bljh->blh', ZQ, Z[:, :L])
        gt = _sigmoid(Hn @ Wg)[:, :, None]
        cor = self.beta * gt * orr

        yy = long + loc + self.feed * u
        yy = yy.copy()
        yy[:, :, :H] += cor
        X1 = X0 + yy @ Wout
        Hh, r2 = _rms(X1)
        uf = Hh @ W1
        act = np.maximum(uf, 0.0)
        X2 = X1 + act @ W2
        HF, rF = _rms(X2)

        E8 = E[:, :H]
        uk = (np.isin(x, self.keyids)[:, :, None].astype(u.dtype)
              if self.keyids is not None else np.zeros((b, L, 1), u.dtype))
        direct = self.dbeta * uk * (orr @ E8.T)
        logits = HF @ O + direct
        loss, prob = _ce(logits, y)
        if not train:
            return dict(loss=loss, logits=logits, state_bytes=self.state_bytes,
                        YN=YN, long=long, Z=Z, orr=orr, uk=uk, u=u)
        rows = np.arange(b)[:, None]; cols = np.arange(L)[None, :]
        dl = prob.copy(); dl[rows, cols, y] -= 1.0; dl /= (b * L)

        g = {k: np.zeros_like(z) for k, z in p.items()}
        udl = self.dbeta * uk * dl
        g['E'][:, :H] = np.einsum('blV,blh->Vh', udl, orr)
        dorr_direct = udl @ E8

        g['O'] = np.einsum('bld,blV->dV', HF, dl)
        dX = _rms_bw(X2, rF, dl @ O.T)
        dact = dX @ W2.T
        g['W2'] = np.einsum('bld,ble->de', act, dX)
        duf = dact * (uf > 0)
        g['W1'] = np.einsum('bld,ble->de', Hh, duf)
        dX = dX + _rms_bw(X1, r2, duf @ W1.T)
        g['Wout'] = np.einsum('bli,blj->ij', yy, dX)
        dyy = dX @ Wout.T
        dX0 = dX.copy()

        dcor = dyy[:, :, :H]
        dzg = (dcor * orr).sum(-1) * self.beta * gt[:, :, 0] * (1 - gt[:, :, 0])
        g['Wg'] = np.einsum('bld,bl->d', Hn, dzg)
        dHn_gate = dzg[:, :, None] * Wg[None, None, :]
        dorr_res = dcor * self.beta * gt

        dlong_total = dyy.copy()
        dloc = dyy.copy()
        du = dyy * self.feed

        dUP = np.einsum('btd,dk->btkd', dloc, wloc)
        g['wloc'] = np.einsum('btkd,btd->dk', UP, dloc)
        dup = np.zeros_like(up)
        for k in range(KLOCAL):
            dup[:, k:k + L, :] += dUP[:, :, k, :]
        du += dup[:, KLOCAL - 1:KLOCAL - 1 + L, :]

        # 时不变字典 readout 反传
        g['coef'] = np.einsum('btd,btmd->md', dlong_total, YN) * self.l2inv[:, None]
        dyn_direct = dlong_total[:, :, None, :] * ce[None, None, :, :]
        G1 = np.zeros((b, M, D))
        Gn1 = np.zeros((b, M, D)); Gn2 = np.zeros((b, M, D))
        for t in range(L - 1, -1, -1):
            G1 = dyn_direct[:, t] + a[None, :, None] * Gn1 + bb[None, :, None] * Gn2
            du[:, t] += np.einsum('bmd,m->bd', G1, c)
            Gn2, Gn1 = Gn1, G1

        cor_grad = dorr_direct + dorr_res
        dS_ex = ZQ[:, :, :, None] * cor_grad[:, :, None, :]
        Gex = np.zeros((b, J, H), u.dtype)
        for t in range(L - 1, -1, -1):
            du[:, t, :H] += np.einsum('bjh,bj->bh', Gex, ZC[:, t])
            Gex = dS_ex[:, t] + (1 - ZC[:, t, :, None]) * Gex

        dA = du * gg
        dzgg = du * A * gg * (1 - gg)
        g['Win'] = np.einsum('bli,blj->ij', Hn, dA)
        g['Wgate'] = np.einsum('bli,blj->ij', Hn, dzgg)
        dHn = dA @ Win.T + dzgg @ Wgate.T + dHn_gate
        dX0 += _rms_bw(X0, rn, dHn)
        np.add.at(g['E'], x, dX0)
        return dict(loss=loss, grads=g)
