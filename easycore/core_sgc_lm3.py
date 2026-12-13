#!/usr/bin/env python3
"""SGC 主 mixer + 选择性寻址器（README §3 架构响应），接进同一 harness。

保留纯 SGC 本体的全部算子：
  _init_oscillator_grid（阻尼振荡基字典 rho/theta）
  二阶 IIR 递推 yn=a·y1+b·y2+c·u（等价于 fft_causal_conv(u, build_kernel)）
  content_gate / local 卷积 / feed / out_proj / 残差
长程谱卷积输出 long 承担语言建模质量轴。

精确检索由 README 自己写的「O(1) 状态作为选择性寻址器 + sidecar 精确引用」提供：
  Z:(J=64,H=8) 按 keysep 地址硬覆盖（等价于振荡字典中 rho→0 的退化模式）
  orr = Z[addr(x_t)]，直通路 logits += dbeta·u_t·(orr @ E[:, :8]^T)

状态：IIR y1/y2 2·M·D·4 = 4096 B + Z 64·8·4 = 2048 B + local 384 B = 6528 B，
与 L、|V| 无关；无 QKᵀ、无 (L,L) 分数、无注意力模块。
"""
import numpy as np
import core_sgc_lm2 as S2
import core_forever12 as B12

D, M, KLOCAL = S2.D, S2.M, S2.KLOCAL
J, H = 64, 8
BETA = 2.0
_ce, _rms, _rms_bw, _sigmoid = B12._ce, B12._rms, B12._rms_bw, B12._sigmoid
_shift = B12._shift


def init_params(rng, V, dff=128):
    p = S2.init_params(rng, V, dff)
    p['Wg'] = rng.normal(0, 0.08, (D,)).astype(np.float64)
    return p


proj = S2.proj
gradfix = S2.gradfix


class SGCLMBlock(S2.SGCLMBlock):
    def __init__(self, *a, beta=BETA, **kw):
        super().__init__(*a, **kw)
        self.beta = float(beta)
        self.ks = np.sort(self.keyids) if self.keyids is not None else None

    def _addr(self, x):
        if self.ks is None:
            return np.clip(x, 0, J - 1).astype(np.int64)
        pos = np.searchsorted(self.ks, x)
        isk = (pos < self.ks.size) & (self.ks[np.minimum(pos, self.ks.size - 1)] == x)
        return np.where(isk, np.minimum(pos, self.ks.size - 1),
                        self.ks.size + (np.asarray(x) % (J - self.ks.size))).astype(np.int64)

    @property
    def state_bytes(self):
        return 2 * M * D * 4 + J * H * 4 + (KLOCAL - 1) * D * 4

    def forward(self, p, x, y, train=True):
        b, L = x.shape
        (E, Win, Wgate, coef, Wout, wloc, W1, W2, O, Wq, Wg) = (
            p['E'], p['Win'], p['Wgate'], p['coef'], p['Wout'],
            p['wloc'], p['W1'], p['W2'], p['O'], p['Wq'], p['Wg'])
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

        zq = Hn @ Wq
        if self.read_mode == 'qgate':
            qg = _sigmoid(zq)
        elif self.read_mode == 'softmax':
            e = np.exp(zq - zq.max(-1, keepdims=True)); qg = e / e.sum(-1, keepdims=True)
        else:
            qg = np.ones_like(zq)
        ce_eff = ce[None, :, :] * qg[:, :, :, None]
        long = np.einsum('btmd,btmd->btd', YN, ce_eff)

        up = np.pad(u, ((0, 0), (KLOCAL - 1, 0), (0, 0)))
        UP = np.stack([up[:, k:k + L, :] for k in range(KLOCAL)], axis=2)
        loc = np.einsum('btkd,dk->btd', UP, wloc)

        # 选择性寻址器：按 keysep 地址硬覆盖的振荡状态银行
        xp = _shift(x, 1)
        ZC = np.eye(J, dtype=u.dtype)[self._addr(xp)]
        Z = np.zeros((b, L + 1, J, H), u.dtype)
        for t in range(L):
            Z[:, t + 1] = (Z[:, t] * (1 - ZC[:, t, :, None])
                           + ZC[:, t, :, None] * u[:, t, None, :H])
        Sr = Z[:, :L]
        ZQ = np.eye(J, dtype=u.dtype)[self._addr(x)]
        orr = np.einsum('blj,bljh->blh', ZQ, Sr)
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

        # readout 门控反传
        dce_eff = dlong_total[:, :, None, :] * YN
        g['coef'] = np.einsum('btmd,btm->md', dce_eff, qg) * self.l2inv[:, None]
        dqg = np.einsum('btmd,md->btm', dce_eff, ce)
        if self.read_mode == 'qgate':
            dzq = dqg * qg * (1 - qg)
        elif self.read_mode == 'softmax':
            dzq = qg * (dqg - (qg * dqg).sum(-1, keepdims=True))
        else:
            dzq = np.zeros_like(dqg)
        g['Wq'] = np.einsum('bli,blm->im', Hn, dzq)
        dHn_q = dzq @ Wq.T

        dyn_direct = dlong_total[:, :, None, :] * ce_eff
        G1 = np.zeros((b, M, D))
        Gn1 = np.zeros((b, M, D)); Gn2 = np.zeros((b, M, D))
        for t in range(L - 1, -1, -1):
            G1 = dyn_direct[:, t] + a[None, :, None] * Gn1 + bb[None, :, None] * Gn2
            du[:, t] += np.einsum('bmd,m->bd', G1, c)
            Gn2, Gn1 = Gn1, G1

        # 选择性寻址器反传
        cor_g = dorr_direct + dorr_res
        dS_ex = ZQ[:, :, :, None] * cor_g[:, :, None, :]
        Gex = np.zeros((b, J, H), u.dtype)
        for t in range(L - 1, -1, -1):
            du[:, t, :H] += np.einsum('bjh,bj->bh', Gex, ZC[:, t])
            Gex = dS_ex[:, t] + (1 - ZC[:, t, :, None]) * Gex

        dA = du * gg
        dzgg = du * A * gg * (1 - gg)
        g['Win'] = np.einsum('bli,blj->ij', Hn, dA)
        g['Wgate'] = np.einsum('bli,blj->ij', Hn, dzgg)
        dHn = dA @ Win.T + dzgg @ Wgate.T + dHn_q + dHn_gate
        dX0 += _rms_bw(X0, rn, dHn)
        np.add.at(g['E'], x, dX0)
        return dict(loss=loss, grads=g)
