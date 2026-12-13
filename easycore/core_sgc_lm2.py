#!/usr/bin/env python3
"""SGC 本体路径 v2：content-gated dictionary readout。

在 core_sgc_lm.py 的纯 IIR/振荡字典 mixer 上，把 readout 从时不变的
`long = sum_m ce[m,d]*YN[t,m,d]` 改为**当前 token 内容依赖**的字典模式门控：
    qgate = sigmoid(Hn @ Wq)                   (b,L,M)
    read[t,d] = sum_m ce[m,d] * YN[t,m,d] * qgate[t,m]
仍是 SGC 本体：状态是 IIR 的 y1/y2（2·M·D·4）+ local buffer，
无 QKᵀ、无 (L,L) 分数、无内容寻址槽 S(64,16)、无注意力模块。
新增的只有 readout 门控参数 Wq（静态权重，不占常驻状态）。
"""
import numpy as np
import core_sgc_lm as S1
import core_forever12 as B12

D, M, KLOCAL = S1.D, S1.M, S1.KLOCAL
_ce, _rms, _rms_bw, _sigmoid = B12._ce, B12._rms, B12._rms_bw, B12._sigmoid


def init_params(rng, V, dff=128):
    p = S1.init_params(rng, V, dff)
    p['Wq'] = rng.normal(0, 0.08, (D, M)).astype(np.float64)
    return p


proj = S1.proj
gradfix = S1.gradfix


class SGCLMBlock(S1.SGCLMBlock):
    def __init__(self, *a, read_mode='qgate', **kw):
        super().__init__(*a, **kw)
        self.read_mode = read_mode

    @property
    def state_bytes(self):
        return 2 * M * D * 4 + (KLOCAL - 1) * D * 4

    def forward(self, p, x, y, train=True):
        b, L = x.shape
        (E, Win, Wgate, coef, Wout, wloc, W1, W2, O, Wq) = (
            p['E'], p['Win'], p['Wgate'], p['coef'], p['Wout'],
            p['wloc'], p['W1'], p['W2'], p['O'], p['Wq'])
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

        zq = Hn @ Wq                                   # (b,L,M)
        if self.read_mode == 'qgate':
            qg = _sigmoid(zq)
        elif self.read_mode == 'softmax':
            e = np.exp(zq - zq.max(-1, keepdims=True)); qg = e / e.sum(-1, keepdims=True)
        else:
            qg = np.ones_like(zq)
        ce_eff = ce[None, :, :] * qg[:, :, :, None]    # (b,L,M,D)
        long = np.einsum('btmd,btmd->btd', YN, ce_eff)

        up = np.pad(u, ((0, 0), (KLOCAL - 1, 0), (0, 0)))
        UP = np.stack([up[:, k:k + L, :] for k in range(KLOCAL)], axis=2)
        loc = np.einsum('btkd,dk->btd', UP, wloc)
        yy = long + loc + self.feed * u
        X1 = X0 + yy @ Wout
        Hh, r2 = _rms(X1)
        uf = Hh @ W1
        act = np.maximum(uf, 0.0)
        X2 = X1 + act @ W2
        HF, rF = _rms(X2)

        E8 = E[:, :D]
        uk = (np.isin(x, self.keyids)[:, :, None].astype(u.dtype)
              if self.keyids is not None else np.zeros((b, L, 1), u.dtype))
        direct = self.dbeta * uk * (long @ E8.T)
        logits = HF @ O + direct
        loss, prob = _ce(logits, y)
        if not train:
            return dict(loss=loss, logits=logits, state_bytes=self.state_bytes,
                        YN=YN, long=long, uk=uk, u=u)
        rows = np.arange(b)[:, None]; cols = np.arange(L)[None, :]
        dl = prob.copy(); dl[rows, cols, y] -= 1.0; dl /= (b * L)

        g = {k: np.zeros_like(z) for k, z in p.items()}
        udl = self.dbeta * uk * dl
        g['E'][:, :D] = np.einsum('blV,bld->Vd', udl, long)
        dlong_read = udl @ E8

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

        dlong_total = dyy + dlong_read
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
        G = np.zeros((b, M, D))
        G_next1 = np.zeros((b, M, D)); G_next2 = np.zeros((b, M, D))
        for t in range(L - 1, -1, -1):
            G = dyn_direct[:, t] + a[None, :, None] * G_next1 + bb[None, :, None] * G_next2
            du[:, t] += np.einsum('bmd,m->bd', G, c)
            G_next2, G_next1 = G_next1, G

        dA = du * gg
        dzg = du * A * gg * (1 - gg)
        g['Win'] = np.einsum('bli,blj->ij', Hn, dA)
        g['Wgate'] = np.einsum('bli,blj->ij', Hn, dzg)
        dHn = dA @ Win.T + dzg @ Wgate.T + dHn_q
        dX0 += _rms_bw(X0, rn, dHn)
        np.add.at(g['E'], x, dX0)
        return dict(loss=loss, grads=g)
