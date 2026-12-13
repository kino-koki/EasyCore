#!/usr/bin/env python3
"""v27（第十八轮）：词表版 fc8_l05 + 零额外参数「门控直达 logits」检索通路。

诊断（本轮实测）：真扩词表下归一化 bpc 稳（0.53/0.62/0.54），
语言建模没崩；检索 EM 从 0.9062 掉到 0.3750/0.2031 的唯一原因是
**正确 value 在 V 个 logits 里的排名** 0.2/65 → 4.6/256 → 20.1/1024
—— 检索读出 orr 只经"残差→FFN→RMSNorm→HF→Eᵀ"间接影响 logits，
V 变大时被 V 个候选词稀释；且 V=1024 时 key_pool 在训练集只出现 1 次，
E[key] 几乎未被训练。

v27 唯一改动（零额外参数、零额外状态、零 |V| 相关新增表）：
    logits = HF @ O  +  dbeta · u_t · (orr_t @ E[:, :8]^T)
    u_t    = 1[x_t ∈ kp]          长度 32 冻结数组，第十四轮同一查询标记
其中 E[:, :8]^T 就是输出码本 O=Eᵀ 的前 8 行 —— **复用已有参数，不新增**。
⇒ 检索读出沿"写入时对齐的码本前 8 维"直达 logits，且 E[:, :8]
通过反向梯度与 orr 协同适应（正是第十四轮 v7 赢在 E/Oᵀ 绑定的机制）。
"""
import numpy as np
import core_forever12 as B12

init_params = B12.init_params
proj = B12.proj
B, DV, H, D, BETA = B12.B, B12.DV, B12.H, B12.D, B12.BETA
_ce = B12._ce
_rms = B12._rms
_rms_bw = B12._rms_bw
_sigmoid = B12._sigmoid
_shift = B12._shift
_shift_bwd = B12._shift_bwd
gradfix = B12.gradfix


class DirectReadBlock(B12.SplitWriteBlock):
    def __init__(self, *a, dbeta=4.0, **kw):
        super().__init__(*a, **kw)
        self.dbeta = float(dbeta)

    @property
    def extra_params(self): return 0      # 复用 E[:, :8]，零新增

    def forward(self, p, x, y, train=True):
        b, L = x.shape
        E, Wv, Wa, Wg, O, W1, W2 = (p['E'], p['Wv'], p['Wa'], p['Wg'],
                                    p['O'], p['W1'], p['W2'])
        X0 = E[x]
        Hn, rn = _rms(X0)
        vn = Hn @ Wv
        xp = _shift(x, 1)
        ZC = np.eye(B, dtype=vn.dtype)[self._addr(xp)]
        z0 = Hn @ Wa
        zt = self.gA * (z0 + self.qctx * _shift(z0, 1)) if self.qctx else self.gA * z0
        zt = zt - zt.max(-1, keepdims=True)
        ew = np.exp(zt); pw = ew / ew.sum(-1, keepdims=True)

        S = np.zeros((b, L + 1, B, DV), vn.dtype)
        for t in range(L):
            ex = S[:, t, :, :H] * (1 - ZC[:, t, :, None]) \
                 + ZC[:, t, :, None] * vn[:, t, None, :H]
            st = self.lam * S[:, t, :, H:] \
                 + (1 - self.lam) * pw[:, t, :, None] * vn[:, t, None, H:]
            S[:, t + 1] = np.concatenate([ex, st], axis=-1)
        Sr = S[:, :L]

        oq = np.einsum('blj,bljd->bld', pw, Sr[:, :, :, H:])
        ZQ = np.eye(B, dtype=vn.dtype)[self._addr(x)]
        orr = np.einsum('blj,bljd->bld', ZQ, Sr[:, :, :, :H])
        gt = _sigmoid(Hn @ Wg)[:, :, None]
        cor = self.beta * gt * orr
        half = np.concatenate([oq, cor], axis=-1)
        o = np.concatenate([half, half], axis=-1)
        X1 = X0 + o
        Hh, r2 = _rms(X1)
        u = Hh @ W1
        act = np.maximum(u, 0.0)
        X2 = X1 + act @ W2
        HF, rF = _rms(X2)

        E8 = E[:, :H]                                   # (V,H) 复用已有参数
        uk = np.isin(x, self.keyids)[:, :, None].astype(vn.dtype) \
             if self.keyids is not None else np.zeros((b, L, 1), vn.dtype)
        direct = self.dbeta * uk * (orr @ E8.T)          # (b,L,V)
        logits = HF @ O + direct
        loss, prob = _ce(logits, y)
        if not train:
            return dict(loss=loss, logits=logits, state_bytes=self.state_bytes,
                        S=S, pw=pw, gt=gt, orr=orr, uk=uk, direct=direct)
        rows = np.arange(b)[:, None]; cols = np.arange(L)[None, :]
        dl = prob.copy(); dl[rows, cols, y] -= 1.0; dl /= (b * L)

        g = {k: np.zeros_like(z) for k, z in p.items()}
        # 直达通路：对 E[:, :8] 与 orr 的梯度（零新增参数）
        udl = self.dbeta * uk * dl                       # (b,L,V)
        g['E'][:, :H] = np.einsum('blV,blh->Vh', udl, orr)
        dorr_direct = udl @ E8                           # (b,L,H)
        g['O'] = np.einsum('bld,blV->dV', HF, dl)
        dX = _rms_bw(X2, rF, dl @ O.T)
        dact = dX @ W2.T
        g['W2'] = np.einsum('bld,ble->de', act, dX)
        du = dact * (u > 0)
        g['W1'] = np.einsum('bld,ble->de', Hh, du)
        dX = dX + _rms_bw(X1, r2, du @ W1.T)
        do = dX.copy()
        dhalf = do[:, :, :DV] + do[:, :, DV:]
        doq = dhalf[:, :, :H]
        dcor = dhalf[:, :, H:]
        dcoef_r = dcor * orr
        dzg = dcoef_r.sum(-1, keepdims=True) * self.beta * gt * (1 - gt)
        g['Wg'] = np.einsum('bld,bl->d', Hn, dzg[:, :, 0])
        dHn_gate = dzg * Wg[None, None, :]
        cor_g = self.beta * gt * dcor + dorr_direct

        dS_ex = ZQ[:, :, :, None] * cor_g[:, :, None, :]
        dS_st = pw[:, :, :, None] * doq[:, :, None, :]
        dp_read = np.einsum('bljd,bld->blj', Sr[:, :, :, H:], doq)
        Gex = np.zeros((b, B, H), Sr.dtype)
        Gst = np.zeros((b, B, H), Sr.dtype)
        dp = np.zeros_like(pw); dvn = np.zeros_like(vn)
        for t in range(L - 1, -1, -1):
            dvn[:, t, :H] = np.einsum('bjd,bj->bd', Gex, ZC[:, t])
            Gex = dS_ex[:, t] + (1 - ZC[:, t, :, None]) * Gex
            dp[:, t] = (1 - self.lam) * np.einsum('bjd,bd->bj', Gst, vn[:, t, H:])
            dvn[:, t, H:] = (1 - self.lam) * np.einsum('bjd,bj->bd', Gst, pw[:, t])
            Gst = dS_st[:, t] + self.lam * Gst
        dp = dp + dp_read
        dss = pw * (dp - (pw * dp).sum(-1, keepdims=True))
        dWt = dss * self.gA
        if self.qctx:
            dWt = dWt + self.qctx * _shift_bwd(dWt, 1)
        g['Wa'] = np.einsum('bld,blj->dj', Hn, dWt)
        dHn_wa = dWt @ Wa.T
        g['Wv'] = np.einsum('bld,blj->dj', Hn, dvn)
        dHn = dvn @ Wv.T + dHn_gate + dHn_wa
        dX0 = dX + _rms_bw(X0, rn, dHn)
        np.add.at(g['E'], x, dX0)
        return dict(loss=loss, grads=g)
