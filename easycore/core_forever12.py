#!/usr/bin/env python3
"""v26（第十六轮）：v7 + 零参数 keysep 标记感知地址，削掉 V=65 双射条件。

v6 的负结果极有价值：软散射统计让纯 bpc 到 3.7614（反超 RWKV 3.7814）、
bpc 混 3.4170，但检索 EM 崩到 0.031 —— 散射会污染已被硬覆盖的槽，
硬查找不再精确。⇒ 墙的成因之一：两条读出共用状态时**写入规则互斥**。

v7 把 4,096 B = S(64×16) 沿 DV 维切成两个独立 O(1) 递推：
  精确区 S[:, :, :8]  ：硬覆盖写入 S[j,:8] ← v_t[:8]，永不散射，供 o_r 检索
  统计区 S[:, :, 8:]  ：λ 衰减 + 软散射 S ← λS + (1−λ)·p_t⊗v_t[8:]，
                        fast-weight 式累积历史统计，供 o_q 质量读出
  p_t = softmax(γA·(Hn@Wa + qctx·shift))，与检索读出共用当前 token 的因果信号。

读出 o_q = p_t @ S_stat (8维)、o_r = S_exact[jQ] (8维)，
零参数 repeat 成 32 维残差输入（不加投影、不加状态）。
"""
import numpy as np

def _ce(logits, y):
    b, L, V = logits.shape
    z = logits - logits.max(-1, keepdims=True)
    e = np.exp(z); s = e.sum(-1, keepdims=True)
    rows = np.arange(b)[:, None]; cols = np.arange(L)[None, :]
    return float(-(z - np.log(s))[rows, cols, y].mean()), e / s


def _shift(a, k=1):
    o = np.zeros_like(a)
    if k < a.shape[1]: o[:, k:] = a[:, :-k]
    return o

B = 64
DV = 16
H = 8                     # 精确区 / 统计区各 8 维
D = 32
DFF = 80
BETA = 2.0


def _rms(a, eps=1e-6):
    r = 1.0 / np.sqrt((a * a).mean(-1, keepdims=True) + eps)
    return a * r, r


def _rms_bw(a, r, dl):
    d = a.shape[-1]
    return r * dl - (r ** 3 / d) * a * (dl * a).sum(-1, keepdims=True)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _shift_bwd(dy, k=1):
    o = np.zeros_like(dy)
    if k < dy.shape[1]: o[:, :-k] = dy[:, k:]
    return o


def init_params(rng, V):
    sc = lambda *s: rng.normal(0, 0.08, s).astype(np.float64)
    return dict(E=sc(V, D), Wv=sc(D, DV), Wa=sc(D, B), Wg=sc(D),
                O=sc(D, V), W1=sc(D, DFF), W2=sc(DFF, D))


def proj(p):
    p['O'] = p['E'].T.copy()


def gradfix(g):
    g['E'] = g['E'] + g['O'].T
    g['O'][:] = 0.0
    return g


class SplitWriteBlock:
    def __init__(self, beta=BETA, gammaA=0.1, qctx=1.5, lam=0.9,
                 keyids=None, addr_mode='idmod'):
        self.beta = float(beta); self.gA = float(gammaA)
        self.qctx = float(qctx); self.lam = float(lam)
        self.B = B
        self.keyids = None if keyids is None else np.asarray(keyids, np.int64)
        self.addr_mode = addr_mode

    def _addr(self, x):
        if self.addr_mode == 'keysep' and self.keyids is not None:
            ks = np.sort(self.keyids)
            pos = np.searchsorted(ks, x)
            isk = (pos < ks.size) & (ks[np.minimum(pos, ks.size - 1)] == x)
            return np.where(isk, np.minimum(pos, ks.size - 1),
                            ks.size + (np.asarray(x) % (B - ks.size))).astype(np.int64)
        return np.clip(x, 0, B - 1).astype(np.int64)

    @property
    def state_bytes(self):
        return B * DV * 4                       # 4096 B fp32

    def step(self, S, j, vt, p):
        """流式一步：O(1) 状态。S:(B,DV), j:int, vt:(DV,), p:(B,)"""
        m = np.zeros(B, S.dtype); m[j] = 1.0
        ex = S[:, :H] * (1 - m)[:, None] + m[:, None] * vt[None, :H]
        st = self.lam * S[:, H:] + (1 - self.lam) * p[:, None] * vt[None, H:]
        return np.concatenate([ex, st], axis=-1)

    def forward(self, p, x, y, train=True):
        b, L = x.shape
        E, Wv, Wa, Wg, O, W1, W2 = (p['E'], p['Wv'], p['Wa'], p['Wg'],
                                    p['O'], p['W1'], p['W2'])
        X0 = E[x]
        Hn, rn = _rms(X0)
        vn = Hn @ Wv                                        # (b,L,DV)
        xp = _shift(x, 1)
        jC = self._addr(xp)
        ZC = np.eye(B, dtype=vn.dtype)[jC]                 # (b,L,B)
        m = ZC[:, :, :, None]
        z0 = Hn @ Wa
        zt = self.gA * (z0 + self.qctx * _shift(z0, 1)) if self.qctx else self.gA * z0
        zt = zt - zt.max(-1, keepdims=True)
        ew = np.exp(zt); pw = ew / ew.sum(-1, keepdims=True)   # (b,L,B)

        # ---- 双区递推：S[t] 是 t 时刻读出的状态 ----
        S = np.zeros((b, L + 1, B, DV), vn.dtype)
        for t in range(L):
            ex = S[:, t, :, :H] * (1 - ZC[:, t, :, None]) \
                 + ZC[:, t, :, None] * vn[:, t, None, :H]
            st = self.lam * S[:, t, :, H:] \
                 + (1 - self.lam) * pw[:, t, :, None] * vn[:, t, None, H:]
            S[:, t + 1] = np.concatenate([ex, st], axis=-1)
        Sr = S[:, :L]

        oq = np.einsum('blj,bljd->bld', pw, Sr[:, :, :, H:])   # (b,L,H) 统计读出
        jQ = self._addr(x)
        ZQ = np.eye(B, dtype=vn.dtype)[jQ]
        orr = np.einsum('blj,bljd->bld', ZQ, Sr[:, :, :, :H])  # (b,L,H) 精确读出
        gt = _sigmoid(Hn @ Wg)[:, :, None]
        cor = self.beta * gt * orr
        half = np.concatenate([oq, cor], axis=-1)               # (b,L,16)
        o = np.concatenate([half, half], axis=-1)               # (b,L,32) 零参数 repeat
        X1 = X0 + o
        Hh, r2 = _rms(X1)
        u = Hh @ W1
        act = np.maximum(u, 0.0)
        X2 = X1 + act @ W2
        HF, rF = _rms(X2)
        logits = HF @ O
        loss, prob = _ce(logits, y)
        if not train:
            return dict(loss=loss, logits=logits, state_bytes=self.state_bytes,
                        S=S, pw=pw, gt=gt)
        rows = np.arange(b)[:, None]; cols = np.arange(L)[None, :]
        dl = prob.copy(); dl[rows, cols, y] -= 1.0; dl /= (b * L)
        g = {k: np.zeros_like(z) for k, z in p.items()}
        g['O'] = np.einsum('bld,blV->dV', HF, dl)
        dX = _rms_bw(X2, rF, dl @ O.T)
        dact = dX @ W2.T
        g['W2'] = np.einsum('bld,ble->de', act, dX)
        du = dact * (u > 0)
        g['W1'] = np.einsum('bld,ble->de', Hh, du)
        dX = dX + _rms_bw(X1, r2, du @ W1.T)
        do = dX.copy()
        dhalf = do[:, :, :DV] + do[:, :, DV:]                  # repeat 的梯度相加
        doq = dhalf[:, :, :H]
        dcor = dhalf[:, :, H:]
        dcoef_r = dcor * orr
        dzg = dcoef_r.sum(-1, keepdims=True) * self.beta * gt * (1 - gt)
        g['Wg'] = np.einsum('bld,bl->d', Hn, dzg[:, :, 0])
        dHn_gate = dzg * Wg[None, None, :]
        cor_g = self.beta * gt * dcor

        # ---- 读出 → S 的梯度（按区拆分） ----
        dS_ex = ZQ[:, :, :, None] * cor_g[:, :, None, :]
        dS_st = pw[:, :, :, None] * doq[:, :, None, :]
        dp_read = np.einsum('bljd,bld->blj', Sr[:, :, :, H:], doq)

        # ---- 倒序递推反传 ----
        Gex = np.zeros((b, B, H), Sr.dtype)
        Gst = np.zeros((b, B, H), Sr.dtype)
        dp = np.zeros_like(pw)
        dvn = np.zeros_like(vn)
        for t in range(L - 1, -1, -1):
            # 精确区：S[t+1] = (1-m)S[t] + m v[:H]
            dvn[:, t, :H] = np.einsum('bjd,bj->bd', Gex, ZC[:, t])
            Gex = dS_ex[:, t] + (1 - ZC[:, t, :, None]) * Gex
            # 统计区：S[t+1] = λS[t] + (1−λ) p_t ⊗ v[H:]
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
