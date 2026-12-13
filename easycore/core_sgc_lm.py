#!/usr/bin/env python3
"""纯 SGC 本体路径的语言模型臂（NumPy fp64），接进 run_psi2 同一 harness。

严格按 sgc_numpy_test.py 复刻的 sgc.py 公式：
  _init_oscillator_grid  → rho, theta（阻尼振荡基字典，冻结网格）
  build_kernel / step    → 二阶 IIR 递推 yn[t]=a·yn[t-1]+b·yn[t-2]+c·u[t]
  content_gate           → u = (Hn@Win)·sigmoid(Hn@Wgate)
  local 卷积 + feed 直连 → y = long + loc + u
  out_proj + 残差        → X1 = X0 + y@Wout

外层通用件与最终配置对等（RMSNorm / FFN / O=Eᵀ / 显式查询标记直通路），
但**不含内容寻址槽 S(64,16)、不含 QKᵀ、不含 softmax 注意力**。
直通路用 SGC 的长程读出 long 代替 orr：
    logits = HF@O + dbeta·u_t·(long @ E[:, :D]^T)

流式状态 = 2·M·D·4 + (Klocal-1)·D·4，与 L、|V| 无关；
训练用 IIR 展开（等价于 fft_causal_conv，第三轮已验证），流式用同一递推。
"""
import numpy as np
import core_forever12 as B12

D = 32
import os as _os
M = int(_os.environ.get('SGC_M', '16'))   # 振荡字典阶数（运行时可调）
KLOCAL = 4
BETA = 2.0
_ce = B12._ce
_rms = B12._rms
_rms_bw = B12._rms_bw
_sigmoid = B12._sigmoid


def init_grid(M=M, mode=None, norm=None):
    """逐行复刻 sgc.py::_init_oscillator_grid（linear + analytic_l2 为 README 推荐组合）。

    字典设计杠杆（零参数、零状态，由环境变量注入以便系统扫描）：
      SGC_DECAYMAX  最大衰减常数 lam_max（默认 8192）
      SGC_FLOOR     linear 频率下界（默认 0.3）
      SGC_MODE      logfreq / linear（默认 linear）
      SGC_NORM      analytic_l2 / none（默认 analytic_l2）
    """
    import math, os
    decay_max = float(os.environ.get('SGC_DECAYMAX', '8192'))
    floor = float(os.environ.get('SGC_FLOOR', '0.3'))
    mode = mode or os.environ.get('SGC_MODE', 'linear')
    norm = norm or os.environ.get('SGC_NORM', 'analytic_l2')
    lam = np.exp(np.linspace(math.log(1.0), math.log(decay_max), M))
    rho = np.exp(-1.0 / lam)
    if mode == 'logfreq':
        theta = np.exp(np.linspace(math.log(math.pi / max(decay_max, 2.0)),
                                   math.log(math.pi / 2 * 0.9), M))
    else:
        theta = np.linspace(floor, math.pi - floor, M)
    return rho, theta


def psi_constants(rho, theta):
    a = 2 * rho * np.cos(theta)
    b = -(rho ** 2)
    c = np.sin(theta)
    z = rho ** 2
    cc = np.cos(2 * theta)
    e = 0.5 / (1 - z) - 0.5 * (cc - z) / (1 - 2 * z * cc + z * z)
    l2inv = 1 / np.sqrt(e)
    import os
    if os.environ.get('SGC_NORM', 'analytic_l2') == 'none':
        l2inv = np.ones_like(l2inv)
    return a, b, c, l2inv


def init_params(rng, V, dff=128):
    sc = lambda *sh: rng.normal(0, 0.08, sh).astype(np.float64)
    return dict(E=sc(V, D), Win=sc(D, D), Wgate=sc(D, D),
                coef=sc(M, D), Wout=sc(D, D), wloc=sc(D, KLOCAL),
                W1=sc(D, dff), W2=sc(dff, D), O=sc(D, V))


def proj(p):
    p['O'] = p['E'].T.copy()


def gradfix(g):
    g['E'] = g['E'] + g['O'].T
    g['O'][:] = 0.0
    return g


class SGCLMBlock:
    def __init__(self, dbeta=1.0, keyids=None, dff=128):
        self.dbeta = float(dbeta)
        self.keyids = None if keyids is None else np.asarray(keyids)
        self.dff = dff
        self.rho, self.theta = init_grid()
        self.a, self.b, self.c, self.l2inv = psi_constants(self.rho, self.theta)
        self.feed = 1.0

    @property
    def state_bytes(self):
        return 2 * M * D * 4 + (KLOCAL - 1) * D * 4

    def forward(self, p, x, y, train=True):
        b, L = x.shape
        (E, Win, Wgate, coef, Wout, wloc, W1, W2, O) = (
            p['E'], p['Win'], p['Wgate'], p['coef'], p['Wout'],
            p['wloc'], p['W1'], p['W2'], p['O'])
        X0 = E[x]
        Hn, rn = _rms(X0)
        A = Hn @ Win
        gg = _sigmoid(Hn @ Wgate)
        u = A * gg                                    # content_gate（SGC 本体）

        ce = coef * self.l2inv[:, None]               # analytic_l2 归一化
        a, bb, c = self.a, self.b, self.c
        y1 = np.zeros((b, M, D)); y2 = np.zeros((b, M, D))
        YN = np.empty((b, L, M, D))
        for t in range(L):
            yn = (a[None, :, None] * y1 + bb[None, :, None] * y2
                  + c[None, :, None] * u[:, t:t + 1, :])
            y2, y1 = y1, yn
            YN[:, t] = yn
        long = np.einsum('btmd,md->btd', YN, ce)      # = fft_causal_conv(u, build_kernel)

        up = np.pad(u, ((0, 0), (KLOCAL - 1, 0), (0, 0)))
        UP = np.stack([up[:, k:k + L, :] for k in range(KLOCAL)], axis=2)  # (b,L,K,D)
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
        # 直通路
        udl = self.dbeta * uk * dl                     # (b,L,V)
        g['E'][:, :D] = np.einsum('blV,bld->Vd', udl, long)
        dlong_read = udl @ E8                          # (b,L,D)

        g['O'] = np.einsum('bld,blV->dV', HF, dl)
        dX = _rms_bw(X2, rF, dl @ O.T)
        dact = dX @ W2.T
        g['W2'] = np.einsum('bld,ble->de', act, dX)
        duf = dact * (uf > 0)
        g['W1'] = np.einsum('bld,ble->de', Hh, duf)
        dX = dX + _rms_bw(X1, r2, duf @ W1.T)

        g['Wout'] = np.einsum('bli,blj->ij', yy, dX)
        dyy = dX @ Wout.T
        dX0 = dX.copy()                                # 残差直连

        dlong_total = dyy + dlong_read
        dloc = dyy.copy()
        du = dyy * self.feed

        # local 卷积反传
        dUP = np.einsum('btd,dk->btkd', dloc, wloc)
        g['wloc'] = np.einsum('btkd,btd->dk', UP, dloc)
        dup = np.zeros_like(up)
        for k in range(KLOCAL):
            dup[:, k:k + L, :] += dUP[:, :, k, :]
        du += dup[:, KLOCAL - 1:KLOCAL - 1 + L, :]

        # 振荡字典 readout / 伴随时间递推
        g['coef'] = np.einsum('btd,btmd->md', dlong_total, YN) * self.l2inv[:, None]
        dyn_direct = dlong_total[:, :, None, :] * ce[None, None, :, :]   # (b,L,M,D)
        G = np.zeros((b, M, D))
        G_next1 = np.zeros((b, M, D)); G_next2 = np.zeros((b, M, D))
        for t in range(L - 1, -1, -1):
            G = dyn_direct[:, t] + a[None, :, None] * G_next1 + bb[None, :, None] * G_next2
            du[:, t] += np.einsum('bmd,m->bd', G, c)
            G_next2, G_next1 = G_next1, G

        # content_gate 反传
        dA = du * gg
        dzg = du * A * gg * (1 - gg)
        g['Win'] = np.einsum('bld,bld...->...', Hn, dA) if False else np.einsum('bli,blj->ij', Hn, dA)
        g['Wgate'] = np.einsum('bli,blj->ij', Hn, dzg)
        dHn = dA @ Win.T + dzg @ Wgate.T
        dX0 += _rms_bw(X0, rn, dHn)
        np.add.at(g['E'], x, dX0)
        return dict(loss=loss, grads=g)
