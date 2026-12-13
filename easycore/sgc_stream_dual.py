#!/usr/bin/env python3
"""SGC v3 严格 O(1) 流式递推对偶 + 长程漂移验证。

逐 token 递推只保留常驻状态：
  y1,y2 (M,D) 二阶 IIR 振荡状态      2·M·D·4 = 4096 B
  Z (J,H)     按地址硬覆盖状态银行     64·8·4 = 2048 B
  buf (K-1,D) local 卷积缓冲             3·32·4 = 384 B
  prev_j      上一步地址（uint8）             1 B
与整段 forward 逐位比对，覆盖 L=128/256/512/1024。
"""
import sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_sgc_lm3 as S
import run_psi2 as T

D, M, J, H, KLOCAL = S.D, S.M, S.J, S.H, S.KLOCAL


def stream(arm, p, x, dtype=np.float64):
    pp = {k: v.astype(dtype) for k, v in p.items()}
    (E, Win, Wgate, coef, Wout, wloc, W1, W2, O, Wq, Wg) = (
        pp['E'], pp['Win'], pp['Wgate'], pp['coef'], pp['Wout'],
        pp['wloc'], pp['W1'], pp['W2'], pp['O'], pp['Wq'], pp['Wg'])
    a, bb, c = arm.a, arm.b, arm.c
    ce = coef * arm.l2inv[:, None]
    L = x.shape[1]
    y1 = np.zeros((M, D), dtype); y2 = np.zeros((M, D), dtype)
    Z = np.zeros((J, H), dtype)
    buf = np.zeros((KLOCAL - 1, D), dtype)
    prev_j = int(arm._addr(np.array([0]))[0])      # _shift 零填充
    out = np.zeros((1, L, E.shape[0]), dtype)
    for t in range(L):
        xt = int(x[0, t])
        X0 = E[xt]
        Hn, _ = S._rms(X0)
        A = Hn @ Win
        u = A * S._sigmoid(Hn @ Wgate)
        zq = Hn @ Wq
        qg = S._sigmoid(zq) if arm.read_mode == 'qgate' else np.ones_like(zq)
        yn = a[:, None] * y1 + bb[:, None] * y2 + c[:, None] * u[None, :]
        y2, y1 = y1, yn
        long = (yn * ce * qg[:, None]).sum(0)
        win = np.concatenate([buf, u[None, :]], axis=0)     # (K,D)
        loc = np.einsum('kd,dk->d', win, wloc)
        buf = win[1:]

        jq = int(arm._addr(np.array([xt]))[0])
        orr = Z[jq].copy()                                  # 读出在写入之前
        gt = S._sigmoid(Hn @ Wg)
        cor = arm.beta * gt * orr
        yy = long + loc + arm.feed * u
        yy[:H] += cor
        X1 = X0 + yy @ Wout
        Hh, _ = S._rms(X1)
        act = np.maximum(Hh @ W1, dtype(0))
        X2 = X1 + act @ W2
        HF, _ = S._rms(X2)
        uk = dtype(1.0) if (arm.keyids is not None and xt in arm.keyids) else dtype(0.0)
        out[0, t] = HF @ O + arm.dbeta * uk * (orr @ E[:, :H].T)

        Z[prev_j] = u[:H]                                   # 按上一步地址硬覆盖
        prev_j = jq
    return out, dict(y1=y1, y2=y2, Z=Z, buf=buf)


def run():
    res = {}
    for V in [65, 256]:
        COR = T.make_corpus(V); rg = np.random.default_rng(7000)
        arm = S.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=128,
                           read_mode='qgate', beta=6.0)
        p = S.init_params(rg, V, 128); S.proj(p)
        for Le in [128, 256, 512, 1024]:
            oldL, oldD = T.L, T.build_std.__defaults__
            T.L = Le; T.build_std.__defaults__ = (T.BSZ, Le, T.GAP)
            probes = T.probe_set(COR, 20261208)
            T.L = oldL; T.build_std.__defaults__ = oldD
            xs = [g[0] for g in probes[:2]]
            dl, ds = [], []
            for xx in xs:
                o = arm.forward(p, xx, np.zeros_like(xx), train=False)
                st, state = stream(arm, p, xx)
                dl.append(float(np.abs(o['logits'] - st).max()))
                Zfull = o['Z'][0, -1]
                ds.append(float(np.abs(state['Z'] - Zfull).max()))
            key = f'V{V}_L{Le}'
            res[key] = dict(logits_max_abs=max(dl), Z_max_abs=max(ds),
                            state_bytes=arm.state_bytes + 1)
            print(f'{key:<16} logitsΔ={max(dl):.3e} ZΔ={max(ds):.3e}')
    return res


if __name__ == '__main__':
    r = run()
    json.dump(r, open('./sgc_流式对偶.json', 'w'), indent=1, ensure_ascii=False)
    print('→ sgc_流式对偶.json')
