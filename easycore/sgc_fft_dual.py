#!/usr/bin/env python3
"""最终 dm 配置下 SGC 原本「FFT 谱卷积训练 / 二阶 IIR 流式」双形式等价实测。

README 核心机制断言：用 torch.fft 谱卷积训练（O(L log L)）+ 递推流式推理
（O(1) 状态），两者等价（check_dual_form，1e-4 阈值；README 首页声称
fp32 L<=512 误差 <4e-5）。第三轮在默认核上验过，但**最终达成 72/72 的
dm 配置（M=16, decay_max=2048, linear, analytic_l2, qgate）从未验过**，
且 qgate 是逐位置门控，必须确认它不破坏 FFT 训练形式。

做法：把 v3 的 IIR 递推 YN 用解析冲激响应 + rfft 卷积重算：
  h_m[tau] = rho_m^tau · sin((tau+1)·theta_m)      （c=sin(theta) 的二阶 IIR 冲激响应）
  YN_fft[b,:,m,d] = fft_causal_conv(u[b,:,d], h_m)
  long = einsum(YN_fft, coef·l2inv·qg)             逐位置门控，O(L·M·D)
再整段 logits 与 v3.forward 比对。
"""
import sys, json, time, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_sgc_lm3 as S3
import run_psi2 as T
import core_sgc_lm as S1

D, M, KLOCAL = S3.D, S3.M, S3.KLOCAL
J, H = S3.J, S3.H


def impulse_response(rho, theta, L):
    """sgc.py::build_kernel 的字典部分：K[tau,m] = rho^tau sin((tau+1)theta)。"""
    tau = np.arange(L)[:, None]
    return (rho[None, :] ** tau) * np.sin((tau + 1) * theta[None, :])


def fft_yn(u, h):
    """sgc.py::fft_causal_conv，对每个 (b,m,d) 独立 rfft(n=2L) 相乘 + irfft。"""
    b, L, Dd = u.shape
    Mm = h.shape[1]
    U = np.fft.rfft(u, n=2 * L, axis=1)                       # (b,2L//2+1,D)
    Hf = np.fft.rfft(h, n=2 * L, axis=0)                      # (2L//2+1,M)
    out = np.fft.irfft(U[:, :, None, :] * Hf[None, :, :, None], n=2 * L, axis=1)
    return out[:, :L, :, :]                                    # (b,L,M,D)


def fft_forward(arm, p, x, dtype=np.float64):
    """用 FFT 训练形式重算 v3 的整段 logits（逐位置门控仍保留）。"""
    pp = {k: v.astype(dtype) for k, v in p.items()}
    (E, Win, Wgate, coef, Wout, wloc, W1, W2, O, Wq, Wg) = (
        pp['E'], pp['Win'], pp['Wgate'], pp['coef'], pp['Wout'],
        pp['wloc'], pp['W1'], pp['W2'], pp['O'], pp['Wq'], pp['Wg'])
    b, L = x.shape
    X0 = E[x]
    Hn, _ = S3._rms(X0)
    u = (Hn @ Win) * S3._sigmoid(Hn @ Wgate)

    h = impulse_response(arm.rho.astype(dtype), arm.theta.astype(dtype), L)
    YN = fft_yn(u, h)
    zq = Hn @ Wq
    qg = (S3._sigmoid(zq) if arm.read_mode == 'qgate' else np.ones_like(zq))
    ce = coef * arm.l2inv[:, None]
    long = np.einsum('btmd,btmd->btd', YN, ce[None, :, :] * qg[:, :, :, None])

    up = np.pad(u, ((0, 0), (KLOCAL - 1, 0), (0, 0)))
    UP = np.stack([up[:, k:k + L, :] for k in range(KLOCAL)], axis=2)
    loc = np.einsum('btkd,dk->btd', UP, wloc)
    xp = S3._shift(x, 1)
    ZC = np.eye(J, dtype=dtype)[arm._addr(xp)]
    Z = np.zeros((b, L + 1, J, H), dtype)
    for t in range(L):
        Z[:, t + 1] = (Z[:, t] * (1 - ZC[:, t, :, None])
                       + ZC[:, t, :, None] * u[:, t, None, :H])
    ZQ = np.eye(J, dtype=dtype)[arm._addr(x)]
    orr = np.einsum('blj,bljh->blh', ZQ, Z[:, :L])
    gt = S3._sigmoid(Hn @ Wg)[:, :, None]
    yy = long + loc + arm.feed * u
    yy = yy.copy(); yy[:, :, :H] += arm.beta * gt * orr
    X1 = X0 + yy @ Wout
    Hh, _ = S3._rms(X1)
    act = np.maximum(Hh @ W1, dtype(0))
    X2 = X1 + act @ W2
    HF, _ = S3._rms(X2)
    uk = (np.isin(x, arm.keyids)[:, :, None].astype(dtype)
          if arm.keyids is not None else np.zeros((b, L, 1), dtype))
    logits = HF @ O + arm.dbeta * uk * (orr @ E[:, :H].T)
    return dict(logits=logits, YN=YN, long=long, u=u, qg=qg)


def run():
    os.environ.setdefault('SGC_M', '16')
    os.environ.setdefault('SGC_DECAYMAX', '2048')
    os.environ.setdefault('SGC_FLOOR', '0.3')
    os.environ.setdefault('SGC_MODE', 'linear')
    os.environ.setdefault('SGC_NORM', 'analytic_l2')
    res = {}
    for V in [65, 256, 1024]:
        COR = T.make_corpus(V)
        rg = np.random.default_rng(7000)
        arm = S3.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=128,
                            read_mode='qgate', beta=6.0)
        p = S3.init_params(rg, V, 128); S3.proj(p)
        for Le in [64, 128, 256, 512, 1024]:
            oldL, oldD = T.L, T.build_std.__defaults__
            T.L = Le; T.build_std.__defaults__ = (T.BSZ, Le, T.GAP)
            probes = T.probe_set(COR, 20261208)
            T.L = oldL; T.build_std.__defaults__ = oldD
            x = probes[0][0]
            o = arm.forward(p, x, np.zeros_like(x), train=False)
            for dt in [np.float64, np.float32]:
                f = fft_forward(arm, p, x, dtype=dt)
                eY = float(np.abs(o['YN'] - f['YN']).max())
                eL = float(np.abs(o['long'] - f['long']).max())
                eG = float(np.abs(o['logits'] - f['logits']).max())
                # 相对量：logits rms
                rms = float(np.sqrt((o['logits'] ** 2).mean()))
                k = f'V{V}_L{Le}_{np.dtype(dt).name}'
                res[k] = dict(YN_max_abs=eY, long_max_abs=eL, logits_max_abs=eG,
                              logits_rel=eG / rms, logits_rms=rms,
                              check_dual_form_1e4=bool(eG < 1e-4),
                              readme_4e5=bool(eG < 4e-5))
                print(f'{k:<24} YNΔ={eY:.3e} longΔ={eL:.3e} logitsΔ={eG:.3e} '
                      f'rel={eG/rms:.3e} 1e-4={"PASS" if eG<1e-4 else "FAIL"} '
                      f'4e-5={"PASS" if eG<4e-5 else "FAIL"}', flush=True)
    # FFT 训练形式 vs IIR 递推形式的复杂度增长（同一组 u，单进程）
    wall = {}
    COR = T.make_corpus(65); rg = np.random.default_rng(7000)
    arm = S3.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=128, read_mode='qgate', beta=6.0)
    p = S3.init_params(rg, 65, 128); S3.proj(p)
    for Le in [128, 256, 512, 1024, 2048]:
        oldL, oldD = T.L, T.build_std.__defaults__
        T.L = Le; T.build_std.__defaults__ = (T.BSZ, Le, T.GAP)
        x = T.probe_set(COR, 20261208)[0][0]
        T.L = oldL; T.build_std.__defaults__ = oldD
        X0 = p['E'][x]; Hn, _ = S3._rms(X0)
        u = (Hn @ p['Win']) * S3._sigmoid(Hn @ p['Wgate'])
        h = impulse_response(arm.rho, arm.theta, Le)
        t0 = time.perf_counter()
        for _ in range(3): Yf = fft_yn(u, h)
        tf = (time.perf_counter() - t0) / 3
        t0 = time.perf_counter()
        for _ in range(3):
            y1 = np.zeros((u.shape[0], M, D)); y2 = np.zeros_like(y1)
            Yi = np.empty((u.shape[0], Le, M, D))
            for t in range(Le):
                yn = (arm.a[None, :, None] * y1 + arm.b[None, :, None] * y2
                      + arm.c[None, :, None] * u[:, t:t + 1, :])
                y2, y1 = y1, yn; Yi[:, t] = yn
        ti = (time.perf_counter() - t0) / 3
        wall[str(Le)] = dict(fft_s=round(tf, 5), iir_s=round(ti, 5),
                             ratio=round(ti / tf, 3),
                             YN_max_abs=float(np.abs(Yf - Yi).max()))
        print(f'复杂度 L={Le:<5} FFT={tf*1e3:7.2f}ms  IIR={ti*1e3:7.2f}ms  '
              f'IIR/FFT={ti/tf:.2f}  YNΔ={np.abs(Yf-Yi).max():.2e}', flush=True)
    return res, wall


if __name__ == '__main__':
    r, w = run()
    json.dump(dict(dual=r, complexity=w),
              open('./sgc_FFT双形式等价.json', 'w'), indent=1, ensure_ascii=False)
    print('→ sgc_FFT双形式等价.json')
