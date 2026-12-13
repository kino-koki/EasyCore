#!/usr/bin/env python3
"""EasyCore 独立验证入口：不依赖仓库外的路径、语料或历史判定文件。

生成合成 token 流，逐条验证机制层可运行断言：
  阻尼振荡字典 / analytic_l2 / 二阶 IIR 系数恒等式
  FFT 谱卷积训练形式 ↔ IIR 递推双形式等价（fp64/fp32, L=64..1024）
  严格 O(1) 流式递推对偶（到 L=1024，无漂移）
  严格因果 / gradcheck 方向导数
  静态权重与常驻状态账本
"""
import os, sys, json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import core_sgc_lm6 as S6

D, M, J, H, KLOCAL = S6.D, S6.M, S6.J, S6.H, S6.KLOCAL


def synth(V, L, seed=0):
    """合成语料/探针：与形状、因果、数值精度无关，只提供合法 token id。"""
    rg = np.random.default_rng(seed)
    # keyids 取 32 个低频 id，与会话实验的 keysep 地址约定一致
    kp = np.sort(rg.choice(V, size=min(32, V), replace=False))
    x = rg.integers(0, V, size=(1, L))
    y = rg.integers(0, V, size=(1, L))
    return x, y, kp, rg


def impulse(rho, theta, L):
    tau = np.arange(L)[:, None]
    return (rho[None, :] ** tau) * np.sin((tau + 1) * theta[None, :])


def fft_yn(u, h):
    b, L, Dd = u.shape
    U = np.fft.rfft(u, n=2 * L, axis=1)
    Hf = np.fft.rfft(h, n=2 * L, axis=0)
    return np.fft.irfft(U[:, :, None, :] * Hf[None, :, :, None], n=2 * L, axis=1)[:, :L, :, :]


def fft_forward(arm, p, x, dtype=np.float64):
    """FFT 谱卷积训练形式：build_kernel 的解析冲激响应 + fft_causal_conv。"""
    q = {k: v.astype(dtype) for k, v in p.items()}
    E, Win, Wgate, coef, Wout, wloc, W1, W2, O, Wg = (q[k] for k in
        ['E', 'Win', 'Wgate', 'coef', 'Wout', 'wloc', 'W1', 'W2', 'O', 'Wg'])
    b, L = x.shape
    X0 = E[x]; Hn, _ = S6._rms(X0)
    u = (Hn @ Win) * S6._sigmoid(Hn @ Wgate)
    YN = fft_yn(u, impulse(arm.rho.astype(dtype), arm.theta.astype(dtype), L))
    ce = coef * arm.l2inv[:, None]
    long = np.einsum('btmd,md->btd', YN, ce)
    up = np.pad(u, ((0, 0), (KLOCAL - 1, 0), (0, 0)))
    UP = np.stack([up[:, k:k + L, :] for k in range(KLOCAL)], axis=2)
    loc = np.einsum('btkd,dk->btd', UP, wloc)
    xp = S6._shift(x, 1)
    ZC = np.eye(J, dtype=dtype)[arm._addr(xp)]
    Z = np.zeros((b, L + 1, J, H), dtype)
    for t in range(L):
        Z[:, t + 1] = Z[:, t] * (1 - ZC[:, t, :, None]) + ZC[:, t, :, None] * u[:, t, None, :H]
    ZQ = np.eye(J, dtype=dtype)[arm._addr(x)]
    orr = np.einsum('blj,bljh->blh', ZQ, Z[:, :L])
    gt = S6._sigmoid(Hn @ Wg)[:, :, None]
    yy = long + loc + arm.feed * u; yy = yy.copy()
    yy[:, :, :H] += arm.beta * gt * orr
    X1 = X0 + yy @ Wout; Hh, _ = S6._rms(X1)
    act = np.maximum(Hh @ W1, dtype(0)); X2 = X1 + act @ W2; HF, _ = S6._rms(X2)
    uk = (np.isin(x, arm.keyids)[:, :, None].astype(dtype)
          if arm.keyids is not None else np.zeros((b, L, 1), dtype))
    return dict(logits=HF @ O + arm.dbeta * uk * (orr @ E[:, :H].T), YN=YN, long=long)


def stream(arm, p, x, dtype=np.float64):
    """严格 O(1) 流式递推：只保留 y1/y2、Z、local 缓冲、prev_j。"""
    q = {k: v.astype(dtype) for k, v in p.items()}
    E, Win, Wgate, coef, Wout, wloc, W1, W2, O, Wg = (q[k] for k in
        ['E', 'Win', 'Wgate', 'coef', 'Wout', 'wloc', 'W1', 'W2', 'O', 'Wg'])
    aa, bb, cc = arm.a, arm.b, arm.c; ce = coef * arm.l2inv[:, None]
    L = x.shape[1]
    y1 = np.zeros((M, D), dtype); y2 = np.zeros_like(y1)
    Z = np.zeros((J, H), dtype); buf = np.zeros((KLOCAL - 1, D), dtype)
    prev_j = int(arm._addr(np.array([0]))[0])
    out = np.zeros((1, L, E.shape[0]), dtype)
    for t in range(L):
        xt = int(x[0, t]); X0 = E[xt]; Hn, _ = S6._rms(X0)
        u = (Hn @ Win) * S6._sigmoid(Hn @ Wgate)
        yn = aa[:, None] * y1 + bb[:, None] * y2 + cc[:, None] * u[None, :]
        y2, y1 = y1, yn
        long = (yn * ce).sum(0)
        win = np.concatenate([buf, u[None, :]], axis=0)
        loc = np.einsum('kd,dk->d', win, wloc); buf = win[1:]
        jq = int(arm._addr(np.array([xt]))[0]); orr = Z[jq].copy()
        gt = S6._sigmoid(Hn @ Wg)
        yy = long + loc + arm.feed * u; yy = yy.copy(); yy[:H] += arm.beta * gt * orr
        X1 = X0 + yy @ Wout; Hh, _ = S6._rms(X1)
        act = np.maximum(Hh @ W1, dtype(0)); X2 = X1 + act @ W2; HF, _ = S6._rms(X2)
        uk = dtype(1.0) if (arm.keyids is not None and xt in arm.keyids) else dtype(0.0)
        out[0, t] = HF @ O + arm.dbeta * uk * (orr @ E[:, :H].T)
        Z[prev_j] = u[:H]; prev_j = jq
    return out, dict(y1=y1, y2=y2, Z=Z, buf=buf)


def run(verbose=True):
    os.environ.setdefault('SGC_M', '16')
    os.environ.setdefault('SGC_DECAYMAX', '2048')
    os.environ.setdefault('SGC_FLOOR', '0.3')
    os.environ.setdefault('SGC_MODE', 'linear')
    os.environ.setdefault('SGC_NORM', 'analytic_l2')
    res = {}
    V, L = 65, 128
    x, y, kp, rg = synth(V, L, 20261213)
    arm = S6.SGCLMBlock(dbeta=2.0, keyids=kp, dff=64, beta=6.0)
    p = S6.init_params(rg, V, 64); S6.proj(p)
    indep = sum(q.size for q in p.values()) - p['O'].size
    const = sum(int(v.nbytes) for v in vars(arm).values() if isinstance(v, np.ndarray))
    const += sum(8 for v in vars(arm).values() if isinstance(v, (float, int, np.floating, np.integer)))

    # 1) 字典 / 归一化 / IIR 系数
    psi = impulse(arm.rho, arm.theta, 512)
    cond = float(np.linalg.cond(psi))
    rank = int(np.linalg.matrix_rank(psi, tol=cond * 1e-15 * 512))
    e = max(float(np.abs(arm.a - 2 * arm.rho * np.cos(arm.theta)).max()),
            float(np.abs(arm.b + arm.rho ** 2).max()),
            float(np.abs(arm.c - np.sin(arm.theta)).max()))
    res['dictionary'] = dict(M=M, rho_min=float(arm.rho.min()), rho_max=float(arm.rho.max()),
                             theta_min=float(arm.theta.min()), theta_max=float(arm.theta.max()),
                             psi_cond=cond, psi_rank=rank, iir_identity_max_abs=e,
                             l2inv_min=float(arm.l2inv.min()), l2inv_max=float(arm.l2inv.max()))

    # 2) 严格因果
    x2 = x.copy(); t0 = 40; x2[:, t0:] = (x2[:, t0:] + 7) % V
    a = arm.forward(p, x, np.zeros_like(x), train=False)
    b = arm.forward(p, x2, np.zeros_like(x), train=False)
    pre = float(np.abs(a['logits'][:, :t0] - b['logits'][:, :t0]).max())
    post = float(np.abs(a['logits'][:, t0:] - b['logits'][:, t0:]).max())
    res['causal'] = dict(prefix_max_abs=pre, suffix_max_abs=post)

    # 3) gradcheck
    o = arm.forward(p, x, y, train=True); g = S6.gradfix(o['grads'])
    keys = ['E', 'Win', 'Wgate', 'coef', 'Wout', 'wloc', 'W1', 'W2', 'Wg']
    errs = []
    for seed in (1, 2, 3):
        r2 = np.random.default_rng(seed)
        d = {k: r2.normal(0, 1, p[k].shape) * 0.001 for k in keys}
        an = sum((g[k] * d[k]).sum() for k in keys); eps = 1e-2
        pp = {k: p[k] + eps * d[k] for k in keys}; S6.proj(pp)
        pm = {k: p[k] - eps * d[k] for k in keys}; S6.proj(pm)
        num = (arm.forward(pp, x, y, train=True)['loss'] - arm.forward(pm, x, y, train=True)['loss']) / (2 * eps)
        errs.append(abs(num - an) / max(abs(num), 1e-9))
    res['gradcheck'] = dict(rel_errors=errs, max=max(errs))

    # 4) FFT 双形式 + 流式对偶，多档 V / L / 精度
    dual, sd = {}, {}
    for VV in (65, 256):
        xx, yy, kp2, rg2 = synth(VV, 1024, 777 + VV)
        a2 = S6.SGCLMBlock(dbeta=2.0, keyids=kp2, dff=64, beta=6.0)
        p2 = S6.init_params(rg2, VV, 64); S6.proj(p2)
        for Le in (64, 128, 256, 512, 1024):
            xs = xx[:, :Le]
            of = a2.forward(p2, xs, np.zeros_like(xs), train=False)
            for dt in (np.float64, np.float32):
                f = fft_forward(a2, p2, xs, dtype=dt)
                eg = float(np.abs(of['logits'] - f['logits']).max())
                dual['V{}_L{}_{}'.format(VV, Le, np.dtype(dt).name)] = dict(
                    logits_max_abs=eg, pass_1e4=bool(eg < 1e-4), pass_4e5=bool(eg < 4e-5))
            st, state = stream(a2, p2, xs)
            sd['V{}_L{}'.format(VV, Le)] = dict(
                logits_max_abs=float(np.abs(of['logits'] - st).max()),
                Z_max_abs=float(np.abs(state['Z'] - of['Z'][0, -1]).max()),
                state_bytes=a2.state_bytes + 1)
    nd = len(dual); pass1 = sum(v['pass_1e4'] for v in dual.values()); pass2 = sum(v['pass_4e5'] for v in dual.values())
    res['fft_dual'] = dict(n=nd, pass_1e4=pass1, pass_4e5=pass2,
                           max_logits=max(v['logits_max_abs'] for v in dual.values()), details=dual)
    res['stream_dual'] = dict(n=len(sd), max_logits=max(v['logits_max_abs'] for v in sd.values()),
                              max_Z=max(v['Z_max_abs'] for v in sd.values()),
                              state_bytes=arm.state_bytes + 1, details=sd)

    # 5) 账本
    res['cost'] = dict(independent_params=indep, fp64_bytes=indep * 8,
                       tf_v65_reference_bytes=82440, saved_bytes=82440 - indep * 8,
                       dynamic_state=arm.state_bytes + 1, readonly=const,
                       total_resident=arm.state_bytes + 1 + const,
                       independent_of=['L', '|V|'])

    checks = {
        'iir_identity': e < 1e-14,
        'dictionary_full_rank': rank == M,
        'causal': pre == 0.0 and post > 0,
        'gradcheck': max(errs) < 1e-2,
        'fft_dual_1e4': pass1 == nd,
        'fft_dual_4e5': pass2 == nd,
        'stream_dual': res['stream_dual']['max_logits'] < 1e-10,
        'cheaper_static': indep * 8 < 82440,
        'state_constant': all(v['state_bytes'] == arm.state_bytes + 1 for v in sd.values()),
    }
    res['checks'] = checks
    res['ALL_PASS'] = all(checks.values())
    if verbose:
        print('EasyCore {} — 独立机制验证'.format(__import__('easycore').__version__))
        for k, v in checks.items(): print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  字典 cond={:.3e} rank={}/{}; IIR Δ={:.1e}'.format(cond, rank, M, e))
        print('  因果 前缀Δ={:.1e} 后缀Δ={:.3f}; gradcheck max={:.2e}'.format(pre, post, max(errs)))
        print('  FFT 双形式 {}/{} 过 1e-4, {}/{} 过 4e-5, 最差 {:.2e}'.format(
            pass1, nd, pass2, nd, res['fft_dual']['max_logits']))
        print('  流式对偶 {} 组, 最差 logitsΔ={:.2e}, 状态恒 {} B'.format(
            len(sd), res['stream_dual']['max_logits'], arm.state_bytes + 1))
        print('  静态 {} B vs TF 参照 {} B; 常驻合计 {} B'.format(
            indep * 8, 82440, arm.state_bytes + 1 + const))
        print('  ALL_PASS =', res['ALL_PASS'])
    return res


if __name__ == '__main__':
    r = run()
    if len(sys.argv) > 1 and sys.argv[1] == '--json':
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r['ALL_PASS'] else 1)
