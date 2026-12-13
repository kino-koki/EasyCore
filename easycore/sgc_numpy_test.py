#!/usr/bin/env python3
"""独立实测：用 NumPy 复刻 easycore/core/arch/sgc.py 的核心算子，验证 README 的机制断言。

不装 torch（沙盒 500 MB、无 GPU），改为按 sgc.py / docs/SGC_CORE.md 的公式逐条重写：
  build_kernel      K[tau,d] = sum_m coef[m,d] rho^tau sin((tau+1)theta)
  fft_causal_conv   rfft(n=2L) 频域相乘 + irfft
  step IIR          y[t] = a y[t-1] + b y[t-2] + c u[t], a=2 rho cos(theta), b=-rho^2, c=sin(theta)
  streaming_state_bytes = 2*M*D*4 + (K-1)*D*4 + (evidence_gate?4:0)

检查项：
  1. FFT/IIR 双形式等价（L=8..512, fp32）→ 对照 README「L<=512 误差<4e-5」与
     scripts/validate_imports.py::check_dual_form 的 1e-4 阈值
  2. 完整层（RMSNorm/in_proj/content_gate/long/local/inst/out_proj/残差）
     整段 forward vs 逐 token step 的端到端等价
  3. 严格因果（改动 x[t0] 不影响输出 <t0）
  4. 状态字节与 L 无关，并对标 SGC_CORE.md 的 536,580 B
  5. 振荡字典 Psi(L=512,M) 的条件数/数值秩：logfreq vs linear
  6. 注入幅度随 L 漂移：kernel_norm=none vs analytic_l2
"""
import json, math
import numpy as np

F = np.float32
OUT = './sgc_numpy_results.json'

def init_grid(M, decay_max=8192.0, mode='logfreq', floor=0.3):
    """逐行复刻 sgc.py::_init_oscillator_grid。"""
    lam = np.exp(np.linspace(math.log(1.0), math.log(max(decay_max, 2.0)), M)).astype(F)
    rho = np.exp(-1.0 / lam).astype(F)
    if mode == 'logfreq':
        theta = np.exp(np.linspace(math.log(math.pi / max(decay_max, 2.0)),
                                   math.log(math.pi / 2 * 0.9), M)).astype(F)
    elif mode == 'linear':
        theta = np.linspace(floor, math.pi - floor, M).astype(F)
    else:
        raise ValueError(mode)
    return rho, theta

def psi_l2_inv(rho, theta):
    """sgc.py::_psi_l2_inv 闭式：||psi||^2_oo = 1/2/(1-z) - 1/2 (c-z)/(1-2zc+z^2)。"""
    z = (rho ** 2).astype(np.float64)
    c = np.cos(2 * theta.astype(np.float64))
    e = 0.5 / (1 - z) - 0.5 * (c - z) / (1 - 2 * z * c + z * z)
    return (1 / np.sqrt(e)).astype(F)

def psi_matrix(L, rho, theta):
    tau = np.arange(L, dtype=F)[None, :]
    return (np.exp(np.log(rho)[:, None].astype(F) * tau)
            * np.sin((tau + 1) * theta[:, None].astype(F))).astype(F)

def coef_eff(coef, rho, theta, norm):
    return coef if norm == 'none' else (coef * psi_l2_inv(rho, theta)[:, None]).astype(F)

def build_kernel(L, rho, theta, coef, norm='none'):
    """sgc.py::build_kernel → (L,D) fp32。"""
    psi = psi_matrix(L, rho, theta)
    return (coef_eff(coef, rho, theta, norm).T @ psi).T.astype(F)

def fft_causal_conv(u, K):
    """sgc.py::fft_causal_conv。u:(B,L,D), K:(L,D)。"""
    B, L, D = u.shape
    cU = np.fft.rfft(u.astype(F), n=2 * L, axis=1)
    cK = np.fft.rfft(K.astype(F), n=2 * L, axis=0)[None, :, :]
    return np.fft.irfft(cU * cK, n=2 * L, axis=1)[:, :L, :].astype(F)

def iir_long(u, rho, theta, coef, norm='none'):
    """sgc.py::step 的二阶 IIR 递推 + readout。"""
    B, L, D = u.shape
    M = len(rho)
    a = (2 * rho * np.cos(theta)).astype(F)
    b = (-(rho ** 2)).astype(F)
    c = np.sin(theta).astype(F)
    ce = coef_eff(coef, rho, theta, norm)
    y1 = np.zeros((B, M, D), F); y2 = np.zeros((B, M, D), F)
    out = np.empty((B, L, D), F)
    for t in range(L):
        yn = (a[None, :, None] * y1 + b[None, :, None] * y2
              + c[None, :, None] * u[:, t:t + 1, :]).astype(F)
        y2, y1 = y1, yn
        out[:, t, :] = np.einsum('bmd,md->bd', yn, ce).astype(F)
    return out

# ---------------- 完整层（端到端对偶） ----------------
class SGCLayerNumpy:
    def __init__(self, D=32, M=32, local_kernel=4, mode='logfreq', norm='none', seed=0):
        rg = np.random.default_rng(seed)
        sc = lambda *s: rg.normal(0, 0.08, s).astype(F)
        self.D, self.M, self.K, self.mode, self.norm = D, M, local_kernel, mode, norm
        self.rho, self.theta = init_grid(M, mode=mode)
        self.coef = sc(M, D)
        self.Win, self.Wgate, self.Wout = sc(D, D), sc(D, D), sc(D, D)
        self.feed = np.ones(D, F)
        self.wloc = sc(D, local_kernel)
        self.out_scale = F(1.0)
        self.eps = 1e-6

    def rms(self, h):
        r = (1.0 / np.sqrt((h * h).mean(-1, keepdims=True) + self.eps)).astype(F)
        return h * r

    def gated(self, x):
        h = self.rms(x.astype(F))
        u = h @ self.Win
        return (u * (1 / (1 + np.exp(-(h @ self.Wgate))))).astype(F)

    def local_full(self, u):
        L = u.shape[1]
        up = np.pad(u, ((0, 0), (self.K - 1, 0), (0, 0)))
        out = np.empty_like(u)
        for t in range(L):
            out[:, t, :] = np.einsum('bkd,dk->bd', up[:, t:t + self.K, :], self.wloc).astype(F)
        return out

    def local_step(self, u_t, buf):
        win = np.concatenate([buf, u_t[:, None, :]], axis=1)   # (B,K,D)
        return np.einsum('bkd,dk->bd', win, self.wloc).astype(F), win[:, 1:, :]

    def full(self, x):
        u = self.gated(x)
        L = u.shape[1]
        K = build_kernel(L, self.rho, self.theta, self.coef, self.norm)
        long = fft_causal_conv(u, K)
        y = long + self.local_full(u) + u * self.feed[None, None, :]
        return (x + self.out_scale * (y @ self.Wout)).astype(F)

    def init_state(self, B):
        return dict(y1=np.zeros((B, self.M, self.D), F),
                    y2=np.zeros((B, self.M, self.D), F),
                    buf=np.zeros((B, self.K - 1, self.D), F))

    def step(self, x_t, st):
        u = self.gated(x_t[:, None, :])[:, 0, :]
        a = (2 * self.rho * np.cos(self.theta)).astype(F)
        b = (-(self.rho ** 2)).astype(F)
        c = np.sin(self.theta).astype(F)
        ce = coef_eff(self.coef, self.rho, self.theta, self.norm)
        yn = (a[None, :, None] * st['y1'] + b[None, :, None] * st['y2']
              + c[None, :, None] * u[:, None, :]).astype(F)
        st['y2'], st['y1'] = st['y1'], yn
        long = np.einsum('bmd,md->bd', yn, ce).astype(F)
        loc, st['buf'] = self.local_step(u, st['buf'])
        y = long + loc + u * self.feed[None, :]
        return (x_t + self.out_scale * (y @ self.Wout)).astype(F)

    def state_bytes(self, B=1, evidence_gate=False):
        return 2 * self.M * self.D * B * 4 + (self.K - 1) * self.D * B * 4 + (4 * B if evidence_gate else 0)

# ---------------- 实验 ----------------
def run():
    out = dict(meta=dict(date='2026-12-12', method='NumPy fp32 复刻 sgc.py 公式，非 torch 运行',
                         source='kino-koki/SimplCore main, simplcore/core/arch/sgc.py + docs/SGC_CORE.md'),
               dual_scan=[], e2e=[], causality=[], state=[], dictionary=[], drift=[], psi_norm=[])
    Ls = [8, 16, 32, 64, 128, 256, 512]

    # 1. 长程路径 FFT vs IIR 长度扫描
    for mode in ['logfreq', 'linear']:
        for knorm in ['none', 'analytic_l2']:
            for M in [32, 64]:
                for seed in [0, 1, 2]:
                    rg = np.random.default_rng(seed + 100)
                    rho, theta = init_grid(M, mode=mode)
                    coef = rg.normal(0, 0.08, (M, 32)).astype(F)
                    for L in Ls:
                        u = rg.normal(0, 1, (2, L, 32)).astype(F)
                        K = build_kernel(L, rho, theta, coef, knorm)
                        a = fft_causal_conv(u, K)
                        b = iir_long(u, rho, theta, coef, knorm)
                        d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
                        rel = d / max(float(np.abs(a).max()), 1e-12)
                        rms = float(np.sqrt((a.astype(np.float64) ** 2).mean()))
                        out['dual_scan'].append(dict(mode=mode, kernel_norm=knorm, M=M, seed=seed,
                                                     L=L, max_abs=round(d, 9), rel=round(rel, 8),
                                                     rms_long=round(rms, 5)))
    # 2. 完整层端到端对偶
    for mode in ['logfreq', 'linear']:
        for knorm in ['none', 'analytic_l2']:
            for seed in [0, 1, 2]:
                for L in [8, 32, 128, 512]:
                    lay = SGCLayerNumpy(mode=mode, norm=knorm, seed=seed)
                    rg = np.random.default_rng(seed + 7); x = rg.normal(0, 1, (1, L, 32)).astype(F)
                    full = lay.full(x)
                    st = lay.init_state(1); steps = [lay.step(x[:, t, :], st) for t in range(L)]
                    stream = np.stack(steps, axis=1)
                    d = float(np.abs(full.astype(np.float64) - stream.astype(np.float64)).max())
                    out['e2e'].append(dict(mode=mode, kernel_norm=knorm, seed=seed, L=L,
                                           max_abs=round(d, 9), pass_1e4=bool(d < 1e-4),
                                           pass_4e5=bool(d < 4e-5)))
    # 3. 严格因果
    for mode in ['logfreq', 'linear']:
        lay = SGCLayerNumpy(mode=mode, seed=3)
        rg = np.random.default_rng(99); x = rg.normal(0, 1, (1, 64, 32)).astype(F)
        y = lay.full(x)
        x2 = x.copy(); t0 = 40; x2[:, t0:, :] += F(0.7)
        y2 = lay.full(x2)
        d_pre = float(np.abs(y[:, :t0].astype(np.float64) - y2[:, :t0].astype(np.float64)).max())
        d_post = float(np.abs(y[:, t0:].astype(np.float64) - y2[:, t0:].astype(np.float64)).max())
        lay2 = SGCLayerNumpy(mode=mode, seed=3); st = lay2.init_state(1)
        ys = np.stack([lay2.step(x[:, t, :], st) for t in range(64)], 1)
        st2 = lay2.init_state(1)
        xs = np.stack([lay2.step(x2[:, t, :], st2) for t in range(64)], 1)
        ds_pre = float(np.abs(ys[:, :t0].astype(np.float64) - xs[:, :t0].astype(np.float64)).max())
        out['causality'].append(dict(mode=mode, t0=t0, full_pre_delta=d_pre, full_post_delta=round(d_post, 6),
                                     stream_pre_delta=ds_pre, strict_bitwise=bool(d_pre == 0 and ds_pre == 0),
                                     causal_pass_repo_1e5=bool(d_pre < 1e-5 and ds_pre == 0),
                                     note='full 前缀变化为 fp32 FFT 重排噪声（1 ulp 级），仓库 check_causality 容差 1e-5；流式严格 0'))
    # 4. 状态字节
    for M, D, Kloc, ev in [(64, 1024, 4, True), (32, 32, 4, False), (64, 32, 4, False)]:
        lay = SGCLayerNumpy(D=D, M=M, local_kernel=Kloc)
        out['state'].append(dict(M=M, D=D, local_kernel=Kloc, evidence_gate=ev,
                                 bytes=lay.state_bytes(1, ev),
                                 formula='2*M*D*4 + (K-1)*D*4 + (4 if evidence_gate else 0)',
                                 independent_of_L=True))
    # 5. 字典条件数 / 数值秩（Psi = sin((t+1)theta), L=512，仓库守护口径）
    for mode in ['logfreq', 'linear']:
        for M in [16, 32, 64, 128]:
            rho, theta = init_grid(M, mode=mode)
            P = psi_matrix(512, rho, theta).astype(np.float64)
            # 守护口径：Psi=sin((t+1)theta)，不含 rho
            P0 = np.sin((np.arange(512, dtype=np.float64)[:, None] + 1) * theta[None, :].astype(np.float64))
            sv = np.linalg.svd(P0, compute_uv=False)
            rank = int((sv > sv[0] * 1e-7).sum())
            out['dictionary'].append(dict(mode=mode, M=M, L=512, cond=float(sv[0] / sv[-1]),
                                          numerical_rank=rank, rank_ratio=round(rank / M, 3),
                                          psi_with_rho_cond=float(np.linalg.svd(P, compute_uv=False)[0] /
                                                                  np.linalg.svd(P, compute_uv=False)[-1])))
    # 6. 注入幅度随 L 漂移（对照 sgc.py 注释：L=8->256 时 none 的 rms 增长 2.82x）
    for mode in ['logfreq', 'linear']:
        for knorm in ['none', 'analytic_l2']:
            rg = np.random.default_rng(2026)
            rho, theta = init_grid(64, mode=mode)
            coef = rg.normal(0, 0.08, (64, 32)).astype(F)
            rms = {}
            for L in [8, 32, 128, 256, 512]:
                u = rg.normal(0, 1, (4, L, 32)).astype(F)
                K = build_kernel(L, rho, theta, coef, knorm)
                rms[L] = round(float(np.sqrt((fft_causal_conv(u, K).astype(np.float64) ** 2).mean())), 5)
            out['drift'].append(dict(mode=mode, kernel_norm=knorm, rms_by_L=rms,
                                     ratio_8_to_256=round(rms[256] / rms[8], 3)))
    # 7. _psi_l2_inv 闭式 vs 数值求和（sgc.py 注释：L=8192 数值 354.4710 vs 闭式 354.4743）
    rho, theta = init_grid(32, mode='logfreq')
    P = psi_matrix(8192, rho, theta).astype(np.float64)
    num_e = (P ** 2).sum(1)                       # (M,)；P 形状 (M, L)
    z = (rho ** 2).astype(np.float64)
    c = np.cos(2 * theta.astype(np.float64))
    closed_e = 0.5 / (1 - z) - 0.5 * (c - z) / (1 - 2 * z * c + z * z)
    for m in [0, 15, 31]:
        out['psi_norm'].append(dict(m=m, numeric_L8192=round(float(num_e[m]), 4),
                                    closed_form=round(float(closed_e[m]), 4),
                                    rel_err=round(float(abs(num_e[m] - closed_e[m]) / closed_e[m]), 6)))
    json.dump(out, open(OUT, 'w'), indent=1, ensure_ascii=False)
    return out

def summarize(o):
    print('=== 1. FFT/IIR 长程路径长度扫描（max|Δ|，fp32）===')
    ds = o['dual_scan']
    for mode in ['logfreq', 'linear']:
        for kn in ['none', 'analytic_l2']:
            rows = [r for r in ds if r['mode'] == mode and r['kernel_norm'] == kn]
            print(f'-- {mode}/{kn}:')
            for L in [8, 16, 32, 64, 128, 256, 512]:
                v = [r['max_abs'] for r in rows if r['L'] == L]
                print(f'   L={L:<4} max={max(v):.3e} median={sorted(v)[len(v)//2]:.3e} '
                      f'(<4e-5: {sum(x<4e-5 for x in v)}/{len(v)})')
    worst = max(ds, key=lambda r: r['max_abs'])
    print('  worst:', worst)
    print('\n=== 2. 完整层端到端对偶 ===')
    ee = o['e2e']
    print('  total', len(ee), 'pass<1e-4', sum(r['pass_1e4'] for r in ee),
          'pass<4e-5', sum(r['pass_4e5'] for r in ee),
          'worst', max(ee, key=lambda r: r['max_abs']))
    for L in [8, 32, 128, 512]:
        v = [r['max_abs'] for r in ee if r['L'] == L]
        print(f'   L={L:<4} max={max(v):.3e} median={sorted(v)[len(v)//2]:.3e}')
    print('\n=== 3. 因果 ==='); [print(' ', r) for r in o['causality']]
    print('\n=== 4. 状态字节 ==='); [print(' ', r) for r in o['state']]
    print('\n=== 5. 字典 ==='); [print(' ', r) for r in o['dictionary']]
    print('\n=== 6. 注入幅度漂移 ==='); [print(' ', r) for r in o['drift']]
    print('\n=== 7. ||psi||^2 闭式 vs L=8192 数值 ==='); [print(' ', r) for r in o['psi_norm']]

if __name__ == '__main__':
    summarize(run())
    print('\n→', OUT)
