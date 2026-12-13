#!/usr/bin/env python3
"""「实际便宜」实测：单进程隔离，测真实墙钟与峰值 RSS 随 L 的曲线。

不用理论账、不用并行争用下的 wall。每个 (arm, L) 独立子进程，
resource.getrusage(RUSAGE_SELF).ru_maxrss 取峰值，减去同进程
「导入后未前向」的基线 ⇒ 该次前向的净内存增量。

arm:
  sgc_stream  最终 dm 配置的严格 O(1) 流式递推（sgc_stream_dual.stream）
  sgc_fft     FFT 谱卷积训练形式（sgc_fft_dual.fft_forward）
  sgc_full    v3 整段 IIR forward（gradcheck 用的展开形式）
  tf          FullTransformer(rope) 整段 forward（O(L²) 分数 + RoPE）
"""
import sys, json, time, argparse, resource, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def baseline_kb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def make(V=65, L=128):
    import run_psi2 as T
    import core_sgc_lm3 as S3
    COR = T.make_corpus(V)
    rg = np.random.default_rng(7000)
    arm = S3.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=128,
                        read_mode='qgate', beta=6.0)
    p = S3.init_params(rg, V, 128); S3.proj(p)
    oldL, oldD = T.L, T.build_std.__defaults__
    T.L = L; T.build_std.__defaults__ = (T.BSZ, L, T.GAP)
    x = T.probe_set(COR, 20261208)[0][0]
    T.L = oldL; T.build_std.__defaults__ = oldD
    return arm, p, x, COR, rg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='sgc_stream')
    ap.add_argument('--L', type=int, default=128)
    ap.add_argument('--V', type=int, default=65)
    ap.add_argument('--repeat', type=int, default=1)
    a = ap.parse_args()
    arm, p, x, COR, rg = make(a.V, a.L)
    base = baseline_kb()
    t0 = time.perf_counter()
    for _ in range(a.repeat):
        if a.arm == 'sgc_stream':
            import sgc_stream_dual as SD
            out, state = SD.stream(arm, p, x)
            st = arm.state_bytes + 1
        elif a.arm == 'sgc_stream_nc':
            # 真·流式：逐 token 递推，不缓存任何 logits；常驻只有 O(1) 状态
            import core_sgc_lm3 as S3
            dtype = np.float64
            E, Win, Wgate, coef, Wout, wloc, W1, W2, O, Wq, Wg = (
                p['E'], p['Win'], p['Wgate'], p['coef'], p['Wout'],
                p['wloc'], p['W1'], p['W2'], p['O'], p['Wq'], p['Wg'])
            aa, bb, cc = arm.a, arm.b, arm.c
            ce = coef * arm.l2inv[:, None]
            y1 = np.zeros((S3.M, S3.D), dtype); y2 = np.zeros_like(y1)
            Z = np.zeros((S3.J, S3.H), dtype)
            buf = np.zeros((S3.KLOCAL - 1, S3.D), dtype)
            prev_j = int(arm._addr(np.array([0]))[0])
            acc = np.zeros(1, dtype)
            for t in range(a.L):
                xt = int(x[0, t]); X0 = E[xt]
                Hn, _ = S3._rms(X0)
                u = (Hn @ Win) * S3._sigmoid(Hn @ Wgate)
                zq = Hn @ Wq
                qg = S3._sigmoid(zq) if arm.read_mode == 'qgate' else np.ones_like(zq)
                yn = aa[:, None] * y1 + bb[:, None] * y2 + cc[:, None] * u[None, :]
                y2, y1 = y1, yn
                long = (yn * ce * qg[:, None]).sum(0)
                win = np.concatenate([buf, u[None, :]], axis=0)
                loc = np.einsum('kd,dk->d', win, wloc); buf = win[1:]
                jq = int(arm._addr(np.array([xt]))[0])
                orr = Z[jq].copy()
                gt = S3._sigmoid(Hn @ Wg)
                yy = long + loc + arm.feed * u
                yy = yy.copy(); yy[:S3.H] += arm.beta * gt * orr
                X1 = X0 + yy @ Wout
                Hh, _ = S3._rms(X1)
                act = np.maximum(Hh @ W1, dtype(0))
                X2 = X1 + act @ W2
                HF, _ = S3._rms(X2)
                uk = dtype(1.0) if (arm.keyids is not None and xt in arm.keyids) else dtype(0.0)
                lg = HF @ O + arm.dbeta * uk * (orr @ E[:, :S3.H].T)
                acc[0] += lg.sum()          # 只留一个标量，逐 token 消费
                Z[prev_j] = u[:S3.H]; prev_j = jq
            out = acc
            st = arm.state_bytes + 1
        elif a.arm == 'sgc_fft':
            import sgc_fft_dual as FD
            out = FD.fft_forward(arm, p, x)['logits']
            st = arm.state_bytes + 1
        elif a.arm == 'sgc_full':
            out = arm.forward(p, x, np.zeros_like(x), train=False)['logits']
            st = arm.state_bytes + 1
        elif a.arm == 'tf':
            import live_test as R
            tfa = R.tf.FullTransformer(pos_mode='rope', dff=32)
            tfp = R.tf.init_params(rg, a.V, L=a.L, pos_mode='rope', gamma=0.1, dff=32)
            out = tfa.forward(tfp, x, np.zeros_like(x), train=False)['logits']
            st = None
        else:
            raise ValueError(a.arm)
    wall = (time.perf_counter() - t0) / a.repeat
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(arm=a.arm, L=a.L, V=a.V, repeat=a.repeat,
                          wall_ms=round(wall * 1e3, 3),
                          baseline_rss_kb=base, peak_rss_kb=peak,
                          net_rss_kb=peak - base,
                          net_rss_bytes=(peak - base) * 1024,
                          state_bytes=st,
                          logits_shape=list(out.shape))))


if __name__ == '__main__':
    main()
