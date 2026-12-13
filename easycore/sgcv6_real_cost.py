#!/usr/bin/env python3
"""v6（最终便宜配置）实际便宜实测：独立子进程、峰值 RSS、L 曲线。

与 sgc_real_cost.py 同协议，但 arm 换成 v6(dff64, 时不变读出)，
流式/FFT 形式用 sgcv6_verify.py 的实现（不是硬编码 S3 的）。
"""
import sys, json, time, argparse, resource
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def make(V=65, L=128):
    import run_psi2 as T
    import core_sgc_lm6 as S6
    COR = T.make_corpus(V); rg = np.random.default_rng(7000)
    arm = S6.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=64, beta=6.0)
    p = S6.init_params(rg, V, 64); S6.proj(p)
    oldL, oldD = T.L, T.build_std.__defaults__
    T.L = L; T.build_std.__defaults__ = (T.BSZ, L, T.GAP)
    x = T.probe_set(COR, 20261208)[0][0]
    T.L = oldL; T.build_std.__defaults__ = oldD
    return arm, p, x, rg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='sgc_stream_nc')
    ap.add_argument('--L', type=int, default=128)
    ap.add_argument('--V', type=int, default=65)
    ap.add_argument('--repeat', type=int, default=3)
    a = ap.parse_args()
    arm, p, x, rg = make(a.V, a.L)
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    for _ in range(a.repeat):
        if a.arm == 'sgc_stream':
            import sgcv6_verify as V6
            out, state = V6.stream(arm, p, x)
            st = arm.state_bytes + 1
        elif a.arm == 'sgc_stream_nc':
            st = arm.state_bytes + 1
            if True:
                # 逐 token 消费，不保留 (1,L,V) 输出：只留标量累加
                acc = np.zeros(1)
                dtype = np.float64
                pp = {k: v.astype(dtype) for k, v in p.items()}
                E,Win,Wgate,coef,Wout,wloc,W1,W2,O,Wg = (pp[k] for k in
                    ['E','Win','Wgate','coef','Wout','wloc','W1','W2','O','Wg'])
                import core_sgc_lm6 as S6
                aa,bb,cc = arm.a,arm.b,arm.c; ce=coef*arm.l2inv[:,None]
                y1=np.zeros((S6.M,S6.D),dtype);y2=np.zeros_like(y1)
                Z=np.zeros((S6.J,S6.H),dtype);buf=np.zeros((S6.KLOCAL-1,S6.D),dtype)
                prev_j=int(arm._addr(np.array([0]))[0])
                for t in range(a.L):
                    xt=int(x[0,t]);X0=E[xt];Hn,_=S6._rms(X0)
                    u=(Hn@Win)*S6._sigmoid(Hn@Wgate)
                    yn=aa[:,None]*y1+bb[:,None]*y2+cc[:,None]*u[None,:]
                    y2,y1=y1,yn;long=(yn*ce).sum(0)
                    win=np.concatenate([buf,u[None,:]],axis=0)
                    loc=np.einsum('kd,dk->d',win,wloc);buf=win[1:]
                    jq=int(arm._addr(np.array([xt]))[0]);orr=Z[jq].copy()
                    gt=S6._sigmoid(Hn@Wg)
                    yy=long+loc+arm.feed*u;yy=yy.copy();yy[:S6.H]+=arm.beta*gt*orr
                    X1=X0+yy@Wout;Hh,_=S6._rms(X1)
                    act=np.maximum(Hh@W1,dtype(0));X2=X1+act@W2;HF,_=S6._rms(X2)
                    uk=dtype(1.0) if (arm.keyids is not None and xt in arm.keyids) else dtype(0.0)
                    acc[0]+=(HF@O+arm.dbeta*uk*(orr@E[:,:S6.H].T)).sum()
                    Z[prev_j]=u[:S6.H];prev_j=jq
                out=acc
        elif a.arm == 'sgc_fft':
            import sgcv6_verify as V6
            out = V6.fft_forward(arm, p, x)['logits']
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
                          wall_ms=round(wall*1e3,3),
                          baseline_rss_kb=base, peak_rss_kb=peak,
                          net_rss_kb=peak-base, net_rss_bytes=(peak-base)*1024,
                          state_bytes=st, logits_shape=list(np.asarray(out).shape))))

if __name__ == '__main__':main()
