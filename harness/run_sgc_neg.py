#!/usr/bin/env python3
"""契约 Ψ″ 负控轴大样本重测：修复探针伪影 + 3072 样本精确二项检验。

诊断出的 harness bug：run_psi2.probe_set 在**每条探针内**重建
`rl = default_rng(31337)` ⇒ 64 条泄漏探针的 y 随机值只有 19~21 个不同取值，
不独立也不均匀覆盖 V。V=256/1024 时 chance=1/V 很小，主臂固定的
1 次命中/64 条 (=0.0156) 会被误判成"显著高于 chance"，对照恰好 0 命中
又会被配对 CI 判成"输"。这是探针构造伪影，不是模型泄漏。

修复：每条 (V, arm, seed) 用**跨探针持续的全局 rl** 生成独立均匀 y，
并扩到 512 条探针/seed × 6 seeds = 3072 样本/臂/档。
训练/其余口径与 fin*.json / a*.json 逐位一致。
"""
import sys, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_test as R
import run_psi2 as T
import core_forever13 as C13
import core_sgc_lm3 as CSG3


def probe_set_neg(COR, seed, n_probe=512):
    rng = np.random.default_rng(seed)
    rl = np.random.default_rng(31337 + seed)      # 全局持续，跨探针独立
    out = []
    for _ in range(n_probe):
        x, y, m = T.build_std(COR, rng, bsz=1)
        y = np.where(m, rl.integers(0, COR['V'], size=y.shape), y)
        out.append((x, y, m))
    return out


def metrics_neg(arm, p, probes, chunk=8):
    hits = tot = 0
    for i in range(0, len(probes), chunk):
        grp = probes[i:i + chunk]
        x = np.concatenate([g[0] for g in grp], 0)
        y = np.concatenate([g[1] for g in grp], 0)
        m = np.concatenate([g[2] for g in grp], 0)
        lg = arm.forward(p, x, y, train=False)['logits']
        hits += int((lg.argmax(-1)[m] == y[m]).sum()); tot += int(m.sum())
    return dict(hits=hits, total=tot, em=hits / max(tot, 1))


def make_arm(kind, V, COR, rg):
    if kind == 'sgcv6':
        import core_sgc_lm6 as CSG6
        arm = CSG6.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=64, beta=6.0)
        p = CSG6.init_params(rg, V, 64); CSG6.proj(p)
        return arm, p, None, CSG6.proj, CSG6.gradfix
    if kind == 'sgcv3':
        arm = CSG3.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=128,
                              read_mode='qgate', beta=6.0)
        p = CSG3.init_params(rg, V, 128); CSG3.proj(p)
        return arm, p, None, CSG3.proj, CSG3.gradfix
    if kind == 'main':
        arm = C13.DirectReadBlock(beta=2.0, gammaA=0.1, qctx=1.5, lam=0.5,
                                  keyids=COR['kp'], addr_mode='keysep', dbeta=4.0)
        p = C13.init_params(rg, V); C13.proj(p)
        return arm, p, None, C13.proj, C13.gradfix
    if kind == 'tf':
        arm = R.tf.FullTransformer(pos_mode='rope', dff=32)
        p = R.tf.init_params(rg, V, L=R.L, pos_mode='rope', gamma=0.1, dff=32)
        gf = 0.1
    elif kind == 'attn':
        arm = R.at.FullAttentionMixer(gamma=5.0); p = R.at.init_params(rg, V, gamma=5.0); gf = 5.0
    elif kind == 'known':
        arm = R.kn.KnownBlock('rwkv'); p = R.kn.init_params(rg, V, lam=-1.0); R.kn.proj(p); gf = None
    elif kind == 'tf_budget':
        arm = R.fr.FairTF(window=64); p = R.fr.init_params(rg, V, gamma=0.1); gf = 0.1
    return arm, p, gf, (lambda q: None), (lambda g: g)


def train_eval(V, kind, seed, steps=T.STEPS, n_leak=512):
    COR = T.make_corpus(V)
    rg = np.random.default_rng(seed)
    arm, p, gf, PF, GF = make_arm(kind, V, COR, rg)
    m = {k: np.zeros_like(q) for k, q in p.items()}
    vv = {k: np.zeros_like(q) for k, q in p.items()}
    first = last = None; t0 = time.time()
    for step in range(steps):
        x, y, _ = T.build_std(COR, rg)
        o = arm.forward(p, x, y, train=True)
        if first is None: first = o['loss']
        last = o['loss']
        g = R.kn.gradfix(o['grads']) if kind == 'known' else GF(o['grads'])
        R.adam(p, g, m, vv, step + 1)
        if kind == 'known': R.kn.proj(p)
        elif kind in ('main','sgcv3','sgcv6'): PF(p)
        if gf is not None and 'gamma' in p: p['gamma'] = np.float64(gf)
    # 修复后的独立均匀负控，512 条
    P = probe_set_neg(COR, 20261210 + seed, n_leak)
    lk = metrics_neg(arm, p, P)
    return dict(V=V, seed=seed, arm=kind, leak_big=lk,
                chance=1.0 / V, wall=round(time.time() - t0, 1),
                params=int(sum(q.size for q in p.values())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--V', type=int, default=256)
    ap.add_argument('--arm', default='main')
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--out', default='./ng256_main.json')
    a = ap.parse_args()
    out = dict(meta=dict(V=a.V, arm=a.arm, seeds=a.seeds, n_leak=512,
                         note='修复探针伪影：独立均匀 y；训练口径与 fin*/a* 逐位一致'), runs=[])
    for s in range(a.seeds):
        seed = 7000 + s * 101
        r = train_eval(a.V, a.arm, seed)
        out['runs'].append(r)
        lk = r['leak_big']
        print(f"[Ψ″neg V={a.V} {a.arm:<10} seed={seed}] "
              f"leak={lk['hits']}/{lk['total']}={lk['em']:.5f} "
              f"chance={r['chance']:.5f} wall={r['wall']}s", flush=True)
        json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('→', a.out, flush=True)
