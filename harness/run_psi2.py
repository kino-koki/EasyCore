#!/usr/bin/env python3
"""契约 Ψ′ 真扩词表实测：bigram 建真 V=256/1024 词表，fc8_l05 同架构同地址配对。

build / probesets / 训练循环逐行对齐 live_test.build_std 与 live_test.main，
只把语料从 65 字符流换成 bigram token 流，并让地址规则三档一致。
"""
import sys, os, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_test as R
import core_forever12 as C
import core_forever13 as C13
import core_forever14 as C14
import core_forever15 as C15
import core_forever16 as C16
import core_forever17 as C17
import core_forever18 as C18
import core_forever19 as C19
import core_forever20 as C20
import core_forever21 as C21
import core_forever22 as C22
import core_sgc_lm as CSG
import core_sgc_lm2 as CSG2
import core_sgc_lm3 as CSG3
import core_sgc_lm4 as CSG4
import core_sgc_lm5 as CSG5
import core_sgc_lm6 as CSG6
import core_sgc_lm7 as CSG7
import core_sgc_lm8 as CSG8

REPO = os.path.join(os.path.dirname(__file__), '..')
stoi = json.load(open(REPO + '/vocab.json', encoding='utf-8'))['stoi']
SYM = len(stoi)
base = np.array([stoi.get(c, 1) for c in open(REPO + '/corpus.txt', encoding='utf-8').read()], np.int64)
n = base.size
L, GAP, BSZ, LR, STEPS = 128, 96, 4, 0.02, 800
LN2 = np.log(2.0)


def make_corpus(V):
    """V=65: 原字符流；V>65: bigram 真词表（最高频 V-1 个 pair + UNK）。"""
    if V == SYM:
        ids = base.copy()
    else:
        pairs = base[:n // 2 * 2:2].astype(np.int64) * SYM + base[1:n // 2 * 2:2].astype(np.int64)
        tr_pairs = pairs[:int(pairs.size * .9)]
        cnt = np.bincount(tr_pairs, minlength=SYM * SYM)
        top = np.argsort(cnt)[::-1][:V - 1]
        lut = np.full(SYM * SYM, V - 1, np.int64)
        lut[top] = np.arange(V - 1)
        ids = lut[pairs]
    tr, va = ids[:int(ids.size * .9)], ids[int(ids.size * .9):]
    cnt = np.bincount(tr, minlength=V)
    kp = np.argsort(cnt)[:32].astype(np.int64)   # train 低频 32 token（仓库口径）
    return dict(V=V, ids=ids, tr=tr, va=va, kp=kp,
                n_unique=int(len(np.unique(va))))


def build_std(COR, rng, bsz=BSZ, L=L, min_gap=GAP):
    """逐行对齐 live_test.build_std。"""
    V, real_ids, kp = COR['V'], COR['tr'], COR['kp']
    nn = real_ids.size
    xs = np.empty((bsz, L), np.int64); ys = np.empty((bsz, L), np.int64)
    mask = np.zeros((bsz, L), bool)
    for b in range(bsz):
        k = int(kp[rng.integers(0, len(kp))])
        v = int(rng.integers(0, V))
        while v == k: v = int(rng.integers(0, V))
        st = int(rng.integers(0, nn - L - 2))
        filler = real_ids[st:st + L + 1].copy()
        repl = (k + 7) % V
        while repl in kp: repl = (repl + 1) % V
        seg = filler.copy()
        seg[np.isin(seg, kp)] = repl
        p = int(rng.integers(2, max(3, L - min_gap - 8)))
        seg[p] = k; seg[p + 1] = v
        qlo = p + 2 + min_gap
        if qlo >= L: qlo = max(p + 2, L - 2)
        q = int(rng.integers(qlo, L)) if qlo < L else L - 1
        seg[q] = k
        if q + 1 <= L: seg[q + 1] = v
        xs[b] = seg[:-1]; ys[b] = seg[1:]
        if q < L: mask[b, q] = True
    return xs, ys, mask


def probe_set(COR, seed, n_probe=64, key_source='pool', leak=False):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_probe):
        if key_source == 'pool':
            x, y, m = build_std(COR, rng, bsz=1)
        else:  # key_source='all' 的泛化探针：从全词表取 key
            V, real_ids = COR['V'], COR['va']
            nn = real_ids.size
            k = int(rng.integers(0, V))
            v = int(rng.integers(0, V))
            while v == k: v = int(rng.integers(0, V))
            st = int(rng.integers(0, nn - L - 2))
            seg = real_ids[st:st + L + 1].copy()
            p = int(rng.integers(2, max(3, L - GAP - 8)))
            seg[p] = k; seg[p + 1] = v
            qlo = p + 2 + GAP
            q = int(rng.integers(qlo, L)) if qlo < L else L - 1
            seg[q] = k
            if q + 1 <= L: seg[q + 1] = v
            x, y, m = seg[:-1][None], seg[1:][None], np.zeros((1, L), bool)
            if q < L: m[0, q] = True
        if leak:
            rl = np.random.default_rng(31337)
            y = np.where(m, rl.integers(0, COR['V'], size=y.shape), y)
        out.append((x, y, m))
    return out


def metrics(arm, p, probes, chunk=8):
    em_hits = em_tot = 0; losses = []; qnll = []
    for i in range(0, len(probes), chunk):
        grp = probes[i:i + chunk]
        x = np.concatenate([g[0] for g in grp], 0)
        y = np.concatenate([g[1] for g in grp], 0)
        m = np.concatenate([g[2] for g in grp], 0)
        o = arm.forward(p, x, y, train=False)
        lg = o['logits']; losses.append(o['loss'])
        em_hits += int((lg.argmax(-1)[m] == y[m]).sum()); em_tot += int(m.sum())
        z = lg - lg.max(-1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        qnll.append(float(-np.take_along_axis(lp, y[..., None], -1)[..., 0][m].mean()))
    return dict(em=em_hits / max(em_tot, 1), bpc=float(np.mean(losses) / LN2),
                nll=float(np.mean(qnll)))


def pure_bpc(COR, arm, p, n_batch=8, bsz=8):
    rng = np.random.default_rng(999)
    va, L_ = COR['va'], L
    losses = []
    for _ in range(n_batch):
        st = rng.integers(0, va.size - L_ - 1, size=bsz)
        seg = np.stack([va[s:s + L_ + 1] for s in st])
        losses.append(arm.forward(p, seg[:, :-1], seg[:, 1:], train=False)['loss'])
    return float(np.mean(losses) / LN2)


SGCMODE = False
SGC_DBETA = 1.0
SGC_READ = 'qgate'
SGC_V3 = False
SGC_V4 = False
SGC_V5 = False
SGC_V6 = False
SGC_V7 = False
SGC_V8 = False
SGC_GAMMA = 1.0
SGC_LAMSTAT = 0.5
SGC_BETA = 3.0

def train_eval(V, seed, addr='keysep', steps=STEPS, lam=0.5, direct=False, dbeta=4.0, dmode=8, alpha=1.0, infer_only=False, qctx=1.5, beta=2.0, gammaA=0.1, dff=80,
                 act_kind='relu', ss=1.0, os=1.0, eval_L=None, train_L=None):
    _sw = bool(train_L is not None and train_L != L)
    if _sw:
        globals()['_TL_OLD_L'], globals()['_TL_OLD_D'] = L, build_std.__defaults__
        globals()['L'] = train_L; build_std.__defaults__ = (BSZ, train_L, GAP)
    COR = make_corpus(V)
    rg = np.random.default_rng(seed)
    earm = None
    if SGCMODE:
        MM = CSG8 if SGC_V8 else (CSG7 if SGC_V7 else (CSG6 if SGC_V6 else (CSG5 if SGC_V5 else (CSG4 if SGC_V4 else (CSG3 if SGC_V3 else (CSG2 if SGC_READ != 'none' else CSG))))))
        arm = (MM.SGCLMBlock(dbeta=SGC_DBETA, keyids=COR['kp'], dff=dff,
                             read_mode=SGC_READ, beta=SGC_BETA,
                             gamma=SGC_GAMMA, lamstat=SGC_LAMSTAT)
               if SGC_V5 else (MM.SGCLMBlock(dbeta=SGC_DBETA, keyids=COR['kp'], dff=dff,
                             read_mode=SGC_READ, beta=SGC_BETA)
               if (SGC_V3 or SGC_V4 or SGC_V6 or SGC_V7 or SGC_V8) else (MM.SGCLMBlock(dbeta=SGC_DBETA, keyids=COR['kp'], dff=dff, read_mode=SGC_READ)
                               if SGC_READ != 'none' else MM.SGCLMBlock(dbeta=SGC_DBETA, keyids=COR['kp'], dff=dff))))
        p = MM.init_params(rg, V, dff); MM.proj(p)
        PF, GF = MM.proj, MM.gradfix
    elif direct:
        MM = {8: C13, 32: C14, 82: C15, 83: C16, 84: C17, 88: C18, 89: C19, 90: C20, 91: C21, 92: C22}[dmode]
        extra = dict(alpha=alpha) if dmode == 88 else {}
        if dmode == 90: extra.update(act_kind=act_kind, ss=ss, os=os)
        arm = MM.DirectReadBlock(beta=beta, gammaA=gammaA, qctx=qctx, lam=lam,
                                 keyids=COR['kp'], addr_mode=addr,
                                 dbeta=dbeta, **extra)
        if dmode == 91:
            p = MM.init_params_realloc(rg, V, dff); MM.proj(p)
        elif dmode in (89, 90, 92):
            p = MM.init_params(rg, V, dff); MM.proj(p)
        else:
            p = MM.init_params(rg, V); MM.proj(p)
        PF, GF = MM.proj, MM.gradfix
        if infer_only:
            import copy
            earm = copy.copy(arm); earm.dbeta = dbeta
            arm.dbeta = 0.0            # 训练期通路完全不激活
    else:
        arm = C.SplitWriteBlock(beta=beta, gammaA=gammaA, qctx=qctx, lam=lam,
                                keyids=COR['kp'] if addr == 'keysep' else None,
                                addr_mode=addr)
        p = C.init_params(rg, V); C.proj(p)
        PF, GF = C.proj, C.gradfix
    earm = earm if earm is not None else arm

    m = {k: np.zeros_like(q) for k, q in p.items()}
    vv = {k: np.zeros_like(q) for k, q in p.items()}
    first = last = None; t0 = time.time()
    for step in range(steps):
        x, y, msk = build_std(COR, rg)
        o = (arm.forward(p, x, y, train=True, mask=msk) if dmode == 84
            else arm.forward(p, x, y, train=True))
        if first is None: first = o['loss']
        last = o['loss']
        R.adam(p, GF(o['grads']), m, vv, step + 1)
        PF(p)
    if eval_L is not None and eval_L != L:
        globals()['_OLD_L'] = L
        globals()['L'] = eval_L
        globals()['_OLD_DEFAULTS'] = build_std.__defaults__
        build_std.__defaults__ = (BSZ, eval_L, GAP)
    probes = dict(main=probe_set(COR, 20261208),
                  gen=probe_set(COR, 20261209, key_source='all'),
                  leak=probe_set(COR, 20261210, leak=True),
                  noprior=probe_set(COR, 20261211))
    axes = {k: metrics(earm, p, ps) for k, ps in probes.items()}
    pure = pure_bpc(COR, earm, p)
    if eval_L is not None and '_OLD_L' in globals():
        globals()['L'] = globals()['_OLD_L']
        build_std.__defaults__ = globals()['_OLD_DEFAULTS']
    if _sw:
        globals()['L'] = globals()['_TL_OLD_L']
        build_std.__defaults__ = globals()['_TL_OLD_D']
    return dict(V=V, seed=seed, arm=('v27_direct' if direct else 'fc8_l05_' + addr),
                direct=direct, dbeta=dbeta if direct else 0.0, addr=addr,
                sgc=bool(SGCMODE),
                state_bytes=arm.state_bytes,
                params=int(sum(q.size for q in p.values())),
                E_params=int(p['E'].size), E_bytes=int(p['E'].size * 4),
                n_unique_val=COR['n_unique'],
                first_loss=float(first), last_loss=float(last),
                collapsed=bool(last >= first * .98),
                collapsed_em=bool(axes['main']['em'] < 0.05),
                wall=round(time.time() - t0, 1), axes=axes,
                pure_bpc_full=pure,
                bpc_over_entropy=float(axes['main']['bpc'] / np.log2(V)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--V', type=int, default=65)
    ap.add_argument('--addr', default='keysep')
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--direct', action='store_true')
    ap.add_argument('--dbeta', type=float, default=4.0)
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--infer-only', action='store_true')
    ap.add_argument('--qctx', type=float, default=1.5)
    ap.add_argument('--lam', type=float, default=0.5)
    ap.add_argument('--beta', type=float, default=2.0)
    ap.add_argument('--gammaA', type=float, default=0.1)
    ap.add_argument('--seed-offset', type=int, default=0)
    ap.add_argument('--eval-L', type=int, default=None)
    ap.add_argument('--train-L', type=int, default=None)
    ap.add_argument('--dff', type=int, default=80)
    ap.add_argument('--act', default='relu')
    ap.add_argument('--ss', type=float, default=1.0)
    ap.add_argument('--os', type=float, default=1.0)
    ap.add_argument('--sgc-v8', action='store_true')
    ap.add_argument('--sgc-v7', action='store_true')
    ap.add_argument('--sgc-v6', action='store_true')
    ap.add_argument('--sgc-v5', action='store_true')
    ap.add_argument('--sgc-gamma', type=float, default=1.0)
    ap.add_argument('--sgc-lamstat', type=float, default=0.5)
    ap.add_argument('--sgc-v4', action='store_true')
    ap.add_argument('--sgc-v3', action='store_true')
    ap.add_argument('--sgc-read', default='qgate', choices=['qgate','softmax','none'])
    ap.add_argument('--sgc', action='store_true', help='纯 SGC 本体路径')
    ap.add_argument('--dmode', type=int, default=8, help='8=v27前8列, 32=v28全列, 82=v29嵌入对齐')
    ap.add_argument('--out', default='./ps2_v65.json')
    a = ap.parse_args()
    globals()['SGCMODE'] = bool(a.sgc)
    globals()['SGC_DBETA'] = float(a.dbeta)
    globals()['SGC_READ'] = a.sgc_read
    globals()['SGC_V3'] = bool(a.sgc_v3)
    globals()['SGC_V4'] = bool(a.sgc_v4)
    globals()['SGC_V5'] = bool(a.sgc_v5)
    globals()['SGC_V6'] = bool(a.sgc_v6)
    globals()['SGC_V7'] = bool(a.sgc_v7)
    globals()['SGC_V8'] = bool(a.sgc_v8)
    globals()['SGC_GAMMA'] = float(a.sgc_gamma)
    globals()['SGC_LAMSTAT'] = float(a.sgc_lamstat)
    globals()['SGC_BETA'] = float(a.beta)
    COR = make_corpus(a.V)
    out = dict(meta=dict(V=a.V, addr=a.addr, seeds=a.seeds, seed_offset=a.seed_offset, steps=a.steps,
                         direct=a.direct, dbeta=a.dbeta if a.direct else 0.0, dmode=a.dmode, alpha=a.alpha,
                         infer_only=a.infer_only, qctx=a.qctx, beta=a.beta, gammaA=a.gammaA, dff=a.dff, act=a.act, ss=a.ss, os=a.os, eval_L=a.eval_L, train_L=a.train_L, sgc=a.sgc,
                         n_unique_val=COR['n_unique'],
                         kp=COR['kp'].tolist(),
                         note='真扩词表语料，build 协议逐行对齐 live_test'), runs=[])
    for s in range(a.seeds):
        seed = 7000 + (s + a.seed_offset) * 101
        r = train_eval(a.V, seed, a.addr, a.steps, direct=a.direct, dbeta=a.dbeta, dmode=a.dmode, alpha=a.alpha, infer_only=a.infer_only, qctx=a.qctx, lam=a.lam, beta=a.beta, gammaA=a.gammaA, dff=a.dff, act_kind=a.act, ss=a.ss, os=a.os, eval_L=a.eval_L, train_L=a.train_L)
        out['runs'].append(r)
        print(f"[Ψ′ V={a.V} addr={a.addr} direct={a.direct} β={a.dbeta if a.direct else 0} seed={seed}] "
              f"state={r['state_bytes']} params={r['params']} E={r['E_params']} "
              f"uniq={r['n_unique_val']} EM={r['axes']['main']['em']:.4f} "
              f"bpc混={r['axes']['main']['bpc']:.4f} 纯={r['pure_bpc_full']:.4f} "
              f"泛化={r['axes']['gen']['em']:.4f} 去先验={r['axes']['noprior']['em']:.4f} "
              f"泄漏={r['axes']['leak']['em']:.4f} 崩={r['collapsed_em']} "
              f"wall={r['wall']}s", flush=True)
        json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('→', a.out, flush=True)
