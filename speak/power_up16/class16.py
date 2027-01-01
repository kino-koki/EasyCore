#!/usr/bin/env python3
"""第十六轮 T1：解析分布式类表示 + 「未见但合法组合」的判别检验。

无梯度/优化器/checkpoint/预训练语料/外部 LLM。
类映射与类计数只由 wd['train'] 导出；K 由训练流内部验证选定；
评估集信息只在最终判别时单向使用。

    python class16.py
"""
import os
import sys
import json
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up15', '/data/workspace/power_up14',
           '/data/workspace/power_up13', '/data/workspace/power_up12',
           '/data/workspace/power_up11', '/data/workspace/power_up10',
           '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import power_judge2 as PJ       # noqa: E402
import generalize as G          # noqa: E402
import speak_words as W         # noqa: E402
import data_axis as DA          # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')
SPECIAL = {0, 1, 2}     # <unk> <eos> <pad>


def signatures(seq, V=256):
    """纯计数：每词的左/右上下文分布（L1 归一化），512 维稀疏签名。"""
    L = defaultdict(Counter)
    R = defaultdict(Counter)
    for a, b in zip(seq, seq[1:]):
        L[b][a] += 1
        R[a][b] += 1
    S = {}
    for v in range(V):
        lv, rv = L[v], R[v]
        nl = sum(lv.values()) or 1
        nr = sum(rv.values()) or 1
        S[v] = (dict((k, c / nl) for k, c in lv.items()),
                dict((k, c / nr) for k, c in rv.items()))
    return S, L, R


def simhash_classes(S, m, seed=20270101):
    """确定性 PRNG 超平面投影（架构内 PRNG 同风格，闭式、零迭代）。"""
    rng = np.random.default_rng(seed)
    V = max(S) + 1
    dim = 2 * V
    H = rng.normal(size=(m, dim)) / np.sqrt(dim)
    out = {}
    for v in range(V):
        lv, rv = S[v]
        x = np.zeros(dim, np.float64)
        for k, c in lv.items():
            x[k] = c
        for k, c in rv.items():
            x[V + k] = c
        bits = (H @ x) >= 0
        code = 0
        for b in bits:
            code = (code << 1) | int(b)
        out[v] = code
    return out


def greedy_classes(S, K, passes=2, seed=20270101):
    """解析聚类：余弦到质心，质心解析求mean，无梯度/优化器/迭代目标函数。"""
    V = max(S) + 1
    dim = 2 * V
    X = np.zeros((V, dim), np.float64)
    for v in range(V):
        lv, rv = S[v]
        for k, c in lv.items():
            X[v, k] = c
        for k, c in rv.items():
            X[v, V + k] = c
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(nrm, 1e-12)
    rng = np.random.default_rng(seed)
    # 确定性初始化：按模长降序取前 K 个不同向量作种子
    order = np.argsort(-nrm.ravel())
    seeds = []
    for v in order:
        if len(seeds) >= K:
            break
        if all(np.dot(Xn[v], Xn[s]) < 0.999 for s in seeds):
            seeds.append(int(v))
    while len(seeds) < K:
        seeds.append(int(len(seeds) % V))
    C = Xn[seeds].copy()
    assign = np.zeros(V, int)
    for _ in range(passes):
        sim = Xn @ C.T                      # (V,K) 余弦
        assign = np.argmax(sim, axis=1)
        for k in range(K):
            idx = np.where(assign == k)[0]
            if len(idx):
                C[k] = Xn[idx].mean(0)
                C[k] /= max(np.linalg.norm(C[k]), 1e-12)
    return dict((v, int(assign[v])) for v in range(V))


def class_lm(cseq, K, smooth=1.0):
    """闭式计数：类 3-gram 插值回退 P(cc|ca,cb)。"""
    c1 = Counter(cseq)
    c2 = Counter(zip(cseq, cseq[1:]))
    c3 = Counter(zip(cseq, cseq[1:], cseq[2:]))
    N = len(cseq)
    def p1(c):
        return (c1[c] + smooth) / (N + smooth * K)
    def p2(cb, cc):
        return (c2[(cb, cc)] + smooth * p1(cc)) / (c1[cb] + smooth)
    def p3(ca, cb, cc):
        return (c3[(ca, cb, cc)] + smooth * p2(cb, cc)) / (c2[(ca, cb)] + smooth)
    return dict(c1=c1, c2=c2, c3=c3, N=N, K=K, p1=p1, p2=p2, p3=p3,
                state_bytes=(4 * (len(c1) + len(c2) + len(c3))))


def internal_validate(cseq, K, frac=0.8):
    """只用训练流内部：前 80% 拟合，后 20% 类 3-gram 平均对数似然。"""
    n = int(len(cseq) * frac)
    lm = class_lm(cseq[:n], K)
    vals = [np.log(max(lm['p3'](a, b, c), 1e-12))
            for a, b, c in zip(cseq[n:], cseq[n + 1:], cseq[n + 2:])]
    return float(np.mean(vals)) if vals else -99.0


def score_grams(grams, cls, lm):
    return np.array([np.log(max(lm['p3'](cls[a], cls[b], cls[c]), 1e-12))
                     for a, b, c in grams], np.float64)


def auc(pos, neg):
    """Mann-Whitney AUC（闭式秩和）。"""
    a = np.sort(np.asarray(pos, np.float64))
    b = np.asarray(neg, np.float64)
    # 对每个负样本数正样本小于它的个数
    lo = np.searchsorted(a, b, 'left')
    hi = np.searchsorted(a, b, 'right')
    # P(pos > neg) + 0.5 P(pos == neg)，标准 AUC 方向
    return float(1.0 - (lo + 0.5 * (hi - lo)).sum() / (len(a) * len(b)))


def boot_auc(pos, neg, n=10000, seed=20270101):
    rng = np.random.default_rng(seed)
    p = np.asarray(pos, np.float64); q = np.asarray(neg, np.float64)
    out = np.empty(n)
    for i in range(n):
        out[i] = auc(rng.choice(p, len(p), replace=True),
                     rng.choice(q, len(q), replace=True))
    return [round(float(np.percentile(out, 2.5)), 4),
            round(float(np.percentile(out, 97.5)), 4)]


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = G.build_sets(d, wd, eval3, held4)
    seq = list(map(int, wd['train']))
    V = wd['V']
    print('[data] V={} train={} train3={} pure={}'.format(
        V, len(seq), len(sets['train3']), len(sets['pure'])), flush=True)

    t0 = time.time()
    S, L, R = signatures(seq, V)
    print('[signatures] {:.2f}s'.format(time.time() - t0), flush=True)

    # ---- K 选择：只用训练流内部验证 ----
    print('\n=== internal validation (training stream ONLY) ===', flush=True)
    cands = []
    for m in (3, 4, 5, 6, 7):
        K = 2 ** m
        cls = simhash_classes(S, m)
        cseq = [cls[int(w)] for w in seq]
        v = internal_validate(cseq, K)
        cands.append(dict(method='simhash', m=m, K=K, val=v))
        print('  simhash m={} K={:3d} internal_LL={:.4f}'.format(
            m, K, v), flush=True)
    for K in (8, 16, 32, 64):
        cls = greedy_classes(S, K)
        cseq = [cls[int(w)] for w in seq]
        v = internal_validate(cseq, K)
        cands.append(dict(method='greedy', m=None, K=K, val=v))
        print('  greedy  K={:3d} internal_LL={:.4f}'.format(K, v), flush=True)
    best = max(cands, key=lambda x: x['val'])
    print('  [selected K by TRAIN-ONLY criterion]', best, flush=True)

    # 正/负集
    train3 = sets['train3']
    pure = [g for g in sets['pure']
            if not (set(g) & SPECIAL)]
    rng = np.random.default_rng(20270101)
    freq = Counter(seq)
    vocab = [v for v in range(V) if v not in SPECIAL and freq[v] > 0]
    probs = np.array([freq[v] for v in vocab], np.float64)
    probs /= probs.sum()
    def sample_novel(n):
        out = []
        while len(out) < n:
            a, b, c = rng.choice(vocab, 3, p=probs)
            g = (int(a), int(b), int(c))
            if g not in train3 and g not in eval3:
                out.append(g)
        return out
    neg_uni = sample_novel(len(pure))
    neg_unif = []
    while len(neg_unif) < len(pure):
        g = tuple(int(x) for x in rng.choice(vocab, 3))
        if g not in train3 and g not in eval3:
            neg_unif.append(g)
    print('\n[sets] pure_clean={} neg_unigram={} neg_uniform={}'.format(
        len(pure), len(neg_uni), len(neg_unif)), flush=True)

    # 阶梯对照打分
    bigr = set(zip(seq, seq[1:]))
    def s_exact(g):
        return 1.0 if g in train3 else 0.0
    def s_comp(g):
        a, b, c = g
        return float(((a, b) in bigr) and ((b, c) in bigr))
    N = len(seq)
    def s_uni(g):
        return np.prod([np.log((freq[v] + 1) / (N + V)) for v in g])

    # 用选定的类在**全训练流**上重建类模型
    if best['method'] == 'simhash':
        cls = simhash_classes(S, best['m'])
    else:
        cls = greedy_classes(S, best['K'])
    cseq = [cls[int(w)] for w in seq]
    lm = class_lm(cseq, best['K'])
    sc_cls = lambda g: np.log(max(lm['p3'](cls[g[0]], cls[g[1]], cls[g[2]]), 1e-12))
    print('[class LM] K={} |c1|={} |c2|={} |c3|={} state={}B'.format(
        best['K'], len(lm['c1']), len(lm['c2']), len(lm['c3']),
        lm['state_bytes']), flush=True)

    methods = dict(exact=s_exact, composable=s_comp,
                   unigram=s_uni, **{'class': sc_cls})
    print('\n=== T1 discrimination: pure_clean vs random_novel ===', flush=True)
    rows = []
    for name, f in methods.items():
        p = np.array([f(g) for g in pure], np.float64)
        q = np.array([f(g) for g in neg_uni], np.float64)
        q2 = np.array([f(g) for g in neg_unif], np.float64)
        A = auc(p, q); A2 = auc(p, q2)
        ci = boot_auc(p, q)
        rows.append(dict(method=name, auc_vs_unigram=A,
                         auc_ci95=ci, auc_vs_uniform=A2,
                         mean_pos=round(float(p.mean()), 4),
                         mean_neg=round(float(q.mean()), 4)))
        print('  {:10s} AUC={:.4f} CI={} | vs_uniform={:.4f} '
              'mean_pos={:.3f} mean_neg={:.3f}'.format(
                  name, A, ci, A2, p.mean(), q.mean()), flush=True)

    # class vs composable / unigram 的 AUC 差（配对 bootstrap）
    pc = np.array([sc_cls(g) for g in pure], np.float64)
    qc = np.array([sc_cls(g) for g in neg_uni], np.float64)
    deltas = {}
    for name, f in methods.items():
        if name == 'class':
            continue
        p = np.array([f(g) for g in pure], np.float64)
        q = np.array([f(g) for g in neg_uni], np.float64)
        rng2 = np.random.default_rng(20270101)
        dd = []
        for _ in range(4000):
            ip = rng2.integers(0, len(pc), len(pc))
            iq = rng2.integers(0, len(qc), len(qc))
            dd.append(auc(pc[ip], qc[iq]) - auc(p[ip], q[iq]))
        deltas[name] = dict(mean_diff=round(float(np.mean(dd)), 4),
                            ci95=[round(float(np.percentile(dd, 2.5)), 4),
                                  round(float(np.percentile(dd, 97.5)), 4)])
        print('  [class - {}] AUC diff={} CI={}'.format(
            name, deltas[name]['mean_diff'], deltas[name]['ci95']), flush=True)

    base = rows[3]
    comp = rows[1]
    uni = rows[2]
    passed = bool(base['auc_ci95'][0] > 0.5
                  and deltas['composable']['ci95'][0] > 0
                  and deltas['unigram']['ci95'][0] > 0)
    print('\n[T1 PASS]', passed, flush=True)

    # 导出类映射/计数摘要供 T2 使用
    out = dict(mode='class16', selected=best, candidates=cands,
               sets=dict(n_pure_clean=len(pure),
                         n_neg_unigram=len(neg_uni),
                         n_neg_uniform=len(neg_unif),
                         n_eval3=len(eval3), n_train3=len(train3)),
               class_lm=dict(K=best['K'], n_c1=len(lm['c1']),
                             n_c2=len(lm['c2']), n_c3=len(lm['c3']),
                             state_bytes=lm['state_bytes']),
               discrimination=rows, auc_deltas=deltas, t1_pass=passed,
               note='K 由训练流内部验证（前80%/后20%类似然）选定，'
                    '评估集信息只在最终判别单向使用；'
                    '判别信号不等于生成能力或组合泛化')
    json.dump(out, open(os.path.join(EVID, 'class16.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    # 保存类映射到本地供 T2
    json.dump(dict(method=best['method'], m=best['m'], K=best['K'],
                   cls=dict((str(k), v) for k, v in cls.items())),
              open(os.path.join(EVID, 'class_map.json'), 'w'),
              ensure_ascii=False, indent=1)
    print('[saved] class16.json / class_map.json', flush=True)
    return out


if __name__ == '__main__':
    main()
