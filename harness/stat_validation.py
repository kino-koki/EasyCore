#!/usr/bin/env python3
"""P0：18-seed 全轴配对与 TOST 等价/改进界（预登记、可复现）。

把五轮攻坚的「8/8」「12/12」方向一致读数升级为可复核统计结论。
口径（执行前写死，不可事后调整）：

* 18 个 seed：0..17（``np.random.default_rng(seed)`` 决定分块重排）
* 4 类真实系统文本流：english_prose / python_code / switch / interleave
* 2 档：on / max（均带 cap_mult=1 + narrow_idx='on' 的位级等价压缩）
* 配对：A = 关闭质量型 opt-in；B = kn_back + kn_backoff + kn_w 全开
        同一 seed、同一条流、同一档，同步单循环，Δ = bpc_A − bpc_B
* L = 8192，块长 512；字母表按每类源文本全集固定，不随 seed 变化
* 配对 bootstrap 10000 次（rng=20261230）→ 95%CI；符号检验双侧 binomial
* 8 组主要比较（4 语料 × 2 档）用 Holm-Bonferroni 校正
* TOST 等价界 margin = 0.001 bit（预登记的可忽略界，维护者可按成本调整；
  调整后必须重跑全部读数，不能只改判据）

分块重排是**新口径**：保留真实文本的局部字符统计、随机化全局块顺序，
用于估计 seed 波动；不能与原始连续四设定的 bpc 直接连线比较。
逐位等价类改动由 `--verify-cap` 的位级断言守护，本脚本只对类别 (b)
「同状态质量改进」做统计推断。

    python -m harness.stat_validation --quick   # 3 seed 自检
    python -m harness.stat_validation           # 18 seed 全量（人读）
    python -m harness.stat_validation --json    # 机器可读
"""
import os
import sys
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from easycore.easy_adapt import Easy  # noqa: E402
from harness.real_text_eval import corpus  # noqa: E402

# ---------------- 预登记常量 ----------------
SEEDS = tuple(range(18))
CORPORA = ('english_prose', 'python_code', 'switch', 'interleave')
MODES = ('on', 'max')
L = 8192
BLOCK = 512
N_BOOT = 10000
BOOT_SEED = 20261230
MARGIN = 0.001            # bit，预登记的可忽略界
PREREG = dict(seeds=list(SEEDS), corpora=list(CORPORA), modes=list(MODES),
              L=L, block=BLOCK, n_boot=N_BOOT, boot_seed=BOOT_SEED,
              margin=MARGIN,
              note='分块重排真实系统文本流；同一 seed/语料/档配对 A vs B；'
                   'A=cap1+narrow（无质量 opt-in），B=A+kn_back+kn_backoff+kn_w；'
                   'Δ=bpc_A−bpc_B；8 组 Holm 校正；TOST 等价界 0.001 bit')


def _source(name):
    """返回 (源文本列表, 是否块级交替, 固定字母表字符串)。"""
    en = corpus('english_prose')
    py = corpus('python_code')
    if name == 'english_prose':
        return [en], False, en
    if name == 'python_code':
        return [py], False, py
    if name == 'switch':
        return [en, py], False, en + py
    if name == 'interleave':
        return [en, py], True, en + py
    raise ValueError(name)


def stream(name, seed):
    """按 seed 从真实文本取连续块拼接/交替成固定长度流；字母表固定。"""
    srcs, alt, alpha_src = _source(name)
    rng = np.random.default_rng(seed)
    alpha = sorted(set(alpha_src))
    idx = {c: i for i, c in enumerate(alpha)}
    out = []
    j = 0
    while len(out) < L:
        s = srcs[j % len(srcs)]
        n = len(s)
        st = int(rng.integers(0, max(1, n - BLOCK)))
        out.extend(idx[c] for c in s[st:st + BLOCK])
        j += 1
        if not alt:
            # 非交替语料：前半/后半按源切分（switch），或始终同一源
            if name == 'switch':
                j = 0 if len(out) < L // 2 else 1
            else:
                j = 0
    return np.asarray(out[:L], np.int64), len(alpha)


def _pair(job):
    """一个 (seed, corpus, mode) 的配对跑，返回 Δ 与两份 bpc。"""
    seed, name, mode = job
    seq, V = stream(name, seed)
    c = dict(V=V, deep=mode, cap_mult=1, narrow_idx='on')
    a = Easy(**c)
    b = Easy(kn_back='on', kn_backoff='on', kn_w='on', **c)
    la, lb = [], []
    for tok in seq:
        pa = a.predict()
        pb = b.predict()
        la.append(-pa[int(tok)] / math.log(2))
        lb.append(-pb[int(tok)] / math.log(2))
        a.observe(int(tok))
        b.observe(int(tok))
    ba, bb = float(np.mean(la)), float(np.mean(lb))
    return dict(seed=seed, corpus=name, mode=mode, V=V,
                bpc_A=round(ba, 6), bpc_B=round(bb, 6),
                delta=round(ba - bb, 6),
                state_same=(a.state_bytes == b.state_bytes),
                states=[a.state_bytes, b.state_bytes])


def _binom_p(k, n):
    """双侧符号检验 p（零假设 p=0.5），纯组合实现。"""
    from math import comb
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2 ** n)
    return float(min(1.0, 2 * tail))


def _t_p(t, df):
    """学生 t 分布单侧尾概率（无 scipy 时用数值积分）。"""
    try:
        from scipy.stats import t as tdist
        return float(tdist.sf(t, df))
    except Exception:
        # 正则不完全贝塔函数的连分数/数值积分兜底
        x = df / (df + t * t)
        return float(0.5 * _betainc(df / 2.0, 0.5, x) if t > 0
                     else 1.0 - 0.5 * _betainc(df / 2.0, 0.5, x))


def _betainc(a, b, x):
    """正则不完全贝塔函数（Numerical Recipes 连分数）。"""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def _betacf(a, b, x):
    tiny, eps, itmax = 1e-30, 3e-14, 300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < eps:
            break
    return h


def analyse(rows, seeds):
    """逐组配对 bootstrap / 符号检验 / TOST / Holm 校正。"""
    rng = np.random.default_rng(BOOT_SEED)
    groups = {}
    for name in CORPORA:
        for mode in MODES:
            d = np.array([r['delta'] for (nm, md), r in rows
                          if nm == name and md == mode], np.float64)
            if d.size == 0:
                continue
            n = d.size
            mean = float(d.mean())
            sd = float(d.std(ddof=1)) if n > 1 else 0.0
            draws = rng.choice(d, size=(N_BOOT, n), replace=True).mean(1)
            lo, hi = (float(np.percentile(draws, 2.5)),
                      float(np.percentile(draws, 97.5)))
            pos = int((d > 0).sum())
            neg = int((d < 0).sum())
            zero = n - pos - neg
            p_sign = _binom_p(pos, n) if n else 1.0
            se = sd / math.sqrt(n) if n > 1 else float('inf')
            df = n - 1
            # TOST：H01 μ <= -m vs H02 μ >= m；两者皆拒 => 差异落在 ±m 内（可忽略）
            t1 = (mean + MARGIN) / se if se > 0 else float('inf')
            t2 = (mean - MARGIN) / se if se > 0 else -float('inf')
            p_tost = max(_t_p(t1, df), _t_p(-t2, df)) if se > 0 else 1.0
            equivalent = bool(p_tost < 0.05)
            exceeds_margin = bool(lo > MARGIN)
            groups['{}@{}'.format(mode, name)] = dict(
                n=n, mean_delta_bit=round(mean, 6), sd=round(sd, 6),
                ci95=[round(lo, 6), round(hi, 6)],
                min=round(float(d.min()), 6), max=round(float(d.max()), 6),
                pos=pos, neg=neg, zero=zero, reversal=neg,
                p_sign=p_sign, p_tost_equivalence=p_tost,
                tost_equivalent=equivalent,
                exceeds_prereg_margin=exceeds_margin,
                state_same=bool(all(r['state_same'] for (nm, md), r in rows
                                   if nm == name and md == mode)),
                deltas=[round(float(x), 6) for x in d])
    # Holm-Bonferroni（对 8 组 p_sign）
    keys = sorted(groups, key=lambda k: groups[k]['p_sign'])
    m = len(keys)
    running = 0.0
    for i, k in enumerate(keys):
        adj = min(1.0, (m - i) * groups[k]['p_sign'])
        running = max(running, adj)
        groups[k]['p_sign_holm'] = adj
        groups[k]['significant_holm'] = bool(adj < 0.05)
    return groups


def run(quick=False, verbose=True, workers=3):
    seeds = SEEDS[:3] if quick else SEEDS
    jobs = [(s, n, m) for s in seeds for n in CORPORA for m in MODES]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_pair, jobs))
    rows = [((r['corpus'], r['mode']), r) for r in res]
    groups = analyse(rows, seeds)
    out = dict(mode='p0_stat_validation', preregistered=PREREG,
               seeds=list(seeds), elapsed_s=round(time.time() - t0, 1),
               n_pairs=len(res), groups=groups,
               checks={}, limitations=[
                   '分块重排真实文本流是新口径，不能与原始连续四设定 bpc 直接比较',
                   'TOST margin=0.001 bit 为本次预登记值，调整须重跑全部读数',
                   '仅覆盖 2 档 × 4 类真实文本 × L=8192 的字符级 prequential bpc',
                   '位级等价类改动由 --verify-cap 断言守护，不在此做统计推断',
                   'quick 模式 n=3 时符号检验最小 p=0.25，Holm 检验不适用（记 None）',
                   'toy 机制层对照，不宣称规模化质量、不宣称超越任何预训练模型'])
    c = out['checks']
    c['DIRECTION_CONSISTENT'] = all(g['neg'] == 0 for g in groups.values())
    c['CI_EXCLUDES_ZERO'] = all(g['ci95'][0] > 0 for g in groups.values())
    c['EXCEEDS_PREREG_MARGIN'] = all(g['exceeds_prereg_margin']
                                     for g in groups.values())
    # n=3 的符号检验最小双侧 p=0.25，Holm 校正无分辨力；quick 模式记 None
    # （不作失败信号），全量 18 seed 才判定该 check。
    c['HOLM_SIGNIFICANT'] = (None if quick else
                             all(g['significant_holm']
                                 for g in groups.values()))
    c['STATE_IDENTICAL'] = all(g['state_same'] for g in groups.values())
    c['NO_TOST_EQUIVALENCE'] = all(not g['tost_equivalent']
                                   for g in groups.values())
    out['ALL_PASS'] = all(v is not False for v in c.values())
    if verbose:
        print('mode={} seeds={} pairs={} elapsed={}s'.format(
            'quick' if quick else 'full', len(seeds), len(res),
            out['elapsed_s']))
        for k, g in groups.items():
            print('[{:24s}] Δ={:+.5f} CI=[{:+.5f},{:+.5f}] '
                  'pos/neg/zero={}/{}/{} p_holm={:.4g} '
                  'tost_eq={} >margin={}'.format(
                      k, g['mean_delta_bit'], g['ci95'][0], g['ci95'][1],
                      g['pos'], g['neg'], g['zero'], g['p_sign_holm'],
                      g['tost_equivalent'], g['exceeds_prereg_margin']))
        for k, v in c.items():
            print('[{}] {}'.format('SKIP' if v is None else
                                   ('PASS' if v else 'FAIL'), k))
        print('ALL_PASS={}'.format(out['ALL_PASS']))
    return out


if __name__ == '__main__':
    quick = '--quick' in sys.argv
    as_json = '--json' in sys.argv
    r = run(quick=quick, verbose=not as_json)
    if as_json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r['ALL_PASS'] else 1)
