#!/usr/bin/env python3
"""P2：最小结构能力探针（固定格式、可精确判定、训练/测试长度外推）。

目的不是刷准确率，而是把「免预训练架构在理论上无保证的能力」转成
**可复现的本地失败边界**：用固定字母表把多个独立判定样本串成一条流，
模型在整条流上严格 prequential 在线适应（无任务训练、无监督微调、
无提示工程），只测答案位置一个 token 的预测。

    样本格式:  <payload> '#' <query> '?' <ANSWER>
    ANSWER ∈ 该任务的合法答案集（Y/N 或 0..9）

三个口径（都在答案 token 上）：
  acc_full    : 全 V 上的 argmax == 答案（最严）
  acc_choices : 只在合法答案集内 argmax == 答案（测是否学到判别信号）
  nll_choices : 答案集上重新归一后的 -log2 p(答案)（bit，越低越好）

基线：uniform（解析）、在线 trigram+回退 n-gram（同类免预训练计数模型）、
Easy 的 3 个配置。**未**做在线 SGD 小 LSTM/SSM（那违反无梯度红线，
若加入必须单独标注），如实登记为未覆盖。

长度外推：前半流 payload 长度 k_short，后半 k_long；分别统计准确率，
失败信号是「同长度 memorization 高分、长度外推立即崩」。

    python -m harness.capability_probe --quick   # 自检
    python -m harness.capability_probe           # 全量 + JSON
"""
import os
import sys
import json
import math
import time
from collections import defaultdict

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from easycore.easy_adapt import Easy  # noqa: E402

# ---------------- 预登记常量 ----------------
ALPHABET = 'abcdefghijklmnopqrstuvwxyz0123456789#?YNA+-*()'
SEP, QMARK = '#', '?'
YES, NO = 'Y', 'N'
DIGITS = '0123456789'
N_SAMPLES = 160           # 每任务、每长度段
K_SHORT = (4, 8)          # 前半：短 payload
K_LONG = (12, 20)         # 后半：长 payload（长度外推）
SEED = 20261231
LOG2 = math.log(2)

TASKS = ('copy_last', 'parity', 'count', 'palindrome',
         'anagram', 'bracket', 'add', 'reverse_last')
PREREG = dict(tasks=list(TASKS), n_samples=N_SAMPLES,
              k_short=list(K_SHORT), k_long=list(K_LONG), seed=SEED,
              alphabet=ALPHABET,
              format='<payload> # <query> ? <ANSWER>',
              metrics=['acc_full', 'acc_choices', 'nll_choices'],
              note='严格 prequential 在线适应，无任务训练/监督微调/提示工程；'
                   '答案集内 argmax 与 -log2 p 同报；短/长 payload 分段统计')


def _syms(rng, k, pool=None):
    pool = pool or 'abcdefghijklmnopqrstuvwxyz0123456789'
    return [pool[int(rng.integers(0, len(pool)))] for _ in range(k)]


def _sample(task, k, rng, shielded=False):
    """返回 (payload+query 前缀字符列表, 正确答案字符, 合法答案集)。

    shielded=True 时在 '?' 前插入 3~6 个随机符号作为屏障，使 '?' 前的
    局部上下文不再携带标签信息；答案仍由 payload/query 的全局结构决定。
    """
    if task == 'copy_last':
        p = _syms(rng, k)
        q = _syms(rng, 3)
        return p + [SEP] + q + [QMARK], p[-1], set('abcdefghijklmnopqrstuvwxyz0123456789')
    if task == 'parity':
        p = _syms(rng, k, 'ab')
        return p + [SEP, QMARK], YES if p.count('a') % 2 else NO, {YES, NO}
    if task == 'count':
        p = _syms(rng, k, 'aab')
        return p + [SEP, QMARK], DIGITS[min(p.count('a'), 9)], set(DIGITS)
    if task == 'palindrome':
        p = _syms(rng, k, 'ab')
        ok = rng.integers(0, 2)
        q = p + p[::-1] if ok else p + list(reversed(p[:-1])) + ['b' if p[0] == 'a' else 'a']
        # 保证反例确实非回文
        return q + [SEP, QMARK], YES if q == q[::-1] else NO, {YES, NO}
    if task == 'anagram':
        a = _syms(rng, k, 'abc')
        ok = rng.integers(0, 2)
        b = a[::-1] if ok else list(a)
        if not ok:
            b[0] = 'a' if a.count('a') == 0 else 'b'
            if sorted(a) == sorted(b):
                b[0] = 'c'
        return a + [SEP] + b + [QMARK], YES if sorted(a) == sorted(b) else NO, {YES, NO}
    if task == 'bracket':
        n = max(2, k // 2)
        ok = rng.integers(0, 2)
        q = ['('] * n + [')'] * n if ok else ['('] * n + [')'] * (n - 1) + ['(']
        bal, good = 0, True
        for c in q:
            bal += 1 if c == '(' else -1
            good &= bal >= 0
        good &= bal == 0
        return q + [SEP, QMARK], YES if good else NO, {YES, NO}
    if task == 'add':
        x, y = int(rng.integers(0, 9)), int(rng.integers(0, 9))
        # payload 填充到 k 长（噪声），query 放加法式
        pad = _syms(rng, k)
        q = [DIGITS[x], '+', DIGITS[y]]
        return pad + [SEP] + q + [QMARK], DIGITS[(x + y) % 10], set(DIGITS)
    if task == 'reverse_last':
        p = _syms(rng, k)
        return p + [SEP, QMARK], p[0], set('abcdefghijklmnopqrstuvwxyz0123456789')
    raise ValueError(task)


def _shield(pre, rng):
    if not pre or pre[-1] != QMARK:
        return pre
    pad = _syms(rng, int(rng.integers(3, 7)))
    return pre[:-1] + pad + [QMARK]


def build_stream(task, seed=SEED, shielded=False):
    """一条流的全部 token + 答案位置标注（短段在前、长段在后）。"""
    rng = np.random.default_rng(seed)
    toks, marks = [], []
    for seg, kr in (('short', K_SHORT), ('long', K_LONG)):
        for _ in range(N_SAMPLES):
            pre, ans, choices = _sample(
                task, int(rng.integers(kr[0], kr[1] + 1)), rng, shielded)
            if shielded:
                pre = _shield(pre, rng)
            for c in pre:
                toks.append(c)
            marks.append((len(toks), ans, choices, seg))
            toks.append(ans)
    return toks, marks


class Uniform:
    def predict(self, V):
        return np.full(V, -math.log(V))

    def observe(self, t, V):
        pass


class NGram:
    """在线 trigram → bigram → unigram 回退（免预训练计数基线，Jeffreys 平滑）。"""
    def __init__(self, V):
        self.V = V
        self.c = [defaultdict(lambda: np.zeros(V)) for _ in range(3)]

    def _ctx(self, hist, n):
        return tuple(hist[-n:]) if len(hist) >= n else None

    def predict(self, V):
        p = np.ones(V) * 0.5 / V          # Jeffreys 地板
        # 逐级回退插值（固定解析浓度，无拟合）
        for n in (2, 1, 0):
            ctx = self._ctx(self.hist, n) if n else ()
            z = self.c[n].get(ctx)
            if z is None:
                continue
            s = z.sum()
            if s <= 0:
                continue
            lam = 1.0 / (n + 2)
            p = p + lam * (z + 0.5) / (s + 0.5 * V)
            p /= p.sum()
        return np.log(p + 1e-12)

    def observe(self, t, V):
        for n in (2, 1, 0):
            ctx = self._ctx(self.hist, n) if n else ()
            self.c[n][ctx][t] += 1.0
        self.hist.append(t)

    def reset(self):
        self.hist = []


def _eval_one(model_kind, cfg, task, shielded=False):
    idx = {c: i for i, c in enumerate(ALPHABET)}
    V = len(ALPHABET)
    toks, marks = build_stream(task, shielded=shielded)
    mark_by_pos = {p: (idx[a], sorted({idx[c] for c in ch}), s)
                   for p, a, ch, s in marks}
    if model_kind == 'uniform':
        m = Uniform()
    elif model_kind == 'ngram':
        m = NGram(V); m.reset()
    else:
        m = Easy(V=V, **cfg)
    rec = {s: {'n': 0, 'full': 0, 'choices': 0, 'nll': 0.0}
           for s in ('short', 'long', 'all')}
    for pos, t in enumerate(toks):
        lp = m.predict(V) if model_kind != 'easy' else m.predict()
        ti = idx[t]
        if pos in mark_by_pos:
            ai, ci, seg = mark_by_pos[pos]
            sub = lp[ci]
            lsub = sub - np.log(np.exp(sub - sub.max()).sum()) - sub.max()
            pred_full = int(np.argmax(lp))
            pred_choice = ci[int(np.argmax(sub))]
            bits = float(-lsub[ci.index(ai)] / LOG2)
            for s in (seg, 'all'):
                r = rec[s]; r['n'] += 1
                r['full'] += int(pred_full == ai)
                r['choices'] += int(pred_choice == ai)
                r['nll'] += bits
        m.observe(ti, V) if model_kind != 'easy' else m.observe(ti)
    return {s: dict(n=r['n'],
                    acc_full=round(r['full'] / r['n'], 4),
                    acc_choices=round(r['choices'] / r['n'], 4),
                    nll_choices=round(r['nll'] / r['n'], 4))
            for s, r in rec.items()}


def run(quick=False, verbose=True):
    cfg_full = dict(deep='on', cap_mult=1, narrow_idx='on',
                    kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')
    cfg_base = dict(deep='on', cap_mult=1, narrow_idx='on')
    models = [('uniform', {}), ('ngram', {}),
              ('easy_base', cfg_base), ('easy_full', cfg_full)]
    tasks = TASKS[:3] if quick else TASKS
    global N_SAMPLES
    if quick:
        N_SAMPLES = 40
    out = dict(mode='p2_capability_probe', preregistered=PREREG,
               n_samples_effective=N_SAMPLES, models=[m[0] for m in models],
               results={}, limitations=[
                   '严格 prequential 在线适应，非任务训练/监督微调/提示工程；'
                   '与 Madasu&Srivastava 2022 的 from-scratch 监督训练口径不可直接比较',
                   '未做在线 SGD 小 LSTM/SSM 对照（违反无梯度红线），如实登记为未覆盖',
                   '答案集内 argmax 是宽容口径，不能等同于开放式生成能力；'
                   'np.argmax 平局取答案集首个元素（uniform 基线因此不等于 1/|choices|，'
                   '应以其解析 nll=log2|choices| 为准）',
                   '单一字母表、单一格式、单一种子；不宣称跨格式/跨语言泛化',
                   'toy 机制层对照，不宣称规模化质量、不宣称超越任何预训练模型'])
    t0 = time.time()
    for name, cfg in models:
        kind = 'uniform' if name == 'uniform' else ('ngram' if name == 'ngram' else 'easy')
        out['results'][name] = {}
        for task in tasks:
            out['results'][name][task] = _eval_one(kind, cfg, task)
            if verbose:
                r = out['results'][name][task]['all']
                print('[{:10s}] {:14s} acc_full={:.3f} acc_choices={:.3f} '
                      'nll={:.3f}'.format(name, task, r['acc_full'],
                                          r['acc_choices'], r['nll_choices']),
                      flush=True)
    out['elapsed_s'] = round(time.time() - t0, 1)
    return out


if __name__ == '__main__':
    if '--shielded' in sys.argv:
        rr = run_shielded(verbose='--json' not in sys.argv)
        if '--json' in sys.argv:
            print(json.dumps(rr, indent=1, ensure_ascii=False))
    else:
        r = run(quick='--quick' in sys.argv, verbose='--json' not in sys.argv)
        if '--json' in sys.argv:
            print(json.dumps(r, indent=1, ensure_ascii=False))


# ---------------- 格式泄漏审计（P2 关键护栏） ----------------
def local_lookup_baseline(task, c, n_samples=None, shielded=False):
    """只按 '?' 前 c 个字符做 key→答案频次查表（prequential 众数预测）。

    若很小的 c 就能复现某任务的"高分"，说明该任务被局部统计捷径解决，
    不构成结构能力证据。这是 P2 的判定护栏，不是新模型。
    """
    global N_SAMPLES
    saved = N_SAMPLES
    if n_samples:
        N_SAMPLES = n_samples
    try:
        toks, marks = build_stream(task, shielded=shielded)
    finally:
        N_SAMPLES = saved
    idx = {ch: i for i, ch in enumerate(ALPHABET)}
    V = len(ALPHABET)
    mark_by_pos = {p: (idx[a], sorted({idx[x] for x in ch}), s)
                   for p, a, ch, s in marks}
    # 局部 key = ? 前 c 个字符 + 位置是否为 '?' 后一步
    tab = defaultdict(lambda: defaultdict(float))
    rec = {s: {'n': 0, 'choices': 0, 'nll': 0.0}
           for s in ('short', 'long', 'all')}
    hist = []
    for pos, t in enumerate(toks):
        ti = idx[t]
        if pos in mark_by_pos:
            ai, ci, seg = mark_by_pos[pos]
            key = tuple(hist[-c:]) if c else ()
            z = tab[key]
            s = sum(z.values())
            p = np.array([(z[j] + 0.5) / (s + 0.5 * len(ci))
                          for j in ci], np.float64)
            p /= p.sum()
            pred = ci[int(np.argmax(p))]
            bits = float(-math.log2(max(p[ci.index(ai)], 1e-12)))
            for ss in (seg, 'all'):
                r = rec[ss]; r['n'] += 1
                r['choices'] += int(pred == ai)
                r['nll'] += bits
            tab[key][ai] += 1.0
        hist.append(ti)
    return {s: dict(n=r['n'],
                    acc_choices=round(r['choices'] / r['n'], 4),
                    nll_choices=round(r['nll'] / r['n'], 4))
            for s, r in rec.items()}


def leak_audit(shielded=False):
    out = {}
    for task in TASKS:
        out[task] = {f'local_c{c}': local_lookup_baseline(task, c, shielded=shielded)
                     for c in (1, 2, 3, 4, 8)}
    return out


def run_shielded(verbose=True):
    """抗泄漏变体：'?' 前加随机屏障后重测四模型 + 局部查表上限。"""
    cfg_full = dict(deep='on', cap_mult=1, narrow_idx='on',
                    kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')
    cfg_base = dict(deep='on', cap_mult=1, narrow_idx='on')
    models = [('uniform', {}), ('ngram', {}),
              ('easy_base', cfg_base), ('easy_full', cfg_full)]
    out = dict(mode='p2_shielded_probe', results={}, local_upper={})
    t0 = time.time()
    for name, cfg in models:
        kind = ('uniform' if name == 'uniform'
                else ('ngram' if name == 'ngram' else 'easy'))
        out['results'][name] = {}
        for task in TASKS:
            out['results'][name][task] = _eval_one(kind, cfg, task, shielded=True)
    out['local_upper'] = leak_audit(shielded=True)
    out['elapsed_s'] = round(time.time() - t0, 1)
    if verbose:
        for t in TASKS:
            r = out['results']['easy_full'][t]['all']
            lc = max(out['local_upper'][t][f'local_c{c}']['all']['acc_choices']
                     for c in (1, 2, 3, 4, 8))
            print('[{:14s}] easy_full acc={:.3f} nll={:.3f} '
                  'local_upper={:.3f}'.format(t, r['acc_choices'],
                                              r['nll_choices'], lc))
    return out


# ---------------- 统计判据 ----------------
def _wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def _binom_sf(k, n, p0):
    """单侧 P(X >= k | Binom(n,p0))，纯组合实现。"""
    from math import comb
    return float(sum(comb(n, i) * p0 ** i * (1 - p0) ** (n - i)
                     for i in range(k, n + 1)))


CHOICE_SIZE = {'copy_last': 36, 'parity': 2, 'count': 10, 'palindrome': 2,
               'anagram': 2, 'bracket': 2, 'add': 10, 'reverse_last': 36}


def significance(results, tasks=TASKS):
    """每个 (模型, 任务) 的 acc_choices 相对理论随机地板的 Wilson CI 与单侧检验。"""
    out = {}
    for model, per in results.items():
        out[model] = {}
        for t in tasks:
            r = per.get(t)
            if not r:
                continue
            n = r['all']['n']
            k = int(round(r['all']['acc_choices'] * n))
            p0 = 1.0 / CHOICE_SIZE[t]
            lo, hi = _wilson(k, n)
            p = _binom_sf(k, n, p0)
            out[model][t] = dict(n=n, k=k, acc=round(k / n, 4),
                                 chance=round(p0, 4), ci95=[lo, hi],
                                 p_one_sided=p,
                                 above_chance=bool(p < 0.05 and lo > p0),
                                 nll_choices=r['all']['nll_choices'],
                                 nll_chance=round(math.log2(CHOICE_SIZE[t]), 4))
    return out
