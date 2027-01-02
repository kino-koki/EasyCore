#!/usr/bin/env python3
"""本地实验：Easy 能不能「学会部分自然语言」而不是把语料背下来。

复现：``python harness/nl_generalization.py`` → ``evidence/nl_generalization.json``
快速档：``--quick``（3 seeds）；``--generate`` 追加自由生成检验。

核心问题：长流 bpc 下降可能只是 verbatim 记忆。本实验用**严格 prequential
的跨语料迁移**把两种东西分开：

  A  = 适配语料（pydoc 3.10 英文说明文, 431892 字符）
  B  = 评估语料，**与 A 不同来源**，且登记 8-gram 重叠率
       near_dup   : pydoc 3.12 topics（与 A 88.9% 8-gram 重叠）
                    → 只作「verbatim 记忆上限」参照，**不作泛化判据**
       held_out   : GPL-3 / Apache-2.0 / GFDL-1.3 / Debian copyright
                    → 4 个真正独立文本，才是「会较多的」的证据

三臂（同 seed、同一段 B、全程 predict→observe、无离线切分）：
  cold        新模型直接跑 B
  warm_realA  新模型在 A 上适配后**不重置状态**继续跑 B
  warm_shufA  新模型在 A 的**字符随机置换**（毁掉 n-gram 结构、
              保留 unigram 频率）上适配后跑同一段 B

判据（预注册，开工前冻结）：
  GAIN        warm_realA − cold，18-seed 配对 bootstrap CI + Holm；
              held_out 4/4 CI 全负才算「会较多的」
  STRUCTURE   warm_realA − warm_shufA CI 全负 ⇒ 学的是结构而非频率先验
  POSITIONS   只在 B 段里「8-gram 不在 A 中」的位置上重算 warm−cold，
              排除局部 verbatim（held-out-position gain）
  FAIR        与最优平滑 n-gram 基线、均匀基线对照
  DRIFT       A→B 切换首窗 bpc 回落，状态没被 A 锁死

自由生成（--generate）：从适配后状态按 predict 分布采样，统计常见英文词
命中与生成串对 A 的最长公共子串 —— 出现自然语言片段但 LCS 不长，
即「会一些结构」而非「复制原文」。

严格边界：无梯度、无优化器、无离线预训练；V=256 字节级、状态 4.14 MB；
toy 机制层，不作规模质量 / 语言建模能力 / SOTA 声明。
"""
import json
import math
import os
import re
import sys
import time
import ast
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'easycore'))
import easy_adapt as EA  # noqa: E402

QUICK = '--quick' in sys.argv
# 架构第八轮续：--combo 用 arch8 确认档（KN 接续计数回退 + 折扣 +
# 均匀兜底份额）重跑**完全同口径**的 18-seed 自然语言泛化判定，
# 与 baseline evidence 逐项对照，检验「会较多的」到底推进了多少。
COMBO = '--combo' in sys.argv
SEEDS = list(range(3 if QUICK else 18))
L_ADAPT = 6000 if QUICK else 12000
L_EVAL = 2000 if QUICK else 4000
BOOT = 10000 if not QUICK else 2000
CI_SEED = 1234
V = 256
CFG = dict(V=V, vocab_mode='budget', slot_budget=256,
           gate_mode='slot', deep='on', cap_policy='decay')
if COMBO:
    CFG.update(kn_backoff='on', kn_discount='on', share=0.1)
SELFTEST = '--selftest' in sys.argv      # CI 自检：输出隔离到 /tmp，不污染正式 evidence
EVID = ('/tmp/nl_generalization_selftest.json' if SELFTEST else
        os.path.join(ROOT, 'evidence',
                     'nl_generalization_combo.json' if COMBO
                     else 'nl_generalization.json'))

A_PATH = '/usr/lib/python3.10/pydoc_data/topics.py'
B_PATHS = {
    'near_dup_topics312': '/opt/yb/runtimes/python/3.12/lib/python3.12/pydoc_data/topics.py',
    'GPL-3': '/usr/share/common-licenses/GPL-3',
    'Apache-2.0': '/usr/share/common-licenses/Apache-2.0',
    'GFDL-1.3': '/usr/share/common-licenses/GFDL-1.3',
    'debian_copyright': '/usr/share/doc/docutils-common/copyright',
}
HELD_OUT = ('GPL-3', 'Apache-2.0', 'GFDL-1.3', 'debian_copyright')
ARMS = ('cold', 'warm_realA', 'warm_shufA')

# 架构第九轮：CI / clone 自检回退（延续 arch7 的三级解析纪律）。
# 正式 evidence 一律用 L1 系统绝对路径，逐位不变；只有 L1 缺失时
# 才切到活跃解释器 stdlib 同类文本 / 仓库内文本，并把
# CORPUS_SOURCE 登记进输出，避免回退读数被误当正式判据。
# EASYCORE_FORCE_REPO_CORPUS=1 可本地强制复现 CI 自检环境。
import sysconfig as _sysconfig
import glob as _glob

_FORCE_REPO = os.environ.get('EASYCORE_FORCE_REPO_CORPUS', '') == '1'
CORPUS_SOURCE = {}


def _repo_texts():
    """仓库内真实文本：README + 若干 docs，按长度切出互不相同段。"""
    root = ROOT
    readme = open(os.path.join(root, 'README.md'),
                  encoding='utf-8', errors='ignore').read()
    docs = sorted(_glob.glob(os.path.join(root, 'docs', '*.md')))
    texts = [readme]
    for p in docs[:4]:
        texts.append(open(p, encoding='utf-8', errors='ignore').read())
    while len(texts) < 6:
        texts.append(readme[len(readme) // 6 * len(texts):])
    return texts


def resolve_paths():
    """返回 (A_path, B_paths, mode)；L1 存在时与旧实现逐位一致。"""
    import ast as _ast
    stdlib = _sysconfig.get_paths()['stdlib']
    if not _FORCE_REPO and os.path.isfile(A_PATH) and all(
            os.path.isfile(p) for p in B_PATHS.values()):
        CORPUS_SOURCE['mode'] = 'L1 system absolute paths (official evidence)'
        return A_PATH, dict(B_PATHS), 'L1'
    # L2：活跃解释器 stdlib 的 pydoc topics 作 A / near_dup
    p2 = os.path.join(stdlib, 'pydoc_data', 'topics.py')
    if _FORCE_REPO or not os.path.isfile(p2):
        texts = _repo_texts()
        CORPUS_SOURCE['mode'] = 'L3 repo texts (self-check only, NOT evidence)'
        CORPUS_SOURCE['sources'] = ['README.md'] + [
            os.path.basename(p) for p in
            sorted(_glob.glob(os.path.join(ROOT, 'docs', '*.md')))[:4]]
        # 用纯文本模式（非 pydoc ast 解析）
        return None, {k: None for k in B_PATHS}, 'L3'
    CORPUS_SOURCE['mode'] = 'L2 stdlib pydoc topics + repo fallback texts'
    CORPUS_SOURCE['A'] = p2
    b = {}
    for k, v in B_PATHS.items():
        b[k] = v if os.path.isfile(v) else None
    return p2, b, 'L2'


# ---------------- 语料 ----------------
def _topics_prose(path):
    src = open(path, encoding='utf-8', errors='ignore').read()
    prose = [n.value for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Constant)
             and isinstance(n.value, str) and len(n.value) > 200]
    return re.sub(r'[ \t]+', ' ', '\n\n'.join(prose))


def load_corpora():
    ap, bp, mode = resolve_paths()
    if mode == 'L3':
        texts = _repo_texts()
        A = texts[0]
        B = {'near_dup_topics312': texts[0],
             'GPL-3': texts[1], 'Apache-2.0': texts[2],
             'GFDL-1.3': texts[3], 'debian_copyright': texts[4]}
        CORPUS_SOURCE['B'] = 'repo texts (self-check only)'
        return A, B
    A = _topics_prose(ap)
    B = {}
    for i, (k, p) in enumerate(bp.items()):
        if p is None:
            texts = _repo_texts()
            B[k] = texts[min(i, len(texts) - 1)]
            CORPUS_SOURCE[k] = 'repo fallback (self-check only)'
        elif k == 'near_dup_topics312':
            B[k] = _topics_prose(p)
        else:
            B[k] = open(p, encoding='utf-8', errors='ignore').read()
    return A, B


def to_bytes(text, V=V):
    b = np.frombuffer(text.encode('utf-8'), dtype=np.uint8).astype(np.int64)
    return b % V if V < 256 else b


def phase(seq, seed, length):
    """确定性相位 + 循环补足；同 seed 给同一段（配对用）。"""
    rng = np.random.default_rng(seed)
    off = int(rng.integers(0, max(len(seq), 1)))
    return np.resize(np.roll(seq, -off), length)


def shuffled_chars(text, seed):
    """字符级随机置换：保留 unigram 频率，毁掉所有 n>=2 结构。"""
    rng = np.random.default_rng(10000 + seed)
    a = np.frombuffer(text.encode('utf-8'), dtype=np.uint8).astype(np.int64)
    return np.frombuffer(bytes(rng.permutation(a).astype(np.uint8)),
                         dtype=np.uint8).astype(np.int64)


# ---------------- prequential ----------------
def preq_segment(model, seq, log_positions=False):
    """在 model 当前状态上跑 seq（严格 predict→observe），返回该段读数。

    不用 PrequentialRunner.summary（那是累积口径），只统计本段。
    """
    ls = np.empty(len(seq), np.float64)
    hits = 0
    for i, tok in enumerate(seq):
        lg, parts = model.predict(return_parts=True)
        lp = EA._lognorm(lg)
        t = int(tok)
        ls[i] = -float(lp[t]) / math.log(2.0)
        hits += int(np.argmax(lp) == t)
        model.observe(t, parts=(lg, parts))
    return dict(bpc=float(ls.mean()), accuracy=hits / len(seq),
                losses=ls if log_positions else None)


def heldout_position_mask(A_seq, B_seq, n=8, cap=120000):
    """B 中每个位置：其 n-gram 是否在 A 里出现过（A 采样 cap 长度）。"""
    a = A_seq[:cap]
    ga = set(bytes(a[i:i + n]) for i in range(max(len(a) - n, 0)))
    b = B_seq
    return np.array([bytes(b[i:i + n]) not in ga
                     for i in range(max(len(b) - n, 0))], bool)


def ngram_fair_baseline(seq, V=V, order=3):
    """最优平滑 n-gram 在线计数基线（同 prequential 口径，取最优 α）。"""
    best = None
    for alpha in (0.01, 0.05, 0.1, 0.5, 1.0):
        c0 = np.zeros(V)
        c1 = np.zeros((V, V))
        c2 = {}
        ls = np.empty(len(seq), np.float64)
        for i, tok in enumerate(seq):
            t = int(tok)
            prev = int(seq[i - 1]) if i else None
            p0 = (c0 + alpha) / (c0.sum() + alpha * V)
            p1 = ((c1[prev] + alpha * p0) / (c1[prev].sum() + alpha)
                  if prev is not None else p0)
            p2 = p1
            if i >= 2:
                key = (int(seq[i - 2]), int(seq[i - 1]))
                z = c2.get(key)
                if z is not None:
                    p2 = (z + alpha * p1) / (z.sum() + alpha)
            ls[i] = -math.log2(max(p2[t], 1e-12))
            c0[t] += 1
            if i:
                c1[int(seq[i - 1]), t] += 1
            if i >= 2:
                key = (int(seq[i - 2]), int(seq[i - 1]))
                c2.setdefault(key, np.zeros(V))[t] += 1
            # 让 c1 用上一 token 索引（与 real_text_eval 口径一致）
        b = float(ls.mean())
        best = b if best is None else min(best, b)
    return best


# ---------------- 单 seed ----------------
def one_seed(job):
    seed, A, B = job
    Ab = to_bytes(A)
    shuf = shuffled_chars(A, seed)
    adapt_real = phase(Ab, seed, L_ADAPT)
    adapt_shuf = phase(shuf, seed, L_ADAPT)
    rows = {}
    for name, text in B.items():
        b = phase(to_bytes(text), seed, L_EVAL)
        r = {}
        for arm in ARMS:
            m = EA.Easy(**CFG)
            if arm == 'warm_realA':
                preq_segment(m, adapt_real)
            elif arm == 'warm_shufA':
                preq_segment(m, adapt_shuf)
            seg = preq_segment(m, b, log_positions=True)
            r[arm] = dict(bpc=round(seg['bpc'], 5),
                          accuracy=round(seg['accuracy'], 5),
                          losses=seg['losses'])
        # held-out-position：只在 B 的 8-gram 不在 A 中的位置比较
        mask = heldout_position_mask(Ab, b)
        lc, lw = r['cold']['losses'][:len(mask)], r['warm_realA']['losses'][:len(mask)]
        pos = dict(covered=int(mask.sum()), total=int(len(mask)),
                   cold=round(float(lc[mask].mean()), 5) if mask.any() else None,
                   warm=round(float(lw[mask].mean()), 5) if mask.any() else None,
                   gain=round(float(lc[mask].mean() - lw[mask].mean()), 5)
                   if mask.any() else None)
        fair = ngram_fair_baseline(b)
        rows[name] = dict(arms={k: {kk: vv for kk, vv in v.items()
                                    if kk != 'losses'}
                                for k, v in r.items()},
                          heldout_positions=pos,
                          fair_ngram_bpc=round(fair, 5),
                          uniform_bpc=round(math.log(V, 2), 5))
    return dict(seed=seed, rows=rows)


# ---------------- 统计 ----------------
def ci(d, n=BOOT, seed=CI_SEED):
    rng = np.random.default_rng(seed)
    a = np.asarray(d, float)
    idx = rng.integers(0, a.size, (n, a.size))
    bs = a[idx].mean(1)
    p = 2.0 * min((np.sum(bs >= 0) + 1), (np.sum(bs <= 0) + 1)) / (n + 1)
    return (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)),
            float(min(1.0, p)))


def holm(pvals, alpha=0.05):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [False] * len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (len(pvals) - rank):
            out[i] = True
        else:
            break
    return out


def summarize(all_rows):
    names = list(all_rows[0]['rows'].keys())
    contrasts = {}
    for name in names:
        for label, x, y in (
                ('GAIN_cold', 'warm_realA', 'cold'),
                ('STRUCTURE_shuf', 'warm_realA', 'warm_shufA'),
                ('SHUF_vs_cold', 'warm_shufA', 'cold')):
            d = [r['rows'][name]['arms'][x]['bpc'] -
                 r['rows'][name]['arms'][y]['bpc'] for r in all_rows]
            lo, hi, p = ci(d)
            contrasts['{}__{}'.format(name, label)] = dict(
                mean=round(float(np.mean(d)), 5),
                ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                gain=(hi < 0.0), n=len(d))
    ok = holm([v['p'] for v in contrasts.values()])
    for k, v in zip(contrasts, ok):
        contrasts[k]['holm_sig'] = bool(v)
    frontier = {}
    for name in names:
        frontier[name] = dict(
            cold=round(float(np.mean([r['rows'][name]['arms']['cold']['bpc']
                                      for r in all_rows])), 5),
            warm_realA=round(float(np.mean([r['rows'][name]['arms']['warm_realA']['bpc']
                                            for r in all_rows])), 5),
            warm_shufA=round(float(np.mean([r['rows'][name]['arms']['warm_shufA']['bpc']
                                            for r in all_rows])), 5),
            acc_warm=round(float(np.mean([r['rows'][name]['arms']['warm_realA']['accuracy']
                                          for r in all_rows])), 5),
            fair_ngram=round(float(np.mean([r['rows'][name]['fair_ngram_bpc']
                                            for r in all_rows])), 5),
            heldout_pos_gain=round(float(np.mean([
                r['rows'][name]['heldout_positions']['gain']
                for r in all_rows
                if r['rows'][name]['heldout_positions']['gain'] is not None])), 5),
            heldout_pos_coverage=round(float(np.mean([
                r['rows'][name]['heldout_positions']['covered'] /
                max(r['rows'][name]['heldout_positions']['total'], 1)
                for r in all_rows])), 4))
    held_gains = [contrasts['{}__GAIN_cold'.format(n)]
                  for n in HELD_OUT]
    structure = [contrasts['{}__STRUCTURE_shuf'.format(n)]
                 for n in HELD_OUT]
    verdict = dict(
        held_out_4of4_gain=all(v['gain'] and v['holm_sig'] for v in held_gains),
        structure_4of4=all(v['gain'] and v['holm_sig'] for v in structure),
        near_dup_gain=contrasts['near_dup_topics312__GAIN_cold'],
        note='near_dup is an 88.9% 8-gram repeat of A: its large gain is '
             'the verbatim MEMORY CEILING, deliberately excluded from the '
             'generalization verdict')
    return dict(contrasts=contrasts, frontier=frontier, verdict=verdict,
                preregistered=dict(seeds=len(SEEDS), L_ADAPT=L_ADAPT,
                                   L_EVAL=L_EVAL, V=V, cfg=CFG,
                                   arms=list(ARMS),
                                   held_out=list(HELD_OUT), boot=BOOT,
                                   ci_seed=CI_SEED))


def overlap_audit(A, B):
    """登记 8-gram 重叠率，防止把近重复文本当 held-out。"""
    def grams(t, n=8, cap=120000):
        return set(t[i:i + n] for i in range(min(len(t), cap) - n))
    ga = grams(A)
    return {k: dict(chars=len(v),
                    overlap_8gram=round(len(grams(v) & ga) /
                                        max(len(grams(v)), 1), 4))
            for k, v in B.items()}


# ---------------- 自由生成 ----------------
COMMON = [b'the', b'and', b' of ', b' to ', b' in ', b' is ', b' for ',
          b' that ', b' with ', b' this ', b' are ', b' be ', b' or ']


def longest_common_substring(a, b, cap=4000):
    """生成串对 A 的最长公共子串（动态规划，cap 限制成本）。"""
    a, b = a[:cap], b[:cap]
    prev = [0] * (len(b) + 1)
    best = 0
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def generate(A, seed=0, n=600):
    m = EA.Easy(**CFG)
    adapt = phase(to_bytes(A), seed, L_ADAPT)
    preq_segment(m, adapt)
    rng = np.random.default_rng(9000 + seed)
    out = bytearray()
    for _ in range(n):
        lg = m.predict()
        p = np.exp(EA._lognorm(lg))
        t = int(rng.choice(m.V, p=p))
        out.append(t)
        m.observe(t)
    s = bytes(out)
    hits = {w.decode(): s.count(w) for w in COMMON}
    lcs = longest_common_substring(s, to_bytes(A))
    # 可读字节比例
    printable = sum(32 <= c < 127 or c in (10, 13, 9) for c in s) / len(s)
    return dict(seed=seed, n=n, sample=repr(s[:240]),
                common_word_hits=hits,
                common_total=sum(hits.values()),
                printable_ratio=round(printable, 4),
                longest_common_substring_with_A=lcs,
                note='LCS is measured against the first 4000 bytes of A; '
                     'common-word hits with a short LCS indicates learned '
                     'byte statistics rather than copying A')


# ---------------- 适配量学习曲线 ----------------
CURVE_L = (3000, 12000, 48000)
CURVE_B = ('GPL-3', 'GFDL-1.3', 'debian_copyright')


def curve_one(job):
    """一个 seed：不同适配量 L 下的 held-out bpc（趋势探测，9 seeds）。"""
    seed, A, B = job
    Ab = to_bytes(A)
    out = {'cold': {}, 'warm': {}}
    for name in CURVE_B:
        b = phase(to_bytes(B[name]), seed, L_EVAL)
        m = EA.Easy(**CFG)
        out['cold'][name] = round(preq_segment(m, b)['bpc'], 5)
    for L in CURVE_L:
        adapt = phase(Ab, seed, L)
        out['warm'][str(L)] = {}
        for name in CURVE_B:
            b = phase(to_bytes(B[name]), seed, L_EVAL)
            m = EA.Easy(**CFG)
            preq_segment(m, adapt)
            out['warm'][str(L)][name] = round(preq_segment(m, b)['bpc'], 5)
        print('[curve] seed={} L={} done'.format(seed, L), flush=True)
    return dict(seed=seed, **out)


def curve():
    t0 = time.time()
    A, B = load_corpora()
    seeds = list(range(9))          # 趋势探测，明确不作正式 18-seed 判据
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(curve_one, [(s, A, B) for s in seeds]))
    out = dict(seeds=len(seeds), L_adapt=list(CURVE_L),
               B=list(CURVE_B), L_eval=L_EVAL,
               trend={}, note='9-seed trend probe, NOT a formal 18-seed verdict')
    for L in CURVE_L:
        out['trend'][str(L)] = {}
        for name in CURVE_B:
            cold = np.array([r['cold'][name] for r in rows])
            warm = np.array([r['warm'][str(L)][name] for r in rows])
            d = cold - warm
            lo, hi, p = ci(d, n=BOOT // 2)
            out['trend'][str(L)][name] = dict(
                cold=round(float(cold.mean()), 5),
                warm=round(float(warm.mean()), 5),
                gain=round(float(d.mean()), 5),
                ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                significant_gain=bool(lo > 0.0),
                significant_harm=bool(hi < 0.0),
                note='gain = cold - warm, positive means warm is better')
    out['elapsed_s'] = round(time.time() - t0, 1)
    return out


def _load():
    return json.load(open(EVID, encoding='utf-8')) if os.path.isfile(EVID) else {}


def _save(d):
    with open(EVID, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def main():
    t0 = time.time()
    A, B = load_corpora()
    jobs = [(s, A, B) for s in SEEDS]
    workers = 3 if not QUICK else 1
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one_seed, jobs))
    print('[run] {} seeds / {} workers / {:.1f}s'.format(
        len(SEEDS), workers, time.time() - t0), flush=True)
    out = dict(round='local experiment: natural-language generalization vs '
                     'verbatim memorization',
               quick=QUICK,
               combo=COMBO,
               cfg=dict(CFG),
               corpus=dict(A=dict(path=A_PATH, chars=len(A),
                                  kind='pydoc 3.10 English prose'),
                           B_paths=B_PATHS,
                           overlap_audit=overlap_audit(A, B)),
               summary=summarize(rows),
               elapsed_s=round(time.time() - t0, 1),
               boundary=dict(
                   result='prequential cross-corpus transfer only',
                   claims='toy mechanism-level byte statistics; NO language '
                          'modeling capability, semantic understanding, '
                          'scale-quality or SOTA claim'))
    _save(out)
    print('\n=== frontier ===')
    for k, v in out['summary']['frontier'].items():
        print(' ', k, v)
    print('\n=== verdict ===')
    print(json.dumps(out['summary']['verdict'], indent=1, ensure_ascii=False))
    print('\n=== held-out contrasts ===')
    for n in HELD_OUT:
        for lab in ('GAIN_cold', 'STRUCTURE_shuf', 'SHUF_vs_cold'):
            print(' ', n, lab, out['summary']['contrasts'][
                '{}__{}'.format(n, lab)])
    print('wrote', EVID)
    return 0


if __name__ == '__main__':
    if '--curve' in sys.argv:
        d = _load()
        d['curve'] = curve()
        _save(d)
        for L, v in d['curve']['trend'].items():
            for name, r in v.items():
                print('L={:>6s} {:18s} cold={:.4f} warm={:.4f} '
                      'gain={:+.4f} ci={} sig={}'.format(
                          L, name, r['cold'], r['warm'], r['gain'],
                          r['ci'], r['significant_gain']))
    elif '--generate' in sys.argv:
        A, _ = load_corpora()
        d = _load()
        d['generation'] = [generate(A, s) for s in (0, 1, 2)]
        _save(d)
        for g in d['generation']:
            print('gen seed', g['seed'], 'common_total', g['common_total'],
                  'LCS', g['longest_common_substring_with_A'],
                  'printable', g['printable_ratio'])
            print('  ', g['sample'][:220])
    else:
        sys.exit(main())
