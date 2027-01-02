#!/usr/bin/env python3
"""架构第九轮：等长适配下，「语料多样性」能否让 Easy 会得更多。

复现：``python harness/arch_round9.py`` → ``evidence/arch_round9.json``
子档：``--quick``（3 seeds）/ ``--generate``。

问题来自前两轮：
  - ``docs/EASY_NL_GENERALIZATION.md``：学会了可迁移结构但只有
    0.15~0.17 bit，堆适配量 3k→48k 反而更专化（负迁移）。
  - ``docs/EASY_ARCH_ROUND8.md``：归因更正为哈希回退表污染；
    KN 回退 + 折扣 + 均匀兜底把 4/4 泛化修好，增益升到 0.23~0.47 bit。

本轮问的是最后一个自由度：**同样多的 token，换成多个领域的文本
会不会让结构学得更通用**。严格控制：
  适配总长 L_ADAPT 固定（不靠堆量）；
  评估 B 与 seed/phase 完全不变；
  只改变适配语料的构成（single / mixed / foreign）；
  18 seeds，配对 bootstrap CI + Holm。

适配语料三档：
  single  = A（pydoc 3.10 英文说明文）循环补足
  mixed   = A + 3 个与所有 B 8-gram 重叠极低的独立真实文本，
            等长分段拼接（仍补到同一 L_ADAPT）
  foreign = 只用那 3 个独立文本，完全不含 A

新增文本均做 8-gram 重叠审计并登记；与 B 最大重叠 < 0.05 才入选，
避免把近重复文本当独立领域。两档模型配置：baseline 与 combo(arch8)。

严格边界：无梯度、无优化器、无离线预训练；V=256 字节级；
toy 机制层，不作规模质量 / 语言建模能力 / SOTA 声明。
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'easycore'))
import easy_adapt as EA  # noqa: E402
import harness.nl_generalization as NG  # noqa: E402

QUICK = '--quick' in sys.argv
SEEDS = list(range(3 if QUICK else 18))
L_ADAPT = 4000 if QUICK else 12000
L_EVAL = 2000 if QUICK else 4000
BOOT = 10000 if not QUICK else 2000
CI_SEED = 1234
V = 256
BASE = dict(V=V, vocab_mode='budget', slot_budget=256,
            gate_mode='slot', deep='on', cap_policy='decay')
COMBO = dict(BASE, kn_backoff='on', kn_discount='on', share=0.1)
CFG = {'baseline': BASE, 'combo': COMBO}
CORPUS_ARMS = ('single', 'mixed', 'foreign')
HELD_OUT = ('GPL-3', 'Apache-2.0', 'GFDL-1.3', 'debian_copyright')
SELFTEST = '--selftest' in sys.argv
EVID = ('/tmp/arch_round9_selftest.json' if SELFTEST else
        os.path.join(ROOT, 'evidence', 'arch_round9.json'))

# 与所有 B 的 8-gram 重叠都极低的独立真实文本（详见 overlap_audit）。
# 都是本地系统文档：Debian 机器可读版权清单 / 许可说明 / manpages 版权。
EXTRA_PATHS = (
    '/usr/share/doc/libboost-filesystem1.74.0/copyright',
    '/usr/share/doc/manpages-dev/copyright',
    '/usr/share/doc/libwebkit2gtk-4.0-37/copyright',
)


EXTRA_SOURCE = {}


def load_sources():
    A, B = NG.load_corpora()
    extras = []
    for i, p in enumerate(EXTRA_PATHS):
        if os.path.isfile(p):
            extras.append(open(p, encoding='utf-8', errors='ignore').read())
            EXTRA_SOURCE[p] = 'L1 system absolute path'
        else:
            # CI / clone 自检回退：仓库内文本的不同切片，只验脚本可运行
            t = NG._repo_texts()[min(i + 1, 5)]
            extras.append(t * 3)
            EXTRA_SOURCE[p] = 'repo text fallback (self-check only)'
    return A, B, extras


def overlap_audit(A, B, extras):
    """登记适配源与所有评估 B 的 8-gram 重叠率。"""
    def grams(t, n=8, cap=120000):
        return set(t[i:i + n] for i in range(min(len(t), cap) - n))
    gb = {k: grams(v) for k, v in B.items()}
    src = {'A': A}
    for p, t in zip(EXTRA_PATHS, extras):
        src[os.path.basename(os.path.dirname(p)) + '/' +
            os.path.basename(p)] = t
    out = {}
    for name, text in src.items():
        g = grams(text)
        out[name] = dict(chars=len(text),
                         overlap={k: round(len(g & v) / max(len(g), 1), 4)
                                  for k, v in gb.items()},
                         max_vs_B=round(max(len(g & v) / max(len(g), 1)
                                            for v in gb.values()), 4))
    return out


def build_adapt(kind, seed, A, extras, L=L_ADAPT):
    """构造适配流：等长 L，只改语料构成。"""
    Ab = NG.to_bytes(A)
    eb = [NG.to_bytes(t) for t in extras]
    if kind == 'single':
        return NG.phase(Ab, seed, L)
    if kind == 'foreign':
        parts = [NG.phase(x, seed + 700 + i, L // len(eb))
                 for i, x in enumerate(eb)]
    else:  # mixed: A 与 3 个独立文本各占 1/4
        parts = [NG.phase(Ab, seed, L // 4)] + [
            NG.phase(x, seed + 700 + i, L // 4) for i, x in enumerate(eb)]
    seq = np.concatenate(parts)
    return np.resize(seq, L)       # 严格等长，避免"更多 token"混淆


def one_job(job):
    seed, cfg_name, kind = job
    A, B, extras = load_sources()
    cfg = CFG[cfg_name]
    ad = build_adapt(kind, seed, A, extras)
    out = {}
    for name in HELD_OUT:
        b = NG.phase(NG.to_bytes(B[name]), seed, L_EVAL)
        m0 = EA.Easy(**cfg)
        cold = NG.preq_segment(m0, b)['bpc']
        m1 = EA.Easy(**cfg)
        NG.preq_segment(m1, ad)
        seg = NG.preq_segment(m1, b)
        out[name] = dict(cold=round(cold, 5), warm=round(seg['bpc'], 5),
                         delta=round(seg['bpc'] - cold, 5),
                         acc=round(seg['accuracy'], 5))
    return dict(seed=seed, cfg=cfg_name, kind=kind, rows=out)


def ci(d, n=BOOT, seed=CI_SEED):
    return NG.ci(d, n=n, seed=seed)


def confirm():
    t0 = time.time()
    jobs = [(s, c, k) for c in CFG for k in CORPUS_ARMS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(one_job, jobs))
    idx = {(r['cfg'], r['kind'], r['seed']): r['rows'] for r in rows}
    for c in CFG:
        for k in CORPUS_ARMS:
            rs = [r['rows'] for r in rows
                  if r['cfg'] == c and r['kind'] == k]
            print('[run] {:9s} {:8s} delta={}'.format(
                c, k, {b: round(float(np.mean([x[b]['delta'] for x in rs])), 4)
                       for b in HELD_OUT}), flush=True)
    # (1) 每档 warm−cold 增益（负 = 增益）
    gains = {}
    for c in CFG:
        for k in CORPUS_ARMS:
            rs = [r['rows'] for r in rows
                  if r['cfg'] == c and r['kind'] == k]
            for b in HELD_OUT:
                d = [x[b]['delta'] for x in rs]
                lo, hi, p = ci(d)
                gains['{}__{}__{}'.format(c, k, b)] = dict(
                    mean=round(float(np.mean(d)), 5),
                    ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                    gain=bool(hi < 0.0), n=len(d))
    ok = NG.holm([v['p'] for v in gains.values()])
    for kk, v in zip(gains, ok):
        gains[kk]['holm_sig'] = bool(v)
    # (2) 同 cfg 下 mixed/foreign 相对 single 的 warm bpc 配对差
    pairwise = {}
    for c in CFG:
        for k in ('mixed', 'foreign'):
            for b in HELD_OUT:
                d = [idx[(c, k, s)][b]['warm'] -
                     idx[(c, 'single', s)][b]['warm'] for s in SEEDS]
                lo, hi, p = ci(d)
                pairwise['{}__{}__{}'.format(c, k, b)] = dict(
                    mean=round(float(np.mean(d)), 5),
                    ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                    gain=bool(hi < 0.0), n=len(d))
    ok2 = NG.holm([v['p'] for v in pairwise.values()])
    for kk, v in zip(pairwise, ok2):
        pairwise[kk]['holm_sig'] = bool(v)
    frontier = {}
    for c in CFG:
        for k in CORPUS_ARMS:
            rs = [r['rows'] for r in rows
                  if r['cfg'] == c and r['kind'] == k]
            frontier['{}__{}'.format(c, k)] = dict(
                mean_warm={b: round(float(np.mean([x[b]['warm'] for x in rs])), 5)
                           for b in HELD_OUT},
                mean_delta={b: round(float(np.mean([x[b]['delta'] for x in rs])), 5)
                            for b in HELD_OUT},
                mean_acc={b: round(float(np.mean([x[b]['acc'] for x in rs])), 5)
                          for b in HELD_OUT},
                worst=max(round(float(np.mean([x[b]['delta'] for x in rs])), 5)
                          for b in HELD_OUT))
    verdict = dict(
        mixed_better_than_single_4of4=all(
            pairwise['{}__mixed__{}'.format(c, b)]['gain'] and
            pairwise['{}__mixed__{}'.format(c, b)]['holm_sig']
            for c in CFG for b in HELD_OUT),
        mixed_beats_single_any=sum(
            pairwise['{}__mixed__{}'.format(c, b)]['gain']
            for c in CFG for b in HELD_OUT),
        foreign_better_than_single_4of4=all(
            pairwise['{}__foreign__{}'.format(c, b)]['gain'] and
            pairwise['{}__foreign__{}'.format(c, b)]['holm_sig']
            for c in CFG for b in HELD_OUT),
        all_arms_4of4_gain={
            '{}__{}'.format(c, k): all(gains['{}__{}__{}'.format(c, k, b)]['gain']
                                   for b in HELD_OUT)
            for c in CFG for k in CORPUS_ARMS},
        note='equal-length control: ONLY adaptation corpus composition '
             'varies; 18 seeds paired CI + Holm')
    A, B, extras = load_sources()
    return dict(gains=gains, pairwise=pairwise, frontier=frontier,
                verdict=verdict, overlap=overlap_audit(A, B, extras),
                corpus_source=dict(NG.CORPUS_SOURCE),
                extra_source=dict(EXTRA_SOURCE),
                elapsed_s=round(time.time() - t0, 1),
                preregistered=dict(seeds=len(SEEDS), cfg=list(CFG),
                                   corpus_arms=list(CORPUS_ARMS),
                                   held_out=list(HELD_OUT),
                                   L_ADAPT=L_ADAPT, L_EVAL=L_EVAL,
                                   equal_length=True, boot=BOOT,
                                   ci_seed=CI_SEED, base=BASE,
                                   combo=COMBO,
                                   extra_paths=list(EXTRA_PATHS)))


def generate():
    """自由生成对照：single / mixed 两种适配语料，combo 档。"""
    A, B, extras = load_sources()
    out = {}
    for kind in ('single', 'mixed'):
        out[kind] = []
        for seed in (0, 1, 2):
            m = EA.Easy(**COMBO)
            NG.preq_segment(m, build_adapt(kind, seed, A, extras))
            rng = np.random.default_rng(9000 + seed)
            s = bytearray()
            for _ in range(600):
                lg = m.predict()
                p = np.exp(EA._lognorm(lg))
                t = int(rng.choice(m.V, p=p))
                s.append(t)
                m.observe(t)
            bs = bytes(s)
            hits = {w.decode(): bs.count(w) for w in NG.COMMON}
            out[kind].append(dict(
                seed=seed, sample=repr(bs[:240]),
                common_total=sum(hits.values()),
                common_word_hits=hits,
                printable_ratio=round(sum(32 <= c < 127 or c in (10, 13, 9)
                                          for c in bs) / len(bs), 4),
                LCS=NG.longest_common_substring(bs, NG.to_bytes(A))))
    return out


def _save(d):
    with open(EVID, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def _load():
    return json.load(open(EVID, encoding='utf-8')) if os.path.isfile(EVID) else {}


def main():
    out = dict(round='arch9: equal-length multi-domain adaptation',
               quick=QUICK, confirm=confirm(),
               boundary=dict(
                   result='no architecture change; corpus composition only',
                   claims='toy mechanism-level; no scale-quality / language '
                          'modeling capability / SOTA claim'))
    _save(out)
    print('\n=== verdict ===')
    print(json.dumps(out['confirm']['verdict'], indent=1, ensure_ascii=False))
    print('\n=== pairwise (mixed/foreign vs single) ===')
    for k, v in out['confirm']['pairwise'].items():
        print(' ', k, v)
    print('\n=== gains ===')
    for k, v in out['confirm']['gains'].items():
        print(' ', k, v['mean'], v['ci'], 'gain', v['gain'])
    print('\n=== overlap ===')
    for k, v in out['confirm']['overlap'].items():
        print(' ', k, 'chars', v['chars'], 'max_vs_B', v['max_vs_B'])
    print('wrote', EVID)
    return 0


if __name__ == '__main__':
    if '--generate' in sys.argv:
        d = _load()
        d['generation'] = generate()
        _save(d)
        for kind, gs in d['generation'].items():
            for g in gs:
                print(kind, 'seed', g['seed'], 'common', g['common_total'],
                      'LCS', g['LCS'], 'printable', g['printable_ratio'])
                print('  ', g['sample'][:200])
    else:
        sys.exit(main())
