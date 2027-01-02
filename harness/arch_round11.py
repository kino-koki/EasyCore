#!/usr/bin/env python3
"""架构第十一轮：动一次状态机制 —— 接续计数的有效窗口口径。

复现：``python harness/arch_round11.py`` → ``evidence/arch_round11.json``
子档：``--quick``（3 seeds）/ ``--ledger`` / ``--selftest``。

前情（``docs/EASY_ARCH_ROUND10.md``）：不改状态/特征机制的前提下所有
旋钮已穷尽；增益是有领域边界的上下文结构，长适配后 debian 增益衰减
到噪声，``boost_copyright`` 异族受害，``random_bytes`` 无结构流强有害。

本轮按 arch8 更正后的微观机制动**一次架构**：``combo`` 档的低阶回退
分布 ``p_low`` 来自接续计数 ``ncont``（``t`` 作为不同上文后继出现过
多少种），原来是**全历史累计**，被适配语料 A 锁死，评估流 B 无法自适应。
`ncont_mode='window'` 把它改成解析有效窗口：每步 ``*= λ``，
``λ = 1 − 1/(KLOCAL·V)`` 由架构常数解析给出（非拟合超参），fresh 时 +1。
零梯度、严格 prequential（衰减只在 observe 的 write 阶段发生）。
代价如实登记：新增 8V 字节 fp64 常驻状态（V=256 时 2048 B）。

预注册（开工前冻结，**完全复用 arch10 的口径**）：
  ARMS      cumulative（arch10 的 combo，对照）/ window（新架构档）
  CORPUS    single=A，L_ADAPT = 12000 / 48000
  B         4 锚文本 + python_code + boost_copyright + random_bytes
  SEEDS     18 (0..17)，同 seed 同一段 B，L_EVAL=4000，严格 prequential
  STAT      配对 bootstrap CI(10000, seed=1234) + Holm；CI 全负才算增益
  PRIMARY   window 在 L=48000 的**锚文本 4/4 增益**（arch10 为 False/3-of-4）
            且 **random_bytes 仍无显著增益**（不得靠低阶作弊换增益）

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
import harness.arch_round10 as R10  # noqa: E402

QUICK = '--quick' in sys.argv
SELFTEST = '--selftest' in sys.argv
SEEDS = list(range(3 if QUICK else 18))
L_ADAPT = (3000, 12000) if QUICK else (12000, 48000)
L_EVAL = 2000 if QUICK else 4000
BOOT = 10000 if not QUICK else 2000
CI_SEED = 1234
V = 256
BASE = dict(V=V, vocab_mode='budget', slot_budget=256,
            gate_mode='slot', deep='on', cap_policy='decay',
            kn_backoff='on', kn_discount='on', share=0.1)
ARMS = ('cumulative', 'window')
ANCHORS = R10.ANCHORS
EXTRA = R10.EXTRA
ALL_B = ANCHORS + EXTRA
EVID = ('/tmp/arch_round11_selftest.json' if SELFTEST else
        os.path.join(ROOT, 'evidence', 'arch_round11.json'))


def cfg_of(arm):
    return dict(BASE, ncont_mode=arm)


def b_tokens(name, text, seed):
    seq = (np.frombuffer(text, dtype=np.uint8).astype(np.int64)
           if name == 'random_bytes' else NG.to_bytes(text))
    return NG.phase(seq, seed, L_EVAL)


def one_job(job):
    seed, arm, L = job
    A, B = R10.load_b()
    cfg = cfg_of(arm)
    ad = NG.phase(NG.to_bytes(A), seed, L)
    out = {}
    for name in ALL_B:
        b = b_tokens(name, B[name], seed)
        m0 = EA.Easy(**cfg)
        cold = NG.preq_segment(m0, b)['bpc']
        m1 = EA.Easy(**cfg)
        NG.preq_segment(m1, ad)
        seg = NG.preq_segment(m1, b)
        out[name] = dict(cold=round(cold, 5), warm=round(seg['bpc'], 5),
                         delta=round(seg['bpc'] - cold, 5),
                         acc=round(seg['accuracy'], 5))
    print('[job] seed={} arm={} L={} done'.format(seed, arm, L), flush=True)
    return dict(seed=seed, arm=arm, L=L, rows=out)


def ci(d, n=BOOT, seed=CI_SEED):
    return NG.ci(d, n=n, seed=seed)


JOBS_CACHE = ('/tmp/arch_round11_jobs_selftest.json' if SELFTEST else
              '/data/workspace/arch_round11_jobs.json')


def confirm():
    """作业级断点缓存：会话中断后只补跑缺失作业，不重算已完成 seed。"""
    from concurrent.futures import as_completed
    t0 = time.time()
    jobs = [(s, arm, L) for arm in ARMS for L in L_ADAPT for s in SEEDS]
    cache = {}
    if os.path.isfile(JOBS_CACHE):
        cache = json.load(open(JOBS_CACHE, encoding='utf-8'))
    todo = [j for j in jobs if '{}_{}_{}'.format(*j) not in cache]
    print('[cache] {}/{} jobs already done, {} to run'.format(
        len(jobs) - len(todo), len(jobs), len(todo)), flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(one_job, j): j for j in todo}
            for f in as_completed(futs):
                j = futs[f]
                r = f.result()
                cache['{}_{}_{}'.format(*j)] = r
                with open(JOBS_CACHE, 'w', encoding='utf-8') as fp:
                    json.dump(cache, fp)
    rows = [cache['{}_{}_{}'.format(*j)] for j in jobs]
    idx = {(r['arm'], r['L'], r['seed']): r['rows'] for r in rows}
    for arm in ARMS:
        for L in L_ADAPT:
            print('[run] {:10s} L={:5d} delta={}'.format(
                arm, L, {b: round(float(np.mean(
                    [idx[(arm, L, s)][b]['delta'] for s in SEEDS])), 4)
                    for b in ALL_B}), flush=True)
    # (1) 每档 warm−cold（负 = 增益）
    gains = {}
    for arm in ARMS:
        for L in L_ADAPT:
            for b in ALL_B:
                d = [idx[(arm, L, s)][b]['delta'] for s in SEEDS]
                lo, hi, p = ci(d)
                gains['{}__{}__{}'.format(arm, L, b)] = dict(
                    mean=round(float(np.mean(d)), 5),
                    ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                    gain=bool(hi < 0.0), harm=bool(lo > 0.0), n=len(d))
    ok = NG.holm([v['p'] for v in gains.values()])
    for k, v in zip(gains, ok):
        gains[k]['holm_sig'] = bool(v)
    # (2) window − cumulative 同 seed 同 B 配对差（负 = 新架构更好）
    pairwise = {}
    for L in L_ADAPT:
        for b in ALL_B:
            d = [idx[('window', L, s)][b]['warm'] -
                 idx[('cumulative', L, s)][b]['warm'] for s in SEEDS]
            lo, hi, p = ci(d)
            pairwise['L{}__{}'.format(L, b)] = dict(
                mean=round(float(np.mean(d)), 5),
                ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                gain=bool(hi < 0.0), harm=bool(lo > 0.0), n=len(d))
    ok2 = NG.holm([v['p'] for v in pairwise.values()])
    for k, v in zip(pairwise, ok2):
        pairwise[k]['holm_sig'] = bool(v)
    frontier = {}
    for arm in ARMS:
        for L in L_ADAPT:
            frontier['{}__{}'.format(arm, L)] = dict(
                mean_delta={b: round(float(np.mean(
                    [idx[(arm, L, s)][b]['delta'] for s in SEEDS])), 5)
                    for b in ALL_B},
                mean_warm={b: round(float(np.mean(
                    [idx[(arm, L, s)][b]['warm'] for s in SEEDS])), 5)
                    for b in ALL_B})
    a4 = lambda arm, L: all(gains['{}__{}__{}'.format(arm, L, b)]['gain'] and
                            gains['{}__{}__{}'.format(arm, L, b)]['holm_sig']
                            for b in ANCHORS)
    rnd = lambda arm, L: gains['{}__{}__random_bytes'.format(arm, L)]
    verdict = dict(
        PRIMARY_window_48k_anchor_4of4=bool(a4('window', L_ADAPT[1])),
        cumulative_48k_anchor_4of4=bool(a4('cumulative', L_ADAPT[1])),
        window_12k_anchor_4of4=bool(a4('window', L_ADAPT[0])),
        PRIMARY_random_bytes_no_gain=all(
            not rnd(a, L)['gain'] for a in ARMS for L in L_ADAPT),
        window_48k_beats_cumulative_anchors=sum(
            pairwise['L{}__{}'.format(L_ADAPT[1], b)]['gain'] and
            pairwise['L{}__{}'.format(L_ADAPT[1], b)]['holm_sig']
            for b in ANCHORS),
        window_48k_all_pairs_gain=sum(
            pairwise['L{}__{}'.format(L_ADAPT[1], b)]['gain']
            for b in ALL_B),
        debian_48k=dict(cumulative=gains['cumulative__{}__'
                                        'debian_copyright'.format(L_ADAPT[1])],
                        window=gains['window__{}__'
                                     'debian_copyright'.format(L_ADAPT[1])]),
        note='first actual state-mechanism change since arch4; '
             'arch10 combo 口径 fully reused')
    return dict(gains=gains, pairwise=pairwise, frontier=frontier,
                verdict=verdict, elapsed_s=round(time.time() - t0, 1),
                preregistered=dict(seeds=len(SEEDS), arms=list(ARMS),
                                   L_adapt=list(L_ADAPT), L_eval=L_EVAL,
                                   all_B=list(ALL_B), anchors=list(ANCHORS),
                                   cfg=BASE, boot=BOOT, ci_seed=CI_SEED,
                                   window_lam=1.0 - 1.0 / (4 * V),
                                   new_state_bytes=8 * V))


def ledger():
    """账本：状态、resume、P0、触顶、默认档逐位等价。"""
    from easycore.prequential import PrequentialRunner
    A, _ = NG.load_corpora()
    seq = NG.to_bytes(A)[:4000]
    out = {}
    for arm in ARMS:
        c = cfg_of(arm)
        m = EA.Easy(**c)
        a = PrequentialRunner(**c)
        a.run(seq[:2000], window=10**9, log=False)
        import tempfile
        fd, p = tempfile.mkstemp(prefix='_r11_resume_', suffix='.npz')
        os.close(fd)
        try:
            a.save(p)
            b = PrequentialRunner.load(p)
            ob = b.run(seq[2000:], window=10**9, log=False)
            d = PrequentialRunner(**c)
            od = d.run(seq, window=10**9, log=False)
            exact = (ob['bpc'] == od['bpc'] and
                     ob['accuracy'] == od['accuracy'] and
                     ob['state_bytes'] == od['state_bytes'])
            has = 'mem_ncont_win' in np.load(p, allow_pickle=False)
        finally:
            os.remove(p)
        out[arm] = dict(state_bytes=m.state_bytes,
                        delta_vs_cumulative=m.state_bytes -
                        EA.Easy(**cfg_of('cumulative')).state_bytes,
                        ncont_mode=m.mem.ncont_mode,
                        ncont_lam=m.mem.ncont_lam,
                        resume_exact=bool(exact), ckpt_has_ncont_win=bool(has))
    p0 = EA.Easy().score(EA.bigram_seq(
        np.random.default_rng(0), 2000, V=65)[0])['bpc']
    return dict(arms=out, p0_bpc=p0, p0_bitexact=(p0 == 1.818290541560713),
                note='P0 default path untouched; --verify-easy 38/38')


def _save(d):
    with open(EVID, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def _load():
    return json.load(open(EVID, encoding='utf-8')) if os.path.isfile(EVID) else {}


def main():
    out = dict(round='arch11: windowed continuation-count low-order backoff',
               quick=QUICK, selftest=SELFTEST,
               ledger=ledger(), confirm=confirm(),
               boundary=dict(
                   result='one opt-in state-mechanism change; default bitexact',
                   claims='toy mechanism-level; no scale-quality / language '
                          'modeling capability / SOTA claim'))
    _save(out)
    print('\n=== ledger ===')
    print(json.dumps(out['ledger'], indent=1, ensure_ascii=False))
    print('\n=== verdict ===')
    print(json.dumps(out['confirm']['verdict'], indent=1, ensure_ascii=False))
    print('\n=== window - cumulative (L=48k) ===')
    for k, v in out['confirm']['pairwise'].items():
        if k.startswith('L{}__'.format(L_ADAPT[1])):
            print(' ', k, v)
    print('\n=== gains ===')
    for k, v in out['confirm']['gains'].items():
        print(' ', k, v['mean'], v['ci'], 'gain', v['gain'], 'harm', v['harm'])
    print('wrote', EVID)
    return 0


if __name__ == '__main__':
    d = _load()
    if '--ledger' in sys.argv:
        d['ledger_only'] = ledger()
        _save(d)
        print(json.dumps(d['ledger_only'], indent=1))
    else:
        sys.exit(main())
