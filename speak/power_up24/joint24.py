#!/usr/bin/env python3
"""第二十四轮 T3：付费买能力——显式可寻址缓冲 × 任务级在线闭式读出。

只读引用 paradigm_p2p / harness.capability_probe / easycore，不改其文件。
严格 prequential，无离线训练、无梯度、无优化器、无外部语料。

    python joint24.py --quick     # 3 seed 自检
    python joint24.py --full      # 18 seed × 8 task 全量
    python joint24.py --long      # 第三道闸长屏障
    python joint24.py --gates     # 判定
"""
import os
import sys
import json
import math
import time
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

UP = '/data/workspace/easy_land'
P2P = '/data/workspace/paradigm_p2p'
for _p in (UP, os.path.join(UP, 'easycore'), P2P):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import harness.capability_probe as CP      # noqa: E402 只读
import easycore.easy_adapt as EA           # noqa: E402 只读
import p2p_experiment as PP                # noqa: E402 只读

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')
V = len(CP.ALPHABET)
IDX = {c: i for i, c in enumerate(CP.ALPHABET)}
LOG2 = math.log(2)
SEEDS = PP.SEEDS
W_CAP = 65536                 # 付费：旧 W=8192 在长屏障 fail-loud
BUDGET = 4000000              # G4 便宜硬闸
MIX_RIDGE = 1.0


class AddressableLarge(PP.AddressableBuffer):
    """A1 付费放大版：环形容量 65536，其余语义与上游逐字一致。"""
    W = W_CAP
    K = 3


class JointAddressableReadout:
    """T3：A1 精确寻址 + B1 闭式 RLS 读出 + 2 维在线闭式混合门。

    严格 prequential：predict() 只用已消费 token；答案监督只在
    observe(supervise=True) 里以闭式 RLS 并入，无梯度/优化器。
    """
    def __init__(self):
        self.a1 = AddressableLarge()
        self.b1 = PP.T2()
        # 2 维在线闭式 ridge：A(2x2), b(2xV)，权重 W=A^{-1}b
        self.A = np.eye(2) * MIX_RIDGE
        self.b = np.zeros((2, V))
        self.W = np.zeros((2, V))
        self._last = None
        self.n_mix = 0
        self.hits = 0
        self.queries = 0

    @property
    def state_bytes(self):
        return int(self.a1.state_bytes + self.b1.state_bytes
                   + self.A.nbytes + self.b.nbytes + self.W.nbytes)

    def _logp(self, lp):
        return np.asarray(lp, np.float64)

    def predict(self):
        la = self._logp(self.a1.predict())
        lb = self._logp(self.b1.predict())
        z = np.array([1.0, 0.0])
        # 二维线性读出：w0 给 A1、w1 给 B1 的 log 空间增量
        logits = (self.W.T @ z) * 0.0
        # 混合：以闭式学习的 g 在两者间插值（默认 g=0 → 纯 B1）
        g = float(np.clip(self.W[0, 0], 0.0, 1.0))
        lp = g * la + (1.0 - g) * lb
        self._last = (z, la, lb)
        return CP._lognorm(lp) if hasattr(CP, '_lognorm') else \
            (lp - np.log(np.exp(lp - lp.max()).sum()) - lp.max())

    def observe(self, ti, supervise=False):
        self.a1.observe(ti)
        self.b1.observe(ti, supervise=supervise)
        if supervise and self._last is not None:
            z, la, lb = self._last
            y = np.zeros(V); y[ti] = 1.0
            self.A += np.outer(z, z)
            self.b += np.outer(z, y)
            self.W = np.linalg.solve(self.A, self.b)
            self.n_mix += 1
            self._last = None
        if self.state_bytes > BUDGET:
            raise MemoryError('T3 budget exceeded: {} > {}'.format(
                self.state_bytes, BUDGET))

    def signature(self):
        return dict(hit_rate=round(self.a1.hit_rate, 4),
                    n_keys=len(self.a1.mem),
                    w_norm=round(float(np.linalg.norm(self.b1.W)), 4),
                    mix_g=round(float(np.clip(self.W[0, 0], 0, 1)), 4),
                    n_mix=int(self.n_mix),
                    state_bytes=int(self.state_bytes))


def make_model(name):
    if name in ('C0', 'C1', 'T1', 'T2'):
        return PP.make_model(name)
    if name == 'T3':
        return JointAddressableReadout()
    raise ValueError(name)


def _predict(m, name):
    return m.predict(V) if name == 'C2' else m.predict()


def _observe(m, name, ti, supervise=False):
    if name in ('T2', 'T3'):
        m.observe(ti, supervise=supervise)
    else:
        m.observe(ti)


def evaluate(name, task, seed, shield='short'):
    toks, marks = PP._stream(task, seed, shield)
    mark_by_pos = {p: (IDX[a], sorted({IDX[c] for c in ch}), s)
                   for p, a, ch, s in marks}
    m = make_model(name)
    rec = {s: {'n': 0, 'full': 0, 'choices': 0, 'nll': 0.0}
           for s in ('short', 'long', 'all')}
    hits = 0
    for pos, t in enumerate(toks):
        lp = _predict(m, name)
        ti = IDX[t]
        is_ans = pos in mark_by_pos
        if is_ans:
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
            if name == 'T3':
                key = tuple(m.a1.hist[-3:]) if len(m.a1.hist) >= 3 else None
                if key in m.a1.mem and m.a1.mem[key].sum() > 0:
                    hits += 1
        _observe(m, name, ti, supervise=is_ans)
    out = {s: dict(n=r['n'],
                   acc_full=round(r['full'] / r['n'], 4),
                   acc_choices=round(r['choices'] / r['n'], 4),
                   nll_choices=round(r['nll'] / r['n'], 4))
           for s, r in rec.items()}
    if name == 'T3':
        m.a1.queries = out['all']['n']; m.a1.hits = hits
    sig = (m.signature() if name in ('T1', 'T2', 'T3') else {})
    return out, sig


def _job(a):
    name, task, seed, shield = a
    r, sig = evaluate(name, task, seed, shield)
    return dict(model=name, task=task, seed=seed, shield=shield,
                result=r, signature=sig)


def _safe_job(a):
    try:
        return _job(a)
    except Exception as e:
        return dict(model=a[0], task=a[1], seed=a[2], shield=a[3],
                    aborted=True,
                    error='{}: {}'.format(type(e).__name__,
                                         str(e))[:200])


def run(mode):
    t0 = time.time()
    if mode == 'quick':
        seeds = SEEDS[:3]; models = ('C0', 'T2', 'T3'); shield = 'short'
    elif mode == 'full':
        seeds = SEEDS; models = ('C0', 'T2', 'T3'); shield = 'short'
    elif mode == 'long2':
        seeds = SEEDS[:6]; models = ('C0', 'T2'); shield = 'long'
    else:
        seeds = SEEDS; models = ('C0', 'T3'); shield = 'long'
    jobs = [(m, t, s, shield) for s in seeds for t in CP.TASKS
            for m in models]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(_safe_job, jobs))
    out = dict(mode='joint24_' + mode, n_seeds=len(seeds),
               n_jobs=len(jobs), elapsed_s=round(time.time() - t0, 1),
               shield=shield, models=list(models), rows=rows)
    fn = {'quick': 'quick24.json', 'full': 'full24.json',
          'long': 'long24.json', 'long2': 'long2_24.json'}[mode]
    json.dump(out, open(os.path.join(EVID, fn), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    ab = sum(1 for r in rows if r.get('aborted'))
    print('{}: {} jobs in {}s, aborted={}'.format(
        mode, len(jobs), out['elapsed_s'], ab), flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--long', action='store_true')
    ap.add_argument('--long2', action='store_true')
    a = ap.parse_args()
    run('quick' if a.quick else ('full' if a.full else
        ('long2' if a.long2 else 'long')))
