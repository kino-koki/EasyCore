#!/usr/bin/env python3
"""第二十七轮：固定特征，只换求解器（RIDGE / GDA / KERN）。

只读引用 paradigm_p2p / harness.capability_probe / easycore，不改其文件。
严格 prequential：无离线训练、无梯度、无优化器、无外部语料。

    python solver27.py --align   # P0 对齐闸：RIDGE 复现 r26 B599
    python solver27.py --full    # 18 seeds × 8 tasks × 4 档
"""
import os
import sys
import json
import math
import time
import argparse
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
os.makedirs(EVID, exist_ok=True)
V = len(CP.ALPHABET)
IDX = {c: i for i, c in enumerate(CP.ALPHABET)}
LOG2 = math.log(2)
SEEDS = PP.SEEDS
BUDGET = 4000000

LAGS_12 = (1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 64, 96)
H = 256                      # 与 r26 一致：无条件创建的只读 addr 表
_rng = np.random.default_rng(0x58E8942)
G = _rng.standard_normal((12 * V + V + 1, 32)) / math.sqrt(12 * V + V + 1)
N_PROTO = 2048
TAU = 8.0
GDA_ALPHA = 1.0
RIDGE_LAM = 1.0


def _logaddexp_reduceat(a, starts, counts):
    """按段 logsumexp：仅对 counts>0 的段，返回 (V,) 的 log-sum-exp。"""
    out = np.full(counts.shape[0], -np.inf)
    idx = np.nonzero(counts > 0)[0]
    if idx.size:
        out[idx] = np.logaddexp.reduceat(a, starts[idx])
    return out


class SolverReadout:
    """共享特征 z，求解器为唯一变量。"""
    def __init__(self, solver='ridge'):
        assert solver in ('ridge', 'gda', 'kern')
        self.solver = solver
        self.d = 12 * V + V + 1          # 599，与 r25/r26 B599 一致
        self.lags = LAGS_12
        self.base = EA.Easy(V=V, **PP.CFG_FULL)
        # r26 无条件创建的只读 addr 表（保持状态/对齐逐位一致）
        self.addr = {K: np.zeros((H, V), np.float32) for K in (2, 3)}
        self.recent = []
        self._last_z = None
        self.n_updates = 0
        if solver == 'ridge':
            self.A = np.eye(self.d) * RIDGE_LAM
            self.b = np.zeros((self.d, V))
            self.W = np.zeros((self.d, V))
        elif solver == 'gda':
            self.n_y = np.zeros(V)
            self.s_y = np.zeros((V, self.d))
            self.q = np.zeros(self.d)          # Σ z_i²（共享方差充分统计量）
            self.n_tot = 0
        else:
            self.P = np.zeros((N_PROTO, 32))
            self.Y = np.zeros(N_PROTO, np.int64)
            self.np = 0
            self._order = None
            self._starts = None
            self._counts = np.zeros(V, np.int64)

    @property
    def state_bytes(self):
        s = (self.base.state_bytes + len(self.recent) * 8
             + sum(a.nbytes for a in self.addr.values()))
        if self.solver == 'ridge':
            s += self.A.nbytes + self.b.nbytes + self.W.nbytes
        elif self.solver == 'gda':
            s += (self.n_y.nbytes + self.s_y.nbytes + self.q.nbytes + 8)
        else:
            s += (self.P.nbytes + self.Y.nbytes + self._counts.nbytes + 8)
        return int(s)

    def _features(self):
        """与 r26 MixReadout(lags=LAGS_12, extras=()) 逐位一致。"""
        lp = np.asarray(self.base.predict(), np.float64)
        z = np.empty(self.d)
        off = 0
        z[off:off + V] = lp; off += V
        for lag in self.lags:
            seg = self.recent[-lag:]
            z[off:off + V] = 0.0
            for j, t in enumerate(seg):
                z[off + t] += math.exp(-j / max(lag, 1))
            off += V
        z[-1] = 1.0
        return z

    def _solve_ridge(self, z):
        return self.W.T @ z

    def _solve_gda(self, z):
        mu = self.s_y / (self.n_y[:, None] + GDA_ALPHA)
        sig2 = 1.0 + self.q / max(self.n_tot, 1)
        pi = (self.n_y + 1.0) / (self.n_y.sum() + V)
        d = z[None, :] - mu
        return np.log(pi + 1e-300) - 0.5 * (d * d / sig2[None, :]).sum(1)

    def _solve_kern(self, z):
        n = self.np
        if n == 0:
            return np.zeros(V)
        pz = G.T @ z
        d2 = ((self.P[:n] - pz[None, :]) ** 2).sum(1)
        score = -d2 / (2.0 * TAU)
        if self._order is None:
            self._order = np.argsort(self.Y[:n])
            self._starts = np.cumsum(np.r_[0, self._counts])[:-1]
        ss = score[self._order]
        return _logaddexp_reduceat(ss, self._starts, self._counts) \
            - math.log(n)

    def predict(self):
        z = self._features()
        self._last_z = z
        if self.solver == 'ridge':
            logits = self._solve_ridge(z)
        elif self.solver == 'gda':
            logits = self._solve_gda(z)
        else:
            logits = self._solve_kern(z)
        return CP._lognorm(logits) if hasattr(CP, '_lognorm') else \
            (logits - np.log(np.exp(logits - logits.max()).sum())
             - logits.max())

    def observe(self, ti, supervise=False):
        self.base.observe(ti)
        self.recent.append(ti)
        lim = max(96, max(self.lags))
        if len(self.recent) > lim:
            self.recent.pop(0)
        if supervise and self._last_z is not None:
            z = self._last_z
            if self.solver == 'ridge':
                y = np.zeros(V); y[ti] = 1.0
                self.A += np.outer(z, z)
                self.b += np.outer(z, y)
                self.W = np.linalg.solve(self.A, self.b)
            elif self.solver == 'gda':
                self.n_y[ti] += 1.0
                self.s_y[ti] += z
                self.q += z * z
                self.n_tot += 1
            else:
                p = self.np % N_PROTO
                old = int(self.Y[p]) if self.np >= N_PROTO else -1
                self.P[p] = G.T @ z
                self.Y[p] = ti
                if self.np >= N_PROTO and old >= 0:
                    self._counts[old] -= 1
                self._counts[ti] += 1
                self.np += 1
                self._order = None
                self._starts = None
            self.n_updates += 1
            self._last_z = None
        if self.state_bytes > BUDGET:
            raise MemoryError('solver27 budget exceeded: {} > {}'.format(
                self.state_bytes, BUDGET))

    def signature(self):
        return dict(solver=self.solver, d=int(self.d),
                    n_updates=int(self.n_updates),
                    state_bytes=int(self.state_bytes),
                    addr_bytes=int(sum(a.nbytes for a in self.addr.values())))


SPECS = {'RIDGE': 'ridge', 'GDA': 'gda', 'KERN': 'kern'}


def make_model(name):
    if name == 'C0':
        return PP.make_model('C0')
    return SolverReadout(SPECS[name])


def evaluate(name, task, seed, shield='short'):
    toks, marks = PP._stream(task, seed, shield)
    mark_by_pos = {p: (IDX[a], sorted({IDX[c] for c in ch}), s)
                   for p, a, ch, s in marks}
    m = make_model(name)
    rec = {s: {'n': 0, 'full': 0, 'choices': 0, 'nll': 0.0}
           for s in ('short', 'long', 'all')}
    for pos, t in enumerate(toks):
        lp = m.predict()
        ti = IDX[t]
        is_ans = pos in mark_by_pos
        if is_ans:
            ai, ci, seg = mark_by_pos[pos]
            sub = lp[ci]
            lsub = sub - np.log(np.exp(sub - sub.max()).sum()) - sub.max()
            bits = float(-lsub[ci.index(ai)] / LOG2)
            for s in (seg, 'all'):
                r = rec[s]; r['n'] += 1
                r['full'] += int(int(np.argmax(lp)) == ai)
                r['choices'] += int(ci[int(np.argmax(sub))] == ai)
                r['nll'] += bits
        if name == 'C0':
            m.observe(ti)
        else:
            m.observe(ti, supervise=is_ans)
    out = {s: dict(n=r['n'],
                   acc_full=round(r['full'] / r['n'], 4),
                   acc_choices=round(r['choices'] / r['n'], 4),
                   nll_choices=round(r['nll'] / r['n'], 4))
           for s, r in rec.items()}
    return out, ({} if name == 'C0' else m.signature())


def _job(a):
    name, task, seed, shield = a
    try:
        r, sig = evaluate(name, task, seed, shield)
        return dict(model=name, task=task, seed=seed, shield=shield,
                    result=r, signature=sig)
    except Exception as e:
        return dict(model=name, task=task, seed=seed, shield=shield,
                    aborted=True,
                    error='{}: {}'.format(type(e).__name__,
                                         str(e))[:200])


def run(mode, workers=4):
    if mode == 'align':
        seeds = SEEDS; models = ('RIDGE',)
        tasks, shield = CP.TASKS, 'short'
    else:
        seeds = SEEDS; models = ('C0', 'RIDGE', 'GDA', 'KERN')
        tasks, shield = CP.TASKS, 'short'
    jobs = [(m, t, s, shield) for s in seeds for t in tasks for m in models]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_job, jobs))
    out = dict(mode='solver27_' + mode, n_seeds=len(seeds),
               n_jobs=len(jobs), elapsed_s=round(time.time() - t0, 1),
               shield=shield, models=list(models), tasks=list(tasks),
               rows=rows)
    json.dump(out, open(os.path.join(EVID, mode + '27.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    ab = sum(1 for r in rows if r.get('aborted'))
    print('{}: {} jobs in {}s, aborted={}'.format(
        mode, len(jobs), out['elapsed_s'], ab), flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--align', action='store_true')
    ap.add_argument('--full', action='store_true')
    a = ap.parse_args()
    run('align' if a.align else 'full')
