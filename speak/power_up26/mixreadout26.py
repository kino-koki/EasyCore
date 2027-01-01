#!/usr/bin/env python3
"""第二十六轮：解析累加器 × 固定槽内容寻址统计特征（换机制，不改架构）。

只读引用 paradigm_p2p / harness.capability_probe / easycore，不改其文件。
严格 prequential：无离线训练、无梯度、无优化器、无外部语料。

    python mixreadout26.py --align    # P0 对齐闸：B599 复现 r25
    python mixreadout26.py --full     # 18 seeds × 8 tasks × 4 档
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

LAGS_4 = (1, 4, 16, 48)
LAGS_12 = (1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 64, 96)
H = 256
_rng = np.random.default_rng(0x82BA929)
COEF = {K: _rng.integers(1, 100000, K).astype(np.int64)
        for K in (2, 3)}


def slot(key, K):
    return int((np.dot(np.asarray(key, np.int64), COEF[K])) % H)


EXTRA = ('sum', 'alt', 'decay16', 'decay48',
         'addr2', 'addr3', 'addr3s', 'diff')


class MixReadout:
    """可配置特征族的任务级在线闭式 RLS 读出 + 固定槽寻址统计。"""
    def __init__(self, lags=LAGS_12, extras=(), ridge=1.0):
        self.lags, self.extras = tuple(lags), tuple(extras)
        self.d = (1 + len(lags) + len(extras)) * V + 1
        self.ridge = ridge
        self.A = np.eye(self.d) * ridge
        self.b = np.zeros((self.d, V))
        self.W = np.zeros((self.d, V))
        self.base = EA.Easy(V=V, **PP.CFG_FULL)
        self.addr = {K: np.zeros((H, V), np.float32) for K in (2, 3)}
        self.recent = []
        self._last_z = None
        self._lp_prev = np.zeros(V)
        self.n_updates = 0

    @property
    def state_bytes(self):
        return int(self.A.nbytes + self.b.nbytes + self.W.nbytes
                   + self.base.state_bytes + len(self.recent) * 8
                   + self._lp_prev.nbytes
                   + sum(a.nbytes for a in self.addr.values()))

    def _accum(self, scale):
        out = np.zeros(V)
        for j, t in enumerate(reversed(self.recent)):
            out[t] += scale(j)
        return out

    def _features(self):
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
        for e in self.extras:
            if e == 'sum':
                v = self._accum(lambda j: 1.0)
            elif e == 'alt':
                v = self._accum(lambda j: 1.0 if j % 2 == 0 else -1.0)
            elif e == 'decay16':
                v = self._accum(lambda j: math.exp(-j / 16.0))
            elif e == 'decay48':
                v = self._accum(lambda j: math.exp(-j / 48.0))
            elif e in ('addr2', 'addr3', 'addr3s'):
                K = 2 if e == 'addr2' else 3
                key = tuple(self.recent[-K:]) if len(self.recent) >= K else None
                c = (self.addr[K][slot(key, K)].astype(np.float64)
                     if key is not None else np.zeros(V))
                if e == 'addr3s':
                    v = np.log((c + 0.5) / (c.sum() + 0.5 * V))
                else:
                    v = np.log1p(c)
            elif e == 'diff':
                v = lp - self._lp_prev
            else:
                raise ValueError(e)
            z[off:off + V] = v; off += V
        z[-1] = 1.0
        self._lp_prev = lp
        return z

    def predict(self):
        z = self._features()
        self._last_z = z
        logits = self.W.T @ z
        return CP._lognorm(logits) if hasattr(CP, '_lognorm') else \
            (logits - np.log(np.exp(logits - logits.max()).sum())
             - logits.max())

    def observe(self, ti, supervise=False):
        # 固定槽寻址统计：只用已消费 token 作 key，写入后才 append 当前 token
        for K in (2, 3):
            if len(self.recent) >= K:
                key = tuple(self.recent[-K:])
                self.addr[K][slot(key, K), ti] += 1.0
        self.base.observe(ti)
        self.recent.append(ti)
        lim = max(96, max(self.lags))
        if len(self.recent) > lim:
            self.recent.pop(0)
        if supervise and self._last_z is not None:
            z = self._last_z
            y = np.zeros(V); y[ti] = 1.0
            self.A += np.outer(z, z)
            self.b += np.outer(z, y)
            self.W = np.linalg.solve(self.A, self.b)
            self.n_updates += 1
            self._last_z = None
        if self.state_bytes > BUDGET:
            raise MemoryError('mix26 budget exceeded: {} > {}'.format(
                self.state_bytes, BUDGET))

    def signature(self):
        return dict(d=int(self.d), lags=list(self.lags),
                    extras=list(self.extras),
                    w_norm=round(float(np.linalg.norm(self.W)), 4),
                    n_updates=int(self.n_updates),
                    state_bytes=int(self.state_bytes),
                    addr_bytes=int(sum(a.nbytes for a in self.addr.values())))


SPECS = {
    'B599': dict(lags=LAGS_12, extras=()),
    'F415': dict(lags=LAGS_4,
                 extras=('sum', 'alt', 'addr2', 'addr3')),
    'F599': dict(lags=LAGS_4,
                 extras=('sum', 'alt', 'decay16', 'decay48',
                         'addr2', 'addr3', 'addr3s', 'diff')),
}


def make_model(name):
    if name == 'C0':
        return PP.make_model('C0')
    return MixReadout(**SPECS[name])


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
        seeds = SEEDS; models = ('B599',)
        tasks, shield = ('bracket', 'count', 'copy_last'), 'short'
    else:
        seeds = SEEDS; models = ('C0', 'B599', 'F415', 'F599')
        tasks, shield = CP.TASKS, 'short'
    jobs = [(m, t, s, shield) for s in seeds for t in tasks for m in models]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_job, jobs))
    out = dict(mode='mixreadout26_' + mode, n_seeds=len(seeds),
               n_jobs=len(jobs), elapsed_s=round(time.time() - t0, 1),
               shield=shield, models=list(models), tasks=list(tasks),
               rows=rows)
    json.dump(out, open(os.path.join(EVID, mode + '26.json'), 'w',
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
