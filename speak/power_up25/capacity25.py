#!/usr/bin/env python3
"""第二十五轮：容量阶梯——B1 闭式读出的特征容量/特征族扫描。

只读引用 paradigm_p2p / harness.capability_probe / easycore，不改其文件。
严格 prequential，无离线训练、无梯度、无优化器、无外部语料。

    python capacity25.py --align    # P0 对齐闸：B231 复现 r24
    python capacity25.py --scan     # 6 seeds × 8 tasks × 4 档
    python capacity25.py --edge     # B599 拐点 3 seeds × 3 tasks
    python capacity25.py --uncap    # 长屏障解除对照（只读诊断）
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
LAGS_8 = (1, 2, 4, 8, 16, 32, 48, 64)
LAGS_12 = (1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 64, 96)


class CapReadout:
    """可配置特征族的任务级在线闭式 RLS 读出（复刻 PP.T2 语义）。"""
    def __init__(self, lags=LAGS_4, mode='plain', base_cfg=None,
                 ridge=1.0):
        self.lags, self.mode = tuple(lags), mode
        self.d = (len(lags) + 1) * V + 1
        self.ridge = ridge
        self.A = np.eye(self.d) * ridge
        self.b = np.zeros((self.d, V))
        self.W = np.zeros((self.d, V))
        self.base = EA.Easy(V=V, **(base_cfg or PP.CFG_FULL))
        self.recent = []
        self._last_z = None
        self._lp_prev = np.zeros(V)
        self.n_updates = 0

    @property
    def state_bytes(self):
        return int(self.A.nbytes + self.b.nbytes + self.W.nbytes
                   + self.base.state_bytes + len(self.recent) * 8
                   + self._lp_prev.nbytes)

    def _features(self):
        lp = np.asarray(self.base.predict(), np.float64)
        z = np.empty(self.d)
        z[:V] = lp
        off = V
        # 特征族替换：把第一个 lag 桶换成 Δlogp（d 不变）
        buckets = list(self.lags)
        if self.mode == 'diff':
            z[off:off + V] = lp - self._lp_prev
            off += V
            buckets = buckets[1:]
        for lag in buckets:
            seg = self.recent[-lag:]
            z[off:off + V] = 0.0
            for j, t in enumerate(seg):
                z[off + t] += math.exp(-j / max(lag, 1))
            off += V
        z[-1] = 1.0
        self._lp_prev = lp
        return z

    def predict(self):
        z = self._features()
        self._last_z = z
        logits = self.W.T @ z
        return CP._lognorm(logits) if hasattr(CP, '_lognorm') else \
            (logits - np.log(np.exp(logits - logits.max()).sum()) - logits.max())

    def observe(self, ti, supervise=False):
        self.base.observe(ti)
        self.recent.append(ti)
        if len(self.recent) > max(96, max(self.lags)):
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
            raise MemoryError('cap25 budget exceeded: {} > {}'.format(
                self.state_bytes, BUDGET))

    def signature(self):
        return dict(d=int(self.d), lags=list(self.lags), mode=self.mode,
                    w_norm=round(float(np.linalg.norm(self.W)), 4),
                    n_updates=int(self.n_updates),
                    state_bytes=int(self.state_bytes))


SPECS = {
    'C0': None,
    'B231': dict(lags=LAGS_4, mode='plain'),
    'B415': dict(lags=LAGS_8, mode='plain'),
    'B231e': dict(lags=LAGS_4, mode='diff'),
    'B599': dict(lags=LAGS_12, mode='plain'),
    # 长屏障解除对照：只改 base 配置（deep=off 不触 SparseCnt cap）
    'U231': dict(lags=LAGS_4, mode='plain',
                 base_cfg=dict(deep='off', cap_mult=1, narrow_idx='on')),
}


def make_model(name):
    if name == 'C0':
        return PP.make_model('C0')
    return CapReadout(**SPECS[name])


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
            m.observe(ti)          # Easy.observe 不接受 supervise（实现修正）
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
        seeds, models, tasks, shield = SEEDS[:1], ('B231',), CP.TASKS, 'short'
    elif mode == 'scan':
        seeds, models = SEEDS[:6], ('C0', 'B231', 'B415', 'B231e')
        tasks, shield = CP.TASKS, 'short'
    elif mode == 'edge':
        seeds = SEEDS[:3]; models = ('B231', 'B599')
        tasks, shield = ('bracket', 'count', 'copy_last'), 'short'
    elif mode == 'confirm':
        # 6-seed Holm 功效不足（24 组校正下符号检验最小 p=0.375），
        # 用 r24 的 18-seed 全量口径确认 B415 的实质增益
        seeds = SEEDS; models = ('C0', 'B415')
        tasks, shield = CP.TASKS, 'short'
    elif mode == 'edge18':
        seeds = SEEDS; models = ('B231', 'B599')
        tasks, shield = ('bracket', 'count', 'copy_last'), 'short'
    else:   # uncap 只读诊断
        seeds = SEEDS[:3]; models = ('C0', 'U231')
        tasks, shield = ('copy_last', 'add', 'reverse_last'), 'long'
    jobs = [(m, t, s, shield) for s in seeds for t in tasks for m in models]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_job, jobs))
    out = dict(mode='capacity25_' + mode, n_seeds=len(seeds),
               n_jobs=len(jobs), elapsed_s=round(time.time() - t0, 1),
               shield=shield, models=list(models), tasks=list(tasks),
               rows=rows)
    json.dump(out, open(os.path.join(EVID, mode + '25.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    ab = sum(1 for r in rows if r.get('aborted'))
    print('{}: {} jobs in {}s, aborted={}'.format(
        mode, len(jobs), out['elapsed_s'], ab), flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    MODES = ('align', 'scan', 'edge', 'uncap', 'confirm', 'edge18')
    for k in MODES:
        ap.add_argument('--' + k, action='store_true')
    a = ap.parse_args()
    run(next(k for k in MODES if getattr(a, k)))
