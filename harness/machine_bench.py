#!/usr/bin/env python3
"""架构第六轮：实机基准 —— 把 0.4~4 天的外推区间收成一个真值。

在目标机器（Xeon E5-2690 v4, 14c/28t, DDR4-2400 4ch）上直接跑：

    # 1) 缩放校准（约几分钟）：workers 1/2/4/8/14 各跑短分片
    OPENBLAS_NUM_THREADS=1 python harness/machine_bench.py --calibrate \
        --out evidence/machine_bench.json

    # 2) 真正的 1e9-token 18 流（长时间，可断点续）
    OPENBLAS_NUM_THREADS=1 numactl --cpunodebind=0 --membind=0 \
      python harness/machine_bench.py --run-1e9 \
        --out evidence/run1e9.json --out-dir shards/ --resume

设计要点：
  - 不改模型、不改判定口径：直接用 easycore.shards.run_shards 的
    18-seed 独立流；配置固定为第四轮推荐档（arch4 CFG）。
  - --calibrate 用固定小分片量测缩放曲线，实测斜率/饱和点，
    给出 1e9 的**实测依据**外推（区分理想线性上界与拟合值）。
  - --run-1e9 把 1e9 拆成 18 片（每片 55,555,556 步），
    per-shard npz checkpoint 可断点续；总耗时与 bpc 落 JSON。
  - 一律如实登记：不外推成别机器的结论，不把循环语料包装成
    独立 1e9 语料（--input 可给真实语料文件）。

严格边界：无梯度、无优化器、无离线预训练；toy 机制层，
不作规模质量/SOTA 声明。
"""
import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'easycore'))
from easycore.shards import run_shards  # noqa: E402

CFG = dict(V=256, vocab_mode='budget', slot_budget=256,
           gate_mode='slot', deep='on', readout='rls', cap_policy='decay')
N_SHARDS = 18
TOTAL = 1_000_000_000
SHARD_TOKENS = math.ceil(TOTAL / N_SHARDS)


def machine_info():
    info = dict(platform=platform.platform(), processor=platform.processor(),
                python=sys.version.split()[0], numpy=np.__version__)
    try:
        cpus = open('/proc/cpuinfo').read()
        m = [l.split(':', 1)[1].strip() for l in cpus.splitlines()
             if l.startswith('model name')]
        info['cpu_model'] = m[0] if m else 'unknown'
        info['logical_cores'] = len([l for l in cpus.splitlines()
                                     if l.startswith('processor')])
    except OSError:
        pass
    for key, path in [('threads', 'OPENBLAS_NUM_THREADS'),
                      ('numactl', 'NUMA_BIND')]:
        info[key] = os.environ.get(path, 'unset')
    return info


def calibrate(args):
    """workers 阶梯的实测缩放曲线。"""
    cfg = dict(CFG)
    if args.input:
        corpus = args.input
    else:
        corpus = None
    grid = [int(x) for x in args.workers.split(',')]
    out = dict(mode='calibrate', machine=machine_info(), cfg=cfg,
               shard_tokens=args.cal_tokens, n_shards=N_SHARDS,
               corpus=corpus or 'README.md (cyclic)',
               measurements={})
    for w in grid:
        a = run_shards(cfg, shard_tokens=args.cal_tokens,
                       n_shards=min(N_SHARDS, max(w * 2, 4)),
                       window=max(args.cal_tokens // 2, 1),
                       workers=w, corpus=corpus, verbose=False)
        out['measurements']['workers_{}'.format(w)] = dict(
            workers=w, n_shards=a['n_shards'], wall_s=a['wall_s'],
            aggregate_tok_per_s=a['aggregate_tok_per_s'],
            per_worker_tok_per_s=round(a['aggregate_tok_per_s'] / w, 1),
            speedup_vs_single=a['speedup_vs_single'],
            bpc_mean=a['bpc_mean'], bpc_std=a['bpc_std'])
        print('[cal] workers={:2d}  {:9.1f} tok/s  per_worker={:8.1f}  '
              'speedup={:.2f}x  bpc={:.4f}'.format(
                  w, a['aggregate_tok_per_s'],
                  a['aggregate_tok_per_s'] / w,
                  a['speedup_vs_single'], a['bpc_mean']), flush=True)
    xs = np.array(grid, float)
    ys = np.array([out['measurements']['workers_{}'.format(w)]
                   ['aggregate_tok_per_s'] for w in grid], float)
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = np.polyval([slope, intercept], xs)
    ss = 1.0 - float(np.sum((ys - pred) ** 2) /
                     max(np.sum((ys - ys.mean()) ** 2), 1e-9))
    best = float(ys.max())
    out['fit'] = dict(
        slope_per_core=round(float(slope), 1),
        intercept=round(float(intercept), 1), r2=round(ss, 4),
        measured_peak_tok_per_s=round(best, 1),
        peak_workers=int(grid[int(np.argmax(ys))]),
        days_1e9_at_measured_peak=round(TOTAL / best / 86400, 3),
        days_1e9_ideal_linear_14c=round(
            float(TOTAL / (ys[0] * 14) / 86400), 3),
        days_1e9_fitted_14c=round(
            float(TOTAL / max(float(slope * 14 + intercept), 1) / 86400), 3),
        note='measured_peak is the fast answer; fitted/ideal are '
             'extrapolations for comparison, not measurements')
    return out


def run_1e9(args):
    """真跑 18 流 × 55,555,556 步 = 1,000,000,008 token。"""
    cfg = dict(CFG)
    out_dir = args.out_dir or os.path.join(ROOT, 'shards')
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    a = run_shards(cfg, shard_tokens=args.shard_tokens or SHARD_TOKENS,
                   n_shards=N_SHARDS, window=args.window,
                   workers=int(args.workers), corpus=args.input,
                   out_dir=out_dir, resume=args.resume, verbose=True)
    wall = time.time() - t0
    total = a['total_tokens']
    out = dict(mode='run_1e9', machine=machine_info(), cfg=cfg,
               total_tokens=total, n_shards=N_SHARDS, workers=int(args.workers),
               wall_s=round(wall, 1),
               days=round(wall / 86400, 3),
               aggregate_tok_per_s=a['aggregate_tok_per_s'],
               bpc_mean=a['bpc_mean'], bpc_std=a['bpc_std'],
               bpc_ci95=a['bpc_ci95'], accuracy_mean=a['accuracy_mean'],
               uniform_bpc=a['uniform_bpc'], state_bytes=a['state_bytes'],
               corpus=args.input or 'README.md (cyclic, NOT independent 1e9 corpus)',
               per_shard=a['shards'],
               note='verbatim-friendly cyclic corpus inflates scores; '
                    'supply --input for an independent corpus')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--run-1e9', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--input', default=None)
    ap.add_argument('--workers', default='14',
                    help="校准档为逗号分隔 workers 阶梯，如 1,2,4,8,14；"
                         "--run-1e9 时为单个整数")
    ap.add_argument('--cal-tokens', type=int, default=3000)
    ap.add_argument('--window', type=int, default=1_000_000)
    ap.add_argument('--shard-tokens', type=int, default=None)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if not (args.calibrate or args.run_1e9):
        ap.error('choose --calibrate or --run-1e9')
    out = calibrate(args) if args.calibrate else run_1e9(args)
    p = args.out or os.path.join(
        ROOT, 'evidence',
        'machine_bench.json' if args.calibrate else 'run1e9.json')
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('wrote', p)
    if args.calibrate:
        print('fit', out['fit'])
    else:
        print('TOTAL {} tokens in {} days, bpc {}±{}'.format(
            out['total_tokens'], out['days'],
            out['bpc_mean'], out['bpc_std']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
