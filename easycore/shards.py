#!/usr/bin/env python3
"""架构第四轮：多核独立流分片（让 1e9-token PA 在这颗 U 上真正可操作）。

**为什么是分片独立流而不是切分一条流**：prequential 状态有严格因果依赖，
一条 1e9 流不可并行切分。但 18-seed 独立流是仓库既有的统计判定口径
（p25 教训：6-seed 不作正式判据），每条流状态独立、天然可并行。
E5-2690 v4 的 14 物理核 → workers=14，18 个 job 近 14× 总吞吐。

零梯度、无优化器、无离线预训练；每片可单独 checkpoint / resume。
"""
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import easy_adapt as EA
import prequential as PQ


def _one_shard(a):
    """worker：一条独立 seed 的 prequential 流。"""
    (seed, shard_tokens, window, cfg, corpus_path, out_dir, resume) = a
    tk = PQ.ByteTokenizer(V=cfg['V'])
    if corpus_path and os.path.isfile(corpus_path):
        data = open(corpus_path, 'rb').read()
    else:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data = open(os.path.join(root, 'README.md'), 'rb').read()
    seq = tk.encode_bytes(data)
    # 每片用 seed 做确定性相位偏移，避免所有片读同一前缀
    rng = np.random.default_rng(seed)
    off = int(rng.integers(0, max(len(seq), 1)))
    seq = np.resize(np.roll(seq, -off), shard_tokens)
    ck = os.path.join(out_dir, 'shard_{:02d}.npz'.format(seed)) if out_dir else None
    if resume and ck and os.path.isfile(ck):
        r = PQ.PrequentialRunner.load(ck)
    else:
        r = PQ.PrequentialRunner(**cfg)
    t0 = time.time()
    out = r.run(seq, window=window, log=False)
    dt = time.time() - t0
    if ck:
        r.save(ck)
    return dict(seed=seed, n=shard_tokens,
                bpc=out['bpc'], accuracy=out['accuracy'],
                uniform_bpc=round(math.log(cfg['V'], 2), 4),
                state_bytes=out['state_bytes'],
                tok_per_s=round(shard_tokens / max(dt, 1e-9), 1),
                elapsed_s=round(dt, 2),
                guard=r.saturation_guard(tail=4),
                windows=out['windows'], checkpoint=ck)


def run_shards(cfg, shard_tokens=20000, n_shards=18, window=5000,
               workers=14, corpus=None, out_dir=None, resume=False,
               verbose=True):
    """并跑 n_shards 条独立流，返回合并证据。"""
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    jobs = [(i, shard_tokens, window, cfg, corpus, out_dir, resume)
            for i in range(n_shards)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n_shards)) as ex:
        rows = list(ex.map(_one_shard, jobs))
    wall = time.time() - t0
    bp = np.array([r['bpc'] for r in rows], float)
    ac = np.array([r['accuracy'] for r in rows], float)
    tps = np.array([r['tok_per_s'] for r in rows], float)
    agg = dict(
        n_shards=n_shards, shard_tokens=shard_tokens,
        total_tokens=n_shards * shard_tokens, workers=min(workers, n_shards),
        wall_s=round(wall, 2),
        aggregate_tok_per_s=round(n_shards * shard_tokens / wall, 1),
        bpc_mean=round(float(bp.mean()), 4), bpc_std=round(float(bp.std()), 4),
        bpc_ci95=[round(float(np.quantile(bp, 0.025)), 4),
                  round(float(np.quantile(bp, 0.975)), 4)],
        accuracy_mean=round(float(ac.mean()), 4),
        uniform_bpc=round(math.log(cfg['V'], 2), 4),
        state_bytes=rows[0]['state_bytes'],
        per_shard_tok_per_s_mean=round(float(tps.mean()), 1),
        speedup_vs_single=round(n_shards * shard_tokens / wall / tps.mean(), 2),
        days_for_1e9_at_this_aggregate=round(
            1e9 / (n_shards * shard_tokens / wall) / 86400, 2),
        cfg=cfg, shards=rows)
    if verbose:
        print('[shards] {} jobs / {} workers / {}s wall'.format(
            n_shards, min(workers, n_shards), round(wall, 1)), flush=True)
        print('[shards] aggregate {:.0f} tok/s, bpc {:.4f}±{:.4f}, '
              'acc {:.4f}, uniform {:.4f}'.format(
                  agg['aggregate_tok_per_s'], agg['bpc_mean'], agg['bpc_std'],
                  agg['accuracy_mean'], agg['uniform_bpc']), flush=True)
        print('[shards] speedup {:.2f}x, 1e9 at this aggregate ≈ {:.2f} days'.format(
            agg['speedup_vs_single'],
            agg['days_for_1e9_at_this_aggregate']), flush=True)
    return agg
