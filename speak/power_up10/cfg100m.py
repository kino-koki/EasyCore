#!/usr/bin/env python3
"""100M 级免预训练实例的解析配置与账本。

不改 Easy 架构代码，只把状态档位从第九轮 5.5MB 付到 ≈1e8 B。
"""
import os
import sys
import json
import time

for _p in ('/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
from easy_adapt import Easy     # noqa: E402

# 第九轮 CFG 基础上只升档：deep max -> ultra，cap_mult 1 -> 3.0
CFG100M = dict(deep='ultra', cap_mult=3.0, narrow_idx='on',
               kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')

CFG_5M = dict(B4.CFG)     # deep='max', cap_mult=1, 其余 opt-in 同款

TARGET_BYTES = 100_000_000


def make(d, cfg=None):
    return Easy(V=d['V'], **dict(CFG100M if cfg is None else cfg))


def learn100m(d, verbose=True, cfg=None):
    m = make(d, cfg)
    t0 = time.time()
    for t in d['train']:
        m.observe(int(t))
    if verbose:
        print('[boot100m] V={} train={} state={:,}B {:.2f}s'.format(
            d['V'], len(d['train']), m.state_bytes, time.time() - t0))
    return m


def ledger(m):
    """状态账本分解（解析，只读）。"""
    parts = dict(res=m.res.state_bytes, ridge=m.ridge.state_bytes,
                 mem=m.mem.state_bytes, mem2=m.mem2.state_bytes,
                 deep=(m.deep.state_bytes if m.deep_on else 0),
                 slot_acc=m.mem.J * m.K * 8,
                 other=(m.state_bytes - m.res.state_bytes - m.ridge.state_bytes
                        - m.mem.state_bytes - m.mem2.state_bytes
                        - (m.deep.state_bytes if m.deep_on else 0)
                        - m.mem.J * m.K * 8))
    top = max(parts, key=parts.get)
    return dict(total=int(m.state_bytes), parts={k: int(v) for k, v in parts.items()},
                dominant=top, dominant_pct=round(parts[top] / m.state_bytes, 4),
                target=int(TARGET_BYTES),
                target_diff=int(m.state_bytes - TARGET_BYTES),
                target_ratio=round(m.state_bytes / TARGET_BYTES, 4),
                K=m.K, deep_order=m.deep_order, deep_scale=m.deep_scale,
                cap_mult=m.cap_mult, idx_mode=m.idx_mode,
                n_experts=len(m.EXPERTS),
                v_limit=256, v_ok=bool(m.V <= 256),
                note='无梯度/优化器/checkpoint/预训练语料；权重由 PRNG 展开后冻结')


def cap_headroom(m):
    """稀疏节点池触顶审计：nnz/C 峰值（fail-loud 口径）。"""
    out = []
    tables = [('mem2', m.mem2.Zval)]
    if m.deep_on:
        tables += [('deep_k{}'.format(k + 3), z)
                   for k, z in enumerate(m.deep.Z)]
    for name, z in tables:
        cur, cap = int(z.n), int(z.C)
        out.append(dict(name=name, nnz=cur, C=cap,
                        nnz_per_C=round(cur / max(1, cap), 4),
                        overflow=bool(cur >= cap)))
    return out
