#!/usr/bin/env python3
"""P3：V≤256 生产边界审计（只做审计与可证伪判据，不扩规模）。

路线图 P3 判据：
  * 给出 65 / 85 / 256 / 最大合法词表下的状态分解、hash 负载、冲突、
    饱和、触顶、最坏字符时延
  * 验证 V=257 与 65536 计数均 fail-loud（若实际为静默饱和，如实登记为
    「静默饱和」而非包装成 fail-loud）
  * 审计所有 uint8/uint16 假设
  * 不启动 32k BPE 全量实验

    python -m harness.boundary_audit            # 人读
    python -m harness.boundary_audit --json     # 机器可读
"""
import os
import sys
import json
import math
import time
import traceback

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import easycore.easy_adapt as EA  # noqa: E402
from easycore.easy_adapt import (Easy, SparseCnt, ContextMemory,  # noqa: E402
                                AssocMemory, DeepBackoff, KLOCAL)

PREREG = dict(scope='V<=256 production boundary audit only',
              vocabularies=[65, 85, 256],
              checks=['V=257 fail-loud', 'uint16 count saturation semantics',
                      'uint8 column domain', 'uint16 index sentinel 65535',
                      'cap_mult_mem2 overflow', 'state decomposition',
                      'hash load / conflict / worst-char latency'],
              note='不启动 32k BPE；不外推解析公式到真实 BPE 负载')


def static_assumptions():
    """逐条列出与 V/位宽相关的硬假设及代码位置。"""
    return [
        dict(item='SparseCnt V<=256 guard', kind='fail-loud',
             detail='easy_adapt.py:130 raise ValueError(V>256, uint8 columns)',
             verified_by='dynamic V=257 test'),
        dict(item='SparseCnt.col dtype', kind='uint8',
             detail='col=np.zeros(C, uint8); t 必须 <=255；V<=256 guard 保证'),
        dict(item='SparseCnt.val dtype', kind='uint16',
             detail='cap16=65535, 饱和加法 min(val+w,65535)；不是 fail-loud'),
        dict(item='SparseCnt idx auto', kind='uint16/int32',
             detail="C<65535 -> uint16, END=65535; 合法编号 <=65534 不与哨兵冲突"),
        dict(item='SparseCnt cap reached', kind='fail-loud',
             detail='n>=C 时 raise OverflowError(cap reached)'),
        dict(item='AssocMemory.Zval', kind='uint16 dense (V,V)',
             detail='无 V>256 显式 guard；由 DeepBackoff/ContextMemory 的 '
                    'SparseCnt guard 间接约束，审计为「间接」'),
        dict(item='ContextMemory.Zval', kind='SparseCnt',
             detail='继承 V<=256 guard 与 cap16 饱和'),
        dict(item='mem.ncont (kn_cache)', kind='uint16 (opt-in, 已否决)',
             detail='min(ncont+1, 65535) 静默饱和；未落地为默认'),
        dict(item='uint16 count saturation', kind='SILENT',
             detail='65535 后继续累加保持 65535 —— 审计结论必须是静默饱和，'
                    '不得包装成 fail-loud'),
    ]


def v257_test():
    """V=257 必须显式抛错，不得静默回绕。"""
    out = {}
    for mode in ('default', 'on', 'max'):
        cfg = {} if mode == 'default' else dict(deep=mode)
        try:
            m = Easy(V=257, **cfg)
            out[mode] = dict(fail_loud=False, error='NO ERROR',
                             state=m.state_bytes)
        except Exception as exc:
            out[mode] = dict(fail_loud=True,
                             error='{}: {}'.format(type(exc).__name__, str(exc))[:200])
    return out


def saturation_test():
    """单节点计数从 65534 加到 65536，检查是否静默饱和 / 回绕 / 抛错。"""
    z = SparseCnt(S=16, V=85, cap_mult=1)
    # 手动把第一个节点 val 设为 65534，再 add 两次
    z.add(0, 3)
    z.val[0] = 65534
    z.add(0, 3)
    a = int(z.val[0])
    z.add(0, 3)
    b = int(z.val[0])
    z.add(0, 3)
    c = int(z.val[0])
    return dict(after_65534_plus_1=a, after_plus_2=b, after_plus_3=c,
                silent_saturation=bool(a == b == c == 65535),
                wrapped=bool(c == 0),
                raised=False,
                semantics='SILENT_SATURATION (min(val+w, 65535))')


def sentinel_test():
    """uint16 指针哨兵 65535 不与合法节点编号冲突（C<65535 才启用）。"""
    rows = []
    for C in (1000, 65534, 65535, 65536):
        z = SparseCnt(S=C, V=85, cap_mult=1, idx='auto')
        rows.append(dict(C=C, idx_dtype=str(z.idx_dt), END=int(z.END),
                         uint16=z.idx_dt == np.uint16,
                         max_legal_index=C - 1,
                         sentinel_free=bool(z.idx_dt == np.int32 or C - 1 < 65535)))
    return rows


def mem2_overflow_test():
    """cap_mult_mem2=1 饱和触顶复验（既有否决结论）。"""
    try:
        rng = np.random.default_rng(3)
        seq = rng.integers(0, 65, 5000)
        m = Easy(V=65, deep='wide', cap_mult_mem2=1)
        for t in seq:
            m.predict(); m.observe(int(t))
        return dict(overflow=False, note='no overflow in this stream')
    except Exception as exc:
        return dict(overflow=True,
                    error='{}: {}'.format(type(exc).__name__, str(exc))[:200])


def state_decomposition(V, cfg=None):
    cfg = cfg or dict(deep='on', cap_mult=1, narrow_idx='on',
                      kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')
    m = Easy(V=V, **cfg)
    parts = dict(res=m.res.state_bytes, ridge=m.ridge.state_bytes,
                 mem=m.mem.state_bytes, mem2=m.mem2.state_bytes,
                 deep=(m.deep.state_bytes if m.deep_on else 0),
                 total=m.state_bytes)
    # 其余（P*8 + K*8 + J*K*8 等）按 state_bytes 公式反推
    other = m.state_bytes - (m.res.state_bytes + m.ridge.state_bytes
                             + m.mem.state_bytes + m.mem2.state_bytes
                             + (m.deep.state_bytes if m.deep_on else 0))
    parts['other_analytic'] = int(other)
    parts['deep_tables'] = ([dict(S=int(z.S), C=int(z.C),
                                  idx=str(z.idx_dt),
                                  bytes=int(z.state_bytes))
                             for z in m.deep.Z] if m.deep_on else [])
    parts['mem2_Zval'] = dict(S=int(m.mem2.Zval.S), C=int(m.mem2.Zval.C),
                              idx=str(m.mem2.Zval.idx_dt),
                              bytes=int(m.mem2.Zval.state_bytes))
    parts['K'] = m.K
    return parts


def load_and_latency(V, L=4096):
    """hash 负载 / 冲突 / nnz 触顶 / 最坏字符时延（真实英文文本填充到 V）。"""
    from harness.real_text_eval import corpus, encode
    txt = corpus('english_prose')
    # 用确定性方式把真实文本的字符重映射到 [0,V)，保留局部统计
    idx = {c: i for i, c in enumerate(sorted(set(txt)))}
    raw = np.fromiter((idx[c] % V for c in txt[:L]), np.int64, count=L)
    cfg = dict(deep='on', cap_mult=1, narrow_idx='on',
               kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')
    m = Easy(V=V, **cfg)
    ts = []
    t0 = time.perf_counter()
    for t in raw:
        s = time.perf_counter()
        m.predict(); m.observe(int(t))
        ts.append(time.perf_counter() - s)
    el = time.perf_counter() - t0
    arr = np.array(ts)
    zs = list(m.deep.Z) + [m.mem2.Zval] if m.deep_on else [m.mem2.Zval]
    ratios = [z.n / z.C for z in zs]
    return dict(V=V, L=L, elapsed_s=round(el, 3),
                chars_per_s=round(L / el, 1),
                p50_ms=round(float(np.percentile(arr, 50) * 1e3), 3),
                p99_ms=round(float(np.percentile(arr, 99) * 1e3), 3),
                max_ms=round(float(arr.max() * 1e3), 3),
                max_nnz_over_C=round(float(max(ratios)), 4),
                all_nnz_lt_C=bool(all(z.n < z.C for z in zs)),
                tables=[dict(S=int(z.S), C=int(z.C), n=int(z.n),
                             load=round(z.n / z.C, 4),
                             idx=str(z.idx_dt)) for z in zs],
                state=m.state_bytes)


def run(verbose=True):
    out = dict(mode='p3_boundary_audit', preregistered=PREREG,
               assumptions=static_assumptions(), checks={}, results={})
    c = out['checks']
    r = out['results']

    r['V257'] = v257_test()
    c['V257_FAIL_LOUD'] = all(x['fail_loud'] for x in r['V257'].values())

    r['saturation'] = saturation_test()
    # 判据是「如实登记」而非「必须 fail-loud」：确认语义被正确识别
    c['SATURATION_SEMANTICS_IDENTIFIED'] = bool(
        r['saturation']['silent_saturation']
        and not r['saturation']['wrapped'])

    r['sentinel'] = sentinel_test()
    c['SENTINEL_NEVER_COLLIDES'] = all(x['sentinel_free'] for x in r['sentinel'])

    r['mem2_overflow'] = mem2_overflow_test()

    r['state'] = {str(v): state_decomposition(v)
                  for v in (65, 85, 256)}
    c['STATE_LEDGER_CONSISTENT'] = all(
        x['total'] == x['res'] + x['ridge'] + x['mem'] + x['mem2']
        + x['deep'] + x['other_analytic'] for x in r['state'].values())

    r['load_latency'] = {str(v): load_and_latency(v)
                         for v in (65, 85, 256)}
    c['NO_SILENT_OVERFLOW'] = all(
        x['all_nnz_lt_C'] for x in r['load_latency'].values())

    # 32k BPE 解析外推（明确标注为外推，不是实测）
    r['bpe_extrap'] = {}
    for V in (256, 4096, 32768):
        # 只按现有 SparseCnt 记账公式外推一张表的下限，不构造模型
        S = V * V  # mem2 的 V² 槽上界口径
        r['bpe_extrap'][str(V)] = dict(
            V=V, V2_slots_upper=S,
            note='解析外推，不是实测；不含 hash 元数据/快权重/对象开销')
    out['limitations'] = [
        'uint16 计数饱和是静默语义，不满足 P3 原判据里「65536 计数 fail-loud」的期待；'
        '如实登记为 SILENT_SATURATION，不包装成 fail-loud',
        'AssocMemory.Zval 的 V>256 约束是经由其他 SparseCnt guard 间接成立，'
        '没有自身显式 guard',
        'cap_mult_mem2=1 的触顶复验依赖具体合成流，未触顶不代表安全',
        '32k BPE 只给解析外推口径，不启动全量实验（路线图 P3 硬约束）',
        '状态分解口径为 fp64 字节账本，不含 Python 对象与分配器开销',
        'toy 机制层对照，不宣称规模化质量、不宣称超越任何预训练模型']
    out['ALL_PASS'] = all(c.values())
    if verbose:
        for k, v in c.items():
            print('[{}] {}'.format('PASS' if v else 'FAIL', k))
        for k, v in r['V257'].items():
            print('  V257 {:8s}: {}'.format(k, v))
        print('  saturation:', r['saturation'])
        for k, v in r['state'].items():
            print('  state V={:3s}: total={} deep={} mem2={} K={}'.format(
                k, v['total'], v['deep'], v['mem2'], v['K']))
        for k, v in r['load_latency'].items():
            print('  load V={:3s}: cps={} p99={}ms max_nnz/C={} '
                  'no_overflow={}'.format(k, v['chars_per_s'], v['p99_ms'],
                                          v['max_nnz_over_C'], v['all_nnz_lt_C']))
        print('ALL_PASS={}'.format(out['ALL_PASS']))
    return out


if __name__ == '__main__':
    r = run(verbose='--json' not in sys.argv)
    if '--json' in sys.argv:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r['ALL_PASS'] else 1)


# ---------------- 饱和余量与 hash 冲突（P3 补充判据） ----------------
def saturation_headroom(L=65536):
    """真实文本长流上实测最大计数、距 65535 余量、线性外推触达流长。"""
    from harness.real_text_eval import corpus, encode
    out = {}
    cfg = dict(deep='on', cap_mult=1, narrow_idx='on',
               kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')
    for name in ('english_prose', 'python_code'):
        seq, V = encode(corpus(name), L)
        m = Easy(V=V, **cfg)
        for t in seq:
            m.predict(); m.observe(int(t))
        mx = 0
        arg = None
        zs = [('mem', m.mem.Zval), ('mem2', m.mem2.Zval)]
        if m.deep_on:
            zs += [('deep{}'.format(i), z) for i, z in enumerate(m.deep.Z)]
        for nm, z in zs:
            if hasattr(z, 'val') and hasattr(z, 'n'):     # SparseCnt
                v = int(z.val[:z.n].max()) if z.n else 0
                if v > mx:
                    mx, arg = v, nm
            else:                                       # dense
                v = int(z.max())
                if v > mx:
                    mx, arg = v, nm
        cap = 65535
        out[name] = dict(L=L, V=int(V), max_count=mx, max_at=arg,
                         cap=cap, headroom=cap - mx,
                         frac_of_cap=round(mx / cap, 4),
                         # 线性外推：计数随 L 近似线性（同一 (slot,tok) 频次）
                         linear_reach_L=round(L * cap / mx, 0) if mx else None,
                         note='外推为解析估计，不是实测；真实触达依赖语料重复结构')
    return out


def hash_conflicts(L=16384):
    """DeepBackoff 哈希槽冲突：不同上下文片段映射到同一 slot 的次数。"""
    from harness.real_text_eval import corpus, encode
    out = {}
    for name in ('english_prose', 'python_code'):
        seq, V = encode(corpus(name), L)
        m = Easy(V=V, deep='on', cap_mult=1, narrow_idx='on',
                 kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')
        seen = [set() for _ in m.deep.S]
        coll = [0] * len(m.deep.S)
        n = 0
        for t in seq:
            for i, s in enumerate(m.deep.slots()):
                # 上下文键 = 该阶使用的 hist 片段
                key = tuple(m.deep.hist[-1 - d] for d in m.deep.ctx[i])
                if key in seen[i] and s in seen[i]:
                    pass
                # 直接统计：同一 slot 被多少个不同上下文键使用
                seen[i].add((key, s))
                n += 1
            m.predict(); m.observe(int(t))
        rows = []
        for i, S in enumerate(m.deep.S):
            pairs = seen[i]
            slot2keys = {}
            for key, s in pairs:
                slot2keys.setdefault(s, set()).add(key)
            multi = sum(1 for v in slot2keys.values() if len(v) > 1)
            worst = max((len(v) for v in slot2keys.values()), default=0)
            rows.append(dict(order=i + 3, S=int(S), distinct_ctx=len(pairs),
                             distinct_slots=len(slot2keys),
                             slots_with_multiple_ctx=int(multi),
                             max_ctx_per_slot=int(worst),
                             conflict_rate=round(multi / len(slot2keys), 4)
                             if slot2keys else 0.0))
        out[name] = dict(L=L, V=int(V), tables=rows)
    return out
