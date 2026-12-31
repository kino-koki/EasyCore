#!/usr/bin/env python3
"""P4：opt-in 开启态 31/37 缺口的参数化断言矩阵。

路线图 P4 判据：逐条映射不适用/失败断言，判定「不适用」还是「未适配」；
对不适用项写替代表达，对未适配项补齐；形成开启态全过或明确的参数化
断言矩阵。本脚本走后者，**不改 verify_easy.py 主实现**（保持默认轴 38/38
逐位不变），而是给出 38×2 矩阵 + 每条的参数化解析替代表达。

两轴：
  default = 全 opt-in off（verify-easy 默认口径）
  optin   = cap_mult=1 + narrow_idx=on + kn_back/kn_backoff/kn_w/kn_w_low=on

分类：
  INVARIANT            配置无关不变量（必须在两轴都 PASS，否则是真回归）
  HARDCODED_LEDGER     写死基线解析状态值/区间的历史账本守护 → 不适用
  THRESHOLD_BASELINE   能力增益阈值随对照组被注入而变化 → 未适配

    python -m harness.ledger_matrix             # 人读矩阵
    python -m harness.ledger_matrix --json      # 机器可读
    python -m easycore --verify-matrix          # quick 自检（只跑替代表达）
"""
import os
import sys
import json
import math
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CORE = os.path.join(_ROOT, 'easycore')
for _p in (_ROOT, _CORE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import easy_adapt as EA  # noqa: E402
import verify_easy as VY  # noqa: E402

OPTIN = dict(cap_mult=1, narrow_idx='on',
             kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')
AXES = {'default': {}, 'optin': OPTIN}

# optin 轴上 9 条 FAIL 的逐条分类（依据：断言源码里写死的数值/阈值口径）
CLASSIFY = {
    'state_tradeoff': ('HARDCODED_LEDGER',
        'sizes[fast]/sizes[balanced] 的 0.65 比例阈值写死；开启态窄指针 '
        '逐位等价压缩改变了该比例（176130/263448=0.669），非能力退化'),
    'deep_concentration_families': ('HARDCODED_LEDGER',
        'analytic=1572912 写死 cap_mult=4 的 deep 稀疏账本；开启态 cap=1 '
        '本就应更小（344112），zero_new_store=False 是口径不适用'),
    'deep_wide_frontier': ('HARDCODED_LEDGER',
        'analytic=3145776 写死 cap_mult=4 的 wide 档账本；开启态 950320'),
    'state_bitexact_frontier': ('HARDCODED_LEDGER',
        'ledger_ok 里的 analytic=540720 写死 cap=4 + int32 指针的 on 档账本'),
    'sparse_cap_guard': ('HARDCODED_LEDGER',
        'an=540720 写死 cap=4 的 on 档账本；sizes[85]==an 在开启态不成立'),
    'mem2_count_dtype': ('HARDCODED_LEDGER',
        'ledger_ok 里的 analytic 写死默认 idx=int32 的 mem2.Zval 账本'),
    'max_capability_frontier': ('HARDCODED_LEDGER',
        'ledger 写死 cap=4 解析值；14e6<state<16e6 区间写死未压缩档总状态'),
    'ultra_capability_frontier': ('HARDCODED_LEDGER',
        'ledger 写死 cap=4 解析值；120e6<state<130e6 区间写死未压缩档'),
    'apex_capability_frontier': ('THRESHOLD_BASELINE',
        'min(gains)>=0.015 是 apex 相对 ultra 的增益阈值；开启态 ultra 对照 '
        '也被注入 opt-in，相对增益缩到 0.0066/0.0069。apex 档自身已带 '
        'cap1+KN+kn_w+narrow_idx 联合默认，注入不改变它'),
}

# 需要参数化替代表达的断言（按断言名 → 对应 deep 档）
SUBSTITUTE_MODE = {
    'state_tradeoff': 'off',
    'deep_concentration_families': 'on',
    'deep_wide_frontier': 'wide',
    'state_bitexact_frontier': 'on',
    'sparse_cap_guard': 'on',
    'mem2_count_dtype': 'off',
    'max_capability_frontier': 'max',
    'ultra_capability_frontier': 'ultra',
    'apex_capability_frontier': 'apex',
}

DEEP_SCALE = {'compact': 2, 'on': 1, 'wide': 0.5,
              'max': 0.25, 'ultra': 0.0625, 'apex': 0.03125}
DEEP_ORDER = {'on': 4, 'compact': 4, 'wide': 4,
              'max': 5, 'ultra': 6, 'apex': 7}
ULTRA_CTX = [[2, 1, 0], [3, 2, 1, 0],
             [8, 5, 3, 1, 0], [10, 7, 5, 3, 1, 0]]
APEX_CTX = ULTRA_CTX + [[16, 12, 9, 6, 4, 2, 0]]


def analytic_sparse(S, cap_mult, idx_mode):
    """SparseCnt.state_bytes 的参数化解析式（只由架构常数与轴参数给出）。"""
    C = int(cap_mult * S)
    iw = 2 if (idx_mode == 'auto' and C < 65535) else 4
    return int(C * 1 + C * 2 + C * iw + S * iw + 8)


def analytic_deep(mode, cap_mult, idx_mode):
    """DeepBackoff.state_bytes 的参数化解析式（替代各断言写死的 analytic）。"""
    if mode == 'off':
        return 0
    scale = DEEP_SCALE[mode]
    S3, S4 = int(EA.DEEP_S3 // scale), int(EA.DEEP_S4 // scale)
    order = DEEP_ORDER[mode]
    S = [S3, S4] + [int(S4 * (2 ** (k - 4))) for k in range(5, order + 1)]
    ctx = (APEX_CTX if mode == 'apex'
           else (ULTRA_CTX if mode == 'ultra'
                 else [list(range(k - 1, -1, -1))
                       for k in range(3, order + 1)]))
    hist_len = max(max(pos) + 1 for pos in ctx)
    return int(sum(analytic_sparse(s, cap_mult, idx_mode) for s in S)
               + hist_len * 8)


def analytic_easy_total(m, mode, cap_mult, idx_mode):
    """Easy.state_bytes 的参数化构成（用对象固有维度常数 + 轴解析 deep 账本）。"""
    return int(m.res.state_bytes + m.ridge.state_bytes
               + m.mem.state_bytes + m.mem2.state_bytes
               + EA.P * 8 + m.K * 8
               + m.mem.J * m.K * 8 + m.mem.J * 8
               + m.n_sleep * 8 + m.n_sleep * 8
               + m.K * 8 + 2 * 8
               + analytic_deep(mode, cap_mult, idx_mode))


def axis_cfg(axis, mode=None):
    """复制 Easy 构造的 cfg 合并规则，含 apex 档的联合默认（setdefault）。"""
    c = dict(AXES[axis])
    if mode == 'apex':
        c.setdefault('cap_mult', 1)
        c.setdefault('kn_backoff', 'on')
        c.setdefault('kn_w', 'on')
        c.setdefault('narrow_idx', 'on')
    cap = float(c.get('cap_mult', EA.KLOCAL))
    idx = 'auto' if c.get('narrow_idx', 'off') == 'on' else 'int32'
    return c, cap, idx


def substitutes(verbose=True):
    """逐条运行参数化替代表达：两轴各自核对解析账本 == 实测账本。"""
    out = {}
    for axis in AXES:
        rows = {}
        for name, mode in SUBSTITUTE_MODE.items():
            c, cap, idx = axis_cfg(axis, mode)
            kw = dict(V=85, **c)
            if mode != 'off':
                kw['deep'] = mode
            m = EA.Easy(**kw)
            exp_deep = analytic_deep(mode, cap, idx)
            act_deep = m.deep.state_bytes if m.deep_on else 0
            exp_total = analytic_easy_total(m, mode, cap, idx)
            act_total = m.state_bytes
            # mem2.Zval 单独参数化（cap_mult_mem2 恒 KLOCAL）
            exp_mem2 = analytic_sparse(m.mem2.Zval.S, EA.KLOCAL, idx)
            act_mem2 = m.mem2.Zval.state_bytes
            rows[name] = dict(
                mode=mode, axis=axis, cap_mult=cap, idx_mode=idx,
                apex_joint_default=bool(mode == 'apex'),
                analytic_deep=exp_deep, actual_deep=int(act_deep),
                deep_match=bool(exp_deep == act_deep),
                analytic_total=exp_total, actual_total=int(act_total),
                total_match=bool(exp_total == act_total),
                analytic_mem2_Zval=exp_mem2, actual_mem2_Zval=int(act_mem2),
                mem2_match=bool(exp_mem2 == act_mem2))
        out[axis] = rows
    # apex 档：两轴自身逐位等价（联合默认使其不受注入影响）
    a = EA.Easy(V=85, deep='apex', **AXES['default'])
    b = EA.Easy(V=85, deep='apex', **AXES['optin'])
    apex_same = dict(
        state_default=int(a.state_bytes), state_optin=int(b.state_bytes),
        state_same=bool(a.state_bytes == b.state_bytes),
        cap_default=float(a.cap_mult), cap_optin=float(b.cap_mult),
        kn_default=str(a.kn_backoff), kn_optin=str(b.kn_backoff),
        kn_w_default=str(a.deep.kn_w), kn_w_optin=str(b.deep.kn_w),
        idx_default=str(a.idx_mode), idx_optin=str(b.idx_mode),
        config_identical=bool(
            a.cap_mult == b.cap_mult and a.kn_backoff == b.kn_backoff
            and a.deep.kn_w == b.deep.kn_w and a.idx_mode == b.idx_mode))
    out['apex_axis_invariance'] = apex_same
    if verbose:
        for axis in AXES:
            ok = all(r['deep_match'] and r['total_match'] and r['mem2_match']
                     for r in out[axis].values())
            print('[{}] substitutes axis={} 9/9 ledger identities, all_match={}'
                  .format('PASS' if ok else 'FAIL', axis, ok))
        print('[{}] apex axis invariance: state_same={} config_identical={}'
              .format('PASS' if apex_same['state_same']
                      and apex_same['config_identical'] else 'FAIL',
                      apex_same['state_same'], apex_same['config_identical']))
    return out


def run_axis(axis):
    """在指定轴上强制注入配置后跑 verify_easy.run。"""
    ORIG = EA.Easy
    c = dict(AXES[axis])

    def Injected(*a, **kw):
        for k, v in c.items():
            kw.setdefault(k, v)
        return ORIG(*a, **kw)

    EA.Easy = Injected
    VY.Easy = Injected
    try:
        return VY.run(verbose=False)
    finally:
        EA.Easy = ORIG
        VY.Easy = ORIG


def run(verbose=True, full=True):
    out = dict(mode='p4_ledger_matrix', axes=list(AXES),
               optin_config=OPTIN, classification=CLASSIFY,
               substitute_mode=SUBSTITUTE_MODE, matrix={}, checks={},
               limitations=[
                   '参数化解析账本由架构常数 + 轴参数正向给出，不读对象写死数值；'
                   '但维度常数（P/J/K）取自对象固有属性',
                   '矩阵是两轴行为对照，不新增能力断言、不改 verify_easy.py 主实现',
                   'THRESHOLD_BASELINE 类只证明阈值口径失效与 apex 档两轴自身等价，'
                   '不恢复原来的 min(gains)>=0.015 声明',
                   'toy 机制层对照，不宣称规模化质量、不宣称超越任何预训练模型'])
    t0 = time.time()
    sub = substitutes(verbose=verbose)
    out['substitutes'] = sub

    if full:
        raw = {ax: run_axis(ax) for ax in AXES}
    else:
        raw = None

    if raw:
        names = list(raw['default']['checks'])
        for name in names:
            row = dict(default='PASS' if raw['default']['checks'][name]['PASS']
                       else 'FAIL',
                       optin='PASS' if raw['optin']['checks'][name]['PASS']
                       else 'FAIL')
            row['classification'] = (CLASSIFY.get(name, ('INVARIANT',))[0]
                                     if row['optin'] == 'FAIL' else 'INVARIANT')
            row['reason'] = CLASSIFY.get(name, (None, ''))[1]
            row['detail_optin'] = (raw['optin']['checks'][name]['detail'][:260]
                                   if row['optin'] == 'FAIL' else '')
            out['matrix'][name] = row
        c = out['checks']
        c['MATRIX_COMPLETE'] = bool(len(out['matrix']) == 38
                                    and all(set(v) >= {'default', 'optin'}
                                            for v in out['matrix'].values()))
        c['DEFAULT_AXIS_38_38'] = bool(all(
            v['default'] == 'PASS' for v in out['matrix'].values()))
        inv = [k for k, v in out['matrix'].items()
               if v['classification'] == 'INVARIANT']
        c['NO_INVARIANT_REGRESSION'] = bool(all(
            out['matrix'][k]['optin'] == 'PASS' for k in inv)) and bool(inv)
        fails = [k for k, v in out['matrix'].items() if v['optin'] == 'FAIL']
        c['ALL_FAILS_CLASSIFIED'] = bool(all(
            out['matrix'][k]['classification'] != 'INVARIANT' for k in fails))
        out['n_invariant'] = len(inv)
        out['n_fails_optin'] = len(fails)
        out['axis_totals'] = {
            ax: '{}/{}'.format(sum(v['PASS'] for v in raw[ax]['checks'].values()),
                               len(raw[ax]['checks'])) for ax in AXES}
        if verbose:
            print('=== 38x2 矩阵（仅列出 optin FAIL 与汇总）===')
            for k in fails:
                v = out['matrix'][k]
                print('  {:30s} {}/{}  {}'.format(
                    k, v['default'], v['optin'], v['classification']))
            print('  axis totals:', out['axis_totals'])
    else:
        c = out['checks']
        c['MATRIX_COMPLETE'] = None
        c['DEFAULT_AXIS_38_38'] = None
        c['NO_INVARIANT_REGRESSION'] = None
        c['ALL_FAILS_CLASSIFIED'] = None

    sub_ok = all(all(r['deep_match'] and r['total_match'] and r['mem2_match']
                     for r in sub[ax].values()) for ax in AXES)
    c['SUBSTITUTES_BOTH_AXES'] = bool(sub_ok)
    c['APEX_AXIS_INVARIANT'] = bool(
        sub['apex_axis_invariance']['state_same']
        and sub['apex_axis_invariance']['config_identical'])
    out['ALL_PASS'] = all(v is not False for v in c.values())
    out['elapsed_s'] = round(time.time() - t0, 1)
    if verbose:
        for k, v in c.items():
            print('[{}] {}'.format('SKIP' if v is None else
                                   ('PASS' if v else 'FAIL'), k))
        print('ALL_PASS={} elapsed={}s'.format(out['ALL_PASS'], out['elapsed_s']))
    return out


if __name__ == '__main__':
    r = run(verbose='--json' not in sys.argv,
            full='--quick' not in sys.argv)
    if '--json' in sys.argv:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r['ALL_PASS'] else 1)
