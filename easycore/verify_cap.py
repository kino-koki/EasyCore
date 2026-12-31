#!/usr/bin/env python3
"""EasyCore 稀疏节点池解析倍数（攻坚 E）独立验证：11 条可运行断言。

与 verify_easy.py 互补：既有 36 条守护**基线档**（cap_mult=KLOCAL=4）的
历史状态账本，开启 opt-in 后那些写死解析值的守护不适用；本脚本专验
opt-in 自己的口径：逐位等价、未触顶、状态账本、零训练纯度、KN 联合增益、
窄索引位宽与 per-table auto 账本、每阶 N1+ 回退权重的零状态增益、
接续计数每步复用的逐位等价、N1+ 回退权重低阶作用域的零状态增益。
只依赖 NumPy、包内模块与 harness 的系统真实文本，不需 torch/GPU/checkpoint。
"""
import os
import sys
import json
import math
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import easy_adapt as EA

_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _losses(m, seq):
    ls = []
    for tok in seq:
        lp = m.predict()
        ls.append(-lp[int(tok)] / math.log(2))
        m.observe(int(tok))
    return np.asarray(ls, np.float64)


def _nnz_over_C(m):
    zs = list(m.deep.Z) if m.deep_on else []
    zs.append(m.mem2.Zval)
    return max(z.n / z.C for z in zs), [(z.C, z.n) for z in zs]


def _analytic_deep_state(m):
    """C·(col1+val2+nxt) + S·head + 8/表 + hist，按实际指针 dtype 逐项核对。"""
    if not m.deep_on:
        return 0
    return int(sum(z.C * (1 + 2 + z.nxt.dtype.itemsize)
                   + z.S * z.head.dtype.itemsize + 8
                   for z in m.deep.Z)
               + m.deep.hist.nbytes)


def run(verbose=True):
    out = {'mode': 'cap_mult', 'checks': {}, 'negative_results': {},
           'meta': {'note': 'opt-in 节点池解析倍数；toy 机制层判定，'
                            '不是质量结论、不外推规模化',
                    'self_contained': True}}
    ck = out['checks']

    def check(name, ok, detail=''):
        ck[name] = {'PASS': bool(ok), 'detail': detail}
        if verbose:
            print('[{}] {}{}'.format('PASS' if ok else 'FAIL', name,
                                     ' ' + detail if detail else ''))
        return ok

    rng = np.random.default_rng(0)
    synth = {
        'bigram': EA.bigram_seq(rng, 1024)[0],
        'random': rng.integers(0, 65, 1024),
        'repeat': np.tile(rng.integers(0, 65, 48), 12),
    }

    # 1. 合成语料逐位等价（4 档 × 3 语料）
    worst, rows = 0.0, []
    for mode in ('default', 'on', 'wide', 'max'):
        cfg = {} if mode == 'default' else {'deep': mode}
        for nm, seq in synth.items():
            a = _losses(EA.Easy(V=65, cap_mult=4, **cfg), seq)
            b = _losses(EA.Easy(V=65, cap_mult=1, **cfg), seq)
            d = float(np.abs(a - b).max())
            worst = max(worst, d)
            rows.append((mode, nm, d))
    check('bit_exact_synth', worst == 0.0,
          '12 pairs, max|Δloss|={:.2e}'.format(worst))
    out['negative_results']['synth_pairs'] = rows

    # 2. 真实文本逐位等价（quick 8192，两语料）
    try:
        from harness.real_text_eval import corpus, encode
        rmax = 0.0
        for name in ('english_prose', 'python_code'):
            seq, V = encode(corpus(name), 8192)
            for mode in ('default', 'wide', 'max'):
                cfg = {} if mode == 'default' else {'deep': mode}
                a = _losses(EA.Easy(V=V, cap_mult=4, **cfg), seq)
                b = _losses(EA.Easy(V=V, cap_mult=1, **cfg), seq)
                rmax = max(rmax, float(np.abs(a - b).max()))
        check('bit_exact_real', rmax == 0.0,
              '6 pairs (L=8192), max|Δloss|={:.2e}'.format(rmax))
    except Exception as exc:
        check('bit_exact_real', False, 'unavailable: {}'.format(exc))

    # 3. 未触顶（fail-loud 守护：C 必须严格大于 nnz）
    worst_ratio, pairs = 0.0, []
    for mode in ('on', 'wide', 'max'):
        for nm, seq in synth.items():
            m = EA.Easy(V=65, deep=mode, cap_mult=1)
            _losses(m, seq)
            r, ps = _nnz_over_C(m)
            worst_ratio = max(worst_ratio, r)
            pairs += ps
    all_lt = all(n < C for C, n in pairs)
    check('no_overflow', all_lt and worst_ratio < 1.0,
          'max nnz/C={:.4f}, {} tables, all nnz<C={}'.format(
              worst_ratio, len(pairs), all_lt))

    # 4. 解析状态账本（cap=1 严格更小，且与解析式逐位一致）
    ledgers = {}
    led_ok = True
    for mode in ('on', 'wide', 'max'):
        m4 = EA.Easy(V=85, deep=mode, cap_mult=4)
        m1 = EA.Easy(V=85, deep=mode, cap_mult=1)
        analytic = _analytic_deep_state(m1)
        led_ok &= (m1.deep.state_bytes == analytic
                   and m1.state_bytes < m4.state_bytes
                   and m1.K == m4.K)
        ledgers[mode] = {'cap4': m4.state_bytes, 'cap1': m1.state_bytes,
                         'analytic_deep': analytic,
                         'saved_MB': round((m4.state_bytes
                                           - m1.state_bytes) / 1e6, 3)}
    check('analytic_ledger', led_ok, json.dumps(ledgers, ensure_ascii=False))
    out['negative_results']['ledgers'] = ledgers

    # 5. 零训练纯度 / 确定性 / K 不变 / 状态与 L 无关
    m = EA.Easy(V=65, deep='wide', cap_mult=1)
    d = m.diagnostics()
    s0 = m.state_bytes
    _losses(m, synth['bigram'][:256])
    s1 = m.state_bytes
    m2 = EA.Easy(V=65, deep='wide', cap_mult=1)
    check('purity_and_o1_state',
          d['trainable_params'] == 0 and d['pretraining'] is False
          and d['purity_hits'] == [] and d['deterministic']
          and s0 == s1 and m.K == m2.K == 9,
          'trainable=0 purity=[] K={} state={} B constant'.format(m.K, s0))

    # 6. KN 联合：质量轴不退反进，状态仍比基线小
    try:
        from harness.real_text_eval import corpus, encode
        gains = {}
        joint_ok = True
        for name in ('english_prose', 'python_code'):
            seq, V = encode(corpus(name), 8192)
            base = _losses(EA.Easy(V=V, deep='wide', cap_mult=4), seq).mean()
            joint = _losses(EA.Easy(V=V, deep='wide', cap_mult=1,
                                    kn_back='on',
                                    kn_backoff='on'), seq).mean()
            gains[name] = round(float(base - joint), 4)
            joint_ok &= joint <= base
        check('kn_joint_gain', joint_ok,
              'Δbpc(wide/cap4 → wide/cap1+KN)={}'.format(gains))
        out['negative_results']['kn_joint_gain'] = gains
    except Exception as exc:
        check('kn_joint_gain', False, 'unavailable: {}'.format(exc))

    # 7. 攻坚 F：窄索引位宽逐位等价（opt-in）
    try:
        from harness.real_text_eval import corpus, encode
        n_worst = 0.0
        n_pairs = 0
        for mode in ('default', 'on', 'wide', 'max'):
            cfg = {} if mode == 'default' else {'deep': mode}
            for nm, seq in synth.items():
                c = dict(cfg, cap_mult=1)
                a = _losses(EA.Easy(V=65, **c), seq)
                b = _losses(EA.Easy(V=65, narrow_idx='on', **c), seq)
                n_worst = max(n_worst, float(np.abs(a - b).max()))
                n_pairs += 1
        for name in ('english_prose', 'python_code'):
            seq, V = encode(corpus(name), 8192)
            c = dict(deep='wide', cap_mult=1, kn_back='on',
                     kn_backoff='on')
            a = _losses(EA.Easy(V=V, **c), seq)
            b = _losses(EA.Easy(V=V, narrow_idx='on', **c), seq)
            n_worst = max(n_worst, float(np.abs(a - b).max()))
            n_pairs += 1
        check('narrow_idx_bitexact', n_worst == 0.0,
              '{} pairs, max|dLoss|={:.2e}'.format(n_pairs, n_worst))
    except Exception as exc:
        check('narrow_idx_bitexact', False, 'unavailable: {}'.format(exc))

    # 8. 攻坚 F：per-table auto 位宽、解析账本、未触顶、状态严格更小
    ledgers2, ledger_ok = {}, True
    for mode in ('default', 'on', 'wide', 'max', 'ultra'):
        cfg = {} if mode == 'default' else {'deep': mode}
        a = EA.Easy(V=85, cap_mult=1, **cfg)
        b = EA.Easy(V=85, cap_mult=1, narrow_idx='on', **cfg)
        zs = list(b.deep.Z) + [b.mem2.Zval] if b.deep_on else [b.mem2.Zval]
        auto_ok = all(
            (z.idx_dt == np.uint16) == (z.C < 65535) for z in zs)
        ledger_ok &= (auto_ok and b.state_bytes < a.state_bytes
                      and b.K == a.K
                      and (not b.deep_on
                           or b.deep.state_bytes
                           == _analytic_deep_state(b)))
        ledgers2[mode] = {'int32': a.state_bytes, 'narrow': b.state_bytes,
                          'saved': a.state_bytes - b.state_bytes,
                          'auto_ok': bool(auto_ok),
                          'idx': [str(z.idx_dt) for z in zs]}
    check('narrow_idx_ledger', ledger_ok,
          json.dumps({k: (v['saved'], v['auto_ok']) for k, v
                      in ledgers2.items()}, ensure_ascii=False))
    out['negative_results']['narrow_idx_ledgers'] = ledgers2

    # 9. 攻坚 H：每阶 N1+ 回退权重（kn_w）零状态增益与口径守护
    try:
        from harness.real_text_eval import corpus, encode
        gains, states_ok, finite_ok, synth_ok = {}, True, True, True
        for name in ('english_prose', 'python_code'):
            for L in (8192, 16384):
                seq, V = encode(corpus(name), L)
                c = dict(deep='wide', cap_mult=1, narrow_idx='on',
                         kn_back='on', kn_backoff='on')
                a = EA.Easy(V=V, **c)
                b = EA.Easy(V=V, kn_w='on', **c)
                ls_a = _losses(a, seq)
                ls_b = _losses(b, seq)
                gains['{}@{}'.format(name, L)] = round(float(
                    ls_a.mean() - ls_b.mean()), 4)
                states_ok &= (a.state_bytes == b.state_bytes
                              and a.K == b.K
                              and a.diagnostics()['trainable_params']
                              == b.diagnostics()['trainable_params'] == 0)
                finite_ok &= bool(np.isfinite(ls_b).all())
        for nm, seq in synth.items():
            c = dict(deep='wide', cap_mult=1, narrow_idx='on',
                     kn_back='on', kn_backoff='on')
            a = _losses(EA.Easy(V=65, **c), seq).mean()
            b = _losses(EA.Easy(V=65, kn_w='on', **c), seq).mean()
            synth_ok &= bool(b - a <= 0.02)   # 合成轴容差（repeat +0.0032 登记）
        ok = (all(v > 0 for v in gains.values()) and states_ok
              and finite_ok and synth_ok)
        check('kn_w_zero_state_gain', ok,
              'gains={} state_same={} finite={} synth_ok={}'.format(
                  gains, states_ok, finite_ok, synth_ok))
        out['negative_results']['kn_w_gains'] = gains
    except Exception as exc:
        check('kn_w_zero_state_gain', False, 'unavailable: {}'.format(exc))

    # 10. 攻坚 P1：接续计数每步复用与「每处独立扫描」逐位等价
    try:
        from harness.real_text_eval import corpus, encode
        _read = EA.DeepBackoff.read

        def _force_independent(self, *a, **kw):
            # 模拟优化前的口径：丢弃 _components 传入的派生量，
            # 让 back / base / steep 各自独立扫 (V,V) 列非零。
            kw['ncont'] = None
            kw['p_low'] = None
            return _read(self, *a, **kw)

        worst, state_ok, pairs = 0.0, True, 0
        for name in ('english_prose', 'python_code'):
            seq, V = encode(corpus(name), 8192)
            for mode in ('on', 'wide', 'max'):
                c = dict(deep=mode, cap_mult=1, narrow_idx='on',
                         kn_back='on', kn_backoff='on', kn_w='on')
                EA.DeepBackoff.read = _force_independent
                a = EA.Easy(V=V, **c)
                la = _losses(a, seq)
                EA.DeepBackoff.read = _read
                b = EA.Easy(V=V, **c)
                lb = _losses(b, seq)
                worst = max(worst, float(np.abs(la - lb).max()))
                state_ok &= (a.state_bytes == b.state_bytes
                             and a.K == b.K)
                pairs += 1
        check('p1_reuse_bitexact', worst == 0.0 and state_ok,
              '{} pairs, max|dLoss|={:.2e}, state/K same={}'.format(
                  pairs, worst, state_ok))
    except Exception as exc:
        EA.DeepBackoff.read = _read
        check('p1_reuse_bitexact', False, 'unavailable: {}'.format(exc))

    # 11. 攻坚 P5：N1+ 回退权重的低阶作用域（kn_w_low）零状态增益
    try:
        from harness.real_text_eval import corpus, encode
        gains, states_ok, finite_ok, synth_ok = {}, True, True, True
        for name in ('english_prose', 'python_code'):
            for L in (8192, 16384):
                seq, V = encode(corpus(name), L)
                c = dict(deep='wide', cap_mult=1, narrow_idx='on',
                         kn_back='on', kn_backoff='on', kn_w='on')
                a, b = EA.Easy(V=V, **c), EA.Easy(V=V, kn_w_low='on', **c)
                la, lb = _losses(a, seq), _losses(b, seq)
                gains['{}@{}'.format(name, L)] = round(float(
                    la.mean() - lb.mean()), 4)
                states_ok &= (a.state_bytes == b.state_bytes
                              and a.K == b.K
                              and a.diagnostics()['trainable_params']
                              == b.diagnostics()['trainable_params'] == 0)
                finite_ok &= bool(np.isfinite(lb).all())
        for nm, seq in synth.items():
            c = dict(deep='wide', cap_mult=1, narrow_idx='on',
                     kn_back='on', kn_backoff='on', kn_w='on')
            a = _losses(EA.Easy(V=65, **c), seq).mean()
            b = _losses(EA.Easy(V=65, kn_w_low='on', **c), seq).mean()
            synth_ok &= bool(b - a <= 0.02)   # repeat +0.0013 登记在容差内
        ok = (all(v > 0 for v in gains.values()) and states_ok
              and finite_ok and synth_ok)
        check('kn_w_low_zero_state_gain', ok,
              'gains={} state_same={} finite={} synth_ok={}'.format(
                  gains, states_ok, finite_ok, synth_ok))
        out['negative_results']['kn_w_low_gains'] = gains
    except Exception as exc:
        check('kn_w_low_zero_state_gain', False, 'unavailable: {}'.format(exc))

    # 负结果登记：mem2 压缩在饱和合成语料上触顶（fail-loud，否决）
    hit = None
    try:
        m = EA.Easy(V=65, deep='wide', cap_mult_mem2=1)
        _losses(m, synth['random'])
    except OverflowError as exc:
        hit = str(exc)
    out['negative_results']['kn_w_candidates_rejected'] = {
        'scan': '7 analytic candidates x 2 corpora (quick 8192, wide+KN+cap1+narrow)',
        'kept': 'boost: a <- a*(1+N1+(slot)/V), 12/12 real-text settings win',
        'rejected': {
            'sat': 'a*(logV+N1+)/(logV+V), -0.3030/-0.2559 bit',
            'sat2': 'a*(4logV+N1+)/(4logV+V), -0.0903/-0.0651 bit',
            'sqrt': 'a*sqrt((logV+N1+)/(logV+V)), -0.0458/-0.0208 bit',
            'ratio': 'a*(logV+N1+)/(4logV+V), -0.3088/-0.2559 bit',
            'inv': 'a*(logV+V-N1+)/(logV+V), -0.0047/-0.0039 bit',
            'zero_floor': 'a*N1+/(N1+logV) etc: 0/0 NaN on empty slots'},
        'note': '首轮零地板候选在空槽产生 NaN（已定位为分母退化，非实现 bug）；'
                '改为恒正解析因子后仅 boost 跨设定一致为正，其余否决、不落地'}
    out['negative_results']['p5_cycle1_rejected'] = {
        'scan': '6 candidates x 2 corpora x 3 presets (quick 8192, full opt-in base)',
        'kept': "w12: N1+ weight applied to k=1 and k=2 (scope extension of kn_w)",
        'rejected': {
            'low2': 'second-order continuation distribution N2+(.,t) replacing p_low: '
                    '-0.0020..-0.0164 bit on all 6 settings',
            'prior': 'KN continuation distribution on prior arm: exactly 0 (arm weight 0)',
            'prior2': 'second-order continuation on prior arm: exactly 0 (arm weight 0)',
            'mix': 'analytic 0.5*(p_low+p_low2) blend on back p0: ~0, no gain',
            'w1/w2': 'single-order scope extensions kept only as diagnostics; '
                     'w12 dominates both (additive)'},
        'note': '周期1 确认「二阶接续类型数」不是有效自由度、prior 臂不参与聚合；'
                '唯一有效方向是把已验证的 N1+(slot) 统计量扩展到未使用的低阶槽。'
                '候选读数登记，否决方案未落地'}
    out['negative_results']['cap_mult_mem2_rejected'] = {
        'overflow': hit,
        'note': 'mem2 的 V² 双射槽在饱和合成语料上 nnz 可达槽数，'
                '压缩节点池会触顶；SparseCnt fail-loud，否决、不落地'}
    out['ALL_PASS'] = all(v['PASS'] for v in ck.values())
    return out


if __name__ == '__main__':
    r = run(verbose='--json' not in sys.argv)
    if '--json' in sys.argv:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r['ALL_PASS'] else 1)
