#!/usr/bin/env python3
"""EasyCore 稀疏节点池解析倍数（攻坚 E）独立验证：6 条可运行断言。

与 verify_easy.py 互补：既有 36 条守护**基线档**（cap_mult=KLOCAL=4）的
历史状态账本，开启 opt-in 后那些写死解析值的守护不适用；本脚本专验
opt-in 自己的口径：逐位等价、未触顶、状态账本、零训练纯度、KN 联合增益。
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
    """C·(col1+val2+nxt4) + S·head4 + hist(order·8)，逐项可核对。"""
    if not m.deep_on:
        return 0
    return int(sum(z.C * 7 + z.S * 4 + 8 for z in m.deep.Z)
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

    # 负结果登记：mem2 压缩在饱和合成语料上触顶（fail-loud，否决）
    hit = None
    try:
        m = EA.Easy(V=65, deep='wide', cap_mult_mem2=1)
        _losses(m, synth['random'])
    except OverflowError as exc:
        hit = str(exc)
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
