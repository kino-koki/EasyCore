#!/usr/bin/env python3
"""python -m easycore --version / --doctor / --verify / --real-eval"""
import sys, json


def main():
    import easycore
    a = sys.argv[1:]
    if not a or '--version' in a:
        print('EasyCore {}'.format(easycore.__version__))
    if '--doctor' in a or not a:
        d = easycore.doctor()
        print('brand={} version={} numpy={} python={}'.format(
            d['brand'], d['version'], d['numpy'], d['python']))
        for k, v in d['modules'].items():
            print('  {:24s} {}'.format(k, 'OK' if v is True else v))
        if any(v is not True for v in d['modules'].values()):
            return 1
    if '--verify' in a:
        from easycore import verify
        r = verify.run()
        return 0 if r['ALL_PASS'] else 1
    if '--verify-json' in a:
        from easycore import verify
        print(json.dumps(verify.run(verbose=False), indent=1, ensure_ascii=False))
        return 0
    if '--verify-icsp' in a:
        from easycore import verify_icsp
        as_json = '--json' in a
        r = verify_icsp.run(verbose=not as_json)
        if as_json:
            print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0 if r['ALL_PASS'] else 1
    if '--verify-matrix' in a:
        from harness import ledger_matrix as LM
        r = LM.run(verbose=False, full=False)   # quick：只跑两轴参数化替代表达
        assert r['ALL_PASS'], 'ledger matrix substitutes failed'
        assert r['checks']['SUBSTITUTES_BOTH_AXES']
        assert r['checks']['APEX_AXIS_INVARIANT']
        print('[PASS] verify-matrix: 9x2 parameterized ledger identities, '
              'apex axis-invariant (default 38/38 unchanged)')
        return 0
    if '--verify-boundary' in a:
        from harness import boundary_audit as BA
        r = BA.run(verbose=False)
        # 架构第六轮：修正过时守护。arch1 起列宽由 |V| 解析自适应
        # (uint8/16/32)，V>256 不再 fail-loud 而是被正确支持；旧断言
        # 要求 V257 必须抛错，从 arch1 起就与实现矛盾（此前 CI 未接入
        # 故从未暴露）。新判据：三档 V>256 均正常构造且非零状态，
        # 同时 uint16 饱和语义仍须被如实登记为 SILENT。
        assert r['results']['saturation']['silent_saturation'], \
            'uint16 saturation semantics must stay identified'
        v257 = r['results']['V257']
        assert all((not x['fail_loud']) and x['state'] > 0
                   for x in v257.values()), \
            'V>256 must be supported via adaptive column width (arch1)'
        checks = r['checks']
        assert checks['SATURATION_SEMANTICS_IDENTIFIED'] and \
            checks['SENTINEL_NEVER_COLLIDES'] and \
            checks['STATE_LEDGER_CONSISTENT'] and \
            checks['NO_SILENT_OVERFLOW'], 'boundary invariants regressed'
        assert checks['V257_FAIL_LOUD'] is False, \
            'V257_FAIL_LOUD is expected False since arch1'
        print('[PASS] verify-boundary: 4/4 live invariants, '
              'V>256 adaptive-width supported, uint16 saturation '
              'identified as SILENT; V257_FAIL_LOUD=False registered '
              '(arch1 口径演进, 非回归)')
        return 0
    if '--verify-probe' in a:
        from harness import capability_probe as CP
        r = CP.run(quick=True, verbose=False)
        # 自检只验框架与格式可运行，统计判定以全量证据为准
        assert len(r['results']) == 4
        assert all(len(v) >= 3 for v in r['results'].values())
        assert r['preregistered']['seed'] == 20261231
        print('[PASS] verify-probe quick: format/stream/models ok, '
              'n_samples={}'.format(r['n_samples_effective']))
        return 0
    if '--verify-stat' in a:
        from harness import stat_validation
        as_json = '--json' in a
        r = stat_validation.run(quick=True, verbose=not as_json)
        if as_json:
            print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0 if r['ALL_PASS'] else 1
    if '--verify-cap' in a:
        from easycore import verify_cap
        as_json = '--json' in a
        r = verify_cap.run(verbose=not as_json)
        if as_json:
            print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0 if r['ALL_PASS'] else 1
    if '--verify-easy' in a:
        from easycore import verify_easy
        as_json = '--json' in a
        r = verify_easy.run(verbose=not as_json)
        if as_json:
            print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0 if r['ALL_PASS'] else 1
    if '--real-eval' in a or '--real-eval-json' in a:
        from harness import real_text_eval
        as_json = '--real-eval-json' in a or '--json' in a
        r = real_text_eval.run(verbose=not as_json)
        if as_json:
            print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0 if r['ALL_PASS'] else 1
    if '--adapt-run' in a:
        # Prequential adaptation on a real byte stream (see docs/EASY_ARCH_ROUND2.md)
        from easycore.prequential import ByteTokenizer, PrequentialRunner
        import os
        import numpy as np

        def opt(name, default=None):
            return a[a.index(name) + 1] if name in a and a.index(name) + 1 < len(a) else default

        src = opt('--input')
        V = int(opt('--V', 256))
        n = int(opt('--tokens', 100000))
        window = int(opt('--window', max(n // 8, 1)))
        readout = opt('--readout', 'rls')
        tok = ByteTokenizer(V=V)
        if src and os.path.isfile(src):
            data = open(src, 'rb').read()
            seq = tok.encode_bytes(data)
        else:
            # 无外部语料时用仓库内 README 作可复现的真实文本
            here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data = open(os.path.join(here, 'README.md'), 'rb').read()
            seq = tok.encode_bytes(data)
        seq = np.resize(seq, n)
        kw = dict(V=V, vocab_mode=opt('--vocab-mode', 'id'),
                  readout=readout,
                  cap_policy=opt('--cap-policy', 'decay' if n > 100000 else 'raise'),
                  feature_mode=opt('--feature-mode', 'off'),
                  supervise=opt('--supervise', 'all'),
                  gate_mode=opt('--gate-mode', 'global'),
                  deep=opt('--deep', 'off'),
                  # 架构第八轮：跨领域泛化的既有解析组件（默认 off 逐位不变）
                  kn_backoff=opt('--kn-backoff', 'off'),
                  kn_discount=opt('--kn-discount', 'off'),
                  share=float(opt('--share', 0.0)),
                  ncont_mode=opt('--ncont-mode', 'cumulative'))
        if kw['vocab_mode'] == 'budget':
            kw['slot_budget'] = int(opt('--slot-budget', 256))
        if readout == 'chunk':
            kw['readout_chunk'] = int(opt('--chunk', 256))
        ck = opt('--resume')
        r = PrequentialRunner.load(ck, **kw) if ck and os.path.isfile(ck) else PrequentialRunner(**kw)
        out = r.run(seq, window=window)
        save = opt('--save')
        if save:
            r.save(save)
        print(json.dumps(dict(summary={k: v for k, v in out.items() if k != 'windows'},
                             guard=r.saturation_guard(),
                             windows=out['windows']),
                        indent=1, ensure_ascii=False))
        return 0
    if '--adapt-shards' in a:
        from easycore.shards import run_shards

        def so(name, default=None):
            return (a[a.index(name) + 1]
                    if name in a and a.index(name) + 1 < len(a) else default)

        sV = int(so('--V', 256))
        cfg = dict(V=sV, vocab_mode=so('--vocab-mode', 'budget'),
                   slot_budget=int(so('--slot-budget', 256)),
                   readout=so('--readout', 'rls'),
                   cap_policy=so('--cap-policy', 'decay'),
                   gate_mode=so('--gate-mode', 'slot'),
                   deep=so('--deep', 'on'),
                   kn_backoff=so('--kn-backoff', 'off'),
                   kn_discount=so('--kn-discount', 'off'),
                   share=float(so('--share', 0.0)),
                   ncont_mode=so('--ncont-mode', 'cumulative'))
        agg = run_shards(
            cfg, shard_tokens=int(so('--shard-tokens', 20000)),
            n_shards=int(so('--shards', 18)), window=int(so('--window', 5000)),
            workers=int(so('--workers', 14)), corpus=so('--input'),
            out_dir=so('--out-dir'), resume='--resume' in a)
        out = so('--out')
        if out:
            json.dump(agg, open(out, 'w', encoding='utf-8'),
                      indent=1, ensure_ascii=False)
        print(json.dumps({k: v for k, v in agg.items() if k != 'shards'},
                        indent=1, ensure_ascii=False))
        return 0
    if '--verify-regret' in a:
        from easycore.regret import suite
        import os
        import numpy as np

        def ro(name, default=None):
            return (a[a.index(name) + 1]
                    if name in a and a.index(name) + 1 < len(a) else default)

        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        seq = np.frombuffer(open(os.path.join(here, 'README.md'), 'rb').read(),
                            dtype=np.uint8).astype(np.int64)[:int(ro('--steps', 2500))]
        cfg = dict(V=int(ro('--V', 256)), vocab_mode='budget',
                   slot_budget=256, gate_mode='slot',
                   deep=ro('--deep', 'on'), cap_policy='decay')
        r = suite(seq, cfg, verbose=not ('--json' in a))
        if '--json' in a:
            print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0 if r['ALL_PASS'] else 1
    if '--easy-demo' in a:
        from easycore import Easy
        from easycore.easy_adapt import bigram_seq
        import numpy as np
        rng = np.random.default_rng(1)
        seq, _ = bigram_seq(rng, 512)
        m = Easy()
        r = m.score(seq)
        print('Easy(preset={}) bpc={:.4f} acc={:.4f} state={} B'.format(
            m.preset, r['bpc'], r['accuracy'], r['state_bytes']))
        return 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
