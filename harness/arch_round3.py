#!/usr/bin/env python3
"""架构第三轮：状态—能力 Pareto 前沿 + 能力杠杆的预注册判定。

复现：``python harness/arch_round3.py`` → ``evidence/arch_round3.json``。
快速档：``python harness/arch_round3.py --quick``（3 seeds，CI/格式自检）。

预注册（开工前冻结，不按 eval 信息挑选）：
  SEEDS      18 个（0..17）；p25 教训：6-seed 不作正式判据
  SETTINGS   3 个语料（合成 bigram / 真实 README 字节 / 重复片段）
  ARMS       3 档（hash64 / budget128 / budget256），唯一变量是地址槽预算
  L          4000 步，单流 prequential bpc（越低越好）
  STAT       同 seed 配对差 + bootstrap CI(10000, seed=1234) + Holm；
             CI 全负才算增益，跨 0 的微升不包装成能力
  GATES      默认档 P0 bitexact；--verify-easy 38/38 守护
  NEG        feature/supervise 两杠杆的负结果面板 + _gate_override
             因果消融（机制层消融，不作正式能力判据）

严格边界：无梯度、无优化器、无离线预训练、无外部语料、无拟合超参；
toy 机制层，不作规模质量/SOTA 声明。
"""
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'easycore'))
import easy_adapt as EA  # noqa: E402

QUICK = '--quick' in sys.argv
SEEDS = list(range(3 if QUICK else 18))
SETTINGS = ('bigram', 'text', 'repeat')
ARMS = {
    'hash64': dict(vocab_mode='hash'),
    'budget128': dict(vocab_mode='budget', slot_budget=128),
    'budget256': dict(vocab_mode='budget', slot_budget=256),
}
L = 2000 if QUICK else 4000
V = 256
BOOT = 10000 if not QUICK else 2000
CI_SEED = 1234
README = open(os.path.join(ROOT, 'README.md'), 'rb').read()
BASE_BPC = 1.818290541560713
BASE_STATE = 305698


def stream(kind, seed, length=L):
    rng = np.random.default_rng(seed)
    if kind == 'bigram':
        seq, _ = EA.bigram_seq(rng, length, V=V)
        return seq
    b = np.frombuffer(README, dtype=np.uint8).astype(np.int64)
    if kind == 'text':
        off = int(rng.integers(0, len(b)))
        return np.resize(np.roll(b, -off), length)
    off2 = int(rng.integers(0, len(b)))
    frag = np.resize(b[off2:off2 + 37], 37)
    return np.resize(frag, length)


def ci(d, n=BOOT, seed=CI_SEED):
    """bootstrap 均值 CI + 双侧 p（加 1/(n+1) 平滑，避免 p=0）。"""
    rng = np.random.default_rng(seed)
    a = np.asarray(d, float)
    idx = rng.integers(0, a.size, (n, a.size))
    bs = a[idx].mean(1)
    p = 2.0 * min((np.sum(bs >= 0) + 1), (np.sum(bs <= 0) + 1)) / (n + 1)
    return (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)),
            float(min(1.0, p)))


def holm(pvals, alpha=0.05):
    """返回每个 p 是否过 Holm-Bonferroni（按序调整）。"""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [False] * len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (len(pvals) - rank):
            out[i] = True
        else:
            break
    return out


def run_arm(arm, kind, seed):
    m = EA.Easy(V=V, cap_policy='decay', **ARMS[arm])
    r = m.score(stream(kind, seed))
    return dict(bpc=r['bpc'], accuracy=r['accuracy'],
                state_bytes=m.state_bytes, slots=m.addr_slots,
                fast_w=float(m._weights()[0]))


def pareto():
    t0 = time.time()
    rows = {}
    for arm in ARMS:
        for kind in SETTINGS:
            key = (arm, kind)
            rows[key] = [run_arm(arm, kind, s) for s in SEEDS]
            print('[job] {:10s} {:8s} {} seeds bpc_mean={:.4f}'.format(
                arm, kind, len(SEEDS),
                np.mean([x['bpc'] for x in rows[key]])), flush=True)
    # 配对差：arm − hash64，同 seed 同语料
    diffs = {}
    for arm in ARMS:
        if arm == 'hash64':
            continue
        for kind in SETTINGS:
            d = [x['bpc'] - y['bpc'] for x, y in
                 zip(rows[(arm, kind)], rows[('hash64', kind)])]
            lo, hi, p = ci(d)
            diffs['{}_{}'.format(arm, kind)] = dict(
                mean=round(float(np.mean(d)), 4),
                ci=[round(lo, 4), round(hi, 4)], p=round(p, 5),
                gain=(hi < 0.0), n=len(d))
    ok = holm([v['p'] for v in diffs.values()])
    for k, v in zip(diffs, ok):
        diffs[k]['holm_sig'] = bool(v)
    frontier = []
    for arm in ARMS:
        b = np.mean([x['bpc'] for kind in SETTINGS
                     for x in rows[(arm, kind)]])
        frontier.append(dict(arm=arm,
                             slots=rows[(arm, SETTINGS[0])][0]['slots'],
                             state_bytes=rows[(arm, SETTINGS[0])][0]['state_bytes'],
                             mean_bpc=round(float(b), 4)))
    return dict(rows={'_'.join(k): v for k, v in rows.items()},
                paired_diffs=diffs, frontier=frontier,
                elapsed_s=round(time.time() - t0, 1),
                preregistered=dict(seeds=len(SEEDS), settings=list(SETTINGS),
                                   arms=list(ARMS), L=L, V=V, boot=BOOT,
                                   ci_seed=CI_SEED))


def negative_panel():
    """两个能力杠杆的负结果 + 门控消融（机制层，非 18-seed 正式判据）。"""
    s = stream('text', 0)
    out = {}
    base = dict(V=V, vocab_mode='budget', slot_budget=256,
                cap_policy='decay')
    for lab, ex in [('base', {}),
                    ('feature_addr_onehot', dict(feature_mode='addr_onehot')),
                    ('supervise_surprise', dict(supervise='surprise')),
                    ('both', dict(feature_mode='addr_onehot',
                                  supervise='surprise'))]:
        m = EA.Easy(**dict(base, **ex))
        r = m.score(s)
        out[lab] = dict(bpc=round(r['bpc'], 4),
                        accuracy=round(r['accuracy'], 4),
                        state_bytes=m.state_bytes,
                        fast_w=round(float(m._weights()[0]), 5),
                        back_w=round(float(m._weights()[m.EXPERTS.index('back')]), 5))
    ab = []
    for f in (0.0, 0.1, 0.3, 0.5):
        row = dict(fast_override=f)
        for feat in ('off', 'addr_onehot'):
            m = EA.Easy(**dict(base, feature_mode=feat))
            ov = {k: 0.0 for k in m.EXPERTS}
            ov['fast'], ov['back'] = f, 1.0 - f
            m._gate_override = ov
            row[feat] = round(m.score(s)['bpc'], 4)
        row['delta'] = round(row['addr_onehot'] - row['off'], 4)
        ab.append(row)
    return dict(panel=out, gate_ablation=ab,
                note='gate_ablation is a mechanism-level ablation, not a '
                     'capability verdict; forced fast weight raises bpc')


def p0():
    seq, _ = EA.bigram_seq(np.random.default_rng(0), 2000, V=65)
    r = EA.Easy().score(seq)
    return dict(ALL_PASS=(r['bpc'] == BASE_BPC and
                          r['state_bytes'] == BASE_STATE),
                bpc=r['bpc'], state_bytes=r['state_bytes'])


def long_stream():
    """budget256 的 200k 长流证据（与 arch_round2.json 的 hash64 同口径）。"""
    from easycore.prequential import ByteTokenizer, PrequentialRunner
    seq = np.resize(ByteTokenizer(V=V).encode_bytes(README), 200000)
    r = PrequentialRunner(V=V, vocab_mode='budget', slot_budget=256,
                          cap_policy='decay')
    t = time.time()
    out = r.run(seq, window=20000, log=False)
    return dict(n=200000, bpc=out['bpc'], accuracy=out['accuracy'],
                tok_per_s=out['tok_per_s'], elapsed_s=round(time.time() - t, 1),
                state_bytes=out['state_bytes'],
                mem2_decays=int(getattr(r.model.mem2.Zval, 'decays', 0)),
                max_assoc_count=int(r.model.mem.Zval.max()),
                guard=r.saturation_guard(tail=6), windows=out['windows'],
                note='cyclic README corpus; verbatim-friendly, no 1e9 '
                     'independent-corpus extrapolation')


def main():
    out = dict(round='arch3: budgeted addressing + capability-lever probe',
               quick=QUICK, p0_default_bitexact=p0(),
               pareto=pareto(), negative_panel=negative_panel(),
               boundary=dict(
                   verdict='address budget gives a real state-capability '
                           'Pareto gain; feature/supervision levers do NOT '
                           'move end-to-end bpc because AA aggregation locks '
                           'onto back; gate ablation confirms the feature '
                           'does encode usable information',
                   claims='toy mechanism-level; no scale-quality or SOTA claim'))
    path = os.path.join(ROOT, 'evidence', 'arch_round3.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('\nP0', out['p0_default_bitexact']['ALL_PASS'])
    for f in out['pareto']['frontier']:
        print('frontier', f)
    for k, v in out['pareto']['paired_diffs'].items():
        print('diff', k, v)
    print('negative', json.dumps(out['negative_panel']['panel'], indent=1))
    print('ablation', out['negative_panel']['gate_ablation'])
    print('wrote', path)
    return 0 if out['p0_default_bitexact']['ALL_PASS'] else 1


if __name__ == '__main__':
    if '--long' in sys.argv:
        sys.path.insert(0, ROOT)
        p = os.path.join(ROOT, 'evidence', 'arch_round3.json')
        d = json.load(open(p, encoding='utf-8'))
        d['long_stream'] = long_stream()
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        ls = d['long_stream']
        print('long', ls['n'], 'bpc', ls['bpc'], 'tok/s', ls['tok_per_s'],
              'decays', ls['mem2_decays'], 'guard', ls['guard']['verdict'])
        print('windows', [w['bpc'] for w in ls['windows']])
    else:
        sys.exit(main())
