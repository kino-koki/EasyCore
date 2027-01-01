#!/usr/bin/env python3
"""架构第五轮：验证收口轮（不再堆架构改动）。

复现：``python harness/arch_round5.py`` → ``evidence/arch_round5.json``。
快速档：``--quick``（3 seeds）；`--regret-only` / `--scaling-only` 子档。

三件此前欠着的账：
  1. REGRET     把聚合层遗憾界写成可运行断言（easycore/regret.py）
  2. TRANSFER   真实独立文档上的 prequential 迁移判定，回答
                「长流 bpc 下降是不是只是把循环 README 背下来了」
  3. SCALING    workers=1/2/3 实测缩放曲线，给 14 核外推一个实测依据

预注册（开工前冻结）：
  SEEDS     18（0..17）
  PAIRS     3 组互不相同的仓库内真实文档（A 适配 / B 评估）
  L_ADAPT   2500 步（A，循环到长度）
  L_EVAL    1500 步（B，cold 与 warm 用同一 seed 的同一段）
  CFG       V=256, budget256, gate_mode=slot, deep=on, cap_policy=decay
            即第四轮推荐档；评估全程仍是 predict→observe 的 prequential
  STAT      同 seed 配对差 + bootstrap CI(10000, seed=1234) + Holm；
            CI 全负才算迁移增益
  NEG       不引入外部语料、不引入拟合超参、不改动模型行为

严格边界：无梯度、无优化器、无离线预训练；toy 机制层，
不作规模质量/SOTA 声明。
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
from easycore.regret import suite as regret_suite  # noqa: E402

QUICK = '--quick' in sys.argv
SEEDS = list(range(3 if QUICK else 18))
L_ADAPT = 1200 if QUICK else 2500
L_EVAL = 800 if QUICK else 1500
BOOT = 10000 if not QUICK else 2000
CI_SEED = 1234
V = 256
CFG = dict(V=V, vocab_mode='budget', slot_budget=256,
           gate_mode='slot', deep='on', cap_policy='decay')
PAIRS = (
    ('docs/EASY_RESERVOIR.md',
     'docs/SIMPLCORE_SGC_NATIVE_TRAINING_CROSSCHECK.md'),
    ('docs/SGC_最新口径总纲.md', 'docs/P2_CAPABILITY_PROBE.md'),
    ('docs/攻坚总账.md', 'README.md'),
)
EVID = os.path.join(ROOT, 'evidence', 'arch_round5.json')


def bytes_of(path):
    return np.frombuffer(open(os.path.join(ROOT, path), 'rb').read(),
                         dtype=np.uint8).astype(np.int64)


def phase(b, seed, length):
    """同 seed 给同一段（cold/warm 配对用），确定性相位 + 循环补足。"""
    rng = np.random.default_rng(seed)
    off = int(rng.integers(0, len(b)))
    return np.resize(np.roll(b, -off), length)


def preq_bpc(seq, cfg=CFG):
    """纯 prequential bpc：预测 tok_t 后才吸收 tok_t，无标签泄漏。"""
    from easycore.prequential import PrequentialRunner
    r = PrequentialRunner(**cfg)
    return r.run(seq, window=10 ** 9, log=False)['bpc']


def ci(d, n=BOOT, seed=CI_SEED):
    rng = np.random.default_rng(seed)
    a = np.asarray(d, float)
    idx = rng.integers(0, a.size, (n, a.size))
    bs = a[idx].mean(1)
    p = 2.0 * min((np.sum(bs >= 0) + 1), (np.sum(bs <= 0) + 1)) / (n + 1)
    return (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)),
            float(min(1.0, p)))


def holm(pvals, alpha=0.05):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [False] * len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (len(pvals) - rank):
            out[i] = True
        else:
            break
    return out


def transfer():
    """warm(B|A) vs cold(B)：同 seed 同 B 段的配对迁移增益。"""
    t0 = time.time()
    rows = {}
    from easycore.prequential import PrequentialRunner
    for ia, (pa, pb) in enumerate(PAIRS):
        A, B = bytes_of(pa), bytes_of(pb)
        for s in SEEDS:
            a = phase(A, s, L_ADAPT)
            b = phase(B, s, L_EVAL)
            # warm：在 A 上适配后，状态不重置，直接继续 prequential 跑 B
            r = PrequentialRunner(**CFG)
            r.run(a, window=10 ** 9, log=False)
            warm = r.run(b, window=10 ** 9, log=False)['bpc']
            cold = preq_bpc(b)
            rows[(ia, s)] = dict(warm=warm, cold=cold,
                                 gain=round(cold - warm, 4))
        print('[pair {}] {} -> {}  {} seeds  mean_gain={:.4f}'.format(
            ia, pa, pb, len(SEEDS),
            np.mean([rows[(ia, s)]['gain'] for s in SEEDS])), flush=True)
    diffs = {}
    for ia, (pa, pb) in enumerate(PAIRS):
        d = [rows[(ia, s)]['warm'] - rows[(ia, s)]['cold'] for s in SEEDS]
        lo, hi, p = ci(d)
        diffs['pair{}_{}'.format(ia, os.path.basename(pb))] = dict(
            A=pa, B=pb, mean=round(float(np.mean(d)), 4),
            ci=[round(lo, 4), round(hi, 4)], p=round(p, 5),
            gain=(hi < 0.0), n=len(d),
            warm_mean=round(float(np.mean([rows[(ia, s)]['warm']
                                           for s in SEEDS])), 4),
            cold_mean=round(float(np.mean([rows[(ia, s)]['cold']
                                           for s in SEEDS])), 4))
    ok = holm([v['p'] for v in diffs.values()])
    for k, v in zip(diffs, ok):
        diffs[k]['holm_sig'] = bool(v)
    return dict(paired_diffs=diffs, elapsed_s=round(time.time() - t0, 1),
                rows={'{}_{}'.format(*k): v for k, v in rows.items()},
                preregistered=dict(seeds=len(SEEDS), pairs=[list(p) for p in PAIRS],
                                   L_ADAPT=L_ADAPT, L_EVAL=L_EVAL,
                                   boot=BOOT, ci_seed=CI_SEED, cfg=CFG,
                                   note='no offline train/test split: both '
                                        'arms are strictly prequential'))


def regret():
    seq = bytes_of('README.md')[:2500]
    out = regret_suite(seq, CFG, verbose=False)
    # 再加两档：global/off 必须复现标准 logK，slot/off 同样登记 B
    out['slot_off'] = __import__('easycore.regret', fromlist=['guard']).guard(
        seq, dict(CFG, gate_mode='slot', deep='off'), verbose=False)
    out['ALL_PASS'] = all(v['ALL_PASS'] for v in out.values()
                          if isinstance(v, dict))
    return out


def scaling():
    from easycore.shards import run_shards
    out = {}
    for w in (1, 2, 3):
        a = run_shards(CFG, shard_tokens=3000, n_shards=6,
                       window=1500, workers=w, verbose=False)
        out['workers_{}'.format(w)] = dict(
            workers=w, wall_s=a['wall_s'],
            aggregate_tok_per_s=a['aggregate_tok_per_s'],
            speedup_vs_single=a['speedup_vs_single'],
            bpc_mean=a['bpc_mean'])
        out['workers_{}'.format(w)]['throughput_per_worker'] = round(
            a['aggregate_tok_per_s'] / w, 1)
    xs = np.array([1, 2, 3], float)
    ys = np.array([out['workers_{}'.format(w)]['aggregate_tok_per_s']
                   for w in (1, 2, 3)], float)
    slope = float(np.polyfit(xs, ys, 1)[0])
    ss = 1.0 - float(np.sum((ys - np.polyval(np.polyfit(xs, ys, 1), xs)) ** 2)
                     / max(np.sum((ys - ys.mean()) ** 2), 1e-9))
    return dict(measurements=out, linear_slope_per_core=round(slope, 1),
                linear_r2=round(ss, 4),
                extrapolation_14cores_tok_per_s=round(slope * 14, 1),
                extrapolation_1e9_days=round(1e9 / (slope * 14) / 86400, 2),
                note='sandbox has 3 logical cores; 14-core number is a '
                     'fitted linear extrapolation, NOT a measurement; real '
                     'E5-2690 v4 is memory-bandwidth-bound (76.8 GB/s)')


def p0():
    seq, _ = EA.bigram_seq(np.random.default_rng(0), 2000, V=65)
    r = EA.Easy().score(seq)
    return dict(ALL_PASS=(r['bpc'] == 1.818290541560713 and
                          r['state_bytes'] == 305698),
                bpc=r['bpc'], state_bytes=r['state_bytes'])


def _load():
    return json.load(open(EVID, encoding='utf-8')) if os.path.isfile(EVID) else {}


def _save(d):
    with open(EVID, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def main():
    out = dict(round='arch5: verification closeout (no architecture change)',
               quick=QUICK, p0_default_bitexact=p0(),
               regret=regret(), transfer=transfer(), scaling=scaling(),
               boundary=dict(
                   result='architecture untouched; three open accounts '
                          'closed: runnable regret bound, independent-doc '
                          'transfer verdict, measured scaling curve',
                   claims='toy mechanism-level; no scale-quality or SOTA claim'))
    _save(out)
    print('\nP0', out['p0_default_bitexact']['ALL_PASS'])
    print('regret ALL_PASS', out['regret']['ALL_PASS'])
    for k, v in out['regret'].items():
        if isinstance(v, dict):
            print(' ', k, v['ALL_PASS'], 'B', v['B'],
                  v['bound_tightness'])
    for k, v in out['transfer']['paired_diffs'].items():
        print('transfer', k, v)
    print('scaling', {k: v['aggregate_tok_per_s']
                      for k, v in out['scaling']['measurements'].items()},
          'slope', out['scaling']['linear_slope_per_core'],
          'r2', out['scaling']['linear_r2'],
          '14c days', out['scaling']['extrapolation_1e9_days'])
    print('wrote', EVID)
    return 0 if (out['p0_default_bitexact']['ALL_PASS'] and
                 out['regret']['ALL_PASS']) else 1


if __name__ == '__main__':
    d = _load()
    if '--regret-only' in sys.argv:
        d['regret'] = regret()
        _save(d)
        print('regret', d['regret']['ALL_PASS'])
    elif '--scaling-only' in sys.argv:
        d['scaling'] = scaling()
        _save(d)
        print('scaling', d['scaling']['linear_slope_per_core'],
              d['scaling']['linear_r2'],
              d['scaling']['extrapolation_1e9_days'])
    else:
        sys.exit(main())
