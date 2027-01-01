#!/usr/bin/env python3
"""架构第四轮：聚合层（slot-conditional AA）× 专家供给（deep）预注册判定。

复现：``python harness/arch_round4.py`` → ``evidence/arch_round4.json``。
快速档：``python harness/arch_round4.py --quick``（3 seeds）。
长流档：``python harness/arch_round4.py --long``（追加 200k 证据）。
分片档：``python harness/arch_round4.py --shards``（追加多核证据）。

预注册（开工前冻结，不按 eval 信息挑选）：
  SEEDS     18（0..17），p25 教训：6-seed 不作正式判据
  SETTINGS  3 语料（合成 bigram / 真实 README 字节 / 重复片段）
  ARMS      4 档 = gate_mode(global,slot) × deep(off,on)
  L         4000 步，V=256，budget256 地址档（arch3 判定出的推荐槽预算）
  STAT      同 seed 配对差 + bootstrap CI(10000, seed=1234) + 双侧 p + Holm；
            CI 全负才算增益，跨 0 的微升不包装成能力
  BASE      gate=global, deep=off（arch3 推荐配置，逐位不变）
  NEG       不改动 _weights 之外的任何账本；resume/分片逐位等价守护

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
    'global_off': dict(gate_mode='global', deep='off'),
    'slot_off': dict(gate_mode='slot', deep='off'),
    'global_on': dict(gate_mode='global', deep='on'),
    'slot_on': dict(gate_mode='slot', deep='on'),
}
BASE = 'global_off'
L = 2000 if QUICK else 4000
V = 256
BOOT = 10000 if not QUICK else 2000
CI_SEED = 1234
README = open(os.path.join(ROOT, 'README.md'), 'rb').read()
BASE_BPC = 1.818290541560713
BASE_STATE = 305698
EVID = os.path.join(ROOT, 'evidence', 'arch_round4.json')


def stream(kind, seed, length=L):
    rng = np.random.default_rng(seed)
    if kind == 'bigram':
        return EA.bigram_seq(rng, length, V=V)[0]
    b = np.frombuffer(README, dtype=np.uint8).astype(np.int64)
    off = int(rng.integers(0, len(b)))
    if kind == 'text':
        return np.resize(np.roll(b, -off), length)
    frag = np.resize(b[off:off + 37], 37)
    return np.resize(frag, length)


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


def cfg_of(arm):
    return dict(V=V, vocab_mode='budget', slot_budget=256,
                cap_policy='decay', **ARMS[arm])


def run_arm(arm, kind, seed):
    m = EA.Easy(**cfg_of(arm))
    r = m.score(stream(kind, seed))
    w = m._weights()
    return dict(bpc=r['bpc'], accuracy=r['accuracy'],
                state_bytes=m.state_bytes, K=m.K,
                top_expert=m.EXPERTS[int(np.argmax(w))],
                top_weight=round(float(w.max()), 4))


def pareto():
    t0 = time.time()
    rows = {}
    for arm in ARMS:
        for kind in SETTINGS:
            rows[(arm, kind)] = [run_arm(arm, kind, s) for s in SEEDS]
            print('[job] {:11s} {:8s} {} seeds bpc_mean={:.4f}'.format(
                arm, kind, len(SEEDS),
                np.mean([x['bpc'] for x in rows[(arm, kind)]])), flush=True)
    diffs = {}
    for arm in ARMS:
        if arm == BASE:
            continue
        for kind in SETTINGS:
            d = [x['bpc'] - y['bpc'] for x, y in
                 zip(rows[(arm, kind)], rows[(BASE, kind)])]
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
        frontier.append(dict(arm=arm, state_bytes=rows[(arm, SETTINGS[0])][0]['state_bytes'],
                             K=rows[(arm, SETTINGS[0])][0]['K'],
                             mean_bpc=round(float(b), 4),
                             top=rows[(arm, SETTINGS[0])][0]['top_expert']))
    return dict(rows={'_'.join(k): v for k, v in rows.items()},
                paired_diffs=diffs, frontier=frontier,
                elapsed_s=round(time.time() - t0, 1),
                preregistered=dict(seeds=len(SEEDS), settings=list(SETTINGS),
                                   arms=list(ARMS), base=BASE, L=L, V=V,
                                   boot=BOOT, ci_seed=CI_SEED))


def state_and_resume():
    """零新增状态 + checkpoint/resume 逐位等价（新档）。"""
    from easycore.prequential import ByteTokenizer, PrequentialRunner
    s = ByteTokenizer(V=V).encode_bytes(README)[:4000]
    import tempfile
    out = {}
    for arm in ARMS:
        c = cfg_of(arm)
        m = EA.Easy(**c)
        a = PrequentialRunner(**c)
        a.run(s[:2000], window=10 ** 9, log=False)
        # 架构第七轮：临时 checkpoint 改用 tempfile（CI 无 /data/workspace）
        fd, p = tempfile.mkstemp(prefix='_r4_resume_', suffix='.npz')
        os.close(fd)
        try:
            a.save(p)
            b = PrequentialRunner.load(p)
            ob = b.run(s[2000:], window=10 ** 9, log=False)
            d = PrequentialRunner(**c)
            od = d.run(s, window=10 ** 9, log=False)
        finally:
            if os.path.isfile(p):
                os.remove(p)
        out[arm] = dict(state_bytes=m.state_bytes, K=m.K,
                        gate_mode=m.gate_mode,
                        slot_shrink=m.slot_shrink,
                        resume_exact=(ob['bpc'] == od['bpc'] and
                                      ob['accuracy'] == od['accuracy'] and
                                      ob['state_bytes'] == od['state_bytes']),
                        resume_bpc=ob['bpc'], full_bpc=od['bpc'])
    return out


def long_stream():
    """200k 真实文本长流：与 arch3 的 budget256/global/off 同口径。"""
    from easycore.prequential import ByteTokenizer, PrequentialRunner
    seq = np.resize(ByteTokenizer(V=V).encode_bytes(README), 200000)
    out = {}
    for arm in ('global_off', 'slot_on'):
        r = PrequentialRunner(**cfg_of(arm))
        t = time.time()
        o = r.run(seq, window=20000, log=False)
        out[arm] = dict(n=200000, bpc=o['bpc'], accuracy=o['accuracy'],
                        state_bytes=o['state_bytes'], tok_per_s=o['tok_per_s'],
                        elapsed_s=round(time.time() - t, 1),
                        mem2_decays=int(getattr(r.model.mem2.Zval, 'decays', 0)),
                        guard=r.saturation_guard(tail=6),
                        windows=[w['bpc'] for w in o['windows']],
                        top_experts=[max(w['expert_weights'],
                                         key=w['expert_weights'].get)
                                     for w in o['windows']])
    return out


def shards():
    from easycore.shards import run_shards
    a = run_shards(cfg_of('slot_on'), shard_tokens=6000, n_shards=6,
                   window=3000, workers=3, verbose=False)
    return dict(n_shards=a['n_shards'], total_tokens=a['total_tokens'],
                workers=a['workers'], wall_s=a['wall_s'],
                aggregate_tok_per_s=a['aggregate_tok_per_s'],
                bpc_mean=a['bpc_mean'], bpc_std=a['bpc_std'],
                accuracy_mean=a['accuracy_mean'],
                speedup_vs_single=a['speedup_vs_single'],
                note='sandbox has 3 logical cores; 14-core extrapolation '
                     'is a linear bound, not a measurement')


def p0():
    seq, _ = EA.bigram_seq(np.random.default_rng(0), 2000, V=65)
    r = EA.Easy().score(seq)
    return dict(ALL_PASS=(r['bpc'] == BASE_BPC and
                          r['state_bytes'] == BASE_STATE),
                bpc=r['bpc'], state_bytes=r['state_bytes'])


def _load():
    return json.load(open(EVID, encoding='utf-8')) if os.path.isfile(EVID) else {}


def _save(d):
    with open(EVID, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def main():
    out = dict(round='arch4: slot-conditional AA + expert supply',
               quick=QUICK, p0_default_bitexact=p0(),
               state_and_resume=state_and_resume(),
               pareto=pareto(),
               boundary=dict(
                   gate_note="gate_mode='slot' reuses slot_acc/slot_n which "
                             'were already allocated but never read (dead '
                             'state); zero new resident state',
                   claims='toy mechanism-level; no scale-quality or SOTA claim'))
    _save(out)
    print('\nP0', out['p0_default_bitexact']['ALL_PASS'])
    for f in out['pareto']['frontier']:
        print('frontier', f)
    for k, v in out['pareto']['paired_diffs'].items():
        print('diff', k, v)
    print('state/resume', json.dumps(out['state_and_resume'], indent=1))
    print('wrote', EVID)
    return 0 if (out['p0_default_bitexact']['ALL_PASS'] and
                 all(v['resume_exact'] for v in out['state_and_resume'].values())) else 1


if __name__ == '__main__':
    if '--long' in sys.argv:
        d = _load(); d['long_stream'] = long_stream(); _save(d)
        for k, v in d['long_stream'].items():
            print('long', k, v['bpc'], 'tok/s', v['tok_per_s'],
                  'guard', v['guard']['verdict'], 'windows', v['windows'])
    elif '--shards' in sys.argv:
        d = _load(); d['shards'] = shards(); _save(d)
        print('shards', d['shards'])
    else:
        sys.exit(main())
