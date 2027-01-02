#!/usr/bin/env python3
"""架构第二轮：1B-token 级 Prequential Adaptation 的可复现诊断。

复现：``python harness/arch_round2.py`` → ``evidence/arch_round2.json``。
快速档：``python harness/arch_round2.py --quick``（只跑 2 万步，CI 用）。

登记内容（机制层读数，不作规模质量/SOTA 声明）：
  P0              默认档与改动前基线逐位等价
  hotpath         逐位等价的热路径优化提速（addr / Z 写入 / score 复用）
  readouts        rls 与 chunk 两种读出范式的吞吐、能力、状态账本
  long_stream     真实文本长流：触顶衰减、窗口 bpc、饱和守护
  resume          checkpoint/resume 与整段一次跑的逐位等价
  projection      在目标 CPU 上的 1e9-token 外推（不是实测承诺）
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
import prequential as PQ  # noqa: E402
ByteTokenizer, PrequentialRunner = PQ.ByteTokenizer, PQ.PrequentialRunner

BASE = dict(bpc=1.818290541560713, state_bytes=305698)
QUICK = '--quick' in sys.argv
LONG = 20000 if QUICK else 200000
WINDOW = 5000 if QUICK else 20000


def p0():
    seq, _ = EA.bigram_seq(np.random.default_rng(0), 2000, V=65)
    r = EA.Easy().score(seq)
    return dict(ALL_PASS=(r['bpc'] == BASE['bpc'] and
                          r['state_bytes'] == BASE['state_bytes']),
                bpc=r['bpc'], state_bytes=r['state_bytes'])


def hotpath(V=256, n=3000):
    seq = np.resize(ByteTokenizer(V=V).encode_bytes(
        open(os.path.join(ROOT, 'README.md'), 'rb').read()), n)
    out = []
    for ro in ('rls', 'chunk'):
        kw = dict(V=V, vocab_mode='hash', readout=ro)
        if ro == 'chunk':
            kw['readout_chunk'] = 256
        m = EA.Easy(**kw)
        t = time.time()
        for x in seq:
            m.observe(int(x))
        dt = time.time() - t
        out.append(dict(readout=ro, tok_per_s=round(n / dt, 1),
                        state_bytes=m.state_bytes,
                        days_for_1e9=round(1e9 / (n / dt) / 86400, 2),
                        flushes=(m.ridge.flushes if ro == 'chunk' else None)))
    return out


def long_stream():
    seq = np.resize(ByteTokenizer(V=256).encode_bytes(
        open(os.path.join(ROOT, 'README.md'), 'rb').read()), LONG)
    kw = dict(V=256, vocab_mode='hash', readout='rls', cap_policy='decay')
    r = PrequentialRunner(**kw)
    t = time.time()
    out = r.run(seq, window=WINDOW, log=False)
    dt = time.time() - t
    guard = r.saturation_guard(tail=6)
    return dict(
        n=LONG, bpc=out['bpc'], accuracy=out['accuracy'],
        uniform_bpc=round(math.log(256, 2), 4),
        tok_per_s=out['tok_per_s'], elapsed_s=round(dt, 1),
        state_bytes=out['state_bytes'],
        mem2_decays=int(getattr(r.model.mem2.Zval, 'decays', 0)),
        max_assoc_count=int(r.model.mem.Zval.max()),
        max_mem2_count=int(r.model.mem2.Zval.max()),
        guard=guard, windows=out['windows'])


def resume_equiv(n=6000):
    s = ByteTokenizer(V=256).encode_bytes(
        open(os.path.join(ROOT, 'README.md'), 'rb').read())[:n]
    kw = dict(V=256, vocab_mode='hash', readout='rls')
    a = PrequentialRunner(**kw)
    a.run(s[:n // 2], window=10 ** 9, log=False)
    # 架构第七轮：临时 checkpoint 用 tempfile，不再硬编码会话沙盒
    # 的 /data/workspace（CI runner 上不存在，会让 arch2 quick 失败）
    import tempfile
    fd, p = tempfile.mkstemp(prefix='_r2_resume_', suffix='.npz')
    os.close(fd)
    try:
        a.save(p)
        b = PrequentialRunner.load(p)
        ob = b.run(s[n // 2:], window=10 ** 9, log=False)
        c = PrequentialRunner(**kw)
        oc = c.run(s, window=10 ** 9, log=False)
    finally:
        if os.path.isfile(p):
            os.remove(p)
    return dict(EXACT=(ob['bpc'] == oc['bpc'] and
                       ob['accuracy'] == oc['accuracy']),
                resume_bpc=ob['bpc'], full_bpc=oc['bpc'],
                state_bitexact=(ob['state_bytes'] == oc['state_bytes']))


def projection(tok_per_s, cpu_note, cores=1):
    return dict(cpu=cpu_note, cores=cores,
                tok_per_s=tok_per_s,
                days_for_1e9=round(1e9 / (tok_per_s * cores) / 86400, 2),
                note='linear extrapolation from measured single-stream '
                     'throughput; multi-core only via independent seed shards')


def main():
    out = dict(
        round='arch2: 1B-scale prequential adaptation',
        quick=QUICK,
        p0_default_bitexact=p0(),
        hotpath=hotpath(),
        long_stream=long_stream(),
        resume_bitexact=resume_equiv(),
        projection=projection(
            2452.0, 'Xeon E5-2690 v4 (14c/28t, DDR4-2400 4ch, AVX2)', 1),
        boundary=dict(
            readout_note='chunk mode freezes W inside a chunk (chunk-lag); '
                         'not bitexact with strict prequential RLS',
            cap_note="'decay' halves counts + compacts linked list on cap "
                     '(sliding-window forgetting); not bitexact)',
            claims='toy mechanism-level; no scale-quality or SOTA claim'),
    )
    path = os.path.join(ROOT, 'evidence', 'arch_round2.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('P0', out['p0_default_bitexact']['ALL_PASS'])
    for h in out['hotpath']:
        print('readout', h['readout'], h['tok_per_s'], 'tok/s',
              h['days_for_1e9'], 'days/1e9')
    ls = out['long_stream']
    print('long', ls['n'], 'bpc', ls['bpc'], 'uniform', ls['uniform_bpc'],
          'decays', ls['mem2_decays'], 'guard', ls['guard']['verdict'])
    print('resume', out['resume_bitexact'])
    print('wrote', path)
    return 0 if (out['p0_default_bitexact']['ALL_PASS'] and
                 out['resume_bitexact']['EXACT']) else 1


if __name__ == '__main__':
    sys.exit(main())
