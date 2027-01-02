#!/usr/bin/env python3
"""架构第十轮：能力边界收口 —— 长适配正式判定 + 异质文体 / 无结构对照。

复现：``python harness/arch_round10.py`` → ``evidence/arch_round10.json``
子档：``--quick``（3 seeds）/ ``--calibrate``（机器基准校准归档）。

上一轮（``docs/EASY_ARCH_ROUND9.md``）结论：易调旋钮已试完，
``combo``（KN 接续计数回退 + 折扣 + share=0.1）× ``single`` 适配语料
是唯一 4/4 泛化档；再进一步需要换架构。本轮不改架构，用三组
**18-seed 正式判定**把这个判断的边界钉死：

  BOUNDARY-1  长适配：L=12000 → 48000（16× 于 nl_generalization 的
              L_ADAPT 口径）。arch8 的 --curve 只是 9-seed 趋势且
              声明「非 18-seed 正式判据」，这里正式确认 combo 在
              48k 适配后是否还守得住 4/4。
  BOUNDARY-2  异质文体：新增 python_code（stdlib 真实 .py，与 A
              8-gram 重叠 10.7%）与 boost_copyright（Debian 机器可读
              版权清单，重叠 1.0%），看 4/4 是否只在同类英文说明文成立。
  BOUNDARY-3  无结构对照：random_bytes（i.i.d. 均匀字节，无 n≥2
              结构）。**不应**有显著增益；若有，说明增益来自低阶
              频率作弊而非上下文结构。

严格预注册（开工前冻结）：
  CFG        固定 combo 档，不挑候选
  CORPUS     single=A，与 arch9 的 combo__single 完全同口径
  SEEDS      18 (0..17)，同 seed 同一段 B，严格 prequential
  L_EVAL     4000（与 nl_generalization.py 一致）
  STAT       配对 bootstrap CI(10000, seed=1234) + Holm；CI 全负才算增益
  PRIMARY    long48k 4/4 锚文本增益 + random_bytes 无显著增益

严格边界：无梯度、无优化器、无离线预训练；V=256 字节级；
toy 机制层，不作规模质量 / 语言建模能力 / SOTA 声明。
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'easycore'))
import easy_adapt as EA  # noqa: E402
import harness.nl_generalization as NG  # noqa: E402

QUICK = '--quick' in sys.argv
SELFTEST = '--selftest' in sys.argv
SEEDS = list(range(3 if QUICK else 18))
L_ADAPT = (3000, 12000) if QUICK else (12000, 48000)
L_EVAL = 2000 if QUICK else 4000
BOOT = 10000 if not QUICK else 2000
CI_SEED = 1234
V = 256
COMBO = dict(V=V, vocab_mode='budget', slot_budget=256,
             gate_mode='slot', deep='on', cap_policy='decay',
             kn_backoff='on', kn_discount='on', share=0.1)
ANCHORS = ('GPL-3', 'Apache-2.0', 'GFDL-1.3', 'debian_copyright')
EXTRA = ('python_code', 'boost_copyright', 'random_bytes')
ALL_B = ANCHORS + EXTRA
EVID = ('/tmp/arch_round10_selftest.json' if SELFTEST else
        os.path.join(ROOT, 'evidence', 'arch_round10.json'))

PY_SOURCES = ('contextlib.py', 'argparse.py', 'code.py',
              'compileall.py', 'mimetypes.py', 'ssl.py', 'mailbox.py')
BOOST_COPYRIGHT = '/usr/share/doc/libboost-filesystem1.74.0/copyright'


# ---------------- 语料 ----------------
def load_b():
    """评估语料：L1 系统绝对路径；CI/克隆自检切仓库内回退文本。"""
    A, B = NG.load_corpora()
    import sysconfig
    std = sysconfig.get_paths()['stdlib']
    pys = [os.path.join(std, p) for p in PY_SOURCES]
    if all(os.path.isfile(p) for p in pys) and os.path.isfile(BOOST_COPYRIGHT):
        code = '\n\n'.join(open(p, encoding='utf-8', errors='ignore').read()
                          for p in pys)
        boost = open(BOOST_COPYRIGHT, encoding='utf-8', errors='ignore').read()
        NG.CORPUS_SOURCE['python_code'] = 'L1 stdlib .py sources'
        NG.CORPUS_SOURCE['boost_copyright'] = 'L1 system copyright file'
    else:
        texts = NG._repo_texts()
        code, boost = texts[1] * 3, texts[2] * 3
        NG.CORPUS_SOURCE['python_code'] = 'repo text fallback (self-check only)'
        NG.CORPUS_SOURCE['boost_copyright'] = 'repo text fallback (self-check only)'
    B = dict(B)
    B['python_code'] = code
    B['boost_copyright'] = boost
    # 无结构对照：i.i.d. 均匀字节流，确定性生成（不作真实文本）
    rng = np.random.default_rng(20270102)
    B['random_bytes'] = bytes(rng.integers(0, 256, 60000, dtype=np.uint8))
    NG.CORPUS_SOURCE['random_bytes'] = 'synthetic i.i.d. uniform bytes (control)'
    return A, B


def b_tokens(name, text, seed):
    if name == 'random_bytes':
        # 已是 bytes，直接转 token 流并按 seed 相位切片
        seq = np.frombuffer(text, dtype=np.uint8).astype(np.int64)
    else:
        seq = NG.to_bytes(text)
    return NG.phase(seq, seed, L_EVAL)


def overlap_audit(A, B):
    def grams(t, n=8, cap=120000):
        return set(t[i:i + n] for i in range(min(len(t), cap) - n))
    ga = grams(A)
    out = {}
    for k in ALL_B:
        t = B[k]
        if isinstance(t, bytes):
            out[k] = dict(kind='synthetic i.i.d. bytes',
                          chars=len(t), overlap_A=None, max_vs_anchors=None)
            continue
        g = grams(t)
        oa = len(g & ga) / max(len(g), 1)
        mx = max(len(g & grams(B[a])) / max(len(g), 1)
                 for a in ANCHORS if a != k)
        out[k] = dict(kind='real text', chars=len(t),
                      overlap_A=round(oa, 4), max_vs_anchors=round(mx, 4))
    return out


# ---------------- 判定 ----------------
def one_job(job):
    seed, L = job
    A, B = load_b()
    ad = NG.phase(NG.to_bytes(A), seed, L)
    out = {}
    for name in ALL_B:
        b = b_tokens(name, B[name], seed)
        m0 = EA.Easy(**COMBO)
        cold = NG.preq_segment(m0, b)['bpc']
        m1 = EA.Easy(**COMBO)
        NG.preq_segment(m1, ad)
        seg = NG.preq_segment(m1, b)
        out[name] = dict(cold=round(cold, 5), warm=round(seg['bpc'], 5),
                         delta=round(seg['bpc'] - cold, 5),
                         acc=round(seg['accuracy'], 5))
    print('[job] seed={} L={} done'.format(seed, L), flush=True)
    return dict(seed=seed, L=L, rows=out)


def ci(d, n=BOOT, seed=CI_SEED):
    return NG.ci(d, n=n, seed=seed)


def confirm():
    t0 = time.time()
    jobs = [(s, L) for L in L_ADAPT for s in SEEDS]
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(one_job, jobs))
    idx = {(r['L'], r['seed']): r['rows'] for r in rows}
    gains = {}
    for L in L_ADAPT:
        for b in ALL_B:
            d = [idx[(L, s)][b]['delta'] for s in SEEDS]
            lo, hi, p = ci(d)
            gains['L{}__{}'.format(L, b)] = dict(
                mean=round(float(np.mean(d)), 5),
                ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                gain=bool(hi < 0.0), harm=bool(lo > 0.0), n=len(d))
    ok = NG.holm([v['p'] for v in gains.values()])
    for k, v in zip(gains, ok):
        gains[k]['holm_sig'] = bool(v)
    # 长适配相对短适配的 warm bpc 配对差（正 = 长适配更差）
    drift = {}
    for b in ALL_B:
        d = [idx[(L_ADAPT[1], s)][b]['warm'] -
             idx[(L_ADAPT[0], s)][b]['warm'] for s in SEEDS]
        lo, hi, p = ci(d)
        drift[b] = dict(mean=round(float(np.mean(d)), 5),
                        ci=[round(lo, 5), round(hi, 5)], p=round(p, 5),
                        worse=bool(lo > 0.0), better=bool(hi < 0.0), n=len(d))
    ok2 = NG.holm([v['p'] for v in drift.values()])
    for k, v in zip(drift, ok2):
        drift[k]['holm_sig'] = bool(v)
    frontier = {}
    for L in L_ADAPT:
        frontier[str(L)] = dict(
            mean_delta={b: round(float(np.mean(
                [idx[(L, s)][b]['delta'] for s in SEEDS])), 5)
                for b in ALL_B},
            mean_warm={b: round(float(np.mean(
                [idx[(L, s)][b]['warm'] for s in SEEDS])), 5)
                for b in ALL_B},
            mean_acc={b: round(float(np.mean(
                [idx[(L, s)][b]['acc'] for s in SEEDS])), 5)
                for b in ALL_B})
    anchor4 = lambda L: all(gains['L{}__{}'.format(L, b)]['gain'] and
                            gains['L{}__{}'.format(L, b)]['holm_sig']
                            for b in ANCHORS)
    verdict = dict(
        PRIMARY_long48k_anchor_4of4=bool(anchor4(L_ADAPT[1])),
        short_anchor_4of4=bool(anchor4(L_ADAPT[0])),
        PRIMARY_random_bytes_no_gain=all(
            not gains['L{}__random_bytes'.format(L)]['gain']
            for L in L_ADAPT),
        random_bytes=dict(
            short=gains['L{}__random_bytes'.format(L_ADAPT[0])],
            long=gains['L{}__random_bytes'.format(L_ADAPT[1])]),
        heterogeneous=dict(
            python_code={str(L): gains['L{}__python_code'.format(L)]
                         for L in L_ADAPT},
            boost_copyright={str(L): gains['L{}__boost_copyright'.format(L)]
                             for L in L_ADAPT}),
        long_drift_significant_worse=sum(v['worse'] and v['holm_sig']
                                         for v in drift.values()),
        note='18-seed formal confirmation; arch8 --curve was only a 9-seed '
             'trend probe and explicitly not a formal verdict')
    A, B = load_b()
    return dict(gains=gains, drift=drift, frontier=frontier,
                verdict=verdict, overlap=overlap_audit(A, B),
                corpus_source=dict(NG.CORPUS_SOURCE),
                elapsed_s=round(time.time() - t0, 1),
                preregistered=dict(seeds=len(SEEDS), L_adapt=list(L_ADAPT),
                                   L_eval=L_EVAL, all_B=list(ALL_B),
                                   anchors=list(ANCHORS), extra=list(EXTRA),
                                   cfg=COMBO, boot=BOOT, ci_seed=CI_SEED,
                                   equal_eval=True))


# ---------------- 机器基准校准归档 ----------------
def calibrate():
    """沙盒多档校准，给实机 1e9 耗时区间补一个实测锚（非实机结论）。"""
    import subprocess
    out = os.path.join(ROOT, 'evidence', 'machine_bench_arch10.json')
    p = subprocess.run(
        [sys.executable, os.path.join(ROOT, 'harness', 'machine_bench.py'),
         '--calibrate', '--workers', '1,2,3',
         '--cal-tokens', '3000', '--out', out],
        capture_output=True, text=True)
    return dict(exit=p.returncode, out=out,
                stdout_tail=(p.stdout or p.stderr).strip().splitlines()[-3:],
                note='sandbox EPYC logical-core quota, NOT the 2690v4 '
                     'physical-core target; calibration only')


def _save(d):
    with open(EVID, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def _load():
    return json.load(open(EVID, encoding='utf-8')) if os.path.isfile(EVID) else {}


def main():
    out = dict(round='arch10: capability boundary closure (no arch change)',
               quick=QUICK, selftest=SELFTEST, confirm=confirm(),
               boundary=dict(
                   result='18-seed formal long-adaptation + heterogeneous '
                          'genre + unstructured-byte control',
                   claims='toy mechanism-level; no scale-quality / language '
                          'modeling capability / SOTA claim'))
    _save(out)
    v = out['confirm']['verdict']
    print('\n=== verdict ===')
    print(json.dumps({k: x for k, x in v.items()
                      if k not in ('heterogeneous', 'random_bytes')},
                     indent=1, ensure_ascii=False))
    print('random_bytes', v['random_bytes'])
    print('heterogeneous', json.dumps(v['heterogeneous'], indent=1))
    print('\n=== gains ===')
    for k, x in out['confirm']['gains'].items():
        print(' ', k, x['mean'], x['ci'], 'gain', x['gain'], 'harm', x['harm'])
    print('\n=== overlap ===')
    for k, x in out['confirm']['overlap'].items():
        print(' ', k, x)
    print('wrote', EVID)
    return 0


if __name__ == '__main__':
    if '--calibrate' in sys.argv:
        d = _load()
        d['calibrate'] = calibrate()
        _save(d)
        print(d['calibrate'])
    else:
        sys.exit(main())
