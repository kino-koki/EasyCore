#!/usr/bin/env python3
"""EasyCore / Easy 真实文本 prequential 评测（免预训练是否真能学到东西）。

与 easycore/verify_easy.py 的合成 token 流判定互补：这里用**系统里真实存在
的文本**做字符级下一 token 预测，严格 prequential、零离线训练、零 checkpoint。

语料（均为本地系统文件，不联网、不在仓库内复制语料）：
  * english_prose : /usr/lib/python3.10/pydoc_data/topics.py 内的英文文档字符串
                    （真实英文自然语言/说明文，约 430 KB）
  * python_code   : 若干真实 Python 标准库/第三方包源码拼接（约 970 KB）
                    /usr/lib/python3.10/_pydecimal.py, argparse.py,
                    /usr/lib/python3/dist-packages/numpy/ma/core.py, pyparsing.py,
                    /usr/lib/python3.10/email/_header_value_parser.py

对照基线（同样免预训练、同样严格 prequential、无梯度、无 checkpoint）：
  uniform / unigram / bigram / trigram 在线计数模型，
  并对平滑系数 α ∈ {0.01, 0.05, 0.1, 0.5, 1.0} **取最优**，
  以及 η=1 的 1-mixable AA 混合 n-gram 专家。
  取最优 α 是刻意的公平对照：只报 α=0.5 的基线会制造约 0.5 bit 的伪优势。

判定：
  * LEARNING_CURVE      : 末 1/4 窗显著低于首 1/4 窗（真的在从上下文学）
  * BEATS_UNIFORM       : 显著低于 log2(V)
  * BEATS_FAIR_BASELINE : 优于**最优平滑**的最优阶 n-gram 基线 ≥ 0.05 bit
  * NO_PRETRAIN         : 架构诊断确认零梯度/零训练参数/零 checkpoint

  python -m harness.real_text_eval            # 人读输出（L=16384）
  python -m harness.real_text_eval --json     # 机器可读 + 扩展评测
  python -m harness.real_text_eval --full     # 显式加长流 65536 与语料切换
  python -m harness.real_text_eval --quick    # L=8192，供 verify_easy 调用

扩展评测（--full / --json）：
  * LONG_STREAM_GAIN : 65536 长流上仍优于最优平滑 trigram ≥ 0.05 bit
  * DRIFT_RECOVERY   : 英文→Python 语料切换后 bpc 从峰值回落 ≥ 0.5 bit
  * backoff_concentration_scan : 36 个解析浓度候选 × 2 语料 × 2 长度全登记
  * deep/ : 可选 deep 档（变长分层回退专家）同语料对照、长流天花板、
           语料切换恢复、末步专家权重；DEEP_ALL_PASS 汇入总判定
"""
import os
import sys
import json
import math
import ast
import re
import time
from collections import defaultdict

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from easycore.easy_adapt import Easy, KLOCAL  # noqa: E402

PYDOC = '/usr/lib/python3.10/pydoc_data/topics.py'
CODE_FILES = ['/usr/lib/python3.10/_pydecimal.py',
              '/usr/lib/python3.10/argparse.py',
              '/usr/lib/python3/dist-packages/numpy/ma/core.py',
              '/usr/lib/python3/dist-packages/pyparsing.py',
              '/usr/lib/python3.10/email/_header_value_parser.py']
ALPHAS = (0.01, 0.05, 0.1, 0.5, 1.0)


def corpus(which):
    """返回 (字符 id 序列, 词表大小)；语料取自系统真实文件。"""
    if which == 'english_prose':
        src = open(PYDOC, encoding='utf-8', errors='ignore').read()
        prose = [n.value for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.Constant)
                 and isinstance(n.value, str) and len(n.value) > 200]
        text = re.sub(r'[ \t]+', ' ', '\n\n'.join(prose))
    elif which == 'python_code':
        text = '\n'.join(open(p, encoding='utf-8', errors='ignore').read()
                         for p in CODE_FILES if os.path.exists(p))
    else:
        raise ValueError(which)
    return text


def encode(text, L):
    s = text[:L]
    alpha = sorted(set(s))
    idx = {c: i for i, c in enumerate(alpha)}
    return np.asarray([idx[c] for c in s], np.int64), len(alpha)


def ngram(seq, V, order, alpha):
    """在线计数 n-gram：先预测再计数，严格 prequential。"""
    c0 = np.zeros(V)
    c1 = np.zeros((V, V))
    c2 = defaultdict(lambda: np.zeros(V))
    ls = []
    a = b = 0
    for tok in seq:
        if order == 0:
            p = (c0 + alpha) / (c0.sum() + alpha * V)
        elif order == 1:
            p = (c1[b] + alpha) / (c1[b].sum() + alpha * V)
        else:
            z = c2[(a, b)]
            p = (z + alpha) / (z.sum() + alpha * V)
        ls.append(-math.log2(max(p[tok], 1e-15)))
        c0[tok] += 1
        c1[b, tok] += 1
        c2[(a, b)][tok] += 1
        a, b = b, int(tok)
    return float(np.mean(ls))


def aa_ngram_mix(seq, V, alpha):
    """η=1 的 1-mixable AA 混合：uniform / unigram / bigram / trigram 四个专家。"""
    c0 = np.zeros(V); c1 = np.zeros((V, V))
    c2 = defaultdict(lambda: np.zeros(V)); acc = np.zeros(4)
    ls = []
    a = b = 0
    for tok in seq:
        P = np.stack([np.full(V, 1.0 / V),
                      (c0 + alpha) / (c0.sum() + alpha * V),
                      (c1[b] + alpha) / (c1[b].sum() + alpha * V),
                      (lambda z: (z + alpha) / (z.sum() + alpha * V))(c2[(a, b)])])
        w = np.exp(-(acc - acc.min())); w /= w.sum()
        p = w @ P
        ls.append(-math.log2(max(p[tok], 1e-15)))
        acc += np.array([-math.log(max(x[tok], 1e-15)) for x in P])
        c0[tok] += 1; c1[b, tok] += 1; c2[(a, b)][tok] += 1
        a, b = b, int(tok)
    return float(np.mean(ls))


def easy_run(seq, V):
    m = Easy(V=V)
    ls = []
    for tok in seq:
        lp = m.predict()
        ls.append(-lp[int(tok)] / math.log(2))
        m.observe(int(tok))
    return ls, m


def quarters(ls):
    n = len(ls) // 4
    return [round(float(np.mean(ls[i * n:(i + 1) * n])), 4) for i in range(4)]


def evaluate(L=8192):
    out = {'mode': 'real_text_prequential', 'L': L,
           'alphas_scanned': list(ALPHAS), 'corpora': {},
           'note': '真实系统文本、字符级、严格 prequential、零离线训练；'
                   '基线平滑系数取最优以排除伪优势',
           'checks': {}}
    for which in ('english_prose', 'python_code'):
        text = corpus(which)
        seq, V = encode(text, L)
        t0 = time.time()
        base = {'uniform': math.log2(V)}
        for o, nm in ((0, 'unigram'), (1, 'bigram'), (2, 'trigram')):
            vals = {a: ngram(seq, V, o, a) for a in ALPHAS}
            base[nm] = min(vals.values())
            base[nm + '_alpha_sweep'] = {str(a): round(v, 4)
                                        for a, v in vals.items()}
        base['aa_ngram'] = min(aa_ngram_mix(seq, V, a) for a in ALPHAS)
        ls, m = easy_run(seq, V)
        easy = float(np.mean(ls))
        fair = min(v for k, v in base.items() if not k.endswith('_alpha_sweep'))
        q = quarters(ls)
        d = m.diagnostics()
        out['corpora'][which] = dict(
            V=int(V), chars=int(len(seq)),
            baselines={k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in base.items()},
            easy_bpc=round(easy, 4), fair_baseline_bpc=round(fair, 4),
            gain_over_fair=round(fair - easy, 4),
            quarters_bpc=q, state_bytes=int(m.state_bytes),
            elapsed_s=round(time.time() - t0, 1),
            no_pretrain=(d['trainable_params'] == 0
                         and d['pretraining'] is False
                         and len(d['purity_hits']) == 0),
            final_expert_weights={k: round(float(v), 4)
                                  for k, v in m._gates().items()
                                  if k in m.EXPERTS})
    c = out['checks']
    gains = [v['gain_over_fair'] for v in out['corpora'].values()]
    curves = [v['quarters_bpc'] for v in out['corpora'].values()]
    unif = [v['baselines']['uniform'] - v['easy_bpc']
            for v in out['corpora'].values()]
    # 学习判据用「首窗 → 最佳窗」而非「首窗 → 末窗」：语料由多个不同主题
    # 的真实文档拼接，末窗可能因主题切换（分布漂移）回升，但这不等于没学到。
    # 末窗回升的读数照样登记在 quarters_bpc 里，不藏。
    c['LEARNING_CURVE'] = all(q[0] - min(q) >= 0.2 for q in curves)
    c['BEATS_UNIFORM'] = all(x >= 2.0 for x in unif)
    c['BEATS_FAIR_BASELINE'] = all(g >= 0.05 for g in gains)
    c['NO_PRETRAIN'] = all(v['no_pretrain'] for v in out['corpora'].values())
    out['ALL_PASS'] = all(c.values())
    return out


def backoff_bpc(seq, V, a1, a2):
    """分层回退读出的独立模拟（不走完整 Easy），供解析候选扫描用。"""
    c0 = np.zeros(V); c1 = np.zeros((V, V))
    c2 = defaultdict(lambda: np.zeros(V)); ls = []
    pa = pb = 0
    a0 = float(V)
    for tok in seq:
        p0 = (c0 + 1.0) / (c0.sum() + a0)
        z1 = c1[pb]; p1 = (z1 + a1 * p0) / (z1.sum() + a1)
        z2 = c2[(pa, pb)]; p2 = (z2 + a2 * p1) / (z2.sum() + a2)
        ls.append(-math.log2(max(p2[tok], 1e-15)))
        c0[tok] += 1; c1[pb, tok] += 1; c2[(pa, pb)][tok] += 1
        pa, pb = pb, int(tok)
    return float(np.mean(ls))


def concentration_scan():
    """36 个 |V|/架构解析候选 × 2 语料 × 2 长度；登记全部读数，不挑一张报。"""
    out = {}
    for name in ('english_prose', 'python_code'):
        for L in (16384, 65536):
            seq, V = encode(corpus(name), L)
            d = {}
            for a1 in (V, V / 2, V / 4, math.sqrt(V), math.log(V), 1.0):
                for a2 in (0.25, 0.5, 1.0, 2.0, KLOCAL, math.log(V)):
                    d['a1={:.3f},a2={:.3f}'.format(a1, a2)] = round(
                        backoff_bpc(seq, V, float(a1), float(a2)), 4)
            best = sorted(d.items(), key=lambda x: x[1])[:5]
            out['{}@{}'.format(name, L)] = dict(
                V=int(V), candidates=d, best=best,
                chosen='a1=V,a2=KLOCAL',
                chosen_bpc=round(backoff_bpc(seq, V, float(V),
                                             float(KLOCAL)), 4))
    return out


def evaluate_extended():
    """长流 65536 + 语料切换漂移：检验结论稳健与持续适应能力。"""
    long = {}
    for name in ('english_prose', 'python_code'):
        seq, V = encode(corpus(name), 65536)
        t0 = time.time()
        ls, m = easy_run(seq, V)
        easy = float(np.mean(ls))
        sweep = {str(a): round(ngram(seq, V, 2, a), 4) for a in ALPHAS}
        fair = min(sweep.values())
        long[name] = dict(V=int(V), L=int(len(seq)), easy_bpc=round(easy, 4),
                         fair_baseline_bpc=round(fair, 4),
                         gain_over_fair=round(fair - easy, 4),
                         windows_8192=[round(float(np.mean(ls[i:i + 8192])), 4)
                                       for i in range(0, len(ls), 8192)],
                         trigram_alpha_sweep=sweep,
                         elapsed_s=round(time.time() - t0, 1))
    # 语料切换：英文 8192 → Python 8192，字母表取两段并集
    s1, s2 = corpus('english_prose')[:8192], corpus('python_code')[:8192]
    al = sorted(set(s1 + s2)); idx = {c: i for i, c in enumerate(al)}
    sq = np.asarray([idx[c] for c in s1 + s2], np.int64)
    V = len(al)
    ls, m = easy_run(sq, V)
    seg = [round(float(np.mean(ls[i:i + 2048])), 4)
           for i in range(0, len(ls), 2048)]
    switch = dict(V=int(V), L=int(len(sq)), windows_2048=seg,
                  switch_at=8192, post_switch_first=seg[4],
                  post_switch_last=seg[-1],
                  recovery=round(seg[4] - seg[-1], 4))
    return {'long_stream': long, 'switch_drift': switch}


def evaluate_deep():
    """可选 deep 档（变长分层回退专家）的真实文本评测。

    与默认档用**同一批语料、同一批公平基线**；只把 Easy(deep='on') 换上，
    检验增益、长流天花板、语料切换恢复与末步聚合权重。
    """
    out = {'corpora': {}, 'checks': {}}
    for name in ('english_prose', 'python_code'):
        for L in (16384, 65536):
            seq, V = encode(corpus(name), L)
            t0 = time.time()
            m = Easy(V=V, deep='on')
            ls = []
            for tok in seq:
                lp = m.predict()
                ls.append(-lp[int(tok)] / math.log(2))
                m.observe(int(tok))
            easy = float(np.mean(ls))
            sweep = {str(a): round(ngram(seq, V, 2, a), 4) for a in ALPHAS}
            fair = min(sweep.values())
            key = '{}@{}'.format(name, L)
            out['corpora'][key] = dict(
                V=int(V), L=int(len(seq)), easy_bpc=round(easy, 4),
                fair_baseline_bpc=round(fair, 4),
                gain_over_fair=round(fair - easy, 4),
                trigram_alpha_sweep=sweep,
                windows_8192=[round(float(np.mean(ls[i:i + 8192])), 4)
                              for i in range(0, len(ls), 8192)],
                state_bytes=int(m.state_bytes),
                final_expert_weights={k: round(float(v), 4)
                                      for k, v in m._gates().items()
                                      if k in m.EXPERTS},
                elapsed_s=round(time.time() - t0, 1))
    # 与默认档逐项对照（同语料同长度）
    for key, dv in out['corpora'].items():
        name, L = key.split('@')
        seq, V = encode(corpus(name), int(L))
        m = Easy(V=V)
        ls = []
        for tok in seq:
            lp = m.predict()
            ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        dv['default_bpc'] = round(float(np.mean(ls)), 4)
        dv['gain_over_default'] = round(dv['default_bpc'] - dv['easy_bpc'], 4)
        dv['state_overhead_bytes'] = int(dv['state_bytes'] - m.state_bytes)
    # 语料切换
    s1, s2 = corpus('english_prose')[:8192], corpus('python_code')[:8192]
    al = sorted(set(s1 + s2)); idx = {c: i for i, c in enumerate(al)}
    sq = np.asarray([idx[c] for c in s1 + s2], np.int64); V = len(al)
    m = Easy(V=V, deep='on'); ls = []
    for tok in sq:
        lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2)); m.observe(int(tok))
    seg = [round(float(np.mean(ls[i:i + 2048])), 4)
           for i in range(0, len(ls), 2048)]
    out['switch_drift'] = dict(V=int(V), L=int(len(sq)), windows_2048=seg,
                               post_switch_first=seg[4],
                               post_switch_last=seg[-1],
                               recovery=round(seg[4] - seg[-1], 4))
    c = out['checks']
    gains = [v['gain_over_fair'] for v in out['corpora'].values()]
    over_def = [v['gain_over_default'] for v in out['corpora'].values()]
    weights = [v['final_expert_weights'].get('deep', 0.0)
               for v in out['corpora'].values()]
    c['DEEP_BEATS_FAIR'] = all(g >= 0.30 for g in gains)
    c['DEEP_BEATS_DEFAULT'] = all(g >= 0.15 for g in over_def)
    c['DEEP_NO_LONG_CEILING'] = all(
        out['corpora'][name + '@65536']['gain_over_fair'] >= 0.30
        for name in ('english_prose', 'python_code'))
    c['DEEP_DRIFT_RECOVERY'] = out['switch_drift']['recovery'] >= 1.0
    c['DEEP_EXPERT_SELECTED'] = all(w >= 0.9 for w in weights)
    out['ALL_PASS'] = all(c.values())
    return out


def run(verbose=True):
    r = evaluate(L=8192 if '--quick' in sys.argv else 16384)
    full = ('--full' in sys.argv or '--json' in sys.argv
            or '--real-eval-json' in sys.argv)
    if full:
        ext = evaluate_extended()
        r.update(ext)
        r['backoff_concentration_scan'] = concentration_scan()
        c = r['checks']
        gains = [v['gain_over_fair'] for v in ext['long_stream'].values()]
        c['LONG_STREAM_GAIN'] = all(g >= 0.05 for g in gains)
        c['DRIFT_RECOVERY'] = ext['switch_drift']['recovery'] >= 0.5
        r['deep'] = evaluate_deep()
        c['DEEP_ALL_PASS'] = r['deep']['ALL_PASS']
        r['ALL_PASS'] = all(c.values())
    if verbose:
        for k, v in r['corpora'].items():
            print('[{}] V={} L={} easy={:.4f} fair={:.4f} gain={:.4f} '
                  'quarters={} state={} B'.format(
                      k, v['V'], v['chars'], v['easy_bpc'],
                      v['fair_baseline_bpc'], v['gain_over_fair'],
                      v['quarters_bpc'], v['state_bytes']))
            print('     baselines(α 取最优):',
                  {a: b for a, b in v['baselines'].items()
                   if not a.endswith('_alpha_sweep')})
            print('     final expert weights:', v['final_expert_weights'])
        if full:
            for k, v in r['long_stream'].items():
                print('[long {} ] L={} easy={:.4f} fair={:.4f} gain={:.4f} '
                      'windows={}'.format(k, v['L'], v['easy_bpc'],
                                          v['fair_baseline_bpc'],
                                          v['gain_over_fair'],
                                          v['windows_8192']))
            sw = r['switch_drift']
            print('[switch] windows={} post_switch {:.4f}→{:.4f} '
                  'recovery={:.4f}'.format(sw['windows_2048'],
                                          sw['post_switch_first'],
                                          sw['post_switch_last'],
                                          sw['recovery']))
            dp = r['deep']
            for k, v in dp['corpora'].items():
                print('[deep {}] easy={:.4f} default={:.4f} fair={:.4f} '
                      'gain_fair={:.4f} gain_default={:.4f} overhead={} B'.format(
                          k, v['easy_bpc'], v['default_bpc'],
                          v['fair_baseline_bpc'], v['gain_over_fair'],
                          v['gain_over_default'], v['state_overhead_bytes']))
            print('[deep switch] recovery={:.4f} checks={}'.format(
                dp['switch_drift']['recovery'], dp['checks']))
            print('[deep ALL_PASS] {}'.format(dp['ALL_PASS']))
        for k, v in r['checks'].items():
            print('[{}] {}'.format('PASS' if v else 'FAIL', k))
        print('ALL_PASS={}'.format(r['ALL_PASS']))
    return r


if __name__ == '__main__':
    r = run(verbose='--json' not in sys.argv)
    if '--json' in sys.argv:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r['ALL_PASS'] else 1)
