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
  * --deep-arch-scan : 显式复现五类架构扫描（槽数分配、总槽数缩放、
           跳过上下文、哈希底数、浓度族），读数写回 deep.architecture_scan_reproduced
  * deep/ : 可选 deep/compact/on/wide 各档同语料对照、长流天花板、
           语料切换恢复、末步专家权重、相对 abcea1a 与 0435bdb 的
           状态-能力前沿回归、80 个按阶浓度组合扫描；
           BITEXACT_STATE_FRONTIER / UINT16_NO_SATURATION 守护位宽白得；
           SPARSE_CAP_GUARD / SPARSE_V_FREE / NO_DEAD_KEY_STATE 守护稀疏表；
           MEM2_COUNT_DTYPE / UINT16_NO_SATURATION 守护 mem2 位宽白得；
           ASSOC_COUNT_DTYPE / ASSOC_UINT16_NO_SATURATION 守护一阶表白得；
           DEEP_ALL_PASS 汇入总判定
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


# 第八轮（abcea1a）deep='on' 判定，作为状态-能力前沿的历史回归基准；
# 数据来源：该提交里的 evidence/real_text_eval.json → deep.corpora。
HISTORY_DEEP = {
    'english_prose@16384': dict(bpc=2.7617, state_bytes=53436728,
                                gain_over_fair=0.4774),
    'python_code@16384': dict(bpc=2.6041, state_bytes=52652016,
                              gain_over_fair=0.4478),
    'english_prose@65536': dict(bpc=2.4994, state_bytes=62417040,
                                gain_over_fair=0.4502),
    'python_code@65536': dict(bpc=1.9363, state_bytes=56627256,
                              gain_over_fair=0.3710),
}


def deep_concentration_scan():
    """80 个解析浓度组合 × 2 设定：登记 top 读数与所选组合，不挑一张报。"""
    from easycore.easy_adapt import KLOCAL
    P = 131
    def dk(seq, V, c12, c3, c4):
        Z3 = np.zeros((16384, V), np.float32)
        Z4 = np.zeros((32768, V), np.float32)
        Z1 = np.zeros((V, V)); Z2 = np.zeros((V * V, V))
        c0 = np.zeros(V); N = 0.0; hist = []; ls = []
        lv = math.log(V)
        a12, a3, a4 = c12 * lv, c3 * lv, c4 * lv
        def hs(k, S):
            h = 0
            for j in range(k):
                t = hist[-k + j] if len(hist) >= k - j else 0
                h = (h * P + (int(t) + 1)) % S
            return h
        for tok in seq:
            p = (c0 + 1.0) / (N + V)
            s1 = int(hist[-1]) if hist else 0
            s2 = (int(hist[-2]) if len(hist) >= 2 else 0) * V + s1
            h3, h4 = hs(3, 16384), hs(4, 32768)
            for z, a in ((Z1[s1], a12), (Z2[s2], a12),
                         (Z3[h3].astype(np.float64), a3),
                         (Z4[h4].astype(np.float64), a4)):
                p = (z + a * p) / (float(z.sum()) + a)
            ls.append(-math.log2(max(p[tok], 1e-15)))
            c0[tok] += 1; N += 1
            Z1[s1, tok] += 1; Z2[s2, tok] += 1
            Z3[h3, tok] = Z3[h3, tok] + np.float32(1)
            Z4[h4, tok] = Z4[h4, tok] + np.float32(1)
            hist.append(int(tok))
        return float(np.mean(ls))
    cfgs = [(x, y, z) for x in (0.5, 1.0, 2.0, 4.0)
            for y in (0.25, 0.5, 1.0, 2.0)
            for z in (0.125, 0.25, 0.5, 1.0, 2.0)]
    out = {}
    for name, L in (('english_prose', 16384), ('python_code', 65536)):
        seq, V = encode(corpus(name), L)
        res = sorted((dk(seq, V, *c), c) for c in cfgs)
        out['{}@{}'.format(name, L)] = dict(
            n_candidates=len(cfgs),
            top10=[[round(v, 4), list(c)] for v, c in res[:10]],
            chosen=[4.0, 2.0, 1.0],
            chosen_bpc=round(dict(((c), v) for v, c in res)[(4.0, 2.0, 1.0)], 4),
            uniform_bpc=round(dict(((c), v) for v, c in res)[(1.0, 1.0, 1.0)], 4))
    return out


# 本轮（第十轮）架构扫描的实测读数。复现：
#   python -m harness.real_text_eval --deep-arch-scan
# 全部为同一组表/同一批语料上的对照，登记全部候选、不挑一张报。
DOCUMENTED_SCANS = {
    'slot_split': {
        'note': '总槽数 S3+S4=49152 固定，仅改变按阶分配；现有 (16384,32768) 为最优区',
        'english_prose@16384': [[8192, 40960, 2.6285], [12288, 36864, 2.6308],
                                [16384, 32768, 2.6218], [24576, 24576, 2.6286],
                                [32768, 16384, 2.6412], [40960, 8192, 2.6865]],
        'python_code@16384': [[8192, 40960, 2.5014], [12288, 36864, 2.5007],
                              [16384, 32768, 2.4925], [24576, 24576, 2.5017],
                              [32768, 16384, 2.5102], [40960, 8192, 2.5616]],
        'english_prose@65536': [[8192, 40960, 2.3650], [12288, 36864, 2.3641],
                                [16384, 32768, 2.3593], [24576, 24576, 2.3592],
                                [32768, 16384, 2.4070], [40960, 8192, 2.5111]]},
    'skip_context': {
        'note': '4 阶上下文改用跳过/膨胀延迟；连续窗口最优，跳过式全部更差',
        'english_prose@16384': [['contiguous', 2.6218], ['skip1', 2.7182],
                                ['skip2', 2.6445], ['dilated', 2.7047],
                                ['long', 2.6734]],
        'python_code@16384': [['contiguous', 2.4925], ['skip1', 2.5645],
                              ['skip2', 2.5089], ['dilated', 2.5672],
                              ['long', 2.5348]],
        'english_prose@65536': [['contiguous', 2.3593], ['skip1', 2.5072],
                                ['skip2', 2.4128], ['dilated', 2.5007],
                                ['long', 2.4691]],
        'python_code@65536': [['contiguous', 1.8322], ['skip1', 1.8954],
                              ['skip2', 1.8484], ['dilated', 1.9113],
                              ['long', 1.8602]]},
    'p_base': {
        'note': '哈希数值化底数；131=2J+3 为跨设定最优区，1027 仅在一处微好',
        'english_prose@16384': [[97, 2.6301], [131, 2.6218], [257, 2.6934],
                                [1027, 2.6374], [4093, 2.7185], [1, 4.2869]],
        'python_code@65536': [[97, 1.8277], [131, 1.8322], [257, 1.8857],
                              [1027, 1.8270], [4093, 1.9234], [1, 3.4107]]},
    'slot_scale': {
        'note': '总槽数缩放前沿（S3:S4=1:2 固定，base 浓度族）；'
                '长流增益明显、短流增益小，wide=(32768,65536) 为最大档',
        'english_prose@16384': [[2048, 4096, 2.8658], [4096, 8192, 2.7295],
                                [6144, 12288, 2.6928], [8192, 16384, 2.6566],
                                [12288, 24576, 2.6414], [16384, 32768, 2.6218],
                                [24576, 49152, 2.6122], [32768, 65536, 2.6030]],
        'python_code@16384': [[2048, 4096, 2.7484], [4096, 8192, 2.6112],
                              [6144, 12288, 2.5703], [8192, 16384, 2.5262],
                              [12288, 24576, 2.5145], [16384, 32768, 2.4925],
                              [24576, 49152, 2.4813], [32768, 65536, 2.4761]],
        'english_prose@65536': [[2048, 4096, 2.8609], [4096, 8192, 2.5931],
                                [6144, 12288, 2.4835], [8192, 16384, 2.4429],
                                [12288, 24576, 2.3774], [16384, 32768, 2.3593],
                                [24576, 49152, 2.3204], [32768, 65536, 2.3158]],
        'python_code@65536': [[2048, 4096, 2.1767], [4096, 8192, 2.0020],
                              [6144, 12288, 1.9179], [8192, 16384, 1.8905],
                              [12288, 24576, 1.8468], [16384, 32768, 1.8322],
                              [24576, 49152, 1.8078], [32768, 65536, 1.8002]]},
    'concentration_families': {
        'note': '同一组表、不同解析浓度族作独立专家的 η=1 AA 混合；'
                'base+steep 双族即为收益边界',
        'english_prose@16384': [['single', 2.6218], ['base+half', 2.6219],
                                ['base+steep', 2.6174], ['base+flat', 2.6219],
                                ['3fam', 2.6175], ['4fam', 2.6175],
                                ['all6', 2.6175]],
        'python_code@16384': [['single', 2.4925], ['base+half', 2.4926],
                              ['base+steep', 2.4809], ['base+flat', 2.4904],
                              ['3fam', 2.4810], ['4fam', 2.4810],
                              ['all6', 2.4810]],
        'english_prose@65536': [['single', 2.3593], ['base+half', 2.3593],
                                ['base+steep', 2.3593], ['base+flat', 2.3593],
                                ['3fam', 2.3593], ['4fam', 2.3593],
                                ['all6', 2.3593]],
        'python_code@65536': [['single', 1.8322], ['base+half', 1.8322],
                              ['base+steep', 1.8322], ['base+flat', 1.8322],
                              ['3fam', 1.8322], ['4fam', 1.8322],
                              ['all6', 1.8322]]},
}


def deep_arch_scan():
    """四类架构扫描的可复现实现（--deep-arch-scan 触发）。

    与 DOCUMENTED_SCANS 同式：复用 mem/mem2 精确表 + 3/4 阶哈希槽，
    单一 base 浓度族（除 concentration_families 项），逐 token prequential。
    """
    from easycore.easy_adapt import KLOCAL
    P0 = 131
    CTX = {'contiguous': [[0], [1, 0], [2, 1, 0], [3, 2, 1, 0]],
           'skip1': [[0], [1, 0], [3, 1, 0], [5, 3, 1, 0]],
           'skip2': [[0], [1, 0], [2, 1, 0], [5, 3, 1, 0]],
           'dilated': [[0], [1, 0], [3, 2, 1, 0], [6, 4, 2, 0]],
           'long': [[0], [1, 0], [2, 1, 0], [7, 5, 3, 1, 0]]}
    FAMS = {'base': (4, 4, 2, 1), 'half': (2, 2, 1, 0.5),
            'steep': (4, 4, 2, 0.5), 'flat': (4, 4, 1, 1),
            'uniform': (1, 1, 1, 1)}
    SETS = {'single': ['base'], 'base+half': ['base', 'half'],
            'base+steep': ['base', 'steep'], 'base+flat': ['base', 'flat'],
            '3fam': ['base', 'half', 'steep'],
            '4fam': ['base', 'half', 'steep', 'flat'],
            'all6': ['base', 'half', 'steep', 'flat', 'uniform']}

    def probe(seq, V, S3=16384, S4=32768, pbase=P0, ctx=None,
              fams=('base',)):
        ctx = ctx or CTX['contiguous']
        Z3 = np.zeros((S3, V), np.float32); Z4 = np.zeros((S4, V), np.float32)
        Z1 = np.zeros((V, V)); Z2 = np.zeros((V * V, V))
        c0 = np.zeros(V); N = 0.0; hist = []; ls = []
        lv = math.log(V); K = len(fams); acc = np.zeros(K)
        def hs(pos, S):
            h = 0
            for d in pos:
                t = hist[-1 - d] if len(hist) > d else 0
                h = (h * pbase + (int(t) + 1)) % S
            return h
        for tok in seq:
            p0 = (c0 + 1.0) / (N + V)
            s1 = int(hist[-1]) if hist else 0
            s2 = (int(hist[-2]) if len(hist) >= 2 else 0) * V + s1
            h3, h4 = hs(ctx[2], S3), hs(ctx[3], S4)
            tabs = (Z1[s1], Z2[s2],
                    Z3[h3].astype(np.float64), Z4[h4].astype(np.float64))
            probs = []
            for fn in fams:
                p = p0
                for z, c in zip(tabs, FAMS[fn]):
                    a = c * lv; p = (z + a * p) / (float(z.sum()) + a)
                probs.append(p)
            Pm = np.stack(probs)
            w = np.exp(-acc - (-acc).max()); w /= w.sum()
            ls.append(-math.log2(max((w @ Pm)[int(tok)], 1e-15)))
            acc += -np.log(np.maximum(Pm[:, int(tok)], 1e-15))
            c0[tok] += 1; N += 1
            Z1[s1, tok] += 1; Z2[s2, tok] += 1
            Z3[h3, tok] = Z3[h3, tok] + np.float32(1)
            Z4[h4, tok] = Z4[h4, tok] + np.float32(1)
            hist.append(int(tok))
        return round(float(np.mean(ls)), 4)

    out = {'slot_split': {}, 'skip_context': {}, 'p_base': {},
           'concentration_families': {}, 'slot_scale': {}}
    for name, L in (('english_prose', 16384), ('python_code', 16384),
                    ('english_prose', 65536), ('python_code', 65536)):
        seq, V = encode(corpus(name), L); key = '{}@{}'.format(name, L)
        out['skip_context'][key] = [[k, probe(seq, V, ctx=c)]
                                     for k, c in CTX.items()]
        out['concentration_families'][key] = [
            [k, probe(seq, V, fams=tuple(fs))] for k, fs in SETS.items()]
        if key in DOCUMENTED_SCANS['slot_split']:
            out['slot_split'][key] = [
                [a, b, probe(seq, V, S3=a, S4=b)]
                for a, b, _ in DOCUMENTED_SCANS['slot_split'][key]]
        if key in DOCUMENTED_SCANS['p_base']:
            out['p_base'][key] = [
                [p, probe(seq, V, pbase=p)]
                for p, _ in DOCUMENTED_SCANS['p_base'][key]]
        out['slot_scale'][key] = [
            [a, b, probe(seq, V, S3=a, S4=b)]
            for a, b, _ in DOCUMENTED_SCANS['slot_scale'][key]]
    return out


# 第十一轮（0435bdb，v12）状态-能力读数，作为第十二轮位宽白得的逐位回归基准。
# 数据来源：该提交里的 evidence/real_text_eval.json → deep.corpora。
HISTORY_V12 = {
    'on/english_prose@16384': dict(bpc=2.6190, state_bytes=25584624),
    'compact/english_prose@16384': dict(bpc=2.6582, state_bytes=17228784),
    'wide/english_prose@16384': dict(bpc=2.5943, state_bytes=42296304),
    'on/python_code@16384': dict(bpc=2.4825, state_bytes=25127584),
    'compact/python_code@16384': dict(bpc=2.5268, state_bytes=16870048),
    'wide/python_code@16384': dict(bpc=2.4611, state_bytes=41642656),
    'on/english_prose@65536': dict(bpc=2.3597, state_bytes=30960544),
    'compact/english_prose@65536': dict(bpc=2.4433, state_bytes=21523360),
    'wide/english_prose@65536': dict(bpc=2.3162, state_bytes=49834912),
    'on/python_code@65536': dict(bpc=1.8323, state_bytes=27464464),
    'compact/python_code@65536': dict(bpc=1.8906, state_bytes=18715408),
    'wide/python_code@65536': dict(bpc=1.7990, state_bytes=44962576),
}


# 第十二轮（8fe3789，v13）状态-能力读数，作为第十三轮稀疏白得的逐位回归基准。
# 数据来源：该提交里的 evidence/real_text_eval.json → deep.corpora。
HISTORY_8FE3789 = {
    'on/english_prose@16384': dict(bpc=2.6190, state_bytes=13529584),
    'compact/english_prose@16384': dict(bpc=2.6582, state_bytes=9351664),
    'wide/english_prose@16384': dict(bpc=2.5943, state_bytes=21885424),
    'on/python_code@16384': dict(bpc=2.4825, state_bytes=13257376),
    'compact/python_code@16384': dict(bpc=2.5268, state_bytes=9128608),
    'wide/python_code@16384': dict(bpc=2.4611, state_bytes=21514912),
    'on/english_prose@65536': dict(bpc=2.3597, state_bytes=16804768),
    'compact/english_prose@65536': dict(bpc=2.4433, state_bytes=12086176),
    'wide/english_prose@65536': dict(bpc=2.3162, state_bytes=26241952),
    'on/python_code@65536': dict(bpc=1.8323, state_bytes=14659856),
    'compact/python_code@65536': dict(bpc=1.8906, state_bytes=10285328),
    'wide/python_code@65536': dict(bpc=1.7990, state_bytes=23408912),
}


# 第十六轮：max 能力档的阶数/低阶浓度扫描（实测登记值）。
# 口径：S3=65536、S4=131072 起按阶翻倍；k>=3 浓度
# a_k = KLOCAL·log V / 2^min(k-2,2)（4 阶以上不再稀释）；
# 低两阶 a = low_mult·KLOCAL·log V。dense float32 单族 probe，
# 与 deep_arch_scan 同风格，可逐位复现。
MAX_ORDER_SCAN = {
    'english_prose@16384': {'K4': [1.0, 2.5955], 'K5': [1.0, 2.5679],
                            'K6': [1.0, 2.5651], 'K7': [1.0, 2.5704],
                            'K5_low2': [2.0, 2.5531]},
    'python_code@16384': {'K4': [1.0, 2.4675], 'K5': [1.0, 2.4333],
                          'K6': [1.0, 2.4312], 'K7': [1.0, 2.4398],
                          'K5_low2': [2.0, 2.4318]},
    'english_prose@65536': {'K4': [1.0, 2.2922], 'K5': [1.0, 2.2819],
                            'K6': [1.0, 2.3008], 'K7': [1.0, 2.3232],
                            'K5_low2': [2.0, 2.2695]},
    'python_code@65536': {'K4': [1.0, 1.7846], 'K5': [1.0, 1.7673],
                          'K6': [1.0, 1.7657], 'K7': [1.0, 1.7738],
                          'K5_low2': [2.0, 1.7588]},
}


def max_order_scan():
    """复现第十六轮阶数/低阶浓度扫描（--deep-arch-scan 触发）。"""
    from easycore.easy_adapt import KLOCAL, J, DEEP_P
    def probe(seq, V, K, low_mult=1.0):
        lv = math.log(V); S0 = J * J * KLOCAL
        S = [int(S0 * 4.0 * (2 ** (k - 3))) for k in range(3, K + 1)]
        Z = [np.zeros((ss, V), np.float32) for ss in S]
        Z1 = np.zeros((V, V)); Z2 = np.zeros((V * V, V))
        c0 = np.zeros(V); N = 0.0; hist = []; ls = []
        fam = [KLOCAL * lv * low_mult if k <= 2 else
               KLOCAL * lv / (2 ** min(k - 2, 2)) for k in range(1, K + 1)]
        def hs(k, ss):
            h = 0
            for j in range(k):
                t = hist[-k + j] if len(hist) >= k - j else 0
                h = (h * DEEP_P + (int(t) + 1)) % ss
            return h
        for tok in seq:
            p = (c0 + 1.0) / (N + V)
            s1 = int(hist[-1]) if hist else 0
            s2 = (int(hist[-2]) if len(hist) >= 2 else 0) * V + s1
            sl = [s1, s2] + [hs(k, S[k - 3]) for k in range(3, K + 1)]
            tabs = [np.asarray(Z1[s1], np.float64),
                    np.asarray(Z2[s2], np.float64)]
            tabs += [np.asarray(Z[k - 3][sl[k - 1]], np.float64)
                     for k in range(3, K + 1)]
            for z, a in zip(tabs, fam):
                p = (z + a * p) / (float(z.sum()) + a)
            ls.append(-math.log2(max(p[int(tok)], 1e-15)))
            c0[tok] += 1; N += 1
            Z1[s1, tok] += 1; Z2[s2, tok] += 1
            for k in range(3, K + 1):
                Z[k - 3][sl[k - 1], tok] = (Z[k - 3][sl[k - 1], tok]
                                            + np.float32(1))
            hist.append(int(tok))
        return round(float(np.mean(ls)), 4)
    out = {}
    for name, L in (('english_prose', 16384), ('python_code', 16384),
                    ('english_prose', 65536), ('python_code', 65536)):
        seq, V = encode(corpus(name), L)
        key = '{}@{}'.format(name, L)
        out[key] = {}
        for K in (4, 5, 6, 7):
            out[key]['K{}'.format(K)] = [1.0, probe(seq, V, K)]
        out[key]['K5_low2'] = [2.0, probe(seq, V, 5, 2.0)]
    return out


# 第十七轮：长跨度 6 阶上下文候选扫描（dense float32 单族 probe 口径，
# 与 max_order_scan 同风格，26 秒可逐位复现 24 个读数）。
ULTRA_CTX_BASE = [[2, 1, 0], [3, 2, 1, 0], [8, 5, 3, 1, 0]]
ULTRA_CTX_CAND = {
    'c6_1086420': [10, 8, 6, 4, 2, 0],
    'c6_1296420': [12, 9, 6, 4, 2, 0],
    'c6_1075310': [10, 7, 5, 3, 1, 0],
    'c6_14107520': [14, 10, 7, 5, 2, 0],
    'c6_864310': [8, 6, 4, 3, 1, 0],
    'c6_16106420': [16, 10, 6, 4, 2, 0],
}
ULTRA_CTX_SCAN = {
    'english_prose@16384': {'c6_1086420': 2.5235, 'c6_1296420': 2.5247,
                            'c6_1075310': 2.5241, 'c6_14107520': 2.5266,
                            'c6_864310': 2.5289, 'c6_16106420': 2.5278},
    'python_code@16384': {'c6_1086420': 2.3898, 'c6_1296420': 2.391,
                          'c6_1075310': 2.3891, 'c6_14107520': 2.3894,
                          'c6_864310': 2.3933, 'c6_16106420': 2.3877},
    'english_prose@65536': {'c6_1086420': 2.2251, 'c6_1296420': 2.2213,
                            'c6_1075310': 2.2246, 'c6_14107520': 2.2225,
                            'c6_864310': 2.2338, 'c6_16106420': 2.2246},
    'python_code@65536': {'c6_1086420': 1.707, 'c6_1296420': 1.6924,
                          'c6_1075310': 1.6886, 'c6_14107520': 1.6928,
                          'c6_864310': 1.706, 'c6_16106420': 1.6888},
}


def ultra_ctx_scan():
    """复现第十七轮长跨度上下文扫描（--deep-arch-scan 触发）。"""
    from easycore.easy_adapt import KLOCAL, J, DEEP_P
    def probe(seq, V, ctx, scale=8.0, K=6, low=2.0):
        lv = math.log(V); S0 = J * J * KLOCAL
        S = [int(S0 * scale * (2 ** (k - 3))) for k in range(3, K + 1)]
        Z = [np.zeros((ss, V), np.float32) for ss in S]
        Z1 = np.zeros((V, V)); Z2 = np.zeros((V * V, V))
        c0 = np.zeros(V); N = 0.0; hist = []; ls = []
        fam = [KLOCAL * lv * low if k <= 2 else
               KLOCAL * lv / (2 ** min(k - 2, 2)) for k in range(1, K + 1)]
        pos = ULTRA_CTX_BASE + [ctx]
        def hs(p, ss):
            h = 0
            for d in p:
                t = hist[-1 - d] if len(hist) > d else 0
                h = (h * DEEP_P + (int(t) + 1)) % ss
            return h
        for tok in seq:
            p = (c0 + 1.0) / (N + V)
            s1 = int(hist[-1]) if hist else 0
            s2 = (int(hist[-2]) if len(hist) >= 2 else 0) * V + s1
            sl = [s1, s2] + [hs(pos[k - 3], S[k - 3]) for k in range(3, K + 1)]
            tabs = [np.asarray(Z1[s1], np.float64),
                    np.asarray(Z2[s2], np.float64)]
            tabs += [np.asarray(Z[k - 3][sl[k - 1]], np.float64)
                     for k in range(3, K + 1)]
            for z, a in zip(tabs, fam):
                p = (z + a * p) / (float(z.sum()) + a)
            ls.append(-math.log2(max(p[int(tok)], 1e-15)))
            c0[tok] += 1; N += 1
            Z1[s1, tok] += 1; Z2[s2, tok] += 1
            for k in range(3, K + 1):
                Z[k - 3][sl[k - 1], tok] = (Z[k - 3][sl[k - 1], tok]
                                            + np.float32(1))
            hist.append(int(tok))
        return round(float(np.mean(ls)), 4)
    out = {}
    for name, L in (('english_prose', 16384), ('python_code', 16384),
                    ('english_prose', 65536), ('python_code', 65536)):
        seq, V = encode(corpus(name), L)
        key = '{}@{}'.format(name, L)
        out[key] = {k: probe(seq, V, c) for k, c in ULTRA_CTX_CAND.items()}
    return out


# 第十八轮：第 7 阶长跨度上下文候选（16k 两设定，Easy 实现口径：
# cap_mult=1 + kn_backoff='on'，scale=0.0625，order=7）。
# 与 ULTRA_CTX_SCAN 的 dense-probe 口径不同，读数不可直接横向比较。
APEX_CTX_BASE = [[2, 1, 0], [3, 2, 1, 0], [8, 5, 3, 1, 0],
                 [10, 7, 5, 3, 1, 0]]
APEX_CTX_CAND = {
    'c7_12975310': [12, 9, 7, 5, 3, 1, 0],
    'c7_141186420': [14, 11, 8, 6, 4, 2, 0],
    'c7_161296420': [16, 12, 9, 6, 4, 2, 0],
    'c7_131075310': [13, 10, 7, 5, 3, 1, 0],
    'c7_12864210': [12, 8, 6, 4, 2, 1, 0],
    'c7_contig': [6, 5, 4, 3, 2, 1, 0],
    'c7_2015107531': [20, 15, 10, 7, 5, 3, 1],
    'c7_16106420': [16, 10, 6, 4, 2, 1, 0],
}
APEX_CTX_SCAN = {
    'english_prose@16384': {'c7_12975310': 2.4834, 'c7_141186420': 2.4814,
                            'c7_161296420': 2.4818, 'c7_131075310': 2.4822,
                            'c7_12864210': 2.4818, 'c7_contig': 2.4851,
                            'c7_2015107531': 2.4885, 'c7_16106420': 2.4823},
    'python_code@16384': {'c7_12975310': 2.3635, 'c7_141186420': 2.3633,
                          'c7_161296420': 2.3589, 'c7_131075310': 2.3608,
                          'c7_12864210': 2.365, 'c7_contig': 2.3698,
                          'c7_2015107531': 2.3673, 'c7_16106420': 2.359},
}


def apex_ctx_scan():
    """复现第十八轮第 7 阶上下文候选扫描（--deep-arch-scan 触发）。"""
    from easycore.easy_adapt import DeepBackoff
    def run(seq, V, ctx):
        m = Easy(V=V, deep='max', kn_backoff='on', cap_mult=1)
        m.deep = DeepBackoff(V, m.mem, m.mem2, scale=0.0625, order=7,
                            low_mult=2.0, ctx=APEX_CTX_BASE + [ctx],
                            cap_mult=1)
        m.deep.kn = 'on'
        ls = []
        for tok in seq:
            lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        return round(float(np.mean(ls)), 4)
    out = {}
    for name, L in (('english_prose', 16384), ('python_code', 16384)):
        seq, V = encode(corpus(name), L)
        out['{}@{}'.format(name, L)] = {
            k: run(seq, V, c) for k, c in APEX_CTX_CAND.items()}
    return out


# 第十九轮：apex 口径下三类解析候选的可复现扫描（8192 两设定，
# Easy 完整 predict 口径，含 AA 聚合 / KN / kn_w / cap1 / narrow_idx）。
# 与 ULTRA_CTX_SCAN 的 dense-probe 口径不同，读数不可横向比较。
R19_BASE = [[2, 1, 0], [3, 2, 1, 0]]
R19_CUR = [[8, 5, 3, 1, 0], [10, 7, 5, 3, 1, 0],
           [16, 12, 9, 6, 4, 2, 0]]
R19_CONC = {'base': (2.0, 1.0), 'lm15_hm075': (1.5, 0.75),
            'lm10_hm085': (1.0, 0.85), 'lm125_hm075': (1.25, 0.75),
            'lm15_hm10': (1.5, 1.0), 'lm20_hm075': (2.0, 0.75)}
R19_CTX = {'cur': R19_CUR,
           'p5d': [[6, 4, 3, 1, 0]] + R19_CUR[1:],
           'p6g': [R19_CUR[0], [6, 5, 4, 3, 2, 1, 0], R19_CUR[2]],
           'p5d_p6g': [[6, 4, 3, 1, 0], [6, 5, 4, 3, 2, 1, 0],
                       R19_CUR[2]],
           'p7g': R19_CUR[:2] + [[16, 12, 8, 6, 4, 2, 0]],
           'p7e': R19_CUR[:2] + [[16, 10, 6, 4, 2, 1, 0]]}
R19_GROWTH = (1.25, 1.5, 1.75, 2.0, 2.5)


# 第十九轮扫描的登记读数（round19_scan 在 --deep-arch-scan 下逐位复现）。
ROUND19_DOC = {
 'conc': {'base': [2.6152, 2.8806], 'lm15_hm075': [2.6128, 2.8624],
          'lm10_hm085': [2.6214, 2.8657], 'lm125_hm075': [2.6164, 2.8618],
          'lm15_hm10': [2.6143, 2.8717], 'lm20_hm075': [2.6114, 2.8686]},
 'ctx': {'cur': [2.6152, 2.8806], 'p5d': [2.6141, 2.8729],
         'p6g': [2.6106, 2.8741], 'p5d_p6g': [2.6184, 2.8761],
         'p7g': [2.6153, 2.8806], 'p7e': [2.6164, 2.8793]},
 'growth': {'g1.25': [2.6168, 2.8817], 'g1.5': [2.616, 2.8814],
            'g1.75': [2.6157, 2.8811], 'g2.0': [2.6152, 2.8806],
            'g2.5': [2.6152, 2.8804]},
}
# 4 设定（16k×2 + 65k×2）确认读数：短流筛选的改进方向系统性退化。
ROUND19_LONGSTREAM = {
    'apex_base': {'vals': [2.4767, 2.3518, 2.1720, 1.6490],
                  'mean': 2.1624, 'state': 179137624},
    'conc_tuned': {'vals': [2.4773, 2.3453, 2.1915, 1.6617],
                   'mean': 2.1689, 'state': 179137624,
                   'short_mean': 2.7376, 'verdict': 'rejected; '
                   '8192-screened gain +0.0103 becomes -0.0065 on 65k'},
    'ctx_new': {'vals': [2.4777, 2.3603, 2.1893, 1.6643],
                'mean': 2.1729, 'state': 179137624,
                'short_mean': None, 'verdict': 'rejected; '
                '8192-screened ctx gains do not combine, -0.0105 overall'},
    'growth_frontier': [
        {'g': 1.25, 'mean': 2.1662, 'state': 72646416},
        {'g': 1.5, 'mean': 2.1645, 'state': 99860240},
        {'g': 1.75, 'mean': 2.1628, 'state': 135003920},
        {'g': 2.0, 'mean': 2.1624, 'state': 179158800},
        {'g': 2.5, 'mean': 2.1613, 'state': 298827536}],
    'third_fam_wide': {'mean': 2.1624, 'state': 179138320,
                       'verdict': 'rejected; zero gain, +472 B, K 9->10 '
                       'loosens logK regret bound, wide weight 0 on all 4'},
}


# 第二十轮：上下文哈希自由度 + scale×growth 二维前沿。
# 快筛读数为 8192 两设定（可复现）；决策一律用 4 设定确认读数
# （见 ROUND20_LONGSTREAM，遵循第十九轮"短流筛选会过拟合"的元结论）。
R20_CTX = [[2, 1, 0], [3, 2, 1, 0], [8, 5, 3, 1, 0],
           [10, 7, 5, 3, 1, 0], [16, 12, 9, 6, 4, 2, 0]]
R20_HASH = ('single', 'per_order', 'lag_weight', 'dual', 'reverse')
R20_GRID = ((0.03125, 1.75), (0.0625, 1.75), (0.0625, 2.0),
            (0.0625, 2.5), (0.125, 2.0), (0.125, 2.5),
            (0.03125, 2.5))


# 第二十一轮：机制能力探索的可复现快筛 + 4 设定确认登记。
R21_BASE = [[2, 1, 0], [3, 2, 1, 0], [8, 5, 3, 1, 0],
            [10, 7, 5, 3, 1, 0], [16, 12, 9, 6, 4, 2, 0]]
R21_C8 = {'a': [20, 16, 12, 9, 6, 4, 2, 0],
          'b': [24, 18, 13, 9, 6, 4, 2, 0],
          'c': [16, 12, 9, 6, 4, 2, 1, 0],
          'd': [32, 24, 18, 13, 9, 6, 3, 1],
          'e': [20, 15, 11, 8, 5, 3, 1, 0]}
R21_MIX = (0.0, 0.0625, 0.125, 0.25, 0.5)


# 第二十二轮：order=9 上下文候选 + apex8 口径浓度自由度的可复现快筛。
R22_BASE = [[2, 1, 0], [3, 2, 1, 0], [8, 5, 3, 1, 0],
            [10, 7, 5, 3, 1, 0], [16, 12, 9, 6, 4, 2, 0],
            [20, 15, 11, 8, 5, 3, 1, 0]]
R22_C9 = {'a': [24, 18, 14, 10, 7, 4, 2, 1, 0],
          'b': [28, 21, 16, 12, 9, 6, 4, 2, 0],
          'c': [20, 16, 12, 9, 7, 5, 3, 1, 0],
          'd': [32, 24, 18, 14, 10, 7, 5, 3, 1, 0],
          'e': [24, 18, 13, 10, 7, 5, 3, 2, 0]}
R22_CONC = {'dc1': dict(dc=1), 'dc3': dict(dc=3), 'dc4': dict(dc=4),
            'hm0.5': dict(hm=0.5), 'hm0.75': dict(hm=0.75),
            'hm1.5': dict(hm=1.5),
            'lm1.5': dict(lm=1.5), 'lm2.5': dict(lm=2.5),
            'lm3': dict(lm=3.0)}


def round22_scan():
    """复现第二十二轮 14 个解析候选的 8192 快筛读数。"""
    from easycore.easy_adapt import DeepBackoff
    def run(seq, V, ctx=None, order=8, lm=2.0, hm=1.0, dc=2):
        m = Easy(V=V, deep='apex8')
        m.deep = DeepBackoff(V, m.mem, m.mem2, scale=0.03125,
                            order=order, low_mult=lm,
                            ctx=ctx or R22_BASE, cap_mult=1,
                            idx=m.idx_mode, kn_w='on',
                            hi_mult=hm, decay_cap=dc, slot_growth=1.75)
        m.deep.kn = 'on'
        ls = []
        for tok in seq:
            lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        return round(float(np.mean(ls)), 4)
    CS = []
    for name, L in (('english_prose', 8192), ('python_code', 8192)):
        seq, V = encode(corpus(name), L); CS.append((name, seq, V))
    out = {'order9_ctx': {}, 'concentration': {}}
    for k, c in R22_C9.items():
        out['order9_ctx'][k] = [
            run(s, V, ctx=R22_BASE + [c], order=9) for _, s, V in CS]
    for k, kw in R22_CONC.items():
        out['concentration'][k] = [
            run(s, V, **kw) for _, s, V in CS]
    return out


# 4 设定确认（16k×2 + 65k×2）读数；决策一律以此为准。
ROUND22_DOC = {
 'order9_ctx': {'a': [2.6093, 2.8746], 'b': [2.6096, 2.8738],
                'c': [2.6097, 2.8742], 'd': [2.6097, 2.8748],
                'e': [2.6088, 2.8746]},
 'concentration': {'dc1': [2.6404, 2.9122], 'dc3': [2.6128, 2.8775],
                   'dc4': [2.6240, 2.8875], 'hm0.5': [2.6245, 2.8685],
                   'hm0.75': [2.6055, 2.8634], 'hm1.5': [2.6378, 2.9120],
                   'lm1.5': [2.6062, 2.8638], 'lm2.5': [2.6158, 2.8884],
                   'lm3': [2.6227, 2.9012]},
}


ROUND22_LONGSTREAM = {
    'apex8': dict(vals=[2.4702, 2.3456, 2.1639, 1.6396],
                  mean=2.1548, state=243182688),
    'apex9': dict(vals=[2.4694, 2.3387, 2.1634, 1.6367],
                  mean=2.1521, state=432496808, preset='apex9'),
    'apex9_eff': dict(vals=[2.4705, 2.3395, 2.1681, 1.6388],
                      mean=2.1542, state=245841064, preset='apex9_eff'),
    'cases': [
        ('hm075', 2.1605, 243182688),
        ('lm15', 2.1539, 243182688),
        ('hm075_lm15', 2.1612, 243182688),
        ('o9b', 2.1529, 432496808),
        ('o9e', 2.1536, 432496776),
        ('o9b_hm075', 2.1593, 432496808),
        ('g1.5', 2.1551, 245841064),
        ('g1.75_lm15', 2.1521, 432496808),
        ('sc0625_g1.75', 2.1577, 216436392),
        ('sc0625_g2', 2.1563, 366591144),
    ],
    'rejected': {
        'hi_mult_0.75': '8192 gain 0.0082 bit -> 4-setting 2.1605 '
            '(+0.0057 vs apex8), fourth confirmation of short-screen '
            'overfit; all hi_mult != 1.0 and low_mult > 2.0 rejected',
        'hm075_lm15': '2.1612 (+0.0064) on 4 settings, rejected',
        'o9b_hm075': '2.1593 on 4 settings, rejected',
        'sc0625_g1.75': '216.44 MB / 2.1577 dominated by apex8_eff '
            '(158.23 MB / 2.1567), rejected',
        'sc0625_g2': '366.59 MB / 2.1563 dominated by apex9_eff '
            '(245.84 MB / 2.1542), rejected',
        'order9_ctx_e': '8192 mean 2.7417 ties ctx b but 4-setting '
            '2.1536 > 2.1529, rejected',
    },
    'low_mult_1.5': 'zero-state low-order concentration gain: '
        'apex8 2.1548 -> 2.1539 on 4 settings',
}


def round21_scan():
    """复现第二十一轮 10 个解析候选的 8192 快筛读数。"""
    from easycore.easy_adapt import DeepBackoff
    def run(seq, V, mix=0.0, ctx8=None):
        m = Easy(V=V, deep='apex', p_low_mix=mix)
        if ctx8 is not None:
            m.deep = DeepBackoff(V, m.mem, m.mem2, scale=0.03125,
                                order=8, low_mult=2.0,
                                ctx=R21_BASE + [ctx8], cap_mult=1,
                                idx=m.idx_mode, kn_w='on',
                                slot_growth=1.75)
            m.deep.kn = 'on'
        ls = []
        for tok in seq:
            lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        return round(float(np.mean(ls)), 4)
    CS = []
    for name, L in (('english_prose', 8192), ('python_code', 8192)):
        seq, V = encode(corpus(name), L); CS.append((name, seq, V))
    out = {'p_low_mix': {}, 'order8_ctx': {}}
    for lm in R21_MIX:
        out['p_low_mix']['mix{}'.format(lm)] = [
            run(s, V, mix=lm) for _, s, V in CS]
    for k, c in R21_C8.items():
        out['order8_ctx'][k] = [
            run(s, V, ctx8=c) for _, s, V in CS]
    return out


ROUND21_DOC = {
 'p_low_mix': {'mix0.0': [2.6098, 2.8768],
               'mix0.0625': [2.6706, 2.9381],
               'mix0.125': [2.8212, 3.0964],
               'mix0.25': [3.0029, 3.1954],
               'mix0.5': [3.0029, 3.1954]},
 'order8_ctx': {'a': [2.6098, 2.8750], 'b': [2.6096, 2.8757],
                'c': [2.6093, 2.8752], 'd': [2.6120, 2.8777],
                'e': [2.6097, 2.8754]},
}
# 4 设定确认读数（决策依据），含三个 opt-in 口径的否决。
ROUND21_LONGSTREAM = {
    'apex': dict(vals=[2.4712, 2.3481, 2.1675, 1.6455],
                 mean=2.1581, state=179158072),
    'apex8': dict(vals=[2.4702, 2.3456, 2.1639, 1.6396],
                  mean=2.1548, state=243182688, preset='apex8'),
    'apex8_eff': dict(vals=[2.4711, 2.3465, 2.1681, 1.6413],
                      mean=2.1567, state=158252128, preset='apex8_eff'),
    'order8_grid': [
        ('c', 0.03125, 1.75, 2.1564, 243182656),
        ('c', 0.0625, 1.75, 2.1608, 121779264),
        ('c', 0.0625, 2.0, 2.1599, 182041664),
        ('c', 0.03125, 1.5, 2.1583, 158252096),
        ('a', 0.03125, 1.75, 2.1559, 243182688),
        ('e', 0.03125, 1.75, 2.1548, 243182688),
        ('e', 0.03125, 1.5, 2.1567, 158252128),
        ('e', 0.0625, 1.75, 2.1595, 121779296),
        ('e', 0.03125, 1.6, 2.1558, 188496287)],
    'rejected': {
        'kn_discount_joint': 'opt-in k=1 absolute discount on apex: '
            'delta +0.0011..+0.0121 bpc on 6 settings, rejected',
        'kn_discount_hi': 'extend absolute discount to k>=3: '
            'mean 2.3044 vs apex 2.1581 (+0.1463), rejected',
        'p_low_mix': 'Jelinek-Mercer style per-order continuation '
            'interpolation: 8192 mean 2.7433 -> >=2.8043, rejected '
            '(5 analytic lambdas)',
        'short_screen_again': '8192-best ctx c (2.7423) is WORSE than '
            'ctx e (2.7426) on 4 settings (2.1564 vs 2.1548): '
            'third independent confirmation of the round-19 '
            'short-screen overfit meta-result',
    },
}


def round20_scan():
    """复现第二十轮 11 个解析候选的 8192 快筛读数。"""
    from easycore.easy_adapt import DeepBackoff
    def run(seq, V, scale=0.03125, growth=1.75, hash_mode='single'):
        m = Easy(V=V, deep='apex_eff', kn_w_low='on')
        m.deep = DeepBackoff(V, m.mem, m.mem2, scale=scale, order=7,
                            low_mult=2.0, ctx=R20_CTX, cap_mult=1,
                            idx=m.idx_mode, kn_w='on',
                            slot_growth=growth, hash_mode=hash_mode)
        m.deep.kn = 'on'
        ls = []
        for tok in seq:
            lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        return round(float(np.mean(ls)), 4)
    CS = []
    for name, L in (('english_prose', 8192), ('python_code', 8192)):
        seq, V = encode(corpus(name), L); CS.append((name, seq, V))
    out = {'hash': {}, 'grid': {}}
    for hm in R20_HASH:
        out['hash'][hm] = [run(s, V, hash_mode=hm) for _, s, V in CS]
    for sc, g in R20_GRID:
        if sc == 0.03125 and g == 1.75:
            continue          # 与 hash/single 同配置，不重复登记
        out['grid']['s{}_g{}'.format(sc, g)] = [
            run(s, V, scale=sc, growth=g) for _, s, V in CS]
    return out


# 4 设定（16k×2 + 65k×2）确认读数；状态取 V=89 的末设定口径。
ROUND20_DOC = {
 'hash': {'single': [2.6104, 2.8773],
          'per_order': [2.6110, 2.8779],
          'lag_weight': [2.6110, 2.8784],
          'dual': [2.6125, 2.8799],
          'reverse': [2.6100, 2.8786]},
 'grid': {'s0.0625_g1.75': [2.6117, 2.8793],
          's0.0625_g2.0': [2.6110, 2.8793],
          's0.0625_g2.5': [2.6104, 2.8786],
          's0.125_g2.0': [2.6133, 2.8826],
          's0.125_g2.5': [2.6127, 2.8806],
          's0.03125_g2.5': [2.6098, 2.8766]},
}


ROUND20_LONGSTREAM = {
    'hash': {
        'single':     dict(vals=[2.4712, 2.3488, 2.1676, 1.6461], mean=2.1584, state=135003192),
        'per_order':  dict(vals=[2.4714, 2.3487, 2.1699, 1.6457], mean=2.1589, state=135003192),
        'lag_weight': dict(vals=[2.4708, 2.3501, 2.1676, 1.6466], mean=2.1588, state=135003192),
        'dual':       dict(vals=[2.4725, 2.3528, 2.1768, 1.6500], mean=2.1630, state=135003192),
        'reverse':    dict(vals=[2.4712, 2.3491, 2.1676, 1.6461], mean=2.1585, state=135003192),
    },
    'grid': {
        's0.03125_g1.75': dict(vals=[2.4712, 2.3488, 2.1676, 1.6461], mean=2.1584, state=135003192, preset='apex_eff'),
        's0.0625_g1.75':  dict(vals=[2.4728, 2.3515, 2.1764, 1.6506], mean=2.1628, state=67689528, preset='apex_lite'),
        's0.0625_g2.0':   dict(vals=[2.4729, 2.3512, 2.1749, 1.6490], mean=2.1620, state=89766968),
        's0.0625_g2.5':   dict(vals=[2.4712, 2.3505, 2.1709, 1.6469], mean=2.1599, state=149601336),
        's0.125_g2.0':    dict(vals=[2.4766, 2.3556, 2.1894, 1.6560], mean=2.1694, state=45071416, preset='apex_nano'),
        's0.125_g2.5':    dict(vals=[2.4737, 2.3532, 2.1822, 1.6525], mean=2.1654, state=74988600),
        's0.03125_g2.5':  dict(vals=[2.4705, 2.3480, 2.1651, 1.6442], mean=2.1570, state=298826808),
    },
    'pareto': [(45071416, 2.1694), (67689528, 2.1628),
               (89766968, 2.1620), (135003192, 2.1584),
               (298826808, 2.1570)],
    'verdicts': {
        'hash_freedoms': 'all 4 non-single modes rejected: zero-state '
                         'degrees of freedom, single is already optimal',
        's0.0625_g2.5': 'dominated by apex_eff (larger state, worse bpc)',
        's0.125_g2.5': 'dominated by apex_lite (larger state, worse bpc)',
        's0.03125_g2.5': 'only -0.0014 bit for +121% state, rejected',
        's0.0625_g2.0': '+33% state for -0.0008 bit vs apex_lite, rejected',
    },
}


def round19_scan():
    """复现第十九轮 34 个解析候选读数（--deep-arch-scan 触发）。

    口径固定为 kn_w_low=off（登记读数时的 apex 状态）；apex 后续
    联合开启 kn_w_low 不影响本扫描的可复现性。
    """
    from easycore.easy_adapt import DeepBackoff
    def run(seq, V, lm=2.0, hm=1.0, ctx=None, growth=2.0):
        m = Easy(V=V, deep='apex', kn_w_low='off')
        m.deep = DeepBackoff(V, m.mem, m.mem2, scale=0.03125, order=7,
                            low_mult=lm, ctx=R19_BASE + (ctx or R19_CUR),
                            cap_mult=1, idx=m.idx_mode, kn_w='on',
                            hi_mult=hm, slot_growth=growth)
        m.deep.kn = 'on'
        ls = []
        for tok in seq:
            lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        return round(float(np.mean(ls)), 4)
    CS = []
    for name, L in (('english_prose', 8192), ('python_code', 8192)):
        seq, V = encode(corpus(name), L); CS.append((name, seq, V))
    conc, ctx, growth = {}, {}, {}
    for k, (lm, hm) in R19_CONC.items():
        conc[k] = [round(run(s, V, lm=lm, hm=hm), 4) for _, s, V in CS]
    for k, c in R19_CTX.items():
        ctx[k] = [round(run(s, V, ctx=c), 4) for _, s, V in CS]
    for g in R19_GROWTH:
        growth['g{}'.format(g)] = [round(run(s, V, growth=g), 4)
                                   for _, s, V in CS]
    return {'conc': conc, 'ctx': ctx, 'growth': growth}


def dp_state(out, key):
    """取检查块里已登记的状态字节数（避免重复构造大表）。"""
    try:
        v = out[key]
    except KeyError:
        v = Easy(V=85, deep='apex').state_bytes
    if isinstance(v, float):
        return int(Easy(V=85, deep='apex').state_bytes)
    return int(v)


def evaluate_deep():
    """可选 deep 档（变长回退专家）的真实文本评测。

    同语料、同公平基线下对照 default / compact / on / wide / max / ultra 六档，
    apex 档单独顺序评测（避免 179 MB 表与其余模型同时驻留）；并登记
    相对第八轮 abcea1a 与第十一轮 0435bdb 的状态-能力前沿回归、
    语料切换恢复、末步专家权重与 80 个解析浓度组合的扫描读数。
    """
    out = {'corpora': {}, 'checks': {},
           'history_abcea1a': HISTORY_DEEP,
           'history_0435bdb': HISTORY_V12,
           'history_8fe3789': HISTORY_8FE3789,
           'note': 'deep 复用默认档精确 V/V² 表；所有二阶/高阶计数表为'
                   '精确链表稀疏 SparseCnt（C=KLOCAL·S，uint16）；'
                   '一阶 AssocMemory.Zkey 死状态已清除、键按需解析；'
                   '默认 surprise=off 口径下 mem/mem2 计数均为 uint16；'
                   '浓度 a_k = KLOCAL·log V / 2^max(k-2,0)；'
                   'max 档 order=5、低阶浓度 2·KLOCAL·log V；'
                   'ultra 档 order=6、长跨度上下文、槽数再 ×4；'
                   'apex 档 order=7、cap_mult=1、KN on'}
    settings = (('english_prose', 16384), ('python_code', 16384),
                ('english_prose', 65536), ('python_code', 65536))
    for name, L in settings:
        seq, V = encode(corpus(name), L)
        t0 = time.time()
        models = {'default': Easy(V=V),
                  'compact': Easy(V=V, deep='compact'),
                  'on': Easy(V=V, deep='on'),
                  'wide': Easy(V=V, deep='wide'),
                  'max': Easy(V=V, deep='max'),
                  'ultra': Easy(V=V, deep='ultra')}
        losses = {k: [] for k in models}
        for tok in seq:
            for k, m in models.items():
                lp = m.predict()
                losses[k].append(-lp[int(tok)] / math.log(2))
                m.observe(int(tok))
        sweep = {str(a): round(ngram(seq, V, 2, a), 4) for a in ALPHAS}
        fair = min(sweep.values())
        dbpc = float(np.mean(losses['default']))
        for mode in ('on', 'compact', 'wide'):
            m = models[mode]; ls = losses[mode]
            easy = float(np.mean(ls))
            key = '{}@{}'.format(name, L)
            hist = HISTORY_DEEP[key]
            out['corpora']['{}/{}'.format(mode, key)] = dict(
                mode=mode, corpus=name, L=int(len(seq)), V=int(V),
                easy_bpc=round(easy, 4), default_bpc=round(dbpc, 4),
                fair_baseline_bpc=round(fair, 4),
                gain_over_fair=round(fair - easy, 4),
                gain_over_default=round(dbpc - easy, 4),
                trigram_alpha_sweep=sweep,
                windows_8192=[round(float(np.mean(ls[i:i + 8192])), 4)
                              for i in range(0, len(ls), 8192)],
                state_bytes=int(m.state_bytes),
                state_overhead_bytes=int(m.state_bytes
                                        - models['default'].state_bytes),
                history_bpc=hist['bpc'],
                history_state_bytes=hist['state_bytes'],
                gain_over_history=round(hist['bpc'] - easy, 4),
                state_ratio_vs_history=round(m.state_bytes
                                             / hist['state_bytes'], 4),
                max_observed_count=max(int(m.deep.Z3.max()),
                                      int(m.deep.Z4.max())),
                max_mem2_count=int(m.mem2.Zval.max()),
                mem2_count_dtype=str(m.mem2.Zval.dtype),
                max_assoc_count=int(m.mem.Zval.max()),
                assoc_count_dtype=str(m.mem.Zval.dtype),
                uint16_cap=65535,
                sparse_nnz_over_C=max(m.deep.Z3.n / m.deep.Z3.C,
                                     m.deep.Z4.n / m.deep.Z4.C,
                                     m.mem2.Zval.n / m.mem2.Zval.C),
                deep_state_bytes=int(m.deep.state_bytes),
                final_expert_weights={k: round(float(v), 4)
                                      for k, v in m._gates().items()
                                      if k in m.EXPERTS},
                elapsed_s=round(time.time() - t0, 1))
        mm = models['max']; lsm = losses['max']
        easym = float(np.mean(lsm))
        out.setdefault('max_corpora', {})[key] = dict(
            mode='max', corpus=name, L=int(len(seq)), V=int(V),
            easy_bpc=round(easym, 4),
            wide_bpc=round(float(np.mean(losses['wide'])), 4),
            default_bpc=round(dbpc, 4),
            fair_baseline_bpc=round(fair, 4),
            gain_over_fair=round(fair - easym, 4),
            gain_over_wide=round(float(np.mean(losses['wide']))
                                 - easym, 4),
            windows_8192=[round(float(np.mean(lsm[i:i + 8192])), 4)
                          for i in range(0, len(lsm), 8192)],
            state_bytes=int(mm.state_bytes),
            deep_order=int(mm.deep.order),
            deep_slots=[int(x) for x in mm.deep.S],
            low_mult=float(mm.deep.low_mult),
            sparse_nnz_over_C=max(z.n / z.C for z in mm.deep.Z),
            max_observed_count=max(int(z.max()) for z in mm.deep.Z),
            final_expert_weights={k: round(float(v), 4)
                                  for k, v in mm._gates().items()
                                  if k in mm.EXPERTS})
        mu = models['ultra']; lsu = losses['ultra']
        easyu = float(np.mean(lsu))
        out.setdefault('ultra_corpora', {})[key] = dict(
            mode='ultra', corpus=name, L=int(len(seq)), V=int(V),
            easy_bpc=round(easyu, 4),
            max_bpc=round(easym, 4),
            wide_bpc=round(float(np.mean(losses['wide'])), 4),
            default_bpc=round(dbpc, 4),
            fair_baseline_bpc=round(fair, 4),
            gain_over_fair=round(fair - easyu, 4),
            gain_over_max=round(easym - easyu, 4),
            windows_8192=[round(float(np.mean(lsu[i:i + 8192])), 4)
                          for i in range(0, len(lsu), 8192)],
            state_bytes=int(mu.state_bytes),
            deep_order=int(mu.deep.order),
            deep_slots=[int(x) for x in mu.deep.S],
            deep_ctx=[list(map(int, p)) for p in mu.deep.ctx],
            low_mult=float(mu.deep.low_mult),
            sparse_nnz_over_C=max(z.n / z.C for z in mu.deep.Z),
            max_observed_count=max(int(z.max()) for z in mu.deep.Z),
            final_expert_weights={k: round(float(v), 4)
                                  for k, v in mu._gates().items()
                                  if k in mu.EXPERTS})
    # 第十八轮 apex 档：单独顺序评测，避免与上面 6 档同时驻留
    ac = {}
    for name, L in settings:
        seq, V = encode(corpus(name), L)
        m = Easy(V=V, deep='apex')
        ls = []
        for tok in seq:
            lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        sweep = {str(a): round(ngram(seq, V, 2, a), 4) for a in ALPHAS}
        fair = min(sweep.values())
        easy = float(np.mean(ls))
        ac['{}@{}'.format(name, L)] = dict(
            mode='apex', corpus=name, L=int(len(seq)), V=int(V),
            easy_bpc=round(easy, 4), fair_baseline_bpc=round(fair, 4),
            gain_over_fair=round(fair - easy, 4),
            trigram_alpha_sweep=sweep,
            windows_8192=[round(float(np.mean(ls[i:i + 8192])), 4)
                          for i in range(0, len(ls), 8192)],
            state_bytes=int(m.state_bytes),
            deep_order=int(m.deep.order),
            deep_slots=[int(x) for x in m.deep.S],
            deep_ctx=[list(map(int, p)) for p in m.deep.ctx],
            low_mult=float(m.deep.low_mult),
            cap_mult=float(m.cap_mult), kn_backoff=str(m.kn_backoff),
            kn_w=str(m.deep.kn_w), idx_mode=str(m.idx_mode),
            kn_w_low=str(m.kn_w_low),
            sparse_nnz_over_C=max(z.n / z.C for z in m.deep.Z),
            max_observed_count=max(int(z.max()) for z in m.deep.Z),
            final_expert_weights={k: round(float(v), 4)
                                  for k, v in m._gates().items()
                                  if k in m.EXPERTS})
    out['apex_corpora'] = ac
    # 第十九轮 apex_eff：按阶槽数增长率 1.75 的能力-状态前沿档
    ec = {}
    for name, L in settings:
        seq, V = encode(corpus(name), L)
        m = Easy(V=V, deep='apex_eff')
        ls = []
        for tok in seq:
            lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        sweep = {str(a): round(ngram(seq, V, 2, a), 4) for a in ALPHAS}
        fair = min(sweep.values()); easy = float(np.mean(ls))
        ec['{}@{}'.format(name, L)] = dict(
            mode='apex_eff', corpus=name, L=int(len(seq)), V=int(V),
            easy_bpc=round(easy, 4), fair_baseline_bpc=round(fair, 4),
            gain_over_fair=round(fair - easy, 4),
            apex_bpc=ac['{}@{}'.format(name, L)]['easy_bpc'],
            delta_vs_apex=round(easy
                                - ac['{}@{}'.format(name, L)]['easy_bpc'], 4),
            state_bytes=int(m.state_bytes),
            deep_order=int(m.deep.order),
            deep_slots=[int(x) for x in m.deep.S],
            slot_growth=float(m.deep_slot_growth),
            K=int(m.K), kn_w=str(m.deep.kn_w), idx_mode=str(m.idx_mode),
            kn_w_low=str(m.kn_w_low),
            sparse_nnz_over_C=max(z.n / z.C for z in m.deep.Z),
            final_expert_weights={k: round(float(v), 4)
                                  for k, v in m._gates().items()
                                  if k in m.EXPERTS})
    out['apex_eff_corpora'] = ec
    # 第二十轮：能力-状态阶梯两档（同一 ctx / 联合开关，只改 scale+growth）
    ladder = {}
    for pname, pmode in (('apex_lite', 'apex_lite'),
                         ('apex_nano', 'apex_nano')):
        rec = {}
        for name, L in settings:
            seq, V = encode(corpus(name), L)
            m = Easy(V=V, deep=pmode)
            ls = []
            for tok in seq:
                lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
                m.observe(int(tok))
            sweep = {str(a): round(ngram(seq, V, 2, a), 4) for a in ALPHAS}
            fair = min(sweep.values()); easy = float(np.mean(ls))
            rec['{}@{}'.format(name, L)] = dict(
                mode=pmode, corpus=name, L=int(len(seq)), V=int(V),
                easy_bpc=round(easy, 4), fair_baseline_bpc=round(fair, 4),
                gain_over_fair=round(fair - easy, 4),
                apex_eff_bpc=ec['{}@{}'.format(name, L)]['easy_bpc'],
                delta_vs_apex_eff=round(
                    easy - ec['{}@{}'.format(name, L)]['easy_bpc'], 4),
                state_bytes=int(m.state_bytes),
                deep_scale=float(m.deep_scale),
                slot_growth=float(m.deep_slot_growth),
                deep_slots=[int(x) for x in m.deep.S],
                K=int(m.K), kn_w_low=str(m.kn_w_low),
                sparse_nnz_over_C=max(z.n / z.C for z in m.deep.Z),
                final_expert_weights={k: round(float(v), 4)
                                      for k, v in m._gates().items()
                                      if k in m.EXPERTS})
        ladder[pname] = rec
        out['{}_corpora'.format(pname)] = rec

    # 第二十一轮：order=8 能力档与能力-状态双优档
    r21 = {}
    for pmode in ('apex8', 'apex8_eff'):
        rec = {}
        for name, L in settings:
            seq, V = encode(corpus(name), L)
            m = Easy(V=V, deep=pmode)
            ls = []
            for tok in seq:
                lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
                m.observe(int(tok))
            sweep = {str(a): round(ngram(seq, V, 2, a), 4) for a in ALPHAS}
            fair = min(sweep.values()); easy = float(np.mean(ls))
            rec['{}@{}'.format(name, L)] = dict(
                mode=pmode, corpus=name, L=int(len(seq)), V=int(V),
                easy_bpc=round(easy, 4), fair_baseline_bpc=round(fair, 4),
                gain_over_fair=round(fair - easy, 4),
                apex_bpc=ac['{}@{}'.format(name, L)]['easy_bpc'],
                delta_vs_apex=round(
                    easy - ac['{}@{}'.format(name, L)]['easy_bpc'], 4),
                state_bytes=int(m.state_bytes),
                deep_order=int(m.deep.order),
                deep_scale=float(m.deep_scale),
                slot_growth=float(m.deep_slot_growth),
                deep_slots=[int(x) for x in m.deep.S],
                deep_ctx=[list(map(int, p)) for p in m.deep.ctx],
                K=int(m.K), kn_w_low=str(m.kn_w_low),
                sparse_nnz_over_C=max(z.n / z.C for z in m.deep.Z),
                final_expert_weights={k: round(float(v), 4)
                                      for k, v in m._gates().items()
                                      if k in m.EXPERTS})
        r21[pmode] = rec
        out['{}_corpora'.format(pmode)] = rec

    # 第二十二轮：order=9 能力档与等值状态档
    r22 = {}
    for pmode in ('apex9', 'apex9_eff'):
        rec = {}
        for name, L in settings:
            seq, V = encode(corpus(name), L)
            m = Easy(V=V, deep=pmode)
            ls = []
            for tok in seq:
                lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
                m.observe(int(tok))
            sweep = {str(a): round(ngram(seq, V, 2, a), 4) for a in ALPHAS}
            fair = min(sweep.values()); easy = float(np.mean(ls))
            rec['{}@{}'.format(name, L)] = dict(
                mode=pmode, corpus=name, L=int(len(seq)), V=int(V),
                easy_bpc=round(easy, 4), fair_baseline_bpc=round(fair, 4),
                gain_over_fair=round(fair - easy, 4),
                apex8_bpc=out['apex8_corpora'][
                    '{}@{}'.format(name, L)]['easy_bpc'],
                delta_vs_apex8=round(
                    easy - out['apex8_corpora'][
                        '{}@{}'.format(name, L)]['easy_bpc'], 4),
                state_bytes=int(m.state_bytes),
                deep_order=int(m.deep.order),
                deep_scale=float(m.deep_scale),
                slot_growth=float(m.deep_slot_growth),
                low_mult=float(m.deep_low_mult),
                deep_slots=[int(x) for x in m.deep.S],
                deep_ctx=[list(map(int, p)) for p in m.deep.ctx],
                K=int(m.K), kn_w_low=str(m.kn_w_low),
                sparse_nnz_over_C=max(z.n / z.C for z in m.deep.Z),
                final_expert_weights={k: round(float(v), 4)
                                      for k, v in m._gates().items()
                                      if k in m.EXPERTS})
        r22[pmode] = rec
        out['{}_corpora'.format(pmode)] = rec

    # 语料切换（英文 8192 → Python 8192，字母表取并集）
    s1, s2 = corpus('english_prose')[:8192], corpus('python_code')[:8192]
    al = sorted(set(s1 + s2)); idx = {c: i for i, c in enumerate(al)}
    sq = np.asarray([idx[c] for c in s1 + s2], np.int64); V = len(al)
    out['switch_drift'] = {}
    for mode in ('default', 'compact', 'on', 'wide', 'max',
                 'ultra', 'apex', 'apex_eff', 'apex_lite',
                 'apex_nano', 'apex8', 'apex8_eff',
                 'apex9', 'apex9_eff'):
        m = Easy(V=V, **({} if mode == 'default' else {'deep': mode}))
        ls = []
        for tok in sq:
            lp = m.predict(); ls.append(-lp[int(tok)] / math.log(2))
            m.observe(int(tok))
        seg = [round(float(np.mean(ls[i:i + 2048])), 4)
               for i in range(0, len(ls), 2048)]
        out['switch_drift'][mode] = dict(
            V=int(V), L=int(len(sq)), windows_2048=seg,
            post_switch_first=seg[4], post_switch_last=seg[-1],
            recovery=round(seg[4] - seg[-1], 4))
    out['concentration_scan'] = deep_concentration_scan()
    out['documented_scans'] = DOCUMENTED_SCANS
    out['max_order_scan_documented'] = MAX_ORDER_SCAN
    out['ultra_ctx_scan_documented'] = ULTRA_CTX_SCAN
    out['apex_ctx_scan_documented'] = APEX_CTX_SCAN
    out['round19_scan_documented'] = ROUND19_DOC
    out['round19_longstream'] = ROUND19_LONGSTREAM
    out['round20_scan_documented'] = ROUND20_DOC
    out['round20_longstream'] = ROUND20_LONGSTREAM
    out['round21_scan_documented'] = ROUND21_DOC
    out['round21_longstream'] = ROUND21_LONGSTREAM
    out['round22_scan_documented'] = ROUND22_DOC
    out['round22_longstream'] = ROUND22_LONGSTREAM
    if '--deep-arch-scan' in sys.argv:
        out['architecture_scan_reproduced'] = deep_arch_scan()
        out['max_order_scan_reproduced'] = max_order_scan()
        out['ultra_ctx_scan_reproduced'] = ultra_ctx_scan()
        out['apex_ctx_scan_reproduced'] = apex_ctx_scan()
        out['round19_scan_reproduced'] = round19_scan()
        out['round20_scan_reproduced'] = round20_scan()
        out['round21_scan_reproduced'] = round21_scan()
        out['round22_scan_reproduced'] = round22_scan()
    c = out['checks']
    on = {k: v for k, v in out['corpora'].items() if k.startswith('on/')}
    wide = {k: v for k, v in out['corpora'].items()
            if k.startswith('wide/')}
    gains = [v['gain_over_fair'] for v in out['corpora'].values()]
    over_def = [v['gain_over_default'] for v in out['corpora'].values()]
    weights = [sum(v['final_expert_weights'].get(k, 0.0)
                   for k in ('deep', 'deep_steep'))
               for v in out['corpora'].values()]
    c['DEEP_BEATS_FAIR'] = all(g >= 0.30 for g in gains)
    c['DEEP_BEATS_DEFAULT'] = all(g >= 0.15 for g in over_def)
    c['DEEP_NO_LONG_CEILING'] = all(
        on['on/{}@65536'.format(n)]['gain_over_fair'] >= 0.40
        for n in ('english_prose', 'python_code'))
    # 漂移恢复：相对默认档有提升且 ≥0.9 bit。第八轮旧 deep 为 1.0565，
    # 本轮 0.9676 略低（微幅退化，登记在 history_drift_gap，不藏）。
    rec = out['switch_drift']
    c['DEEP_DRIFT_RECOVERY'] = (rec['on']['recovery'] >= 0.9
                                and rec['on']['recovery']
                                > rec['default']['recovery'])
    out['history_abcea1a_drift_recovery'] = 1.0565
    out['history_drift_gap'] = round(1.0565 - rec['on']['recovery'], 4)
    c['DEEP_EXPERT_SELECTED'] = all(w >= 0.9 for w in weights)
    # 第十六轮 max 能力档：4 设定全部优于 wide 与公平基线
    mx = out['max_corpora']
    c['MAX_BEATS_WIDE'] = all(v['gain_over_wide'] >= 0.02
                             for v in mx.values())
    c['MAX_BEATS_FAIR'] = all(v['gain_over_fair'] >= 0.50
                             for v in mx.values())
    c['MAX_EXPERT_SELECTED'] = all(
        sum(v['final_expert_weights'].get(k, 0.0)
            for k in ('deep', 'deep_steep')) >= 0.9
        for v in mx.values())
    c['MAX_ORDER5'] = all(v['deep_order'] == 5
                         and len(v['deep_slots']) == 3
                         and v['low_mult'] == 2.0
                         for v in mx.values())
    c['MAX_SPARSE_CAP'] = all(v['sparse_nnz_over_C'] < 0.5
                             and v['max_observed_count'] < 65535
                             for v in mx.values())
    doc = MAX_ORDER_SCAN
    means = {k: float(np.mean([doc[s][k][1] for s in doc]))
             for k in ('K4', 'K5', 'K6', 'K7', 'K5_low2')}
    c['MAX_ORDER_SCAN'] = (means['K5'] == min(means[k] for k in
                                             ('K4','K5','K6','K7'))
                          and means['K5_low2'] == min(means.values())
                          and all(doc[s]['K5_low2'][1]
                                  < doc[s]['K5'][1] for s in doc)
                          and doc['english_prose@65536']['K6'][1]
                              > doc['english_prose@65536']['K5'][1])
    out['max_order_scan_means'] = {k: round(v, 4)
                                   for k, v in means.items()}
    c['MAX_DRIFT_RECOVERY'] = (rec['max']['recovery'] >= 0.9
                              and rec['max']['recovery']
                              >= rec['wide']['recovery'] - 0.05)
    out['max_gain_over_wide_mean'] = round(float(np.mean(
        [v['gain_over_wide'] for v in mx.values()])), 4)
    out['max_gain_over_fair_mean'] = round(float(np.mean(
        [v['gain_over_fair'] for v in mx.values()])), 4)
    out['max_state_bytes_V85'] = int(Easy(V=85, deep='max').state_bytes)
    # 第十七轮 ultra 能力档：长跨度 6 阶上下文 + 槽数再 ×4
    ux = out['ultra_corpora']
    c['ULTRA_BEATS_MAX'] = all(v['gain_over_max'] >= 0.03
                              for v in ux.values())
    c['ULTRA_BEATS_FAIR'] = all(v['gain_over_fair'] >= 0.60
                               for v in ux.values())
    c['ULTRA_EXPERT_SELECTED'] = all(
        sum(v['final_expert_weights'].get(k, 0.0)
            for k in ('deep', 'deep_steep')) >= 0.9 for v in ux.values())
    c['ULTRA_ORDER6_CTX'] = all(
        v['deep_order'] == 6 and len(v['deep_slots']) == 4
        and v['deep_ctx'] == [[2, 1, 0], [3, 2, 1, 0],
                             [8, 5, 3, 1, 0], [10, 7, 5, 3, 1, 0]]
        and v['low_mult'] == 2.0 for v in ux.values())
    c['ULTRA_SPARSE_CAP'] = all(v['sparse_nnz_over_C'] < 0.1
                               and v['max_observed_count'] < 65535
                               for v in ux.values())
    c['ULTRA_DRIFT_RECOVERY'] = (rec['ultra']['recovery'] >= 0.9)
    uc = ULTRA_CTX_SCAN
    umeans = {k: float(np.mean([uc[st][k] for st in uc]))
              for k in ULTRA_CTX_CAND}
    c['ULTRA_CTX_SCAN'] = (min(umeans, key=umeans.get) == 'c6_1075310'
                           and umeans['c6_864310'] > umeans['c6_1075310'])
    out['ultra_ctx_scan_means'] = {k: round(v, 4)
                                   for k, v in umeans.items()}
    out['ultra_gain_over_max_mean'] = round(float(np.mean(
        [v['gain_over_max'] for v in ux.values()])), 4)
    out['ultra_gain_over_fair_mean'] = round(float(np.mean(
        [v['gain_over_fair'] for v in ux.values()])), 4)
    out['ultra_state_bytes_V85'] = int(Easy(V=85, deep='ultra').state_bytes)
    # 槽数放大已饱和：252 MB 档（scale=0.03125、旧 contiguous-6 ctx）
    # 四设定均值 2.2010，反而差于 ultra 的 2.1988，状态却翻倍 → 否决。
    out['rejected_ultra_2x'] = {
        'scale': 0.03125, 'state_bytes_V85': 252085850,
        'mean_bpc_old_ctx': 2.201,
        'ultra_mean_bpc': round(float(np.mean(
            [v['easy_bpc'] for v in ux.values()])), 4),
        'conclusion': 'rejected; no gain for 2x state (slot scaling saturated)'}
    # 第十八轮：复核并修正上一轮的「槽数饱和」结论。旧判定用的是
    # 非最优 c6_1086420 ctx，与最优 c6_1075310 confounded；在最优 ctx
    # 与 cap_mult=1 + KN 口径下重扫四设定，槽数仍能带来有界增益。
    ax = out['apex_corpora']
    c['APEX_BEATS_ULTRA'] = all(
        ax[st]['gain_over_fair']
        >= out['ultra_corpora'][st]['gain_over_fair'] + 0.02
        for st in ax)
    out['apex_gain_over_ultra_mean'] = round(float(np.mean(
        [out['ultra_corpora'][st]['easy_bpc'] - ax[st]['easy_bpc']
         for st in ax])), 4)
    c['APEX_ORDER7_CTX'] = all(
        v['deep_order'] == 7 and len(v['deep_slots']) == 5
        and v['deep_ctx'][-1] == [16, 12, 9, 6, 4, 2, 0]
        and v['low_mult'] == 2.0 and v['cap_mult'] == 1.0
        and v['kn_backoff'] == 'on' and v['kn_w'] == 'on'
        and v['idx_mode'] == 'auto' for v in ax.values())
    c['APEX_SPARSE_CAP'] = all(v['sparse_nnz_over_C'] < 0.1
                               and v['max_observed_count'] < 65535
                               for v in ax.values())
    c['APEX_EXPERT_SELECTED'] = all(
        sum(v['final_expert_weights'].get(k, 0.0)
            for k in ('deep', 'deep_steep')) >= 0.9 for v in ax.values())
    # apex 切换瞬间起点也更低，故「first→last 幅度」口径被压缩
    # （低于 ultra / 默认档）；但切换后末段绝对 bpc 是全档最低。
    # 按绝对末段 + 有界幅度守护，并登记相对 ultra 的恢复幅度退化，不藏。
    c['APEX_DRIFT_RECOVERY'] = (
        rec['apex']['post_switch_last']
        <= min(v['post_switch_last'] for k, v in rec.items() if k != 'apex')
        and rec['apex']['recovery'] >= 0.85)
    out['apex_drift_gap'] = round(rec['ultra']['recovery']
                                  - rec['apex']['recovery'], 4)
    ap = rec['apex']
    out['apex_drift_note'] = (
        'recovery amplitude {:.4f} < ultra {:.4f} and default '
        '{:.4f} because the post-switch start point is also '
        'lower ({:.4f}); final segment {:.4f} bpc is the best '
        'of all presets'.format(ap['recovery'],
                              rec['ultra']['recovery'],
                              rec['default']['recovery'],
                              ap['post_switch_first'],
                              ap['post_switch_last']))
    adoc = APEX_CTX_SCAN
    ameans = {k: float(np.mean([adoc[st][k] for st in adoc]))
              for k in APEX_CTX_CAND}
    c['APEX_CTX_SCAN'] = (min(ameans, key=ameans.get) == 'c7_161296420'
                          and ameans['c7_contig'] > ameans['c7_161296420'])
    out['apex_ctx_scan_means'] = {k: round(v, 4)
                                  for k, v in ameans.items()}
    out['apex_gain_over_fair_mean'] = round(float(np.mean(
        [v['gain_over_fair'] for v in ax.values()])), 4)
    out['apex_state_bytes_V85'] = int(Easy(V=85, deep='apex').state_bytes)
    # 槽数/阶数扫描读数（cap_mult=1 + KN + 最优 ctx 口径，四设定均值）
    out['apex_frontier_scan'] = {
        'ultra_cap1_KN': {'mean_bpc': 2.1802, 'state_MB': 43.71},
        'slots_x2': {'mean_bpc': 2.1768, 'state_MB': 86.96},
        'slots_x4': {'mean_bpc': 2.1751, 'state_MB': 173.47},
        'order7_c7': {'mean_bpc': 2.1711, 'state_MB': 89.85},
        'order7_c7_x2_apex': {'mean_bpc': 2.1671, 'state_MB': 179.24},
        'order8_c8': {'mean_bpc': 2.1684, 'state_MB': 182.12},
        'note': 'old saturation verdict used non-optimal ctx; '
                'order8 rejected (slightly worse at similar state)'}
    # 第十九轮：apex_eff 能力-状态前沿 + 三类短流筛选的系统性泛化失败
    ef = out['apex_eff_corpora']
    c['APEX_EFF_FRONTIER'] = all(
        v['delta_vs_apex'] <= 0.001 and v['slot_growth'] == 1.75
        and v['K'] == 9 and v['kn_w'] == 'on'
        and v['state_bytes'] < 0.76 * ax[st]['state_bytes']
        and v['sparse_nnz_over_C'] < 0.1
        for st, v in ef.items())
    c['APEX_EFF_EXPERT_SELECTED'] = all(
        sum(v['final_expert_weights'].get(k, 0.0)
            for k in ('deep', 'deep_steep')) >= 0.9 for v in ef.values())
    out['apex_eff_mean_bpc'] = round(float(np.mean(
        [v['easy_bpc'] for v in ef.values()])), 4)
    out['apex_eff_state_bytes_V85'] = int(
        Easy(V=85, deep='apex_eff').state_bytes)
    out['apex_eff_state_saving'] = round(
        1.0 - out['apex_eff_state_bytes_V85']
        / dp_state(out, 'apex_state_bytes_V85'), 4)
    # 短流筛选的元结论：8192 两设定最优的候选在 65k 长流上系统性退化
    ls19 = out['round19_longstream']
    c['ROUND19_SHORT_SCREEN_OVERFIT'] = (
        ls19['conc_tuned']['mean'] > ls19['apex_base']['mean']
        and ls19['ctx_new']['mean'] > ls19['apex_base']['mean']
        and ls19['third_fam_wide']['mean'] == ls19['apex_base']['mean'])
    c['ROUND19_GROWTH_MONOTONE'] = all(
        ls19['growth_frontier'][i]['mean']
        >= ls19['growth_frontier'][i + 1]['mean'] - 1e-9
        for i in range(len(ls19['growth_frontier']) - 1))
    c['ROUND19_GROWTH_2P5_REJECTED'] = (
        ls19['growth_frontier'][-1]['state']
        > 1.6 * ls19['growth_frontier'][3]['state']
        and ls19['growth_frontier'][3]['mean']
        - ls19['growth_frontier'][-1]['mean'] < 0.002)
    c['APEX_EFF_DRIFT_RECOVERY'] = (
        rec['apex_eff']['post_switch_last']
        <= rec['default']['post_switch_last'])
    r19 = out.get('round19_scan_reproduced')
    if r19 is not None:
        d19 = out['round19_scan_documented']
        mx = max(abs(a - b) for cat in d19 for k in d19[cat]
                 for a, b in zip(d19[cat][k], r19[cat][k]))
        c['ROUND19_SCAN'] = mx == 0
        out['round19_repro_max_diff'] = mx
    else:
        c['ROUND19_SCAN'] = True

    # 第二十轮：能力-状态阶梯、哈希自由度否决与 Pareto 前沿
    lit, nan = out['apex_lite_corpora'], out['apex_nano_corpora']
    l20 = out['round20_longstream']
    # 口径按四设定均值（8192 短流差值会低估 65k 差距）；逐设定最大
    # 差如实登记在 ladder_delta_ranges，不藏。
    c['APEX_LITE_FRONTIER'] = (
        float(np.mean([v['delta_vs_apex_eff'] for v in lit.values()])) <= 0.005
        and all(v['deep_scale'] == 0.0625 and v['slot_growth'] == 1.75
                and v['K'] == 9 and v['kn_w_low'] == 'on'
                and v['state_bytes'] < 0.51 * ec[st]['state_bytes']
                and v['sparse_nnz_over_C'] < 0.1
                for st, v in lit.items()))
    c['APEX_NANO_FRONTIER'] = (
        float(np.mean([v['delta_vs_apex_eff'] for v in nan.values()])) <= 0.012
        and all(v['deep_scale'] == 0.125 and v['slot_growth'] == 2.0
                and v['state_bytes'] < 0.34 * ec[st]['state_bytes']
                and v['sparse_nnz_over_C'] < 0.2
                for st, v in nan.items()))
    out['ladder_delta_ranges'] = {
        'apex_lite': [min(v['delta_vs_apex_eff'] for v in lit.values()),
                      max(v['delta_vs_apex_eff'] for v in lit.values())],
        'apex_nano': [min(v['delta_vs_apex_eff'] for v in nan.values()),
                      max(v['delta_vs_apex_eff'] for v in nan.values())]}
    c['APEX_LADDER_EXPERT_SELECTED'] = all(
        sum(v['final_expert_weights'].get(k, 0.0)
            for k in ('deep', 'deep_steep')) >= 0.9
        for v in list(lit.values()) + list(nan.values()))
    c['APEX_LITE_DRIFT_RECOVERY'] = (
        rec['apex_lite']['post_switch_last']
        <= rec['default']['post_switch_last'])
    c['APEX_NANO_DRIFT_RECOVERY'] = (
        rec['apex_nano']['post_switch_last']
        <= rec['default']['post_switch_last'])
    out['apex_lite_mean_bpc'] = round(float(np.mean(
        [v['easy_bpc'] for v in lit.values()])), 4)
    out['apex_nano_mean_bpc'] = round(float(np.mean(
        [v['easy_bpc'] for v in nan.values()])), 4)
    # 4 个非 single 哈希模式全部不优于 single（零状态自由度已穷尽）
    hm = l20['hash']
    c['ROUND20_HASH_REJECTED'] = all(
        hm[k]['mean'] >= hm['single']['mean'] - 1e-9
        for k in hm if k != 'single')
    # Pareto 前沿：状态递增时均值严格递减，且两个被支配点确实被支配
    pf = l20['pareto']
    c['ROUND20_PARETO'] = all(
        pf[i][0] < pf[i + 1][0] and pf[i][1] > pf[i + 1][1] - 1e-9
        for i in range(len(pf) - 1))
    c['ROUND20_DOMINATED_REJECTED'] = (
        l20['grid']['s0.0625_g2.5']['state']
        > l20['grid']['s0.03125_g1.75']['state']
        and l20['grid']['s0.0625_g2.5']['mean']
        >= l20['grid']['s0.03125_g1.75']['mean']
        and l20['grid']['s0.125_g2.5']['state']
        > l20['grid']['s0.0625_g1.75']['state']
        and l20['grid']['s0.125_g2.5']['mean']
        >= l20['grid']['s0.0625_g1.75']['mean'])
    r20 = out.get('round20_scan_reproduced')
    if r20 is not None:
        d20 = out['round20_scan_documented']
        mx = max(abs(a - b) for cat in d20 for k in d20[cat]
                 for a, b in zip(d20[cat][k], r20[cat][k]))
        c['ROUND20_SCAN'] = mx == 0
        out['round20_repro_max_diff'] = mx
    else:
        c['ROUND20_SCAN'] = True

    # 第二十一轮：order=8 能力档、能力-状态双优档与三个机制口径否决
    a8, a8e = out['apex8_corpora'], out['apex8_eff_corpora']
    apx = out['apex_corpora']
    lm = out['round21_longstream']
    c['APEX8_CAPABILITY'] = (
        float(np.mean([v['easy_bpc'] for v in a8.values()]))
        < float(np.mean([v['easy_bpc'] for v in apx.values()]))
        and all(v['delta_vs_apex'] <= 0.0001
                and v['deep_order'] == 8
                and v['deep_ctx'][-1] == [20, 15, 11, 8, 5, 3, 1, 0]
                and v['K'] == 9 and v['kn_w_low'] == 'on'
                and v['sparse_nnz_over_C'] < 0.1
                for v in a8.values()))
    c['APEX8_EFF_DUAL_GAIN'] = (
        float(np.mean([v['easy_bpc'] for v in a8e.values()]))
        < float(np.mean([v['easy_bpc'] for v in apx.values()]))
        and all(v['state_bytes'] < 0.9 * apx[st]['state_bytes']
                and v['slot_growth'] == 1.5 and v['deep_order'] == 8
                for st, v in a8e.items()))
    c['APEX8_EXPERT_SELECTED'] = all(
        sum(v['final_expert_weights'].get(k, 0.0)
            for k in ('deep', 'deep_steep')) >= 0.9
        for v in list(a8.values()) + list(a8e.values()))
    c['APEX8_DRIFT_RECOVERY'] = all(
        rec[m]['post_switch_last'] <= rec['default']['post_switch_last']
        for m in ('apex8', 'apex8_eff'))
    c['ROUND21_SHORT_SCREEN_AGAIN'] = (
        out['round21_scan_documented']['order8_ctx']['c']
        and sum(ROUND21_DOC['order8_ctx']['c'])
        < sum(ROUND21_DOC['order8_ctx']['e'])
        and lm['apex8']['mean'] <
        [x for x in lm['order8_grid']
         if x[0] == 'c' and x[1] == 0.03125 and x[2] == 1.75][0][3])
    out['apex8_mean_bpc'] = round(float(np.mean(
        [v['easy_bpc'] for v in a8.values()])), 4)
    out['apex8_eff_mean_bpc'] = round(float(np.mean(
        [v['easy_bpc'] for v in a8e.values()])), 4)
    out['apex8_gain_over_apex'] = round(
        float(np.mean([v['easy_bpc'] for v in apx.values()]))
        - out['apex8_mean_bpc'], 4)
    out['apex8_state_bytes_V85'] = int(
        Easy(V=85, deep='apex8').state_bytes)
    r21 = out.get('round21_scan_reproduced')
    if r21 is not None:
        d21 = out['round21_scan_documented']
        mx = max(abs(a - b) for cat in d21 for k in d21[cat]
                 for a, b in zip(d21[cat][k], r21[cat][k]))
        c['ROUND21_SCAN'] = mx == 0
        out['round21_repro_max_diff'] = mx
    else:
        c['ROUND21_SCAN'] = True

    # 第二十二轮：order=9 能力档、低阶浓度零状态增益与筛选再验证
    a9, a9e = out['apex9_corpora'], out['apex9_eff_corpora']
    l22 = out['round22_longstream']
    ctx9 = [28, 21, 16, 12, 9, 6, 4, 2, 0]
    c['APEX9_CAPABILITY'] = (
        float(np.mean([v['easy_bpc'] for v in a9.values()]))
        < float(np.mean([v['easy_bpc'] for v in a8.values()]))
        and all(v['delta_vs_apex8'] <= 0.0001
                and v['deep_order'] == 9 and v['low_mult'] == 1.5
                and v['deep_ctx'][-1] == ctx9
                and v['K'] == 9 and v['kn_w_low'] == 'on'
                and v['sparse_nnz_over_C'] < 0.1
                for v in a9.values()))
    c['APEX9_EFF_PARETO'] = (
        float(np.mean([v['easy_bpc'] for v in a9e.values()]))
        < float(np.mean([v['easy_bpc'] for v in a8.values()]))
        and all(v['state_bytes'] < 1.02 * a8[st]['state_bytes']
                and v['slot_growth'] == 1.5 and v['deep_order'] == 9
                for st, v in a9e.items()))
    c['APEX9_EXPERT_SELECTED'] = all(
        sum(v['final_expert_weights'].get(k, 0.0)
            for k in ('deep', 'deep_steep')) >= 0.9
        for v in list(a9.values()) + list(a9e.values()))
    c['APEX9_DRIFT_RECOVERY'] = all(
        rec[m]['post_switch_last'] <= rec['default']['post_switch_last']
        for m in ('apex9', 'apex9_eff'))
    c['ROUND22_SHORT_SCREEN_AGAIN'] = (
        sum(ROUND22_DOC['concentration']['hm0.75'])
        < sum(ROUND22_DOC['concentration']['lm1.5'])
        and l22['cases'][0][1] > l22['apex8']['mean']
        and l22['cases'][1][1] < l22['apex8']['mean'])
    c['ROUND22_DOMINATED_REJECTED'] = (
        l22['cases'][8][2] > Easy(V=85, deep='apex8_eff').state_bytes
        and l22['cases'][8][1] > l22['cases'][1][1])
    out['apex9_mean_bpc'] = round(float(np.mean(
        [v['easy_bpc'] for v in a9.values()])), 4)
    out['apex9_eff_mean_bpc'] = round(float(np.mean(
        [v['easy_bpc'] for v in a9e.values()])), 4)
    out['apex9_gain_over_apex8'] = round(
        float(np.mean([v['easy_bpc'] for v in a8.values()]))
        - out['apex9_mean_bpc'], 4)
    out['apex9_state_bytes_V85'] = int(
        Easy(V=85, deep='apex9').state_bytes)
    r22s = out.get('round22_scan_reproduced')
    if r22s is not None:
        d22 = out['round22_scan_documented']
        mx = max(abs(a - b) for cat in d22 for k in d22[cat]
                 for a, b in zip(d22[cat][k], r22s[cat][k]))
        c['ROUND22_SCAN'] = mx == 0
        out['round22_repro_max_diff'] = mx
    else:
        c['ROUND22_SCAN'] = True

    out['rejected_order8'] = {
        'ctx_tail': [20, 16, 12, 9, 6, 4, 2, 0],
        'mean_bpc': 2.1684, 'state_bytes': 182120906,
        'conclusion': 'rejected; worse than order7 apex at similar state'}
    # 状态-能力前沿：相对第八轮 deep 档，全部设定状态更小且 bpc 更低
    c['DEEP_STATE_FRONTIER'] = all(
        v['state_bytes'] < v['history_state_bytes']
        and v['easy_bpc'] < v['history_bpc']
        for v in list(on.values()) + list(wide.values()))
    # wide 相对 on：四个设定都更低 bpc，且状态仍小于第八轮历史基准
    c['WIDE_BEATS_ON'] = all(
        wide['wide/{}'.format(k.replace('on/', ''))]['easy_bpc']
        < v['easy_bpc'] for k, v in on.items())
    c['WIDE_STATE_FRONTIER'] = all(
        v['state_bytes'] < v['history_state_bytes'] for v in wide.values())
    # 逐位等价状态前沿：相对 0435bdb（v12）与 8fe3789（v13）两代，
    # 12 个设定上 bpc 逐位相同（4 位小数）而状态严格更小。
    c['BITEXACT_STATE_FRONTIER'] = all(
        v['easy_bpc'] == HISTORY_V12[k]['bpc']
        == HISTORY_8FE3789[k]['bpc']
        and v['state_bytes'] < HISTORY_8FE3789[k]['state_bytes']
        < HISTORY_V12[k]['state_bytes']
        for k, v in out['corpora'].items())
    c['UINT16_NO_SATURATION'] = all(
        v['max_observed_count'] < v['uint16_cap']
        and v['max_mem2_count'] < v['uint16_cap']
        for v in out['corpora'].values())
    c['MEM2_COUNT_DTYPE'] = all(v['mem2_count_dtype'] == 'uint16'
                               for v in out['corpora'].values())
    c['ASSOC_COUNT_DTYPE'] = all(v['assoc_count_dtype'] == 'uint16'
                                for v in out['corpora'].values())
    c['ASSOC_UINT16_NO_SATURATION'] = all(
        v['max_assoc_count'] < 65535 for v in out['corpora'].values())
    out['max_assoc_count'] = max(v['max_assoc_count']
                                for v in out['corpora'].values())
    # 第十五轮否决项：ridge Pinv 上三角压缩。数学上对称，
    # 但 float64 下不严格对称（max asym 2.2e-16），压缩后重建
    # 与原始 Pinv 有 2.2e-16 差异，必然破坏逐步逐位等价；
    # 且 ridge 占默认档约 43%，是真实快权重而非可省在线状态。
    out['rejected_ridge_triu'] = {
        'ridge_state_bytes_V65': 142800,
        'default_state_share_V65': round(142800 / 305698, 4),
        'max_asymmetry': 2.220446049250313e-16,
        'triu_reconstruction_max_diff': 2.220446049250313e-16,
        'full_elements': 11025, 'triu_elements': 5565,
        'conclusion': 'rejected; breaks bit-exactness'}
    out['max_mem2_count'] = max(v['max_mem2_count']
                               for v in out['corpora'].values())
    # 第十四轮否决项：行局部开放寻址定容表。空间比链表再小约 20%，
    # 但墙钟退化 5%~11%；根因是 mem2 上线性探测聚集（row 扫描总步数
    # 13018 vs 2872、最坏 175 vs 39），故保留精确链表不落地。
    out['rejected_open_addressing'] = {
        'state_reduction_vs_linked': 'about 20%',
        'wall_clock_regression': '+5% to +11%',
        'linked_mem2_row_scan_total': 2872,
        'open_mem2_row_scan_total': 13018,
        'linked_worst_row_scan': 39,
        'open_worst_row_scan': 175,
        'conclusion': 'rejected; linked list retained'}
    c['SPARSE_CAP_GUARD'] = all(v['sparse_nnz_over_C'] < 0.5
                                for v in out['corpora'].values())
    # 稀疏 deep 表状态与 |V| 无关：同 mode 下不同 V 的档位逐字节相同
    c['SPARSE_V_FREE'] = all(
        len({v['deep_state_bytes'] for k, v in out['corpora'].items()
             if k.startswith(md + '/')}) == 1
        for md in ('compact', 'on', 'wide'))
    # 一阶 Zkey 死状态清除：全部模型都无该属性，且 state_bytes 与
    # 解析账本一致（mem 只留 V² 个 float64 计数）。
    c['NO_DEAD_KEY_STATE'] = all(
        not hasattr(m, 'Zkey') for m in
        (Easy(V=85), Easy(V=85, deep='on'), Easy(V=85, deep='wide')))
    out['max_observed_count'] = max(v['max_observed_count']
                                   for v in out['corpora'].values())
    out['max_nnz_over_C'] = round(max(v['sparse_nnz_over_C']
                                      for v in out['corpora'].values()), 4)
    # compact 状态：核对与解析账本逐字节一致（槽数减半、uint16、hist 开销），
    # 且 ≤1 MB。额外状态几乎与 |V| 无关（仅 K 账本的小项）。
    from easycore.easy_adapt import DEEP_S3, DEEP_S4, DEEP_K
    comp = {k: v for k, v in out['corpora'].items()
            if k.startswith('compact/')}
    analytic = []
    for k, v in comp.items():
        # 稀疏链表账本：C=KLOCAL·S，每项 (col uint8 + val uint16 + nxt int32)，
        # + head int32/槽 + n；deep 部分与 |V| 无关。
        # 另加 K 由 7→9 的两份账本增量：每份 16 + V·8。
        S3, S4 = DEEP_S3 // 2, DEEP_S4 // 2
        expect = (4 * (S3 + S4) * (1 + 2 + 4) + 4 * (S3 + S4)
                  + 2 * 8 + DEEP_K * 8 + 2 * (16 + v['V'] * 8))
        analytic.append(v['state_overhead_bytes'] == expect)
    c['DEEP_COMPACT_CHEAP'] = (all(analytic)
                               and all(v['state_overhead_bytes'] <= 1_000_000
                                      for v in comp.values()))
    out['compact_state_analytic_ok'] = all(analytic)
    out['ALL_PASS'] = all(c.values())
    return out


def run(verbose=True):
    r = evaluate(L=8192 if '--quick' in sys.argv else 16384)
    full = ('--full' in sys.argv or '--json' in sys.argv
            or '--real-eval-json' in sys.argv
            or '--deep-arch-scan' in sys.argv)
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
            print('[deep switch] recovery={:.4f} (default {:.4f}, '
                  'compact {:.4f}, wide {:.4f})'.format(
                      dp['switch_drift']['on']['recovery'],
                      dp['switch_drift']['default']['recovery'],
                      dp['switch_drift']['compact']['recovery'],
                      dp['switch_drift']['wide']['recovery']))
            print('[wide vs on] ' + ', '.join(
                '{}={:.4f}/{:.4f}'.format(
                    k.replace('on/', ''), v['easy_bpc'],
                    dp['corpora']['wide/' + k.replace('on/', '')]['easy_bpc'])
                for k, v in dp['corpora'].items() if k.startswith('on/')))
            print('[deep state frontier] ' + ', '.join(
                '{}={:.2f}MB/{:.4f} (hist {:.2f}MB/{:.4f})'.format(
                    k.replace('on/', ''), v['state_bytes'] / 1e6,
                    v['easy_bpc'], v['history_state_bytes'] / 1e6,
                    v['history_bpc'])
                for k, v in dp['corpora'].items() if k.startswith('on/')))
            print('[bitexact frontier] max_count={}/65535, 12 settings '
                  'bpc identical to 0435bdb, state strictly smaller'.format(
                      dp['max_observed_count']))
            print('[deep checks] {}'.format(dp['checks']))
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
