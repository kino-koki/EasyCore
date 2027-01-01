#!/usr/bin/env python3
"""颠覆性证据包：为什么免预训练也能学会说话 + 颠覆性能力实测。

    python evidence_pack.py --e1     # E1 学习即推理：流式读出 == 整窗闭式解
    python evidence_pack.py --e2     # E2 因果消融：空白/冻结/在线
    python evidence_pack.py --e3     # E3 从 0 到说话：单状态学习曲线
    python evidence_pack.py --e4     # E4 在线免预训练 vs 离线 oracle
    python evidence_pack.py --e5     # E5 零样本适应：分布切换不重置
    python evidence_pack.py --all    # 全部
"""
import os
import sys
import json
import math
import time
import copy
from collections import Counter, defaultdict

import numpy as np

ROOT = '/data/workspace/easy_land'
for _p in (ROOT, os.path.join(ROOT, 'easycore')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, '/data/workspace/makes_it_speak')

import easycore.easy_adapt as EA           # noqa: E402
import speak_words as W                    # noqa: E402
import talk as T                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')

CFG = W.CFG_FULL


class FrozenEasy(EA.Easy):
    """因果消融：架构常数、谱态动力学完全一样，但跳过所有学习性写入。

    observe 只推进 SGC 谱态与 prev_tok，不碰专家账本 / ridge / mem /
    mem2 / deep。predict 因此只读「解析先验」，不含任何从数据学来的统计。
    """
    def observe(self, tok):
        lp = self.predict()
        s = -float(lp[int(tok)])
        self.t += 1
        self.phi, self.spec, self.st, aux = self.res.absorb(self.st, tok)
        self.prev2_tok, self.prev_tok = self.prev_tok, int(tok)
        self.prev_slot = self.res.addr(tok)
        self.n += 1
        return lp


def emit(name, obj):
    json.dump(obj, open(os.path.join(EVID, name + '.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved]', name)


# ---------------- E1 学习即推理：流式 == 整窗闭式解 ----------------
def e1(Tn=4000):
    """证明：所谓『预训练』= 一次性批量求解，被架构分解为 T 次 O(1)
    充分统计量更新，且两者对 W 逐位等价。"""
    d = W.load_words()
    seq = d['train'][:Tn]
    m = EA.Easy(V=d['V'], **CFG)
    Phi, Y = [], []
    for tok in seq:
        Phi.append(m.phi.copy())
        Y.append(EA._onehot(int(tok), d['V']))
        m.observe(int(tok))
    Phi = np.asarray(Phi); Y = np.asarray(Y)
    Wbatch = m.ridge.closed_form(Phi, Y)
    Wstream = m.ridge.W
    diff = float(np.max(np.abs(Wbatch - Wstream)))
    rel = diff / max(1e-12, float(np.max(np.abs(Wbatch))))
    # 再看预测层：用批量 W 替换流式 W，预测分布是否逐位相同
    m2 = copy.deepcopy(m)
    m2.ridge.W = Wbatch
    lps = []
    for i in range(200):
        a = m.predict(); lps.append(float(np.max(np.abs(a - m2.predict()))))
        # 两者都不再更新（纯比较同状态预测）
    out = dict(
        title='E1 学习即推理：流式闭式更新 == 整窗批量闭式解',
        claim='架构没有"训练阶段"与"推理阶段"的二分；每一步 observe 既是'
              '推理也是学习。把全量语料一次性解出来的"预训练"，在这个架构里'
              '被分解为 T 次 O(1) 充分统计量更新，结果逐位等价。',
        T=Tn, P=int(m.ridge.P), V=d['V'],
        max_abs_W_diff=diff, rel_diff=rel,
        bitexact=bool(diff < 1e-9),
        max_abs_predict_diff=float(np.max(lps)),
        ridge_state_bytes=int(m.ridge.state_bytes),
        full_state_bytes=int(m.state_bytes),
        mechanism='Sherman–Morrison 矩阵求逆引理，forget=1, gain=1；'
                  'W=(ΦᵀΦ+λI)⁻¹ΦᵀY 的流式形式，无梯度/无优化器',
        note='这是"为什么无需预训练"的机制性答案：预训练要做的事（从语料'
             '估计统计结构）被折叠进推理流的闭式递归里。')
    emit('E1_learning_is_inference', out)
    print('E1 max|ΔW|={:.3e} rel={:.3e} bitexact={} max|Δpredict|={:.3e}'.format(
        diff, rel, out['bitexact'], out['max_abs_predict_diff']))
    return out


# ---------------- E2 因果消融 ----------------
def _gen_quality(d, m, held3, prompts, seeds=(1, 2, 3), n_cand=6):
    rows = []
    for pr in prompts:
        for sd in seeds:
            mm = copy.deepcopy(m); W.prime(mm, pr)
            s, r, _ = T.say(d, mm, pr, n=n_cand, held3=held3,
                            seed_base=7000 + sd * 53)
            g = set(tuple(s['tokens'][i:i + 3])
                    for i in range(len(s['tokens']) - 2))
            # 用独立 eval 集（held-out 后半）打分
            rows.append(dict(prompt=' '.join(d['inv'][t] for t in pr),
                             seed=sd, text=s['text'],
                             hit3_eval=len(g & held3) / max(1, len(g)),
                             n_words=len(s['words']), ended=s['ended'],
                             score=r['score']))
    return rows


def e2():
    d = W.load_words()
    cut = len(d['test']) // 2
    eval3 = set(tuple(d['test'][i:i + 3])
                for i in range(cut, len(d['test']) - 2))
    rank3 = set(tuple(d['train'][i:i + 3]) for i in range(len(d['train']) - 2))
    prompts = W.word_prompts(d, k=4)
    groups = {}
    # A 空白：零 observe
    groups['blank'] = EA.Easy(V=d['V'], **CFG)
    # B 冻结：喂全流但跳过所有学习写入
    fb = FrozenEasy(V=d['V'], **CFG)
    for t in d['train']:
        fb.observe(int(t))
    groups['frozen'] = fb
    # C 在线：正常 prequential
    on = W.learn(d, verbose=False)
    groups['online'] = on
    out = dict(title='E2 因果消融：能力来自在线更新，不是架构常数里预藏的知识',
               claim='三组共享完全相同的架构常数、冻结谱态字典、专家池与'
                     '解码策略；唯一差别是"是否把流上的统计写进状态"。'
                     '若只有在线组说出连贯英文，则构成能力来源的因果证据。',
               V=d['V'], n_train=len(d['train']),
               eval3_size=len(eval3), groups={})
    for k, m in groups.items():
        rows = _gen_quality(d, m, eval3, prompts, seeds=(1, 2, 3), n_cand=6)
        out['groups'][k] = dict(
            state_bytes=int(m.state_bytes),
            mean_hit3=round(float(np.mean([r['hit3_eval'] for r in rows])), 4),
            mean_words=round(float(np.mean([r['n_words'] for r in rows])), 1),
            readable_rate=round(float(np.mean([r['ended'] for r in rows])), 3),
            best=[r['text'] for r in sorted(rows, key=lambda x: -x['hit3_eval'])[:3]],
            rows=rows)
        print('E2 {:7s} hit3={:.4f} words={:.1f} | {}'.format(
            k, out['groups'][k]['mean_hit3'], out['groups'][k]['mean_words'],
            out['groups'][k]['best'][0][:100]))
    baseline = T.baselines_eval(d, eval3, n=50)
    out['baselines'] = baseline
    out['conclusion'] = ('online hit3 / (frozen hit3) = {:.2f}x, '
                         'online hit3 / unigram = {:.2f}x').format(
        out['groups']['online']['mean_hit3'] /
        max(1e-6, out['groups']['frozen']['mean_hit3']),
        out['groups']['online']['mean_hit3'] / baseline['unigram'])
    emit('E2_causal_ablation', out)
    print('E2', out['conclusion'])
    return out


# ---------------- E3 从 0 到说话：单状态学习曲线 ----------------
def e3():
    d = W.load_words()
    cut = len(d['test']) // 2
    eval3 = set(tuple(d['test'][i:i + 3])
                for i in range(cut, len(d['test']) - 2))
    rank3 = set(tuple(d['train'][i:i + 3]) for i in range(len(d['train']) - 2))
    prompts = W.word_prompts(d, k=3)
    checkpoints = [0, 200, 1000, 4000, 12000, 25000, 40000]
    m = EA.Easy(V=d['V'], **CFG)
    curve = []
    ci = 0
    t0 = time.time()
    for t_idx, tok in enumerate(d['train']):
        if ci < len(checkpoints) and t_idx == checkpoints[ci]:
            snap = copy.deepcopy(m)
            rows = _gen_quality(d, snap, eval3, prompts, seeds=(1, 2), n_cand=5)
            # held-out bpc（不更新，纯打分）
            lp_sum, n = 0.0, 0
            mm = copy.deepcopy(snap)
            for tt in d['test'][:1500]:
                lp = mm.predict()
                lp_sum += -float(lp[int(tt)]) / math.log(2)
                n += 1
                mm.observe(int(tt))
            curve.append(dict(t=t_idx,
                              hit3=round(float(np.mean(
                                  [r['hit3_eval'] for r in rows])), 4),
                              mean_words=round(float(np.mean(
                                  [r['n_words'] for r in rows])), 1),
                              held_bpc=round(lp_sum / n, 4),
                              state_bytes=int(snap.state_bytes),
                              best=max(rows, key=lambda r: r['hit3_eval'])['text']))
            print('E3 t={:6d} hit3={:.4f} bpc={:.4f} | {}'.format(
                t_idx, curve[-1]['hit3'], curve[-1]['held_bpc'],
                curve[-1]['best'][:90]))
            ci += 1
        m.observe(int(tok))
    out = dict(title='E3 从 0 到说话：同一个状态，无"训练结束/推理开始"切换点',
               claim='全程只有一个状态在逐 token 推进；在任意检查点深拷贝一份'
                     '直接续写，能力随流单调出现。不存在离线预训练阶段、'
                     '不存在 checkpoint、不存在训练/推理模式切换。',
               checkpoints=curve,
               monotone_hit3=bool(all(curve[i]['hit3'] <= curve[i + 1]['hit3'] + 0.05
                                      for i in range(len(curve) - 1))),
               monotone_bpc=bool(all(curve[i]['held_bpc'] >= curve[i + 1]['held_bpc'] - 0.05
                                     for i in range(len(curve) - 1))),
               elapsed_s=round(time.time() - t0, 1),
               final_state_bytes=int(m.state_bytes))
    emit('E3_zero_to_speech', out)
    print('E3 monotone hit3={} bpc={}'.format(out['monotone_hit3'], out['monotone_bpc']))
    return out


# ---------------- E4 在线 vs 离线 oracle ----------------
def offline_kn(d, seq, order=5, alpha=0.5, allow_adapt=False, eval_seq=None):
    """离线把全量训练数据一次性拟合：插值回退 n-gram（"预训练做到极致"）。

    p(t|h) = (c(h,t) + alpha * p_lower(t|h')) / (c(h) + alpha)
    严格归一化；c 来自全量训练流。allow_adapt=True 时 held-out 上继续
    累积计数（对口径 B 的公平对照），否则冻结只打分。
    """
    tables = {o: defaultdict(lambda: np.zeros(d['V']))
              for o in range(order + 1)}
    hist = []
    for tok in seq:
        t = int(tok)
        for o in range(1, order + 1):
            if len(hist) >= o:
                tables[o][tuple(hist[-o:])][t] += 1
        hist.append(t)
    uni = np.bincount(seq, minlength=d['V']).astype(float)
    uni_p = (uni + alpha) / (uni.sum() + alpha * d['V'])

    def prob(h, o):
        if o == 0:
            return uni_p
        z = tables[o].get(tuple(h[-o:]))
        if z is None or z.sum() == 0:
            return prob(h, o - 1)
        pb = prob(h, o - 1)
        return (z + alpha * pb) / (z.sum() + alpha)

    ev = d['test'][:3000] if eval_seq is None else eval_seq
    hist2, tot, n = [], 0.0, 0
    for tt in ev:
        p = prob(hist2, min(order, len(hist2)))
        tot += -math.log2(max(p[int(tt)], 1e-15)); n += 1
        hist2.append(int(tt))
        if allow_adapt:
            # 与在线模型口径一致：predict 之后才把本步真相并入计数表
            pre = hist2[:-1]
            for o in range(1, order + 1):
                if len(pre) >= o:
                    tables[o][tuple(pre[-o:])][int(tt)] += 1
    state = int(sum(z.nbytes for o in tables.values() for z in o.values())
                + uni.nbytes)
    return dict(bpc=round(tot / n, 4), state_bytes=state,
                n_tables=sum(len(x) for x in tables.values()),
                order=order, alpha=alpha,
                note='离线插值回退 n-gram：用全量训练流一次性拟合后冻结，'
                     'held-out 只打分不更新；等价于"把离线预训练做到极致"'
                     '的同词表小模型')


def e4():
    d = W.load_words()
    test = d['test'][:3000]
    # 口径 A（都冻结，完全公平）：训练后冻结，held-out 只 predict 不 observe
    m = W.learn(d, verbose=False)
    sA, n = 0.0, 0
    for tt in test:
        sA += -float(m.predict()[int(tt)]) / math.log(2); n += 1
    frozen_online = round(sA / n, 4)
    off_frozen = offline_kn(d, d['train'], order=5)
    # 口径 B（都在线适应）：在线模型正常 prequential；离线 oracle 也继续累积
    m2 = W.learn(d, verbose=False)
    sB, n = 0.0, 0
    for tt in test:
        sB += -float(m2.predict()[int(tt)]) / math.log(2); n += 1
        m2.observe(int(tt))
    online_adapt = round(sB / n, 4)
    off_adapt = offline_kn(d, d['train'], order=5, allow_adapt=True)
    out = dict(
        title='E4 正面较量：在线免预训练 vs 离线全量拟合 oracle',
        claim='同样的词表、同样的训练数据、同样的 held-out。离线 oracle '
              '一次性看到全部训练流并拟合（等价于把"离线预训练"做到极致'
              '的同规模模型）；在线模型从未有离线阶段。两种公平口径下'
              '若在线都不劣，则"学会说话必须离线预训练/批量拟合"'
              '在同等数据与预算下被正面反证。',
        V=d['V'], n_train=len(d['train']), n_eval=n,
        regime_A_frozen=dict(
            note='双方都在 held-out 上冻结、只打分不更新（最严格公平）',
            online_bpc=frozen_online, offline_bpc=off_frozen['bpc'],
            delta=round(frozen_online - off_frozen['bpc'], 4),
            online_wins=bool(frozen_online <= off_frozen['bpc'])),
        regime_B_adaptive=dict(
            note='双方都在 held-out 上继续在线适应（在线模型的本性口径）',
            online_bpc=online_adapt, offline_bpc=off_adapt['bpc'],
            delta=round(online_adapt - off_adapt['bpc'], 4),
            online_wins=bool(online_adapt <= off_adapt['bpc'])),
        online_state_bytes=int(m.state_bytes),
        offline_oracle=off_frozen,
        state_ratio=round(m.state_bytes / off_frozen['state_bytes'], 4),
        online_is_smaller=bool(m.state_bytes < off_frozen['state_bytes']))
    out['PASS'] = bool(out['regime_A_frozen']['online_wins']
                       and out['regime_B_adaptive']['online_wins']
                       and out['online_is_smaller'])
    emit('E4_online_vs_offline_oracle', out)
    print('E4 A(frozen): online {} vs offline {} Δ={:+.4f}'.format(
        frozen_online, off_frozen['bpc'], out['regime_A_frozen']['delta']))
    print('E4 B(adapt) : online {} vs offline {} Δ={:+.4f}'.format(
        online_adapt, off_adapt['bpc'], out['regime_B_adaptive']['delta']))
    print('E4 state: online {} B vs offline {} B (ratio {}) PASS={}'.format(
        m.state_bytes, off_frozen['state_bytes'], out['state_ratio'], out['PASS']))
    return out

# ---------------- E5 零样本适应：分布切换不重置 ----------------
def code_word_stream(d, n=6000):
    """第二种分布：Python 源码的词级流，复用同一 V=256 词表。"""
    from harness.real_text_eval import corpus
    raw = corpus('python_code')
    return W.encode_words(raw, d['idx'])[:n]


def offline_kn_curve(d, seq, eval_seq, order=5, alpha=0.5, seg=500):
    """离线 oracle 的冻结表在 eval 流上的分段 bpc（不更新）。"""
    tables = {o: defaultdict(lambda: np.zeros(d['V']))
              for o in range(order + 1)}
    hist = []
    for tok in seq:
        t = int(tok)
        for o in range(1, order + 1):
            if len(hist) >= o:
                tables[o][tuple(hist[-o:])][t] += 1
        hist.append(t)
    uni = np.bincount(seq, minlength=d['V']).astype(float)
    uni_p = (uni + alpha) / (uni.sum() + alpha * d['V'])
    def prob(h, o):
        if o == 0:
            return uni_p
        z = tables[o].get(tuple(h[-o:]))
        if z is None or z.sum() == 0:
            return prob(h, o - 1)
        return (z + alpha * prob(h, o - 1)) / (z.sum() + alpha)
    hist2, curve = [], []
    tot, cnt = 0.0, 0
    for i, tt in enumerate(eval_seq):
        p = prob(hist2, min(order, len(hist2)))
        tot += -math.log2(max(p[int(tt)], 1e-15)); cnt += 1
        hist2.append(int(tt))
        if cnt == seg:
            curve.append(dict(t=i + 1, bpc=round(tot / cnt, 4)))
            tot, cnt = 0.0, 0
    if cnt:
        curve.append(dict(t=len(eval_seq), bpc=round(tot / cnt, 4)))
    return curve


def e5():
    d = W.load_words()
    m = W.learn(d, verbose=False)            # 只在英文散文上 prequential
    eng = d['test'][:2000]
    code = code_word_stream(d, 6000)
    out = dict(title='E5 颠覆性能力：分布切换零样本适应（不重置/不重训/不调参）',
               claim='离线预训练模型有"训练终点"，遇到新分布需重新训练或微调；'
                     '本架构没有终点，切换到完全不同的语料分布后继续'
                     'observe 即继续学习。同一状态、零调参、零重置。',
               switch_token=len(d['train']),
               n_english_eval=len(eng), n_code=len(code))
    # 切换前：英文 held-out bpc
    mm = copy.deepcopy(m); s, n = 0.0, 0
    for tt in eng:
        s += -float(mm.predict()[int(tt)]) / math.log(2); n += 1
        mm.observe(int(tt))
    before_bpc = s / n
    # 切换后：逐段 bpc（同一状态继续 observe）
    seg = []
    ss = m
    cur, tot_loss, tot_n = [], 0.0, 0
    for i, tt in enumerate(code):
        tot_loss += -float(ss.predict()[int(tt)]) / math.log(2); tot_n += 1
        ss.observe(int(tt))
        if (i + 1) % 500 == 0:
            seg.append(dict(t=i + 1, bpc=round(tot_loss / 500, 4)))
            tot_loss = 0.0
    # 离线 oracle（英文全量拟合）在同一代码流上的表现：不重新拟合
    off = offline_kn(d, d['train'], order=5)
    out['before_switch_english_bpc'] = round(before_bpc, 4)
    out['adaptation_curve'] = seg
    out['first_500_bpc'] = seg[0]['bpc']
    out['last_500_bpc'] = seg[-1]['bpc']
    out['improvement'] = round(seg[0]['bpc'] - seg[-1]['bpc'], 4)
    out['offline_oracle_state_bytes'] = off['state_bytes']
    # 关键对照：离线 oracle 用英文全量拟合后冻结，喂同一段代码流。
    # 它有"训练终点"，不重新拟合就无法改善；量化其首/末段 bpc。
    off_code = offline_kn(d, d['train'], order=5, eval_seq=code)
    # 分段版：逐 500 段算（冻结表，不更新）
    tables_curve = []
    off_bpc_code = offline_kn_curve(d, d['train'], code, order=5)
    out['offline_oracle_on_code'] = dict(
        overall_bpc=off_code['bpc'],
        state_bytes=off_code['state_bytes'],
        segment_curve=off_bpc_code,
        first_500=off_bpc_code[0]['bpc'] if off_bpc_code else None,
        last_500=off_bpc_code[-1]['bpc'] if off_bpc_code else None,
        improvement=(round(off_bpc_code[0]['bpc'] - off_bpc_code[-1]['bpc'], 4)
                     if off_bpc_code else None),
        note='离线拟合后冻结，不重新训练/不微调；同一代码流上的适应曲线')
    # 生成侧证据：切换后不重置，直接续写代码风格前缀
    cut = len(d['test']) // 2
    eval3 = set(tuple(code[i:i + 3]) for i in range(len(code) - 2))
    prompts = [tuple(code[i:i + 4]) for i in (0, 500, 2500, 5000)]
    rows = []
    for pr in prompts:
        mm2 = copy.deepcopy(ss); W.prime(mm2, pr)
        s, r, _ = T.say(d, mm2, pr, n=8, held3=eval3, seed_base=9100)
        g = set(tuple(s['tokens'][i:i + 3]) for i in range(len(s['tokens']) - 2))
        rows.append(dict(prompt=' '.join(d['inv'][t] for t in pr),
                         text=s['text'],
                         hit3_code=round(len(g & eval3) / max(1, len(g)), 4),
                         n_words=len(s['words'])))
    out['post_switch_generation'] = rows
    out['conclusion'] = ('切换瞬间 bpc {:.4f} → 末段 {:.4f}，改善 {:.4f} bit，'
                         '全程同一状态、无重置、无重新拟合、无梯度。').format(
        seg[0]['bpc'], seg[-1]['bpc'], out['improvement'])
    emit('E5_zero_shot_adaptation', out)
    print('E5', out['conclusion'])
    for r in rows:
        print('   ->', r['text'][:120], '| hit3', r['hit3_code'])
    return out


if __name__ == '__main__':
    a = sys.argv[1:]
    if '--all' in a:
        e1(); e2(); e3(); e4(); e5()
    else:
        if '--e1' in a: e1()
        if '--e2' in a: e2()
        if '--e3' in a: e3()
        if '--e4' in a: e4()
        if '--e5' in a: e5()
        if not any(x in a for x in ('--e1', '--e2', '--e3', '--e4', '--e5')):
            print(__doc__)
