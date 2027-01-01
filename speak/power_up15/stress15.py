#!/usr/bin/env python3
"""第十五轮 T2/T3：4 seed × 32 轮长会话压力终检 + 长文高阶命中诊断。

    python stress15.py
"""
import os
import sys
import json
import time
import copy
import resource
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up14', '/data/workspace/power_up13',
           '/data/workspace/power_up12', '/data/workspace/power_up11',
           '/data/workspace/power_up10', '/data/workspace/power_up9',
           '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ready_final3 as RF        # noqa: E402
import repair12 as R             # noqa: E402
import detok13 as D              # noqa: E402
import sym14 as S                # noqa: E402
import power14 as P              # noqa: E402
import data_axis as DA           # noqa: E402
import power_judge2 as PJ        # noqa: E402
import talk as T                 # noqa: E402
import speak_words as W          # noqa: E402

EVID = os.path.join(HERE, 'evidence')
N_ROUNDS = 32
SEEDS = [51000 + sd * 997 for sd in range(4)]


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    tv = R.train_vocab(d)
    sr = S.train_sym_rules(d['train_text'],
                           D.train_punct_rules(d['train_text']))
    seq = list(wd['train'])
    train4 = set(tuple(seq[i:i + 4]) for i in range(len(seq) - 3))

    print('=== boot once ===', flush=True)
    t0 = time.time()
    base = RF.ReadyFinal3(verbose=False)
    boot = time.time() - t0
    print('[boot {:.2f}s state={}B]'.format(boot, base.m.state_bytes), flush=True)

    # ---------- T2 长会话压力 ----------
    print('\n=== T2: 4 seeds x 32 rounds = 128 groups ===', flush=True)
    rows = []
    for sd in range(4):
        r = copy.deepcopy(base)
        texts = []
        tseed = time.time()
        for j in range(N_ROUNDS):
            prompt = RF.CHAT_PROMPTS[j % len(RF.CHAT_PROMPTS)]
            seed = SEEDS[sd] + j * 131
            t1 = time.time()
            s = r.sentence(prompt=prompt, seed=seed)
            ms = (time.time() - t1) * 1000
            js = PJ.to_word_s(s, wd)
            jd = T.judge_one(wd, js, eval3, held4, bl['unigram'])
            texts.append(s)
            rows.append(dict(seed=sd, round=j, text=s,
                             latency_ms=round(ms, 1), ALL=jd['ALL'],
                             G1=jd['G1'], G2=jd['G2'], G3=jd['G3'],
                             G4=jd['G4'], hit3=jd['G4_hit3'],
                             unk=R.unk_ratio(s, tv),
                             punct=D.punct_metrics(s, r.pr['rules'])['attach_consistency'],
                             sym=S.sym_metrics(s, r.pr['rules'])['sym_attach'],
                             state_bytes=int(r.m.state_bytes)))
        # 复读：相邻轮次完全相同串
        rep_adj = sum(1 for a, b in zip(texts, texts[1:]) if a == b)
        # 串内周期（简易：3-gram 重复占比）
        cyc = []
        for t in texts:
            tk = W.tokenize(t)
            gl = [tuple(tk[i:i + 3]) for i in range(len(tk) - 2)]
            cyc.append(1 - len(set(gl)) / max(1, len(gl)))
        print('  seed {} done ({:.1f}s) state_const={} adj_dup={} '
              'mean_cyc={:.4f}'.format(
                  sd, time.time() - tseed,
                  len(set(x['state_bytes'] for x in rows
                          if x['seed'] == sd)) == 1,
                  rep_adj, float(np.mean(cyc))), flush=True)

    def seg(a, b):
        x = [r for r in rows if a <= r['round'] < b]
        return dict(rounds='{}-{}'.format(a + 1, b), n=len(x),
                    ALL=round(sum(r['ALL'] for r in x) / len(x), 4),
                    g4=round(sum(r['G4'] for r in x) / len(x), 4),
                    hit3=round(float(np.mean([r['hit3'] for r in x])), 4),
                    unk=round(float(np.mean([r['unk'] for r in x])), 4),
                    punct=round(float(np.mean([r['punct'] for r in x])), 4),
                    sym=round(float(np.mean([r['sym'] for r in x])), 4),
                    latency_ms=round(float(np.mean(
                        [r['latency_ms'] for r in x])), 1))
    segs = [seg(a, a + 8) for a in (0, 8, 16, 24)]
    print('\n  [segment drift]')
    for s in segs:
        print('   ', s)

    # 相邻复读 / 状态恒定
    dup_total = 0
    for sd in range(4):
        tx = [r['text'] for r in rows if r['seed'] == sd]
        dup_total += sum(1 for a, b in zip(tx, tx[1:]) if a == b)
    state_const = len(set(r['state_bytes'] for r in rows)) == 1
    # 时延首段 vs 末段配对
    la = np.array([r['latency_ms'] for r in rows if r['round'] < 8])
    lb = np.array([r['latency_ms'] for r in rows if r['round'] >= 24])
    rng = np.random.default_rng(20270101)
    # 不同长度，用均值差 + CI（各自重采样）
    d = rng.choice(lb, (10000, len(lb)), replace=True).mean(1) - \
        rng.choice(la, (10000, len(la)), replace=True).mean(1)
    lat_stat = dict(mean_diff_ms=round(float(lb.mean() - la.mean()), 1),
                    ci95=[round(float(np.percentile(d, 2.5)), 1),
                          round(float(np.percentile(d, 97.5)), 1)])
    stable = bool(state_const and all(s['ALL'] == 1.0 for s in segs)
                  and all(s['unk'] == 0.0 for s in segs))
    print('\n  [overall] groups={} state_const={} adj_dup={} '
          'lat_first_vs_last={} stable={}'.format(
              len(rows), state_const, dup_total, lat_stat, stable), flush=True)

    # ---------- T3 长文逐句高阶诊断（只读） ----------
    print('\n=== T3: long-text per-sentence h4 vs hit4 (diagnostic) ===', flush=True)
    r = copy.deepcopy(base)
    t0 = time.time()
    lg = r.long(n_sentences=24)
    wall = time.time() - t0
    txt = lg['text']
    # 按训练流句末规则切句（只读）
    parts, cur = [], []
    for t in W.tokenize(txt):
        cur.append(t)
        if t in '.!?':
            parts.append(cur); cur = []
    if cur: parts.append(cur)
    diag = []
    for p in parts:
        ids = [wd['idx'].get(t.lower(), 0) for t in p]
        g4 = [tuple(ids[i:i + 4]) for i in range(max(0, len(ids) - 3))]
        if not g4:
            continue
        h4 = sum(1 for g in g4 if g in train4) / len(g4)
        hit4 = sum(1 for g in g4 if g in held4) / len(g4)
        diag.append(dict(n=len(p), h4=round(h4, 4), hit4=round(hit4, 4)))
    a = np.array([x['h4'] for x in diag], np.float64)
    b = np.array([x['hit4'] for x in diag], np.float64)
    corr = round(float(np.corrcoef(a, b)[0, 1]), 4) if len(a) > 2 else None
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(txt)]
    gall = [tuple(tt[i:i + 4]) for i in range(len(tt) - 3)]
    print('  sentences={} words={} wall={:.1f}s parts={} corr(h4,hit4)={} '
          'mean_h4={:.4f} mean_hit4={:.4f} overall_hit4={:.4f}'.format(
              lg['n_sentences'], lg['n_words'], wall, len(parts), corr,
              float(a.mean()), float(b.mean()),
              sum(1 for g in gall if g in held4) / max(1, len(gall))), flush=True)
    print('  head:', txt[:240], flush=True)

    out = dict(mode='stress15',
               setup=dict(boot_s=round(boot, 2), n_rounds=N_ROUNDS,
                          n_seeds=4, groups=len(rows),
                          state_bytes=int(base.m.state_bytes)),
               segments=segs,
               overall=dict(state_constant=state_const,
                            adjacent_duplicates=dup_total,
                            latency_first_vs_last=lat_stat,
                            stable=stable),
               long_diagnostic=dict(n_sentences=lg['n_sentences'],
                                    n_words=lg['n_words'],
                                    wall_s=round(wall, 1),
                                    n_parts=len(parts),
                                    corr_h4_hit4=corr,
                                    mean_h4=round(float(a.mean()), 4),
                                    mean_hit4=round(float(b.mean()), 4),
                                    per_sentence=diag,
                                    head=txt[:400]),
               peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               note='T2 每 seed 从同一初始状态 deepcopy 出发；'
                    'T3 为只读诊断，不参与生成/重排；主判据一字未改；'
                    'replay=original 默认不变',
               rows=rows)
    json.dump(out, open(os.path.join(EVID, 'stress15.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] stress15.json', flush=True)
    return out


if __name__ == '__main__':
    main()
