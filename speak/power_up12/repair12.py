#!/usr/bin/env python3
"""第十二轮：训练流词表造词修复（解码层后处理）+ 三对照 + 同尺子验收。

    python repair12.py
"""
import os
import sys
import json
import time
import copy
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up11', '/data/workspace/power_up10',
           '/data/workspace/power_up9', '/data/workspace/power_up8',
           '/data/workspace/power_up7', '/data/workspace/power_up6',
           '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4         # noqa: E402
import data_axis as DA           # noqa: E402
import generalize as G           # noqa: E402
import opt9 as O9                # noqa: E402
import round3b as RB             # noqa: E402
import power_judge2 as PJ        # noqa: E402
import long_extend as LE         # noqa: E402
import speak_words as W          # noqa: E402
import talk as T                 # noqa: E402
from easy_adapt import Easy      # noqa: E402

EVID = os.path.join(HERE, 'evidence')

CFG = dict(n_cands=16, w_copy=0.6, w_end=0.08, w_unk=0.25,
           w_bi=0.2, w_4=0.0, w_len=0.0)

W_U = dict(ALL=0.30, full=0.20, long=0.15, div=0.10, pure=0.05,
           boot=0.10, state=0.10)
DIV_BASE = 0.9976


def train_vocab(d):
    """训练流合法词表：只来自 byte_corpus5.train_text，绝不引用评估集。"""
    c = Counter(t.lower() for t in W.tokenize(d['train_text']))
    vocab = set(c)
    state_bytes = sum(len(t.encode('utf-8')) + 1 for t in vocab)
    return dict(counter=c, vocab=vocab, freq=c,
                n_distinct=len(vocab), state_bytes=int(state_bytes),
                note='只读解析表；来自训练流原文切词；不引用任何评估集信息')


def lev(a, b):
    """归一化编辑距离（纯闭式，无学习）。"""
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[lb] / max(la, lb)


class Repairer:
    def __init__(self, tv, mode='lev'):
        self.tv, self.mode = tv, mode
        self.words = sorted(tv['vocab'])
        self.freq = tv['freq']
        self.cache = {}
        # 频次排序的确定性列表（对照 b 用）
        self.by_freq = sorted(self.words, key=lambda w: (-self.freq[w], w))
        self.rng = np.random.default_rng(20270101)

    def _map(self, t):
        if t in self.cache:
            return self.cache[t]
        if self.mode == 'random':
            w = self.words[int(self.rng.integers(0, len(self.words)))]
        elif self.mode == 'freq':
            w = self.by_freq[0]
        else:  # lev
            best, bw = 9.9, None
            for w in self.words:
                v = lev(t, w)
                if v < best - 1e-12 or (abs(v - best) <= 1e-12 and bw is not None
                                        and (self.freq[w], -ord(w[0]) if w else 0)
                                        > (self.freq[bw], -ord(bw[0]) if bw else 0)):
                    best, bw = v, w
            w = bw
        self.cache[t] = (w, best if self.mode == 'lev' else None)
        return self.cache[t]

    def __call__(self, text):
        """按 W.tokenize 的边界替换；保留标点/空白结构。"""
        toks = W.tokenize(text)
        out, n_unk, n_rep = [], 0, 0
        for t in toks:
            key = t.lower()
            if key in self.tv['vocab']:
                out.append(t)
            else:
                n_unk += 1
                w, _ = self._map(key)
                if w is not None and w != key:
                    n_rep += 1
                    out.append(w)
                else:
                    out.append(t)
        return dict(text=' '.join(out), n_tokens=len(toks),
                    n_unk=n_unk, n_repaired=n_rep)


def unk_ratio(text, tv):
    tt = W.tokenize(text)
    return sum(1 for t in tt if t.lower() not in tv['vocab']) / max(1, len(tt))


def judge_rows(pool, wd, eval3, held4, bl_full, bl_pure, sets,
               cfg, rep, tv, long_hit3, boot, state, pool_s, wall_repair):
    """同 opt9.evaluate，唯一新增：判据之前做解码层修复。"""
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for c in cands[:cfg['n_cands']]:
            f = c['f']
            sc = (f['score3']
                  - (cfg['w_unk'] - 0.25) * f['unk_ratio']
                  + cfg['w_end'] * f['ends']
                  - cfg['w_copy'] * f['copy']
                  + cfg['w_bi'] * f['bi']
                  + cfg['w_4'] * f['g4']
                  + cfg['w_len'] * f['length'])
            scored.append((sc, c))
        scored.sort(key=lambda x: -x[0])
        c = scored[0][1]
        r = rep(c['text']) if rep is not None else dict(text=c['text'], n_unk=None)
        js = PJ.to_word_s(r['text'], wd)
        jf = T.judge_one(wd, js, eval3, held4, bl_full['unigram'])
        jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                         bl_pure['unigram'])
        tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(r['text'])]
        gl = [tuple(tt[i:i + 3]) for i in range(len(tt) - 2)]
        rows.append(dict(ALL=jf['ALL'], G1=jf['G1'], G2=jf['G2'],
                         G3=jf['G3'], G4=jf['G4'],
                         full=jf['G4_hit3'], pure=jp['G4_hit3'],
                         div=len(set(gl)) / max(1, len(gl)),
                         unk=unk_ratio(r['text'], tv), g3=set(gl)))
    n = len(rows)
    fv = np.array([r['full'] for r in rows], np.float64)
    pv = np.array([r['pure'] for r in rows], np.float64)
    dv = np.array([r['div'] for r in rows], np.float64)
    uv = np.array([r['unk'] for r in rows], np.float64)
    union = set()
    for r in rows:
        union |= r['g3']
    rng = np.random.default_rng(20270101)
    bf = rng.choice(fv, (10000, n), replace=True).mean(1)
    terms = dict(ALL=min(1.0, sum(r['ALL'] for r in rows) / n),
                 full=min(1.0, fv.mean() / 0.7325),
                 long=min(1.0, long_hit3 / 0.5292),
                 div=min(1.0, dv.mean() / DIV_BASE),
                 pure=min(1.0, pv.mean() / 0.04594771241830065),
                 boot=min(1.0, 14.0 / boot),
                 state=min(1.0, 5505544 / state))
    u = sum(W_U[k] * terms[k] for k in W_U)
    return dict(mode=(rep.mode if rep is not None else 'none'),
                ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                g1=round(sum(r['G1'] for r in rows) / n, 3),
                g2=round(sum(r['G2'] for r in rows) / n, 3),
                g3=round(sum(r['G3'] for r in rows) / n, 3),
                g4=round(sum(r['G4'] for r in rows) / n, 3),
                full_hit3=round(float(fv.mean()), 4),
                full_ci=[round(float(np.percentile(bf, 2.5)), 4),
                         round(float(np.percentile(bf, 97.5)), 4)],
                pure_hit3=round(float(pv.mean()), 4),
                mean_distinct_ratio=round(float(dv.mean()), 4),
                union_distinct_3grams=len(union),
                mean_unk_ratio=round(float(uv.mean()), 4),
                unk_zero_rate=round(float((uv == 0).mean()), 4),
                U=round(u, 4), boot_s=round(boot, 1),
                state_bytes=int(state), pool_wall_s=round(pool_s, 1),
                repair_wall_s=round(wall_repair, 2), rows=rows)


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    bi, g4 = O9.train_grams(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    tv = train_vocab(d)
    print('[train vocab] distinct={} state={} B note={}'.format(
        tv['n_distinct'], tv['state_bytes'], tv['note']), flush=True)

    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    t1 = time.time()
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    pool_s = time.time() - t1
    O9.annotate(pool, wd, bi, g4, ref6)
    print('[boot {:.2f}s pool {:.1f}s]'.format(boot, pool_s), flush=True)

    long_ref = 0.4441   # 第九轮 6 trials x 24 句同口径
    out_rows = []
    for mode in ('none', 'lev', 'random', 'freq'):
        rep = None if mode == 'none' else Repairer(tv, mode)
        t2 = time.time()
        r = judge_rows(pool, wd, eval3, held4, bl_full, bl_pure, sets,
                       CFG, rep, tv, long_ref, boot,
                       int(m.state_bytes) + (tv['state_bytes'] if rep else 0),
                       pool_s, 0.0)
        wall = time.time() - t2
        r['repair_wall_s'] = round(wall, 2)
        out_rows.append({k: v for k, v in r.items() if k != 'rows'})
        print('  mode={:6s} ALL={} g1..g4={}/{}/{}/{} full={:.4f} '
              'pure={:.4f} unk={:.4f} unk0={:.3f} union={} U={:.4f}'.format(
                  mode, r['ALL'], r['g1'], r['g2'], r['g3'], r['g4'],
                  r['full_hit3'], r['pure_hit3'], r['mean_unk_ratio'],
                  r['unk_zero_rate'], r['union_distinct_3grams'], r['U']),
              flush=True)
        # 样例
        for rr in r['rows'][:3]:
            pass

    # 样例对比（前 4 组）
    base = judge_rows(pool, wd, eval3, held4, bl_full, bl_pure, sets,
                      CFG, None, tv, long_ref, boot, int(m.state_bytes),
                      pool_s, 0.0)
    lev = judge_rows(pool, wd, eval3, held4, bl_full, bl_pure, sets,
                     CFG, Repairer(tv, 'lev'), tv, long_ref, boot,
                     int(m.state_bytes) + tv['state_bytes'], pool_s, 0.0)
    # 直接从池里取选中文本做文本样例
    texts = []
    for (ptxt, sd), cands in list(pool.items())[:4]:
        scored = sorted(cands[:16], key=lambda c: -(
            c['f']['score3'] - (CFG['w_unk'] - .25) * c['f']['unk_ratio']
            + CFG['w_end'] * c['f']['ends'] - CFG['w_copy'] * c['f']['copy']
            + CFG['w_bi'] * c['f']['bi']))
        t = scored[0]['text']
        texts.append(dict(prompt=ptxt, before=t,
                          after=Repairer(tv, 'lev')(t)['text']))
    print('\n[text samples]')
    for x in texts:
        print('  before:', x['before'])
        print('  after :', x['after'])

    out = dict(mode='repair12', cfg_rerank=CFG,
               train_vocab=dict(n_distinct=tv['n_distinct'],
                                state_bytes=tv['state_bytes'], note=tv['note']),
               setup=dict(boot_s=round(boot, 2), pool_wall_s=round(pool_s, 1),
                          state_model=int(m.state_bytes),
                          long_hit3_ref=long_ref,
                          baselines_full=bl_full, baselines_pure=bl_pure),
               rows=out_rows, text_samples=texts,
               reference_round9=dict(ALL=1.0, full=0.6136, pure=0.0144,
                                     U=0.9077, unk_ratio_chat=0.2021),
               note='修复只用训练流合法词表 + 编辑距离；'
                    '不改模型/重排/解码采样；主判据一字未改；'
                    'random/freq 为排除"随便换词也行"的对照')
    json.dump(out, open(os.path.join(EVID, 'repair12.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] repair12.json')
    return out


if __name__ == '__main__':
    main()
