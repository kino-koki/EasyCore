#!/usr/bin/env python3
"""第十二轮 b：用第十一轮发现的唯一有效信号（训练流计数命中）驱动造词修复。

    python ngram_repair.py
"""
import os
import sys
import json
import time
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

import repair12 as R             # noqa: E402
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


def to_id(tokens, wd):
    return [wd['idx'].get(t.lower(), 0) for t in tokens]


class NGramRepairer:
    """选词只引用训练流：rank3（训练流 3-gram）+ 词表频次 + 编辑距离。

    依据第十一轮相关性判决：训练流 score3 ↔ full_hit3 = 0.6101/0.6688
    （强正相关），而模型似然几乎正交/微负。所以这里用「替换后能形成多少
    训练流已见 3-gram」作为选词信号，而不是似然或纯形态相似度。
    """
    def __init__(self, tv, rank3, wd, topk=8):
        self.tv, self.rank3, self.wd = tv, rank3, wd
        self.words = sorted(tv['vocab'])
        self.freq = tv['freq']
        self.topk = int(topk)
        self.cache = {}
        self.state_bytes = tv['state_bytes']
        self.note = ('只读：训练流词表 + 训练流 3-gram（rank3 已在重排路径中，'
                     '不新增常驻状态）；候选由编辑距离即时派生、不落盘')

    def _cands(self, t):
        scored = sorted(self.words, key=lambda w: (R.lev(t, w), -self.freq[w], w))
        return scored[:self.topk]

    def __call__(self, text):
        toks = W.tokenize(text)
        ids = to_id(toks, self.wd)
        out, n_unk, n_rep = list(toks), 0, 0
        for i, t in enumerate(toks):
            key = t.lower()
            if key in self.tv['vocab']:
                continue
            n_unk += 1
            if key not in self.cache:
                best = None
                for w in self._cands(key):
                    wi = self.wd['idx'].get(w, 0)
                    # 三个含 i 的 3-gram 窗口，替换后是否 ∈ rank3
                    hit = 0
                    for a, b, c in ((i - 2, i - 1, i), (i - 1, i, i + 1),
                                    (i, i + 1, i + 2)):
                        if a < 0 or c >= len(ids):
                            continue
                        tri = (wi if a == i else ids[a],
                               wi if b == i else ids[b],
                               wi if c == i else ids[c])
                        hit += 1 if tri in self.rank3 else 0
                    score = (hit, -R.lev(key, w), self.freq[w])
                    if best is None or score > best[0]:
                        best = (score, w)
                self.cache[key] = best[1] if best else None
            w = self.cache[key]
            if w is not None and w != key:
                out[i] = w; n_rep += 1
        return dict(text=' '.join(out), n_tokens=len(toks),
                    n_unk=n_unk, n_repaired=n_rep)


# 让 judge_rows 接受任意带 .mode 的 callable
class Mode:
    def __init__(self, name, fn):
        self.mode, self.fn = name, fn
    def __call__(self, text):
        return self.fn(text)


def long_and_chat(dd, m, wd, eval3, held4, bl, rank3, ps, rep, tv):
    """长文 6 trials×24 句 + 连续 8 轮 chat：修复只作用于展示串。"""
    # 长文：LE.one 内部生成，无法直接注入后处理 → 用同机制的独立链
    # 这里改为对 LE.one 的 text 做修复，并重新算 hit3（评估诊断）
    rows = []
    for sd in range(6):
        one = LE.one(dd, m, wd, eval3, held4, bl, rank3, ps, sd, 24)
        r = rep(one['text'])
        txt = r['text']
        tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(txt)]
        gl = [tuple(tt[i:i + 3]) for i in range(len(tt) - 2)]
        h3 = sum(1 for g in gl if g in eval3) / max(1, len(gl))
        gl4 = [tuple(tt[i:i + 4]) for i in range(len(tt) - 3)]
        h4 = sum(1 for g in gl4 if g in held4) / max(1, len(gl4))
        rows.append(dict(hit3=round(h3, 4), hit4=round(h4, 4),
                         n_words=len(txt.split()),
                         unk_ratio=R.unk_ratio(txt, tv),
                         coherent=one.get('coherent', None)))
    return dict(rows=rows,
                mean_hit3=round(float(np.mean([x['hit3'] for x in rows])), 4),
                mean_hit4=round(float(np.mean([x['hit4'] for x in rows])), 4),
                mean_words=round(float(np.mean([x['n_words'] for x in rows])), 1),
                mean_unk=round(float(np.mean([x['unk_ratio'] for x in rows])), 4),
                note='展示串修复后重算命中（评估诊断）；模型状态未回写')


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    bi, g4 = O9.train_grams(wd)
    ref6 = RB.train_6grams(wd)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    tv = R.train_vocab(d)

    t0 = time.time()
    m = Easy(V=dd['V'], **dict(B4.CFG))
    for tt in dd['train']:
        m.observe(int(tt))
    boot = time.time() - t0
    t1 = time.time()
    pool = RB.build_pool_train(dd, m, wd, rank3, ps, n=32)
    pool_s = time.time() - t1
    O9.annotate(pool, wd, bi, g4, ref6)
    print('[boot {:.2f}s pool {:.1f}s rank3={} vocab={}]'.format(
        boot, pool_s, len(rank3), tv['n_distinct']), flush=True)

    long_ref = 0.4441
    modes = {
        'none': None,
        'lev': R.Repairer(tv, 'lev'),
        'random': R.Repairer(tv, 'random'),
        'freq': R.Repairer(tv, 'freq'),
        'ngram8': Mode('ngram8', NGramRepairer(tv, rank3, wd, topk=8)),
        'ngram16': Mode('ngram16', NGramRepairer(tv, rank3, wd, topk=16)),
    }
    rows = []
    for name, rep in modes.items():
        t2 = time.time()
        r = R.judge_rows(pool, wd, eval3, held4, bl_full, bl_pure, sets,
                         R.CFG, rep, tv, long_ref, boot,
                         int(m.state_bytes) + (tv['state_bytes'] if rep else 0),
                         pool_s, 0.0)
        wall = time.time() - t2
        r['repair_wall_s'] = round(wall, 2)
        rows.append({k: v for k, v in r.items() if k != 'rows'})
        print('  {:9s} ALL={} g4={} full={:.4f} pure={:.4f} unk={:.4f} '
              'unk0={:.3f} union={} U={:.4f} ({:.2f}s)'.format(
                  name, r['ALL'], r['g4'], r['full_hit3'], r['pure_hit3'],
                  r['mean_unk_ratio'], r['unk_zero_rate'],
                  r['union_distinct_3grams'], r['U'], wall), flush=True)

    # 最优 ngram 模式的长文确认
    cand = max([r for r in rows if r['mode'].startswith('ngram')],
               key=lambda x: (x['ALL'], x['full_hit3']))
    print('\n[best ngram mode]', cand['mode'], flush=True)
    rep = modes[cand['mode']]
    lc = long_and_chat(dd, m, wd, eval3, held4, bl, rank3, ps, rep, tv)
    print('[long 6 trials] hit3={} hit4={} words={} unk={:.4f}'.format(
        lc['mean_hit3'], lc['mean_hit4'], lc['mean_words'], lc['mean_unk']),
        flush=True)

    # 文本样例
    texts = []
    for (ptxt, sd), cands in list(pool.items())[:4]:
        scored = sorted(cands[:16], key=lambda c: -(
            c['f']['score3'] - (R.CFG['w_unk'] - .25) * c['f']['unk_ratio']
            + R.CFG['w_end'] * c['f']['ends'] - R.CFG['w_copy'] * c['f']['copy']
            + R.CFG['w_bi'] * c['f']['bi']))
        t = scored[0]['text']
        texts.append(dict(prompt=ptxt, before=t, after=rep(t)['text'],
                          lev=R.Repairer(tv, 'lev')(t)['text']))
    print('\n[text samples]')
    for x in texts:
        print('  before:', x['before'])
        print('  ngram :', x['after'])
        print('  lev   :', x['lev'])

    out = dict(mode='ngram_repair', cfg_rerank=R.CFG,
               train_vocab=dict(n_distinct=tv['n_distinct'],
                                state_bytes=tv['state_bytes']),
               setup=dict(boot_s=round(boot, 2), pool_wall_s=round(pool_s, 1),
                          rank3_size=len(rank3),
                          state_model=int(m.state_bytes)),
               signal_note=('第十一轮相关性判决：训练流 score3 ↔ full_hit3 = '
                            '0.6101(100M)/0.6688(5.5M)，模型似然几乎正交/微负；'
                            '故用训练流 3-gram 命中驱动选词'),
               rows=rows, best_mode=cand['mode'], long_confirm=lc,
               text_samples=texts,
               reference_round9=dict(ALL=1.0, full=0.6136, pure=0.0144,
                                     U=0.9077, long_hit3=0.4441),
               note='rank3 已在重排路径中，不新增常驻状态；'
                    '修复只作用于展示串，不回写模型状态；主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'ngram_repair.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] ngram_repair.json')
    return out


if __name__ == '__main__':
    main()
