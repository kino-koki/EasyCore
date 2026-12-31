#!/usr/bin/env python3
"""第六轮：纯净轴成因分解 + 只用训练流信息的组合泛化测试。

    python generalize.py
"""
import os
import sys
import json
import math
import time
import copy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up5', '/data/workspace/power_up4',
           '/data/workspace/power_up3', '/data/workspace/power_up2',
           '/data/workspace/power_up', '/data/workspace/makes_it_speak',
           '/data/workspace/easy_land', '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4        # noqa: E402
import power_judge2 as PJ       # noqa: E402
import round3b as RB            # noqa: E402
import data_axis as DA          # noqa: E402
import final_tune3 as FT        # noqa: E402
import speak_words as W         # noqa: E402
import talk as T                # noqa: E402

EVID = os.path.join(HERE, 'evidence')


def g3(text, wd):
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]
    return set(tuple(tt[i:i + 3]) for i in range(len(tt) - 2))


def build_sets(d, wd, eval3, held4):
    tt = [wd['idx'].get(t.lower(), 0) for t in W.tokenize(d['train_text'])]
    train3 = set(tuple(tt[i:i + 3]) for i in range(len(tt) - 2))
    pure = eval3 - train3
    pure4 = set(x for x in held4
                if x[:3] not in train3 and x[1:] not in train3)
    rank3 = set(tuple(wd['train'][i:i + 3])
                for i in range(len(wd['train']) - 2))
    return dict(train3=train3, rank3=rank3, pure=pure, pure4=pure4)


def annotate(pool, wd, sets):
    """给每个候选标注 novelty（只用训练流 rank3/train3），不碰评估集。"""
    for cands in pool.values():
        for c in cands:
            g = g3(c['text'], wd)
            c['g3'] = g
            c['novelty_rank3'] = 1.0 - len(g & sets['rank3']) / max(1, len(g))
            c['novelty_train3'] = 1.0 - len(g & sets['train3']) / max(1, len(g))
            c['n_novel'] = len(g - sets['train3'])
    return pool


def pool_diagnosis(pool, wd, sets, eval3, pure):
    """成因分解：池子里到底有没有含 pure 的候选（诊断上界，不用于生成）。"""
    n_groups, n_cands = len(pool), sum(len(v) for v in pool.values())
    cands_with_pure, union_pure, union_novel = 0, set(), set()
    best_possible_pure = 0
    for cands in pool.values():
        gp = 0
        for c in cands:
            h = c['g3'] & pure
            if h:
                cands_with_pure += 1
                union_pure |= h
                gp = max(gp, len(h) / max(1, len(c['g3'])))
            union_novel |= (c['g3'] - sets['train3'])
        best_possible_pure += gp
    return dict(n_groups=n_groups, n_cands=n_cands,
                n_cands_with_pure=cands_with_pure,
                cands_with_pure_ratio=round(cands_with_pure / n_cands, 4),
                union_pure_3grams=len(union_pure),
                union_novel_3grams=len(union_novel),
                novel_in_pure=len(union_novel & pure),
                novel_real_ratio=round(len(union_novel & pure) /
                                       max(1, len(union_novel)), 4),
                oracle_pure_hit3_upper=round(best_possible_pure / n_groups, 4),
                note='oracle 上界是诊断用（引用了评估集），绝不用于生成/重排/默认配置')


def evaluate(pool, wd, eval3, held4, bl, bl_pure, sets,
             w_novel=0.0, w_end=0.08, w_copy=0.0, n_cands=24, ref6=None):
    rows = []
    for (ptxt, sd), cands in pool.items():
        scored = []
        for c in cands[:n_cands]:
            r = c['rank']
            sc = (r['score']
                  + w_end * (1.0 if FT.ends_sentence(c['text']) else 0.0)
                  + w_novel * c['novelty_rank3']
                  - w_copy * (0.0 if ref6 is None else
                              RB.copy_ratio(c, wd, ref6)))
            scored.append((sc, c, r))
        scored.sort(key=lambda x: -x[0])
        _, c, r = scored[0]
        js = PJ.to_word_s(r['text'], wd)
        jf = T.judge_one(wd, js, eval3, held4, bl['unigram'])
        jp = T.judge_one(wd, js, sets['pure'], sets['pure4'],
                         bl_pure['unigram'])
        novel = c['g3'] - sets['train3']
        rows.append(dict(prompt=ptxt, seed=sd, text=r['text'],
                         full_hit3=jf['G4_hit3'], pure_hit3=jp['G4_hit3'],
                         ALL=jf['ALL'], pure_ALL=jp['ALL'],
                         novelty=c['novelty_rank3'],
                         n_novel=len(novel),
                         n_pure_hits=len(novel & sets['pure']),
                         novel_real_ratio=round(len(novel & sets['pure']) /
                                                max(1, len(novel)), 4),
                         G1=jf['G1'], G2=jf['G2'], G3=jf['G3'], G4=jf['G4']))
    n = len(rows)
    fv = np.array([r['full_hit3'] for r in rows], np.float64)
    pv = np.array([r['pure_hit3'] for r in rows], np.float64)
    nv = np.array([r['novelty'] for r in rows], np.float64)
    rng = np.random.default_rng(20261231)
    bf = rng.choice(fv, (10000, n), replace=True).mean(1)
    bp = rng.choice(pv, (10000, n), replace=True).mean(1)
    return dict(w_novel=w_novel, w_end=w_end, n_cands=n_cands,
                ALL=round(sum(r['ALL'] for r in rows) / n, 3),
                g1=round(sum(r['G1'] for r in rows) / n, 3),
                g2=round(sum(r['G2'] for r in rows) / n, 3),
                g3=round(sum(r['G3'] for r in rows) / n, 3),
                g4=round(sum(r['G4'] for r in rows) / n, 3),
                full_hit3=round(float(fv.mean()), 4),
                full_ci=[round(float(np.percentile(bf, 2.5)), 4),
                         round(float(np.percentile(bf, 97.5)), 4)],
                pure_hit3=round(float(pv.mean()), 4),
                pure_ci=[round(float(np.percentile(bp, 2.5)), 4),
                         round(float(np.percentile(bp, 97.5)), 4)],
                pure_pos=int((pv > bl_pure['unigram']).sum()),
                pure_ALL=round(sum(r['pure_ALL'] for r in rows) / n, 3),
                mean_novelty=round(float(nv.mean()), 4),
                mean_n_novel=round(float(np.mean([r['n_novel'] for r in rows])), 2),
                mean_n_pure_hits=round(float(np.mean(
                    [r['n_pure_hits'] for r in rows])), 3),
                mean_novel_real_ratio=round(float(np.mean(
                    [r['novel_real_ratio'] for r in rows])), 4),
                rows=rows)


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    sets = build_sets(d, wd, eval3, held4)
    bl_full = T.baselines_eval(wd, eval3, n=50)
    bl_pure = T.baselines_eval(wd, sets['pure'], n=50)
    t0 = time.time(); m = B4.learn(d, verbose=False)
    boot = time.time() - t0
    print('[boot] {:.1f}s V={} state={}B'.format(boot, d['V'], m.state_bytes))
    print('[sets] eval3={} train3={} rank3={} pure={} pure4={} '
          'bl_pure={}'.format(len(eval3), len(sets['train3']),
                              len(sets['rank3']), len(sets['pure']),
                              len(sets['pure4']), bl_pure))

    pool = RB.build_pool_train(d, m, wd, rank3, ps, n=24)
    annotate(pool, wd, sets)
    diag = pool_diagnosis(pool, wd, sets, eval3, sets['pure'])
    print('\n[pool diagnosis]')
    for k, v in diag.items():
        print('  ', k, v)

    print('\n[generalization sweep]')
    configs = []
    for wn in (0.0, 0.1, 0.3, 0.6, 1.0, 2.0):
        r = evaluate(pool, wd, eval3, held4, bl_full, bl_pure, sets,
                     w_novel=wn)
        configs.append({k: v for k, v in r.items() if k != 'rows'})
        print('wn={:.1f} ALL={} full={} pure={:.4f} pure_pos={} '
              'novelty={:.4f} n_novel={:.1f} n_pure={:.3f} '
              'novel_real={:.4f}'.format(
                  wn, r['ALL'], r['full_hit3'], r['pure_hit3'],
                  r['pure_pos'], r['mean_novelty'], r['mean_n_novel'],
                  r['mean_n_pure_hits'], r['mean_novel_real_ratio']))
    out = dict(mode='generalize',
               setup=dict(V=d['V'], boot_s=round(boot, 1),
                          state_bytes=int(m.state_bytes),
                          baselines_full=bl_full, baselines_pure=bl_pure,
                          eval3=len(eval3), train3=len(sets['train3']),
                          rank3=len(sets['rank3']), pure=len(sets['pure']),
                          prompts=len(ps)),
               pool_diagnosis=diag, configs=configs,
               note='novelty 只用训练流 rank3/train3；评估集绝不参与生成或重排；'
                    'oracle 上界仅诊断用；主判据一字未改')
    json.dump(out, open(os.path.join(EVID, 'generalize.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] generalize.json')
    return out


if __name__ == '__main__':
    main()
