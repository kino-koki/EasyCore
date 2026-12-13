#!/usr/bin/env python3
"""参数化判定：给定主臂 6seeds 三档结果，做 72 实质轴 + Bonferroni/Holm。"""
import sys, json, argparse
import numpy as np

BASE = {(65,'tf'):'a65_tf.json',(65,'attn'):'a65_attn.json',(65,'known'):'a65_known.json',(65,'tf_budget'):'a65_tfb.json',
        (256,'tf'):'a256_tf.json',(256,'attn'):'a256_attn.json',(256,'known'):'a256_known.json',(256,'tf_budget'):'a256_tfb.json',
        (1024,'tf'):'a1024_tf.json',(1024,'attn'):'a1024_attn.json',(1024,'known'):'a1024_known.json',(1024,'tf_budget'):'a1024_tfb.json'}
EXTRA = {(65,'tf'):'sgc18full/rt65_tf.json',(65,'attn'):'sgc18full/rt65_attn.json',(65,'known'):'sgc18full/rt65_known.json',(65,'tf_budget'):'sgc18full/rt65_tfb.json',
         (256,'tf'):'sgc18full/rt256_tf.json',(256,'attn'):'sgc18full/rt256_attn.json',(256,'known'):'sgc18full/rt256_known.json',(256,'tf_budget'):'sgc18full/rt256_tfb.json',
         (1024,'tf'):'sgc18full/rt1024_tf.json',(1024,'attn'):'sgc18full/rt1024_attn.json',(1024,'known'):'sgc18full/rt1024_known.json',(1024,'tf_budget'):'sgc18full/rt1024_tfb.json'}
AX = [('bpc',-1),('pure',-1),('em',1),('em_gen',1),('em_noprior',1),('nll',-1)]


def val(r, ax):
    if ax == 'pure': return r['pure_bpc_full']
    m = {'em':'main','em_gen':'gen','em_noprior':'noprior','bpc':'main','nll':'main'}[ax]
    k = {'em':'em','em_gen':'em','em_noprior':'em','bpc':'bpc','nll':'nll'}[ax]
    return r['axes'][m][k]


def boot(d, n=100000, seed=555):
    a = np.array(d)
    bs = a[np.random.default_rng(seed).integers(0, len(a), (n, len(a)))].mean(1)
    p = min(1., max(2 * min((bs >= 0).mean(), (bs <= 0).mean()), 1e-5))
    return float(a.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p


def verdict(ci, s):
    lo, hi = ci
    if (s > 0 and lo > 0) or (s < 0 and hi < 0): return '赢'
    if (s > 0 and hi < 0) or (s < 0 and lo > 0): return '输'
    return '平'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--main', required=True, help='主臂文件模板，{V} 替换为档位')
    ap.add_argument('--out', required=True)
    ap.add_argument('--nseeds', type=int, default=6)
    a = ap.parse_args()
    M = {}
    for V in [65, 256, 1024]:
        M[V] = {r['seed']: r for r in json.load(open(a.main.format(V=V)))['runs']}
    tally = {'赢':0,'平':0,'输':0}; rows = []; details = {}
    for V in [65, 256, 1024]:
        for arm in ['tf','attn','known','tf_budget']:
            C = {r['seed']: r for r in json.load(open(BASE[(V,arm)]))['runs']}
            try:
                for r in json.load(open(EXTRA[(V,arm)]))['runs']: C[r['seed']] = r
            except Exception: pass
            seeds = sorted(set(M[V]) & set(C))[:a.nseeds]
            for ax, s in AX:
                d, ci, p = boot([val(M[V][k], ax) - val(C[k], ax) for k in seeds])
                v = verdict(ci, s); tally[v] += 1
                marg = (-ci[1]) if s < 0 else ci[0]
                rows.append(dict(p=p, V=V, arm=arm, ax=ax, delta=d, ci95=ci,
                                 margin=marg, verdict=v, n=len(seeds)))
                details[f'V{V}_vs_{arm}/{ax}'] = dict(delta=round(d,5), ci95=[round(x,5) for x in ci],
                                                      p=round(p,6), verdict=v)
    rows.sort(key=lambda r: r['p']); m = len(rows); alpha = .05
    holm = sum(1 for i, r in enumerate(rows) if r['p'] < alpha/(m-i) and r['delta']*(-1 if r['ax'] in ('bpc','pure','nll') else 1) > 0)
    bonf = sum(1 for r in rows if r['p'] < alpha/m and r['delta']*(-1 if r['ax'] in ('bpc','pure','nll') else 1) > 0)
    margins = sorted(rows, key=lambda r: r['margin'])
    print(f'nseeds={a.nseeds} 实质轴{m}:', tally, f' Holm={holm}/{m} Bonf={bonf}/{m}',
          f' 最大p={rows[-1]["p"]:.6f} 阈值={alpha/m:.6f}')
    print('Bonf未过:', [(r['V'],r['arm'],r['ax'],round(r['p'],6)) for r in rows if r['p']>=alpha/m])
    print('最紧8:')
    for r in margins[:8]:
        print(f'  V{r["V"]:<5}{r["arm"]:<10}{r["ax"]:<12}Δ={r["delta"]:+.5f} CI[{r["ci95"][0]:+.5f},{r["ci95"][1]:+.5f}] {r["verdict"]}')
    for name, S in [('质量轴',{'bpc','pure','nll'}),('检索轴',{'em','em_gen','em_noprior'})]:
        sub = [r for r in rows if r['ax'] in S]
        print(name, {v:sum(1 for r in sub if r['verdict']==v) for v in ['赢','平','输']},
              '最小边际', round(min(r['margin'] for r in sub),5))
    json.dump(dict(main=a.main, nseeds=a.nseeds, tally=tally, holm=holm, bonf=bonf, n=m,
                   max_p=rows[-1]['p'], thr=alpha/m,
                   min_margin=margins[0]['margin'], details=details,
                   rows=rows), open(a.out,'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
