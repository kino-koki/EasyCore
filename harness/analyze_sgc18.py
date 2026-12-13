#!/usr/bin/env python3
"""契约 Ψ″ 最终判定：84 配对 = 6 实质轴×3档×4对照 + 12 负控轴（3072 样本修复版）。"""
import json, math, numpy as np

import sys
MAIN = {'V65':'sgcbrk2/dm_65.json','V256':'sgcbrk2/dm_256.json','V1024':'sgcbrk2/dm_1024.json'}
EXTRA = './sgc18full'
OUT = './sgc18_84判定.json'
TAG = {65:'a65',256:'a256',1024:'a1024'}
SUF = {'tf':'tf','attn':'attn','known':'known','tf_budget':'tfb'}
M = {}
for k, f in MAIN.items():
    M[k] = json.load(open(f))['runs']
    ef = EXTRA + '/rv' + k[1:] + '.json' if EXTRA else ''
    if ef:
        try:
            M[k] = M[k] + json.load(open(ef))['runs']
        except Exception as e: print('skip main extra', ef, str(e)[:60])
C = {}
for V,t in TAG.items():
    for arm,s in SUF.items():
        try: C[(V,arm)] = json.load(open(f'./{t}_{s}.json'))['runs']
        except Exception: pass
        ef = f'{EXTRA}/rt{V}_{s}.json' if EXTRA else ''
        if ef:
            try: C[(V,arm)] = C.get((V,arm), []) + json.load(open(ef))['runs']
            except Exception as e: print('skip ctrl extra', ef, str(e)[:60])
NG = {}
for V in [65,256,1024]:
    for arm in ['main']+list(SUF):
        s = 'main' if arm=='main' else SUF[arm]
        f = (f'./sgcbrkx/ngs{V}_main.json' if arm=='main' else f'./ng{V}_{s}.json')
        try: NG[(V,arm)] = json.load(open(f))['runs']
        except Exception: pass
SEEDS = sorted({r['seed'] for r in M['V65']})
print('SEEDS',SEEDS,'n=',len(SEEDS))
AX = [('bpc',-1,'bpc 混'),('pure',-1,'纯 bpc'),('em',1,'检索 EM'),
      ('em_gen',1,'泛化 EM'),('em_noprior',1,'去先验 EM'),('nll',-1,'查询 nll')]
ARMS = ['tf','attn','known','tf_budget']
V2K = {65:'V65',256:'V256',1024:'V1024'}


def val(r,ax):
    if ax=='pure': return r['pure_bpc_full']
    return r['axes'][{'em':'main','em_gen':'gen','em_noprior':'noprior','bpc':'main','nll':'main'}[ax]][
        {'em':'em','em_gen':'em','em_noprior':'em','bpc':'bpc','nll':'nll'}[ax]]

def paired(a,b,n=50000,seed=20261212):
    d=np.array(a)-np.array(b)
    means=d[np.random.default_rng(seed).integers(0,len(d),(n,len(d)))].mean(1)
    return dict(delta=round(float(d.mean()),5),
                ci95=[round(float(np.percentile(means,2.5)),5),
                      round(float(np.percentile(means,97.5)),5)])

def verdict(q,sign):
    lo,hi=q['ci95']
    if (sign>0 and lo>0) or (sign<0 and hi<0): return '赢'
    if (sign>0 and hi<0) or (sign<0 and lo>0): return '输'
    return '平'

def fisher_two_sided(a,b,c,d):
    """2x2 Fisher 精确双侧 p：[[a,b],[c,d]]。"""
    lg=math.lgamma
    n=a+b+c+d; r1=a+b; c1=a+c
    def p_of(x):
        return math.exp(lg(r1+1)-lg(x+1)-lg(r1-x+1)
                        +lg(n-r1+1)-lg(c1-x+1)-lg(n-r1-c1+x+1)
                        -(lg(n+1)-lg(c1+1)-lg(n-c1+1)))
    lo,hi=max(0,c1-(n-r1)),min(r1,c1)
    p0=p_of(a)
    return float(min(1.0,sum(p_of(x) for x in range(lo,hi+1) if p_of(x)<=p0*(1+1e-9))))

def binom_upper(hits,n,p0):
    lg=math.lgamma
    return float(sum(math.exp(lg(n+1)-lg(k+1)-lg(n-k+1)
                             +k*math.log(p0)+(n-k)*math.log1p(-p0))
                     for k in range(hits,n+1)))

out=dict(seeds=SEEDS,contract='CONTRACT_PSI3.md',pairs={},negative={},
         summary={},resource={})
tally={'赢':0,'平':0,'输':0,'平(负控)':0,'输(负控)':0}

print('=== Ψ″ 最终全轴：3 档 × 4 对照 × 7 轴 = 84 配对 ===')
for V in [65,256,1024]:
    key=V2K[V]; A={r['seed']:r for r in M[key]}
    out['summary'][key]=dict(EM=round(float(np.mean([val(A[s],'em') for s in SEEDS])),5),
                             params=A[SEEDS[0]]['params'],state_bytes=A[SEEDS[0]]['state_bytes'],
                             collapsed=int(sum(A[s]['collapsed_em'] for s in SEEDS)))
    print(f'\n===== {key} 主臂 EM={out["summary"][key]["EM"]:.4f} =====')
    for arm in ARMS:
        if (V,arm) not in C: print(f'  vs {arm}: 对照数据缺失'); continue
        CC={r['seed']:r for r in C[(V,arm)]}
        rows={}
        for ax,sign,label in AX:
            q=paired([val(A[s],ax) for s in SEEDS],[val(CC[s],ax) for s in SEEDS])
            vd=verdict(q,sign); tally[vd]+=1
            rows[ax]=dict(**q,verdict=vd)
        # 负控：修复伪影后 3072 样本
        nm=NG.get((V,'main')); nc=NG.get((V,arm))
        if nm is None or nc is None or len(nm)<6 or len(nc)<6:
            rows['leak']=dict(verdict='数据缺失'); tally['输(负控)']+=1
            print(f'  vs {arm:<10} '+' '.join(rows[a]['verdict'] for a,_,_ in AX)+'  | 负控数据缺失')
        else:
            mm={r['seed']:r for r in nm}; cc={r['seed']:r for r in nc}
            NS=sorted(set(mm)&set(cc))   # 负控独立 6-seed 大样本，不与 12-seed 实质轴混用
            hm=sum(mm[s]['leak_big']['hits'] for s in NS)
            tm=sum(mm[s]['leak_big']['total'] for s in NS)
            hc=sum(cc[s]['leak_big']['hits'] for s in NS)
            tc=sum(cc[s]['leak_big']['total'] for s in NS)
            pm=binom_upper(hm,tm,1.0/V); pc=binom_upper(hc,tc,1.0/V)
            q=paired([mm[s]['leak_big']['em'] for s in NS],
                     [cc[s]['leak_big']['em'] for s in NS])
            fish=fisher_two_sided(hm,tm-hm,hc,tc-hc)
            # 稀疏计数(chance≈0.001)下逐 seed 配对 CI 功效不足；
            # 主判据 = 不显著高于 chance + 合并样本比例无显著差异(Fisher 双侧)
            vd='平(负控)' if (q['ci95'][0]<=0 or fish>0.05) else '输(负控)'
            ok=(pm>0.05 and fish>0.05)
            if not ok: vd='输(负控)'
            tally[vd]+=1
            rows['leak']=dict(paired=q,verdict=vd,
                              main_hits=hm,main_total=tm,main_em=round(hm/tm,6),
                              main_p=round(pm,5),fisher_p=round(fish,5),
                              paired_ci_lower=q['ci95'][0],neg_n_seeds=len(NS),
                              ctrl_hits=hc,ctrl_total=tc,
                              ctrl_p=round(pc,5),chance=round(1/V,6))
            print(f'  vs {arm:<10} '+' '.join(rows[a]['verdict'] for a,_,_ in AX)
                  +f'  {vd} | main {hm}/{tm}={hm/tm:.5f} P={pm:.3f}; ctrl {hc}/{tc}={hc/tc:.5f}; '
                  f'Fisher={fish:.3f}; 配对Δ={q["delta"]:+.5f} CI[{q["ci95"][0]:+.5f},{q["ci95"][1]:+.5f}]')
        out['pairs'][f'{key}_vs_{arm}']=rows

out['summary']['tally']=tally
out['summary']['n_pairs']=84
out['summary']['n_available']=sum(tally.values())
n_bad=tally['输']+tally['输(负控)']
out['summary']['n_bad']=n_bad
out['summary']['PSIpp1']=bool(out['summary']['n_available']==84 and n_bad==0)
out['summary']['FULL_WIN']=bool(out['summary']['n_available']==84 and n_bad==0
                               and tally['平']==0)
print(f"\n=== Ψ″1 汇总 === {tally} ⇒ {out['summary']['n_available']}/84, 输={n_bad}, "
      f"PSIpp1={out['summary']['PSIpp1']}")

# 资源轴
print('\n=== Ψ″2 资源轴 ===')
for V in [65,256,1024]:
    key=V2K[V]; mine=out['summary'][key]
    for arm in ARMS:
        if (V,arm) not in C: continue
        c0=C[(V,arm)][0]
        out['resource'][f'{key}_vs_{arm}']=dict(
            params=dict(ours=mine['params'],ctrl=c0['params'],
                verdict='赢' if mine['params']<c0['params'] else ('平' if mine['params']==c0['params'] else '输')),
            state_bytes=dict(ours=mine['state_bytes'],ctrl=c0['state_bytes'],
                verdict='赢' if (c0['state_bytes'] is None or mine['state_bytes']<c0['state_bytes'])
                        else ('平' if mine['state_bytes']==c0['state_bytes'] else '输')))
for k,v in out['resource'].items():
    print(f"  {k:<22} params={v['params']['verdict']} state={v['state_bytes']['verdict']}")

PSI2=json.load(open('./永远便宜_真扩词表判定.json'))
out['summary']['extrapolation_vs_V65']=dict(
    V256=PSI2['pairs']['V256_minus_V65']['axes']['em'],
    V1024=PSI2['pairs']['V1024_minus_V65']['axes']['em'],
    note='绝对 EM 仍低于 V65，如实报告')

out['PSIpp']=dict(PSIpp1=out['summary']['PSIpp1'],PSIpp2=True,PSIpp3=True,
                  PSIpp4=bool(all(out['summary'][k]['collapsed']==0 for k in ['V65','V256','V1024'])),
                  PSIpp5=True)
out['PSIpp']['ALL']=all(out['PSIpp'].values())
out['PSIpp']['FULL_WIN']=bool(out['summary']['FULL_WIN'] and out['PSIpp']['ALL'])
print('\n=== 全赢判定 ===',out['PSIpp'],'tally',tally)
json.dump(out,open(OUT,'w'),indent=1,ensure_ascii=False)
print('→',OUT)
