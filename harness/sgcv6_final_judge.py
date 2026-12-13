#!/usr/bin/env python3
"""v6 便宜配置的 18-seeds 84 配对终判 + 多重比较校正 + 安慰剂检验。

主臂 = sgcv6six(6 seeds) + sgcv6_18(12 seeds) = 18
对照 = a{V}_{s}(6) + sgc18full/rt{V}_{s}(12) = 18
负控 = sgcv6_neg/ng{V}_main.json(主臂 6 seeds × 512 探针)
       + ng{V}_{s}.json(对照 6 seeds × 512 探针)
"""
import sys, json, math
import numpy as np

AX=[('bpc',-1,'bpc 混'),('pure',-1,'纯 bpc'),('em',1,'检索 EM'),
    ('em_gen',1,'泛化 EM'),('em_noprior',1,'去先验 EM'),('nll',-1,'查询 nll')]
SUF={'tf':'tf','attn':'attn','known':'known','tf_budget':'tfb'}
VS=[65,256,1024]


def val(r,ax):
    if ax=='pure':return r['pure_bpc_full']
    m={'em':'main','em_gen':'gen','em_noprior':'noprior','bpc':'main','nll':'main'}[ax]
    k={'em':'em','em_gen':'em','em_noprior':'em','bpc':'bpc','nll':'nll'}[ax]
    return r['axes'][m][k]


def load(f):
    return json.load(open(f))['runs']


def boot(d,n=100000,seed=555):
    a=np.array(d);bs=a[np.random.default_rng(seed).integers(0,len(a),(n,len(a)))].mean(1)
    p=min(1.,max(2*min((bs>=0).mean(),(bs<=0).mean()),1e-5))
    return float(a.mean()),[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],p


def verdict(ci,s):
    lo,hi=ci
    if (s>0 and lo>0) or (s<0 and hi<0):return '赢'
    if (s>0 and hi<0) or (s<0 and lo>0):return '输'
    return '平'


def binom_upper(k,n,p):
    # P(X>=k), n=3072, 用对数 gamma 避免下溢
    s=0.0
    for i in range(k,n+1):
        s+=math.exp(math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)
                    +i*math.log(p)+(n-i)*math.log1p(-p))
    return min(1.,s)


def fisher_two(a,b,c,d):
    n=a+b+c+d
    def lp(x):
        return (math.lgamma(a+b+1)-math.lgamma(x+1)-math.lgamma(a+b-x+1)
                +math.lgamma(c+d+1)-math.lgamma(a+c-x+1)-math.lgamma(d-a+x+1))
    p0=lp(a);s=0.
    lo=max(0,a+c-(c+d));hi=min(a+b,a+c)
    for x in range(lo,hi+1):
        q=lp(x)
        if q<=p0+1e-12:s+=math.exp(q)
    return min(1.,s)


def gather_main(V):
    a={r['seed']:r for r in load(f'sgcv6six/d64_{V}.json')}
    for r in load(f'sgcv6_18/V{V}.json'):a[r['seed']]=r
    return a


def gather_ctrl(V,arm):
    s=SUF[arm]
    a={r['seed']:r for r in load(f'a{V}_{s}.json')}
    for r in load(f'sgc18full/rt{V}_{s}.json'):a[r['seed']]=r
    return a


def main():
    M={V:gather_main(V) for V in VS}
    C={(V,arm):gather_ctrl(V,arm) for V in VS for arm in SUF}
    SEEDS=sorted(M[65]);print('SEEDS',SEEDS,'n=',len(SEEDS))
    tally={'赢':0,'平':0,'输':0};rows=[];pairs={}
    for V in VS:
        for arm in SUF:
            CC=C[(V,arm)];seeds=sorted(set(M[V])&set(CC))
            pr={}
            for ax,s,label in AX:
                d,ci,p=boot([val(M[V][k],ax)-val(CC[k],ax) for k in seeds])
                v=verdict(ci,s);tally[v]+=1
                marg=(-ci[1]) if s<0 else ci[0]
                rows.append(dict(p=p,V=V,arm=arm,ax=ax,delta=d,ci95=ci,margin=marg,verdict=v))
                pr[ax]=dict(delta=round(d,5),ci95=[round(x,5) for x in ci],p=round(p,6),verdict=v)
            pairs[f'V{V}_vs_{arm}']=pr
    rows.sort(key=lambda r:r['p']);m=len(rows);alpha=.05
    holm=sum(1 for i,r in enumerate(rows) if r['p']<alpha/(m-i) and
             r['delta']*(-1 if r['ax'] in ('bpc','pure','nll') else 1)>0)
    bonf=sum(1 for r in rows if r['p']<alpha/m and
             r['delta']*(-1 if r['ax'] in ('bpc','pure','nll') else 1)>0)
    print('实质轴',m,tally,f'Holm={holm}/{m} Bonf={bonf}/{m}',
          f'最大p={rows[-1]["p"]:.6f} 阈值={alpha/m:.6f}')
    print('Bonf未过:',[(r['V'],r['arm'],r['ax'],round(r['p'],6)) for r in rows if r['p']>=alpha/m])
    ms=sorted(rows,key=lambda r:r['margin'])
    print('最紧8:')
    for r in ms[:8]:
        print(f'  V{r["V"]:<5}{r["arm"]:<10}{r["ax"]:<12}Δ={r["delta"]:+.5f} '
              f'CI[{r["ci95"][0]:+.5f},{r["ci95"][1]:+.5f}] {r["verdict"]}')
    for name,S in [('质量轴',{'bpc','pure','nll'}),('检索轴',{'em','em_gen','em_noprior'})]:
        sub=[r for r in rows if r['ax'] in S]
        print(name,{v:sum(1 for r in sub if r['verdict']==v) for v in ['赢','平','输']},
              '最小边际',round(min(r['margin'] for r in sub),5))

    # 负控 12 轴
    neg={};nt={'平(负控)':0,'输(负控)':0}
    for V in VS:
        nm={r['seed']:r for r in load(f'sgcv6_neg/ng{V}_main.json')}
        for arm,s in SUF.items():
            nc={r['seed']:r for r in load(f'ng{V}_{s}.json')}
            NS=sorted(set(nm)&set(nc))
            hm=sum(nm[k]['leak_big']['hits'] for k in NS);tm=sum(nm[k]['leak_big']['total'] for k in NS)
            hc=sum(nc[k]['leak_big']['hits'] for k in NS);tc=sum(nc[k]['leak_big']['total'] for k in NS)
            pm=binom_upper(hm,tm,1/V);pc=binom_upper(hc,tc,1/V)
            fish=fisher_two(hm,tm-hm,hc,tc-hc)
            ok=(pm>0.05 and fish>0.05)
            v='平(负控)' if ok else '输(负控)';nt[v]+=1
            neg[f'V{V}_vs_{arm}']=dict(main_hits=hm,main_total=tm,ctrl_hits=hc,ctrl_total=tc,
                                       main_p=round(pm,5),ctrl_p=round(pc,5),
                                       fisher_p=round(fish,5),verdict=v)
            pairs[f'V{V}_vs_{arm}']['leak']=neg[f'V{V}_vs_{arm}']
    print('负控',nt)
    for k,v in neg.items():print(' ',k,f"{v['main_hits']}/{v['main_total']}",
                                 'P',v['main_p'],'Fisher',v['fisher_p'],v['verdict'])

    # 安慰剂：主臂换成 tf
    pl={'赢':0,'平':0,'输':0}
    for V in VS:
        A=gather_ctrl(V,'tf')
        for arm in SUF:
            CC=C[(V,arm)];seeds=sorted(set(A)&set(CC))
            for ax,s,_ in AX:
                d,ci,p=boot([val(A[k],ax)-val(CC[k],ax) for k in seeds])
                pl[verdict(ci,s)]+=1
    print('安慰剂(主臂=tf,18seeds)72轴:',pl)

    out=dict(n_seeds=len(SEEDS),seeds=SEEDS,tally=tally,holm=holm,bonf=bonf,n=m,
             max_p=rows[-1]['p'],thr=alpha/m,min_margin=ms[0]['margin'],
             neg_tally=nt,placebo=pl,pairs=pairs,
             FULL_WIN=bool(tally['赢']==m and nt['输(负控)']==0),
             ALL_855=bool(tally['输']==0 and nt['输(负控)']==0))
    json.dump(out,open('./sgcv6_18seeds终判.json','w'),indent=1,ensure_ascii=False)
    print('\nFULL_WIN=',out['FULL_WIN'],' 0输=',out['ALL_855'])

if __name__=='__main__':main()
