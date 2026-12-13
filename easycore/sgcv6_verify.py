#!/usr/bin/env python3
"""v6 d64（最终便宜配置）验伪：因果 / FFT 双形式 / 流式对偶 / gradcheck / 便宜性总账。

v6 回归原本 SGC 的时不变字典读出（无 Wq/qgate），所以 FFT 训练形式
比 v3 更天然：long = einsum(YN_fft, coef·l2inv)，无逐位置门控。
"""
import sys, json, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_sgc_lm6 as S6
import run_psi2 as T
import sgc_fft_dual as FD

os.environ.setdefault('SGC_M','16'); os.environ.setdefault('SGC_DECAYMAX','2048')
os.environ.setdefault('SGC_FLOOR','0.3'); os.environ.setdefault('SGC_MODE','linear')
os.environ.setdefault('SGC_NORM','analytic_l2')
D,M,J,H,KLOCAL = S6.D,S6.M,S6.J,S6.H,S6.KLOCAL
res = {}


def fft_forward(arm, p, x, dtype=np.float64):
    """v6 时用不变字典读出的 FFT 训练形式。"""
    pp={k:v.astype(dtype) for k,v in p.items()}
    E,Win,Wgate,coef,Wout,wloc,W1,W2,O,Wg = (pp[k] for k in
        ['E','Win','Wgate','coef','Wout','wloc','W1','W2','O','Wg'])
    b,L=x.shape
    X0=E[x]; Hn,_=S6._rms(X0)
    u=(Hn@Win)*S6._sigmoid(Hn@Wgate)
    h=FD.impulse_response(arm.rho.astype(dtype),arm.theta.astype(dtype),L)
    YN=FD.fft_yn(u,h)
    ce=coef*arm.l2inv[:,None]
    long=np.einsum('btmd,md->btd',YN,ce)
    up=np.pad(u,((0,0),(KLOCAL-1,0),(0,0)))
    UP=np.stack([up[:,k:k+L,:] for k in range(KLOCAL)],axis=2)
    loc=np.einsum('btkd,dk->btd',UP,wloc)
    xp=S6._shift(x,1); ZC=np.eye(J,dtype=dtype)[arm._addr(xp)]
    Z=np.zeros((b,L+1,J,H),dtype)
    for t in range(L):
        Z[:,t+1]=Z[:,t]*(1-ZC[:,t,:,None])+ZC[:,t,:,None]*u[:,t,None,:H]
    ZQ=np.eye(J,dtype=dtype)[arm._addr(x)]
    orr=np.einsum('blj,bljh->blh',ZQ,Z[:,:L])
    gt=S6._sigmoid(Hn@Wg)[:,:,None]
    yy=long+loc+arm.feed*u; yy=yy.copy(); yy[:,:,:H]+=arm.beta*gt*orr
    X1=X0+yy@Wout; Hh,_=S6._rms(X1)
    act=np.maximum(Hh@W1,dtype(0)); X2=X1+act@W2; HF,_=S6._rms(X2)
    uk=(np.isin(x,arm.keyids)[:,:,None].astype(dtype) if arm.keyids is not None
        else np.zeros((b,L,1),dtype))
    return dict(logits=HF@O+arm.dbeta*uk*(orr@E[:,:H].T), YN=YN, long=long)


def stream(arm,p,x,dtype=np.float64):
    """v6 严格 O(1) 流式递推（不缓存 logits）。"""
    pp={k:v.astype(dtype) for k,v in p.items()}
    E,Win,Wgate,coef,Wout,wloc,W1,W2,O,Wg=(pp[k] for k in
        ['E','Win','Wgate','coef','Wout','wloc','W1','W2','O','Wg'])
    aa,bb,cc=arm.a,arm.b,arm.c; ce=coef*arm.l2inv[:,None]
    L=x.shape[1]
    y1=np.zeros((M,D),dtype);y2=np.zeros_like(y1)
    Z=np.zeros((J,H),dtype);buf=np.zeros((KLOCAL-1,D),dtype)
    prev_j=int(arm._addr(np.array([0]))[0])
    out=np.zeros((1,L,E.shape[0]),dtype)
    for t in range(L):
        xt=int(x[0,t]);X0=E[xt];Hn,_=S6._rms(X0)
        u=(Hn@Win)*S6._sigmoid(Hn@Wgate)
        yn=aa[:,None]*y1+bb[:,None]*y2+cc[:,None]*u[None,:]
        y2,y1=y1,yn
        long=(yn*ce).sum(0)
        win=np.concatenate([buf,u[None,:]],axis=0)
        loc=np.einsum('kd,dk->d',win,wloc);buf=win[1:]
        jq=int(arm._addr(np.array([xt]))[0]);orr=Z[jq].copy()
        gt=S6._sigmoid(Hn@Wg)
        yy=long+loc+arm.feed*u;yy=yy.copy();yy[:H]+=arm.beta*gt*orr
        X1=X0+yy@Wout;Hh,_=S6._rms(X1)
        act=np.maximum(Hh@W1,dtype(0));X2=X1+act@W2;HF,_=S6._rms(X2)
        uk=dtype(1.0) if (arm.keyids is not None and xt in arm.keyids) else dtype(0.0)
        out[0,t]=HF@O+arm.dbeta*uk*(orr@E[:,:H].T)
        Z[prev_j]=u[:H];prev_j=jq
    return out,dict(y1=y1,y2=y2,Z=Z,buf=buf)


def main():
    COR=T.make_corpus(65);rg=np.random.default_rng(7000)
    arm=S6.SGCLMBlock(dbeta=2.0,keyids=COR['kp'],dff=64,beta=6.0)
    p=S6.init_params(rg,65,64);S6.proj(p)
    indep=sum(q.size for q in p.values())-p['O'].size
    const=sum(int(v.nbytes) for v in vars(arm).values() if isinstance(v,np.ndarray))
    const+=sum(8 for v in vars(arm).values() if isinstance(v,(float,int,np.floating,np.integer)))
    print('独立静态参数',indep,'fp64',indep*8,'B ; TF V65=82440 B ; 便宜',82440-indep*8,'B',
          f'({(82440-indep*8)/82440*100:.2f}%)')
    print('常驻动态',arm.state_bytes+1,'B 只读常量',const,'B 合计',arm.state_bytes+1+const,'B')

    # gradcheck
    x,y,_=T.build_std(COR,rg);o=arm.forward(p,x,y,train=True);g=S6.gradfix(o['grads'])
    keys=['E','Win','Wgate','coef','Wout','wloc','W1','W2','Wg']
    errs=[]
    for seed in [1,2,3]:
        r2=np.random.default_rng(seed);d={k:r2.normal(0,1,p[k].shape)*0.001 for k in keys}
        an=sum((g[k]*d[k]).sum() for k in keys);eps=1e-2
        pp=dict((k,p[k]+eps*d[k]) for k in keys);S6.proj(pp)
        pm=dict((k,p[k]-eps*d[k]) for k in keys);S6.proj(pm)
        num=(arm.forward(pp,x,y,train=True)['loss']-arm.forward(pm,x,y,train=True)['loss'])/(2*eps)
        errs.append(abs(num-an)/max(abs(num),1e-9))
    print('gradcheck 相对误差',[f'{e:.2e}' for e in errs])
    res['gradcheck']=dict(rel_errors=errs,max=max(errs))

    # 严格因果
    x2=x.copy();t0=40;x2[:,t0:]=(x2[:,t0:]+7)%65
    a=arm.forward(p,x,np.zeros_like(x),train=False)['logits']
    b=arm.forward(p,x2,np.zeros_like(x),train=False)['logits']
    pre=float(np.abs(a[:,:t0]-b[:,:t0]).max());post=float(np.abs(a[:,t0:]-b[:,t0:]).max())
    print('严格因果 前缀Δ=',pre,'后缀Δ=',round(post,4));res['causal']=dict(prefix=pre,suffix=post)

    # FFT 双形式 + 流式对偶
    dual={};sd={}
    for V in [65,256,1024]:
        C2=T.make_corpus(V);r2=np.random.default_rng(7000)
        a2=S6.SGCLMBlock(dbeta=2.0,keyids=C2['kp'],dff=64,beta=6.0)
        p2=S6.init_params(r2,V,64);S6.proj(p2)
        for Le in [128,512,1024]:
            oldL,oldD=T.L,T.build_std.__defaults__
            T.L=Le;T.build_std.__defaults__=(T.BSZ,Le,T.GAP)
            xx=T.probe_set(C2,20261208)[0][0]
            T.L=oldL;T.build_std.__defaults__=oldD
            of=a2.forward(p2,xx,np.zeros_like(xx),train=False)
            for dt in [np.float64,np.float32]:
                f=fft_forward(a2,p2,xx,dtype=dt)
                eG=float(np.abs(of['logits']-f['logits']).max())
                k=f'V{V}_L{Le}_{np.dtype(dt).name}'
                dual[k]=dict(logits_max_abs=eG,YN_max_abs=float(np.abs(of['YN']-f['YN']).max()),
                             pass_1e4=bool(eG<1e-4),pass_4e5=bool(eG<4e-5))
            st,state=stream(a2,p2,xx)
            sd[f'V{V}_L{Le}']=dict(logits_max_abs=float(np.abs(of['logits']-st).max()),
                                   Z_max_abs=float(np.abs(state['Z']-of['Z'][0,-1]).max()),
                                   state_bytes=a2.state_bytes+1)
    n=len(dual);p1=sum(v['pass_1e4'] for v in dual.values());p2=sum(v['pass_4e5'] for v in dual.values())
    mx=max(v['logits_max_abs'] for v in dual.values());ms=max(v['logits_max_abs'] for v in sd.values())
    print(f'FFT双形式 {p1}/{n} 过1e-4, {p2}/{n} 过4e-5, 最差 logitsΔ={mx:.2e}')
    print(f'流式对偶 {len(sd)}/{len(sd)} 组(3档×3长度), 最差 logitsΔ={ms:.2e}')
    res['fft_dual']=dict(n=n,pass_1e4=p1,pass_4e5=p2,max_logits=mx,details=dual)
    res['stream_dual']=dict(n=len(sd),max_logits=ms,details=sd)
    res['cost']=dict(independent_params=indep,fp64_bytes=indep*8,tf_v65_bytes=82440,
                     saved_bytes=82440-indep*8,saved_pct=(82440-indep*8)/82440*100,
                     dynamic_state=arm.state_bytes+1,readonly=const,
                     total_resident=arm.state_bytes+1+const)
    json.dump(res,open('./sgcv6_验伪与便宜性.json','w'),indent=1,ensure_ascii=False)
    print('→ sgcv6_验伪与便宜性.json')

if __name__=='__main__':main()
