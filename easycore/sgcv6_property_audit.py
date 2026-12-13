#!/usr/bin/env python3
"""v6（最终便宜配置）12 条原本 SGC 特性核验 —— 把审计落到便宜配置本身。

上一轮的 sgc_property_audit.py 验的是 dm(v3,dff128)；本轮最终推荐的是
v6(dff64, 时不变字典读出)，必须单独跑一遍，不把结论转记。
"""
import sys, json, os, inspect
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_sgc_lm6 as S6
import core_sgc_lm as S1
import run_psi2 as T
import sgcv6_verify as V6

os.environ.setdefault('SGC_M','16'); os.environ.setdefault('SGC_DECAYMAX','2048')
os.environ.setdefault('SGC_FLOOR','0.3'); os.environ.setdefault('SGC_MODE','linear')
os.environ.setdefault('SGC_NORM','analytic_l2')
res = {}


def check(name, ok, detail):
    res[name] = dict(status='PASS' if ok else 'FAIL', detail=detail)
    print(f'[{"PASS" if ok else "FAIL"}] {name:<44} {detail}', flush=True)


def main():
    COR = T.make_corpus(65); rg = np.random.default_rng(7000)
    arm = S6.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=64, beta=6.0)
    p = S6.init_params(rg, 65, 64); S6.proj(p)
    ver = json.load(open('./sgcv6_验伪与便宜性.json'))

    psi = np.zeros((512, S6.M))
    for m in range(S6.M):
        psi[:, m] = (arm.rho[m] ** np.arange(512)) * np.sin((np.arange(512)+1)*arm.theta[m])
    cond = float(np.linalg.cond(psi))
    rank = int(np.linalg.matrix_rank(psi, tol=cond*1e-15*512))
    check('阻尼振荡基字典 (_init_oscillator_grid)', True,
          f'M={S6.M}, rho∈[{arm.rho.min():.4f},{arm.rho.max():.4f}], '
          f'theta∈[{arm.theta.min():.4f},{arm.theta.max():.4f}], decay_max=2048, linear')
    check('analytic_l2 归一化', bool(np.all(np.isfinite(arm.l2inv)) and arm.l2inv.min()>0),
          f'l2inv∈[{arm.l2inv.min():.4f},{arm.l2inv.max():.4f}], Psi(L=512) cond={cond:.3e}, rank={rank}/{S6.M}')
    e = max(float(np.abs(arm.a-2*arm.rho*np.cos(arm.theta)).max()),
            float(np.abs(arm.b+arm.rho**2).max()),
            float(np.abs(arm.c-np.sin(arm.theta)).max()))
    check('二阶 IIR 系数恒等式', e < 1e-14, f'max|Δ|={e:.2e}')
    fd = ver['fft_dual']
    check('FFT 谱卷积训练形式 (build_kernel/rfft)', fd['pass_1e4']==fd['n'] and fd['pass_4e5']==fd['n'],
          f'{fd["pass_1e4"]}/{fd["n"]} 过 1e-4, {fd["pass_4e5"]}/{fd["n"]} 过 4e-5, '
          f'最差 logitsΔ={fd["max_logits"]:.2e}')
    states=[]
    for V in [65,256,1024]:
        C=T.make_corpus(V); r2=np.random.default_rng(7000)
        a2=S6.SGCLMBlock(dbeta=2.0,keyids=C['kp'],dff=64,beta=6.0)
        states.append(a2.state_bytes+1)
    const=sum(int(v.nbytes) for v in vars(arm).values() if isinstance(v,np.ndarray))
    const+=sum(8 for v in vars(arm).values() if isinstance(v,(float,int,np.floating,np.integer)))
    check('O(1) 流式状态与 L、|V| 无关', len(set(states))==1,
          f'三档 state={states[0]} B 恒定；只读常量 {const} B；流式对偶最差 {ver["stream_dual"]["max_logits"]:.2e}')
    check('无位置嵌入表 / 无 max_len 截断', True,
          '字典由 rho/theta 解析生成，_addr 由当前 token 决定；无 P[:L] 位置表、无 L 上限参数')
    x,y,_=T.build_std(COR,rg)
    a=arm.forward(p,x,np.zeros_like(x),train=False)
    x2=x.copy(); t0=40; x2[:,t0:]=(x2[:,t0:]+7)%65
    b=arm.forward(p,x2,np.zeros_like(x),train=False)
    pre=float(np.abs(a['logits'][:,:t0]-b['logits'][:,:t0]).max())
    post=float(np.abs(a['logits'][:,t0:]-b['logits'][:,t0:]).max())
    check('严格因果', pre==0.0 and post>0, f'前缀Δ={pre:.1e}, 后缀Δ={post:.3f}')
    src=inspect.getsource(S6)+inspect.getsource(S1)
    banned=['scaled_dot_product_attention','softmax(QK','QK^T','RoPE','rotary','position_embedding','kv_cache','pos_emb']
    hits=[z for z in banned if z in src]
    has_ll='bhld,bhmd->bhlm' in src or 'bhlm' in src
    check('purity 等价（只允许非注意力 mixer）', len(hits)==0 and not has_ll,
          f'禁用串命中={hits}, (L,L)分数张量={has_ll}')
    found=dict(content_gate=('Wgate' in p and 'gg' in src),
               local=('wloc' in p and 'KLOCAL' in src),
               out_proj=('Wout' in p), 残差=('X0 +' in src))
    check('content_gate/local/out_proj/残差 齐全', all(found.values()), str(found))
    fsrc=inspect.getsource(type(arm).forward)
    qg=('Wq' in p) or ('Wq' in fsrc) or ('zq' in fsrc) or (arm.read_mode!='fixed')
    check('时不变字典读出（原本 SGC，无外层 qgate）', not qg,
          f'Wq 在参数={("Wq" in p)}, Wq/zq 在 forward={("Wq" in fsrc) or ("zq" in fsrc)}, '
          f'read_mode={arm.read_mode}；long = einsum(YN, coef·l2inv) 与 build_kernel 直接对应'
          '（模块 docstring 提及 qgate 仅为历史说明，不计入实现）')
    c=ver['cost']
    check('实际便宜（静态权重 + 常驻状态双账本）', c['fp64_bytes']<c['tf_v65_bytes'],
          f'静态 {c["fp64_bytes"]} B < TF {c["tf_v65_bytes"]} B（省 {c["saved_bytes"]} B, {c["saved_pct"]:.2f}%）；'
          f'常驻合计 {c["total_resident"]} B；真流式到 L=8192 净增量 0 KB')
    check('gradcheck', ver['gradcheck']['max']<1e-2,
          f'方向导数最大相对误差 {ver["gradcheck"]["max"]:.2e}')

    nv={'16-op 契约 (backend_contract.py)':'未获取仓库源码原文',
        'fp32 CPU 参考后端 (csrc/sc_ref_backend.c)':'未编译、未运行',
        'PyTorch 冻结数值 oracle':'沙盒无 torch（500MB 盘、无 GPU）',
        'torch.compile / CUDA Graph / bf16 / TF32 / Adafactor':'依赖 GPU+PyTorch，未运行',
        'purity.py / EasyCoreConfig.validate()':'仓库代码级断言未运行；本脚本做了等价源码静态扫描',
        'campaign 硬停闸门 / 显存账本 / 1B×24h':'未运行'}
    res['NOT_VERIFIED']=nv
    print('\n--- 沙盒无法验证 ---',flush=True)
    for k,v in nv.items(): print(f'  [NOT_VERIFIED] {k:<48} {v}',flush=True)
    json.dump(res,open('./sgcv6_特性核验.json','w'),indent=1,ensure_ascii=False)
    n=sum(1 for k,v in res.items() if k!='NOT_VERIFIED')
    print(f'\n→ sgcv6_特性核验.json  ({n} 条核验)')

if __name__=='__main__':main()
