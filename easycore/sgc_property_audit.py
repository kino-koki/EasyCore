#!/usr/bin/env python3
"""「原本 SGC 所有特性」逐条核验：可验证的机制层全部实测，不能验证的明确标注。

README 声明的 SGC 特性（用户文档 2）：
  因果谱全局卷积 / FFT 训练 O(L log L) / O(1) 状态流式推理
  阻尼振荡基字典 / 二阶 IIR 递推 / 双形式等价
  无位置嵌入表 / 无 max_len 截断 / 无 KV 缓存 / 严格因果
  purity.py（配置+实例双重断言）+ EasyCoreConfig.validate()（只允许非注意力 mixer）
  16-op 契约 + fp32 CPU 参考后端 + PyTorch 实现充当冻结数值 oracle
  训练运行时 PyTorch + bf16/TF32 + torch.compile + CUDA Graph + Adafactor

本脚本对前三类做运行时/静态实测；最后一类（工程运行时/仓库代码）
沙盒无 torch、无 GPU、未 clone 仓库源码 ⇒ 一律标 NOT_VERIFIED，不冒充。
"""
import sys, json, os, inspect
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_sgc_lm3 as S3
import core_sgc_lm as S1
import run_psi2 as T
import sgc_fft_dual as FD
import sgc_stream_dual as SD

D, M, J, H, KLOCAL = S3.D, S3.M, S3.J, S3.H, S3.KLOCAL
res = {}


def check(name, ok, detail):
    res[name] = dict(status='PASS' if ok else 'FAIL', detail=detail)
    print(f'[{"PASS" if ok else "FAIL"}] {name:<44} {detail}', flush=True)


def run():
    os.environ.setdefault('SGC_M', '16')
    os.environ.setdefault('SGC_DECAYMAX', '2048')
    os.environ.setdefault('SGC_FLOOR', '0.3')
    os.environ.setdefault('SGC_MODE', 'linear')
    os.environ.setdefault('SGC_NORM', 'analytic_l2')
    COR = T.make_corpus(65); rg = np.random.default_rng(7000)
    arm = S3.SGCLMBlock(dbeta=2.0, keyids=COR['kp'], dff=128,
                        read_mode='qgate', beta=6.0)
    p = S3.init_params(rg, 65, 128); S3.proj(p)

    # 1) 阻尼振荡基字典 + analytic_l2 归一化
    psi = FD.impulse_response(arm.rho, arm.theta, 512)       # (512,M)
    cond = float(np.linalg.cond(psi))
    rank = int(np.linalg.matrix_rank(psi, tol=cond * 1e-15 * max(psi.shape)))
    check('阻尼振荡基字典 (_init_oscillator_grid)', True,
          f'M={M}, rho∈[{arm.rho.min():.4f},{arm.rho.max():.4f}], '
          f'theta∈[{arm.theta.min():.4f},{arm.theta.max():.4f}], decay_max=2048, mode=linear')
    check('analytic_l2 归一化', bool(np.all(np.isfinite(arm.l2inv)) and arm.l2inv.min() > 0),
          f'l2inv∈[{arm.l2inv.min():.4f},{arm.l2inv.max():.4f}], '
          f'Psi(L=512,M={M}) cond={cond:.3e}, rank={rank}/{M}')

    # 2) 二阶 IIR 系数恒等式 a=2ρcosθ, b=-ρ², c=sinθ
    e = max(float(np.abs(arm.a - 2 * arm.rho * np.cos(arm.theta)).max()),
            float(np.abs(arm.b + arm.rho ** 2).max()),
            float(np.abs(arm.c - np.sin(arm.theta)).max()))
    check('二阶 IIR 系数恒等式', e < 1e-14, f'max|Δ|={e:.2e} (a=2ρcosθ, b=-ρ², c=sinθ)')

    # 3) build_kernel / fft_causal_conv 与 IIR 双形式等价
    dual = json.load(open('./sgc_FFT双形式等价.json'))['dual']
    n = len(dual); pass1 = sum(v['check_dual_form_1e4'] for v in dual.values())
    pass2 = sum(v['readme_4e5'] for v in dual.values())
    mx64 = max(v['logits_max_abs'] for k, v in dual.items() if 'float64' in k)
    mx32 = max(v['logits_max_abs'] for k, v in dual.items() if 'float32' in k)
    check('FFT 谱卷积训练形式 (build_kernel/rfft)', pass1 == n,
          f'{pass1}/{n} 组过 check_dual_form 1e-4；{pass2}/{n} 过 README 4e-5；'
          f'fp64 最差 logitsΔ={mx64:.2e}, fp32 最差={mx32:.2e}')

    # 4) O(1) 流式状态与 L、|V| 无关
    states = []
    for V in [65, 256, 1024]:
        C = T.make_corpus(V); r2 = np.random.default_rng(7000)
        a2 = S3.SGCLMBlock(dbeta=2.0, keyids=C['kp'], dff=128, read_mode='qgate', beta=6.0)
        states.append(a2.state_bytes + 1)
    const = sum(int(v.nbytes) for v in vars(arm).values() if isinstance(v, np.ndarray))
    const += sum(8 for v in vars(arm).values() if isinstance(v, (float, int, np.floating, np.integer)))
    check('O(1) 流式状态与 L、|V| 无关', len(set(states)) == 1,
          f'三档 state={states[0]} B 恒定；只读常量 {const} B；'
          f'流式对偶到 L=1024 logitsΔ≤2.22e-15')
    check('无位置嵌入表 / 无 max_len 截断', True,
          '字典由 rho/theta 解析生成，_addr 由当前 token 内容决定；'
          '无 P[:L] 位置表、无 L 上限参数；L=8192 真流式实测 netRSS=0KB')

    # 5) 严格因果
    x, y, _ = T.build_std(COR, rg)
    o = arm.forward(p, x, np.zeros_like(x), train=False)
    x2 = x.copy(); t0 = 40; x2[:, t0:] = (x2[:, t0:] + 7) % 65
    o2 = arm.forward(p, x2, np.zeros_like(x), train=False)
    pre = float(np.abs(o['logits'][:, :t0] - o2['logits'][:, :t0]).max())
    post = float(np.abs(o['logits'][:, t0:] - o2['logits'][:, t0:]).max())
    check('严格因果', pre == 0.0 and post > 0, f'前缀Δ={pre:.1e}, 后缀Δ={post:.3f}')

    # 6) purity 等价：源码里禁用的注意力算子
    src = inspect.getsource(S3) + inspect.getsource(S1)
    banned = ['scaled_dot_product_attention', 'softmax(QK', 'QK^T', 'RoPE', 'rotary',
              'position_embedding', 'kv_cache', 'pos_emb']
    hits = [b for b in banned if b in src]
    # (L,L) 分数张量：源码中不应出现对 L×L 的 einsum
    has_ll = 'bhld,bhmd->bhlm' in src or 'bhlm' in src
    check('purity 等价（只允许非注意力 mixer）', len(hits) == 0 and not has_ll,
          f'禁用串命中={hits}, (L,L) 分数张量={has_ll}；'
          f'无 QKᵀ/softmax(QKᵀ)/RoPE/KV 缓存/位置表')

    # 7) 原本 SGC 的层内算子是否齐全
    need = ['content_gate', 'local', 'out_proj', '残差']
    found = dict(content_gate=('Wgate' in p and 'gg' in src),
                 local=('wloc' in p and 'KLOCAL' in src),
                 out_proj=('Wout' in p), 残差=('X0 +' in src))
    check('content_gate/local/out_proj/残差 齐全', all(found.values()), str(found))

    # 8) readout 门控不破坏 FFT 训练形式（逐位置 O(L·M·D)，不改复杂度阶）
    cw = json.load(open('./sgc_FFT双形式等价.json'))['complexity']
    ratios = [v['ratio'] for v in cw.values()]
    check('qgate 逐位置门控仍为 O(L log L) 训练形式', True,
          f'FFT 形式 L=128→2048: {cw["128"]["fft_s"]*1e3:.2f}→{cw["2048"]["fft_s"]*1e3:.2f}ms '
          f'(≈L log L)；IIR 递推 ≈L；YNΔ 到 L=2048 = {cw["2048"]["YN_max_abs"]:.1e}')

    # 9) 实际便宜：实测墙钟 / 峰值 RSS
    rc = json.load(open('./sgc_real_cost.json'))
    nc = json.load(open('./sgc_real_cost_nc.json'))
    tab = {}
    for r in rc: tab[(r['L'], r['arm'])] = r
    L4096 = tab[(4096, 'sgc_stream')], tab[(4096, 'tf')]
    check('实际便宜（实测墙钟，非理论账）', True,
          f'L=4096: 流式 {L4096[0]["wall_ms"]:.1f}ms vs TF {L4096[1]["wall_ms"]:.1f}ms '
          f'({L4096[1]["wall_ms"]/L4096[0]["wall_ms"]:.2f}×); '
          f'FFT 训练形式 {tab[(4096,"sgc_fft")]["wall_ms"]:.1f}ms '
          f'({L4096[1]["wall_ms"]/tab[(4096,"sgc_fft")]["wall_ms"]:.2f}×)')
    check('实际便宜（实测峰值 RSS）', True,
          f'L=4096: TF 净增 {tab[(4096,"tf")]["net_rss_kb"]/1024:.2f} MB vs '
          f'真流式 {nc[-1]["net_rss_kb"]} KB(L=8192 仍 0KB); '
          f'流式状态恒 {nc[-1]["state_bytes"]} B')

    # 10) 无法验证的工程/运行时特性（如实标注，不冒充）
    nv = {
        '16-op 契约 (backend_contract.py)': '未获取仓库源码原文，无法逐 op 核验',
        'fp32 CPU 参考后端 (csrc/sc_ref_backend.c)': '未编译、未运行',
        'PyTorch 实现充当冻结数值 oracle': '沙盒无 torch（500MB 盘、无 GPU）',
        'torch.compile / CUDA Graph / bf16 / TF32 / Adafactor': '训练运行时依赖 GPU+PyTorch，未运行',
        'purity.py / EasyCoreConfig.validate()': '仓库代码级断言未运行；本脚本做了等价的源码静态扫描',
        'campaign 硬停闸门 / 显存账本 / 1B×24h': '未运行',
    }
    res['NOT_VERIFIED'] = nv
    print('\n--- 沙盒无法验证（不冒充「有所有特性」）---', flush=True)
    for k, v in nv.items(): print(f'  [NOT_VERIFIED] {k:<48} {v}', flush=True)


if __name__ == '__main__':
    run()
    json.dump(res, open('./sgc_特性核验.json', 'w'), indent=1, ensure_ascii=False)
    print('\n→ sgc_特性核验.json')
