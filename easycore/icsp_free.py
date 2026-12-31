#!/usr/bin/env python3
"""EasyCore 免预训练模式（ICSP-FREE）：冻结谱态 + 上下文内绑定 + 零参数解码。

融合口径
--------
本模块把「无需预训练即可工作」落在 EasyCore 自身已有的三件原生东西上，
不改架构、不新增 mixer 名、不改任何既有模块的缺省行为：

  1. 冻结谱态：沿用 ``core_sgc_lm6`` 的阻尼振荡基字典（``init_grid`` +
     ``psi_constants`` + ``coef``）与二阶 IIR 递推，和 ``verify.stream``
     是同一算子。全部权重由架构内确定性 PRNG 规则展开，**零梯度、零权重
     优化、零 checkpoint**；种子固定为架构常数，每任务预付 0 bit。
  2. 上下文内绑定：直接用 EasyCore 自身的选择性寻址器 ``Z(J,H)``
     （``core_sgc_lm3._addr`` 定容表 + 严格因果单地址写入/单地址读出）。
     它本来就是 EasyCore 用来做精确引用的 O(1) 状态旁路，与免预训练栈
     的 key→value 定容表同构；「学会」的是表内容，不是权重。

     机制边界（如实登记，避免过度宣称）：EasyCore 的 ``Z(J,H)`` 是
     **简化定容表旁路**——``_addr`` 在 keysep 关闭时把 token id 直接截断到
     J 个槽，无 LSH 位码、无逐槽校验门、无高频碰撞槽选择性淘汰、无 pole bank。
     它不是上游 ``sgc_h_long`` 五项机制的完整版，因此本模式**不继承**
     那套云端实证结论（648/648 窗赢、X-mqar EM 等），只主张自己的 10 条断言。
  3. 零参数解码：把闭式 ridge 读出头换成冻结词表嵌入转置
     ``logits = sqrt(D)·(F/‖F‖)@Eᵀ``，尺度由维度解析推出，不是拟合超参。
     再叠加因果计数先验（Jeffreys 0.5 平滑），用**解析互补门**
     ``c = α(1−α)`` 对谱态自适应退火：``logits = c·spec + prior``，
     ``α = 1−exp(−KL(p‖U))``、``KL = logV − H(p)``。逐位置因果、无标签、
     零参数、不用验证集选阈值；``c`` 单峰且上界严格为 1/4（``KL=ln2`` 取到），
     上下文统计不足或充分时两端都自动退火到 0。

严格边界（与 README「实验阶段定位」一致，不越界）
------------------------------------------------
* 零梯度、零权重优化、零下游拟合、零上游训练；不加载任何 checkpoint；
* 无 Q/K/V 三投影、无 softmax 成对打分矩阵、无跨槽归一化权重、
  无 RoPE / 位置表、无随 L 增长的 KV cache；
* 常驻状态与 L、|V| 无关；整窗矩阵形式 ↔ 逐步流式递推是同一算子；
* 能力来自上下文自带统计与架构确定性先验，不是无中生有；
  No-Free-Lunch / Landauer 口径下「信息源全擦除则回到 chance」不在此宣称之外；
* 本模式是 toy 机制层对照，**不是可用模型、不是 SOTA 声明**；
  不宣称规模化质量、不宣称超过官方 Mamba / Transformer。

只依赖 NumPy 与 easycore 包内模块，完全自包含，不需仓库外路径或语料。
"""
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import core_sgc_lm6 as S6
import core_sgc_lm as S1
import core_forever12 as B12

D, M, KLOCAL = S6.D, S6.M, S6.KLOCAL
J, H = S6.J, S6.H
_rms, _sigmoid, _shift = B12._rms, B12._sigmoid, B12._shift

# 架构常数：种子固定为架构的一部分 ⇒ 每任务 0 bit 预付，确定性展开
ARCH_SEED = 20261216
V_DEFAULT = 65

# 解析门族（全部为零参数解析常数，不读标签）
GATES = ('uniform', 'prior', 'gate', 'prod')


# ---------------------------------------------------------------------------
# 冻结架构：确定性 PRNG 展开，绝不更新
# ---------------------------------------------------------------------------
class FreeMixer:
    """冻结的谱态 + 定容表架构；所有张量只读。"""

    def __init__(self, V=V_DEFAULT, seed=ARCH_SEED, dff=64):
        rng = np.random.default_rng(seed)
        self.V = int(V)
        self.p = S6.init_params(rng, self.V, dff=dff)
        self.rho, self.theta = S1.init_grid()
        self.a, self.b, self.c, self.l2inv = S1.psi_constants(self.rho, self.theta)
        # 定容表地址：沿用 EasyCore 自身 _addr 的确定性地址映射
        self._block = S6.SGCLMBlock(dff=dff)
        self.E = self.p['E']                       # (V,D) 冻结词表
        self.coef = self.p['coef']                 # (M,D) 冻结字典系数
        self.Win, self.Wgate = self.p['Win'], self.p['Wgate']
        self.Wout, self.wloc = self.p['Wout'], self.p['wloc']
        self.W1, self.W2, self.Wg = self.p['W1'], self.p['W2'], self.p['Wg']
        # 冻结幅值：全部来自架构，不拟合
        self.feed = self._block.feed
        self.beta = self._block.beta
        self.dbeta = self._block.dbeta
        self.keyids = None
        # 常驻状态账（fp64 字节，与 L 无关）
        self.state_bytes = int(
            (2 * M * D + (KLOCAL - 1) * D + J * H + D) * 8)

    def addr(self, x):
        """定容表槽号：EasyCore 自身 _addr（keysep 关闭时 token id 直接截断到 J 槽）。"""
        return self._block._addr(x)

    def init(self):
        """O(1) 初态：谱态 y1/y2、局部缓冲、定容表 Z、prev。"""
        return dict(
            y1=np.zeros((M, D), np.float64),
            y2=np.zeros((M, D), np.float64),
            loc=np.zeros((KLOCAL - 1, D), np.float64),
            Z=np.zeros((J, H), np.float64),
            prev=0,
            counts=np.zeros(self.V, np.float64),   # 因果计数先验状态
        )


# ---------------------------------------------------------------------------
# 特征：谱态 + 定容表绑定读出（严格因果、逐步 O(1)）
# ---------------------------------------------------------------------------
def step(mixer, st, tok, counts_smooth=0.5):
    """单步流式：返回 (特征 F_t, logits_t, 新状态)；零参数、零梯度。"""
    E = mixer.E
    X0 = E[tok]
    Hn, _ = _rms(X0[None, None, :])
    u = ((Hn @ mixer.Win) * _sigmoid(Hn @ mixer.Wgate))[0, 0]   # (D,)

    # 阻尼振荡基二阶 IIR（与 verify.stream 同式）
    yn = (mixer.a[:, None] * st['y1']
          + mixer.b[:, None] * st['y2'] + mixer.c[:, None] * u[None, :])
    ny1, ny2 = yn, st['y1']
    ce = mixer.coef * mixer.l2inv[:, None]
    long = (ce * yn).sum(0)                                     # 时不变字典读出

    # 短程深度因果卷积（KLOCAL 环形缓冲，O(1)）
    buf = np.vstack([st['loc'], u[None, :]])
    UP = np.stack([buf[k] for k in range(KLOCAL)], axis=0)
    loc = np.einsum('kd,dk->d', UP, mixer.wloc)

    # EasyCore 选择性寻址器 Z(J,H)：前驱 token 的地址写入，当前 token 的地址读出
    prev_addr = int(mixer.addr(np.array([[st['prev']]]))[0, 0])
    cur_addr = int(mixer.addr(np.array([[tok]]))[0, 0])
    # 与整窗形式 Z[:L] 同序：先按当前地址读旧表，再写入前驱地址
    orr = st['Z'][cur_addr].copy()                              # (H,)
    ZC = np.zeros((J, H), np.float64)
    ZC[prev_addr] = u[:H]
    Z = st['Z'] * (1.0 - (np.eye(J)[prev_addr][:, None])) + ZC

    # 合成特征：谱态长程 + 局部 + 直连 + 绑定读出（全部冻结幅值）
    F = long + loc + mixer.feed * u
    F = F.copy()
    F[:H] += mixer.beta * _sigmoid(Hn[0, 0] @ mixer.Wg) * orr

    # 零参数解码：单位化 + 解析尺度 + 冻结词表转置
    norm = np.linalg.norm(F)
    Fn = F / (norm + 1e-12)
    logits = math.sqrt(D) * (Fn @ E.T)

    # 解析可学度门（Laplace 1.0 平滑，与 analytic_gate 同式）
    counts = st['counts'].copy()
    pa = (counts + 1.0) / (counts.sum() + mixer.V)
    kl = float(max(math.log(mixer.V) + (pa * np.log(pa + 1e-12)).sum(), 0.0))
    alpha = 1.0 - math.exp(-kl)
    c = alpha * (1.0 - alpha)                                   # prod: 单峰、上界 1/4
    # Jeffreys 0.5 平滑的对数先验（无信息先验的解析强度）
    prior = np.log((counts + counts_smooth)
                   / (counts.sum() + counts_smooth * mixer.V) + 1e-12)
    logits = c * logits + prior
    counts[tok] += 1.0

    st2 = dict(y1=ny1, y2=ny2, loc=buf[1:], Z=Z, prev=int(tok), counts=counts)
    return F, logits, st2, dict(alpha=alpha, gate=c, kl=kl)


def stream_forward(mixer, seq, counts_smooth=0.5, prompt=None):
    """整段逐步流式：返回逐位置 logits 与特征（严格 O(1) 状态）。"""
    st = mixer.init()
    if prompt is not None:
        for t in prompt:
            _, _, st, _ = step(mixer, st, int(t), counts_smooth)
    Fs, Ls, info = [], [], []
    for t in seq:
        F, lg, st, inf = step(mixer, st, int(t), counts_smooth)
        Fs.append(F); Ls.append(lg); info.append(inf)
    return np.stack(Fs), np.stack(Ls), st, info


# ---------------------------------------------------------------------------
# 整窗矩阵形式（与逐步流式对偶的守护参照）
# ---------------------------------------------------------------------------
def matrix_forward(mixer, seq, counts_smooth=0.5):
    """整窗矩阵形式：批量算谱态/定容表/先验，用于与流式逐位对偶。"""
    L = len(seq)
    x = np.asarray(seq, np.int64)[None, :]
    E = mixer.E
    X0 = E[x]
    Hn, _ = _rms(X0)
    u = (Hn @ mixer.Win) * _sigmoid(Hn @ mixer.Wgate)          # (1,L,D)

    ce = mixer.coef * mixer.l2inv[:, None]
    y1 = np.zeros((1, M, D)); y2 = np.zeros((1, M, D))
    YN = np.empty((1, L, M, D))
    for t in range(L):
        yn = (mixer.a[None, :, None] * y1 + mixer.b[None, :, None] * y2
              + mixer.c[None, :, None] * u[:, t:t + 1, :])
        y2, y1 = y1, yn
        YN[:, t] = yn
    long = np.einsum('btmd,md->btd', YN, ce)[0]

    up = np.pad(u[0], ((KLOCAL - 1, 0), (0, 0)))
    UP = np.stack([up[k:k + L] for k in range(KLOCAL)], axis=1)
    loc = np.einsum('tkd,dk->td', UP, mixer.wloc)

    xp = _shift(x, 1)
    addr_p = mixer.addr(xp)[0]
    addr_q = mixer.addr(x)[0]
    ZC = np.eye(J)[addr_p]
    Z = np.zeros((L + 1, J, H))
    for t in range(L):
        Z[t + 1] = Z[t] * (1 - ZC[t][:, None]) + ZC[t][:, None] * u[0, t, None, :H]
    orr = Z[:L][np.arange(L), addr_q]
    gt = _sigmoid(Hn[0] @ mixer.Wg)[:, None]

    F = long + loc + mixer.feed * u[0]
    F = F.copy()
    F[:, :H] += mixer.beta * gt * orr
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    logits = math.sqrt(D) * (Fn @ E.T)

    # 因果计数（含平滑），与 step 同式
    counts = np.zeros((L, mixer.V))
    onehot = np.eye(mixer.V)[np.asarray(seq)]
    for t in range(L):
        counts[t] = onehot[:t].sum(0)
    pa = (counts + 1.0) / (counts.sum(1, keepdims=True) + mixer.V)
    kl = np.maximum(np.log(mixer.V) + (pa * np.log(pa + 1e-12)).sum(1), 0.0)
    alpha = 1.0 - np.exp(-kl)
    gate = alpha * (1.0 - alpha)                                # c(KL)，上界 1/4
    prior = np.log((counts + counts_smooth)
                   / (counts.sum(1, keepdims=True) + counts_smooth * mixer.V) + 1e-12)
    logits = gate[:, None] * logits + prior
    return F, logits, dict(alpha=alpha, gate=gate, kl=kl)


# ---------------------------------------------------------------------------
# 评估与诊断（零参数、只在合成/给定 token 流上做机制层判定）
# ---------------------------------------------------------------------------
def bpc(logits, seq):
    """逐位置 bits-per-character（自然对数换算到 bit）。"""
    y = np.asarray(seq, np.int64)
    z = logits - logits.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean() / math.log(2.0))


def uniform_baseline(V):
    return math.log2(V)


def purity_scan():
    """AST 静态纯度扫描：禁用标识符/算子不得出现在本模块源码里。"""
    import ast
    banned = ('softmax', 'QK', 'q_proj', 'k_proj', 'v_proj', 'RoPE',
              'backward', 'zero_grad', 'Adam', 'SGD', 'grad_descent',
              'kv_cache', 'torch', 'tensorflow')
    src = open(os.path.abspath(__file__), encoding='utf-8').read()
    tree = ast.parse(src)
    # 只看可执行标识符；文档字符串、注释与 banned 列表本身不算命中
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
    return sorted(nm for nm in names
                  if any(b.lower() in nm.lower() for b in banned))


def diagnostics(mixer=None, seq=None, L=256, seed=0):
    """零训练诊断包：对偶、状态、门恒等式、纯度。"""
    mixer = mixer or FreeMixer()
    rg = np.random.default_rng(seed)
    seq = seq if seq is not None else rg.integers(0, mixer.V, size=L)
    Fs, Ls, st, info = stream_forward(mixer, seq)
    Fm, Lm, mi = matrix_forward(mixer, seq)
    return dict(
        V=mixer.V, D=D, M=M, J=J, H=H, L=len(seq),
        state_bytes=mixer.state_bytes,
        frozen_params=int(sum(v.size for v in mixer.p.values())),
        trainable_params=0,
        stream_matrix_max_abs_F=float(np.abs(Fs - Fm).max()),
        stream_matrix_max_abs_logits=float(np.abs(Ls - Lm).max()),
        gate_identity_max_err=float(max(abs(i['alpha'] + math.exp(-i['kl']) - 1)
                                        for i in info)),
        gate_upper_bound_ok=all(i['gate'] <= 0.25 + 1e-12 for i in info),
        alpha_min=float(min(i['alpha'] for i in info)),
        alpha_max=float(max(i['alpha'] for i in info)),
        purity_hits=purity_scan(),
        bpc_stream=bpc(Ls, seq), bpc_matrix=bpc(Lm, seq),
        uniform_baseline=uniform_baseline(mixer.V),
    )
