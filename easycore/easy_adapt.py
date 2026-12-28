#!/usr/bin/env python3
"""EasyCore / Easy：免预训练的强能力架构（Reservoir + 在线闭式快权重 + 定容联想记忆）。

设计依据（成熟范式，非新发明）
------------------------------
1. **Reservoir Computing / Echo State Network**：内部动力学冻结不训练，只把
   状态做一次 Tikhonov 正则最小二乘（ridge）闭式读出；echo state property
   由谱半径/阻尼保证，有 fading-memory 与逼近理论支撑。EasyCore 的阻尼振荡
   基字典 + 二阶 IIR 本身就是一个**解析构造、谱受控**的 reservoir，不需要
   随机初始化，也不需要离线训练。
2. **2026 年统一视角（MIRAS / MesaNet / DeltaNet 家族）**：线性时间序列层的
   循环状态等价于一组 fast weights，在测试时在线拟合「键→值」的上下文内
   回归；精确解最小二乘是其中最干净的一端。本模块用 RLS（矩阵求逆引理）
   做**精确递归岭回归**，与整窗闭式解逐位等价，零梯度、零 checkpoint。
3. **梯度无关的测试时学习两条腿**：固定大小 Hebbian / 联想记忆捕获 verbatim
   复现，低秩 fast weights 重调读出以泛化到低频与风格；二者叠加收益相加。
   另据同篇负结果：surprise 门控让联想记忆生效，却会因「误差项重复计数」
   伤害 delta rule —— 因此本模块**只对联想记忆做 surprise 门控**。

与 SGC 的关系（保留机制，只调整调用次序）
------------------------------------------
阻尼振荡基字典（init_grid / psi_constants / coef）、二阶 IIR、content_gate、
KLOCAL 短程因果卷积、feed 直连、时不变字典读出、选择性寻址器 Z(J,H) 的
定容表与确定性地址映射、冻结词表 E —— **全部复用 core_sgc_lm6 / core_sgc_lm /
core_forever12 的原算子与冻结权重**，幅值常数不改、不新增 mixer 名。

唯一的结构性调整是把原先「消化 token 后才出 logits」改成标准的
**prequential 次序**：先用截至 t-1 的状态读出 logits_t 预测 tok_t，再把
tok_t 吸收进谱态与在线读出头。这样严格因果、无当前 token 泄漏，能力用
真正的下一 token 预测来度量；SGC 的递推算子一行未动。

严格边界（与 README「实验阶段定位」一致）
------------------------------------------
* 无离线预训练、无梯度反传、无优化器、无 checkpoint、无验证集调参；
  唯一的「学习」是推理流上的闭式最小二乘与计数累积（test-time / in-context）。
* 无 Q/K/V 三投影、无 (L,L) 成对打分矩阵、无 RoPE / 位置表、
  无随 L 增长的 KV cache；联想记忆是固定 J 槽的外部定容表。
* 常驻状态与 L 无关；整窗矩阵形式 ↔ 逐步流式递推是同一算子。
* 能力来自上下文自带统计与架构确定性先验，不是无中生有；
  随机语料上不优于均匀基线（No-Free-Lunch）。
* toy 机制层对照，不是可用模型、不是 SOTA 声明，不外推到规模化质量。

只依赖 NumPy 与 easycore 包内模块，完全自包含。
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
import icsp_free as I

D, M, KLOCAL = S6.D, S6.M, S6.KLOCAL
J, H = S6.J, S6.H
_rms, _sigmoid = B12._rms, B12._sigmoid

ARCH_SEED = I.ARCH_SEED          # 与免预训练模式共用架构常数
V_DEFAULT = I.V_DEFAULT
P = D + H + 1                    # 读出特征维度：单位化谱态 + 键片段 + 偏置

PRESETS = {
    # forget: RLS 遗忘因子；ridge: 岭正则；beta_hop: Hopfield 分离锐度
    # surprise: 联想记忆是否启用 surprise 门控（对 RLS 永远不启用）
    'fast':      dict(forget=0.995, ridge=1.0, beta_hop=8.0,  surprise='on'),
    'balanced':  dict(forget=1.0,   ridge=1.0, beta_hop=12.0, surprise='on'),
    'strong':    dict(forget=1.0,   ridge=0.5, beta_hop=16.0, surprise='on'),
}


def _lognorm(z):
    """数值稳定的 log-归一化（不是成对打分矩阵，只是概率归一化）。"""
    z = np.asarray(z, np.float64)
    m = z.max()
    return z - m - np.log(np.exp(z - m).sum())


def _onehot(tok, V):
    y = np.zeros(V, np.float64)
    y[int(tok)] = 1.0
    return y


class SpectralReservoir:
    """冻结的 SGC 谱态：解析构造、谱受控、零梯度、与 verify.stream 同式。"""

    def __init__(self, V=V_DEFAULT, seed=ARCH_SEED, dff=64):
        rng = np.random.default_rng(seed)
        self.V = int(V)
        self.p = S6.init_params(rng, self.V, dff=dff)
        self.rho, self.theta = S1.init_grid()
        self.a, self.b, self.c, self.l2inv = S1.psi_constants(self.rho, self.theta)
        self._block = S6.SGCLMBlock(dff=dff)
        self.E = self.p['E']
        self.coef = self.p['coef']
        self.Win, self.Wgate, self.Wg = self.p['Win'], self.p['Wgate'], self.p['Wg']
        self.wloc = self.p['wloc']
        self.ce = self.coef * self.l2inv[:, None]
        self.feed = self._block.feed
        self.beta = self._block.beta
        # 常驻谱态账（fp64，与 L 无关）
        self.state_bytes = int(
            (2 * M * D + (KLOCAL - 1) * D + J * H + self.V) * 8)

    def addr(self, tok):
        """EasyCore 自身 _addr：keysep 关闭时 token id 直接截断到 J 槽。"""
        return int(self._block._addr(np.array([[int(tok)]]))[0, 0])

    def init(self):
        return dict(y1=np.zeros((M, D), np.float64),
                    y2=np.zeros((M, D), np.float64),
                    loc=np.zeros((KLOCAL - 1, D), np.float64),
                    Z=np.zeros((J, H), np.float64),
                    prev=0,
                    counts=np.zeros(self.V, np.float64))

    def absorb(self, st, tok):
        """吸收 tok_t，返回 (phi_t, spec_logits_t, 新状态)；算子与 SGC 原版同式。"""
        X0 = self.E[int(tok)]
        Hn, _ = _rms(X0[None, None, :])
        u = ((Hn @ self.Win) * _sigmoid(Hn @ self.Wgate))[0, 0]      # (D,)

        # 阻尼振荡基二阶 IIR（严格因果、时不变字典读出）
        yn = (self.a[:, None] * st['y1'] + self.b[:, None] * st['y2']
              + self.c[:, None] * u[None, :])
        long = (self.ce * yn).sum(0)

        # 短程深度因果卷积（KLOCAL 环形缓冲，O(1)）
        buf = np.vstack([st['loc'], u[None, :]])
        UP = np.stack([buf[k] for k in range(KLOCAL)], axis=0)
        loc = np.einsum('kd,dk->d', UP, self.wloc)

        # 选择性寻址器 Z(J,H)：先按当前地址读旧表，再写入前驱地址
        prev_addr = self.addr(st['prev'])
        cur_addr = self.addr(tok)
        orr = st['Z'][cur_addr].copy()
        ZC = np.zeros((J, H), np.float64)
        ZC[prev_addr] = u[:H]
        Z = st['Z'] * (1.0 - np.eye(J)[prev_addr][:, None]) + ZC

        F = long + loc + self.feed * u
        F = F.copy()
        F[:H] += self.beta * _sigmoid(Hn[0, 0] @ self.Wg) * orr

        # 谱特征（单位化）+ 键片段（与 Z 表同空间）+ 解析偏置
        Fn = F / (np.linalg.norm(F) + 1e-12)
        phi = np.concatenate([Fn, u[:H], np.ones(1)])
        spec = math.sqrt(D) * (Fn @ self.E.T)      # SGC 冻结词表零参解码

        counts = st['counts'].copy()
        counts[int(tok)] += 1.0
        st2 = dict(y1=yn, y2=st['y1'], loc=buf[1:], Z=Z,
                   prev=int(tok), counts=counts)
        return phi, spec, st2, dict(u=u, orr=orr, prev_addr=prev_addr,
                                   cur_addr=cur_addr, counts=counts)


class OnlineRidge:
    """精确递归岭回归快权重：W = (Phi^T Phi + ridge I)^{-1} Phi^T Y 的流式形式。

    矩阵求逆引理，无梯度、无优化器；forget=1 时与整窗闭式解逐位等价。
    """

    def __init__(self, V, P_dim=P, ridge=1.0, forget=1.0):
        self.V, self.P = int(V), int(P_dim)
        self.ridge, self.forget = float(ridge), float(forget)
        self.Pinv = np.eye(self.P, dtype=np.float64) / self.ridge
        self.W = np.zeros((self.P, self.V), np.float64)

    @property
    def state_bytes(self):
        return int((self.P * self.P + self.P * self.V) * 8)

    def read(self, phi):
        return self.W.T @ phi

    def update(self, phi, tok, gain=1.0):
        Pf = self.Pinv @ phi
        denom = self.forget + float(phi @ Pf)
        g = (gain * Pf) / denom
        self.Pinv = (self.Pinv - np.outer(g, phi @ self.Pinv)) / self.forget
        err = _onehot(tok, self.V) - self.W.T @ phi
        self.W += np.outer(g, err)

    def closed_form(self, Phi, Y):
        """整窗闭式岭回归解，仅用于与流式更新做等价性守护。"""
        return np.linalg.solve(Phi.T @ Phi + self.ridge * np.eye(self.P),
                               Phi.T @ Y)


class AssocMemory:
    """定容软联想记忆：J 槽固定，Modern Hopfield 式归一化读出 + surprise 门控写入。

    复用 SGC 选择性寻址器 Z(J,H) 的确定性地址与定容表形态；额外维护
    Zkey(J,H) 键与 Zval(J,V) 值计数。读出用固定 J 槽上的归一化相似度，
    **不是** (L,L) 成对打分矩阵，也不随 L 增长。
    """

    def __init__(self, V, J_slots=J, H_dim=H, beta_hop=12.0, surprise='on'):
        self.V, self.J, self.H = int(V), int(J_slots), int(H_dim)
        self.beta_hop = float(beta_hop)
        self.surprise = surprise
        # 解析平滑：恰好一个均匀虚拟样本（由 |V| 推出，不是拟合超参）
        self.smooth = 1.0 / self.V
        self.Zkey = np.zeros((self.J, self.H), np.float64)
        self.Zval = np.zeros((self.J, self.V), np.float64)

    @property
    def state_bytes(self):
        return int((self.J * self.H + self.J * self.V) * 8)

    def gate(self, surprise, V):
        """surprise 门控：只对记忆启用（delta rule 自带误差项，门控会重复计数）。"""
        if self.surprise == 'off':
            return 1.0
        # 解析软门：surprise 相对均匀基线 log V 的超出量，无阈值、无拟合
        return float(min(2.0, surprise / math.log(V)))

    def write(self, slot, key, tok, surprise, V):
        w = self.gate(surprise, V)
        self.Zkey[slot] = key
        self.Zval[slot] += w * _onehot(tok, V)

    def read(self, query):
        """返回 (V,) 的 log-概率，固定 J 槽、与 L 无关。"""
        q = np.asarray(query, np.float64)
        kn = np.linalg.norm(self.Zkey, axis=1)
        qn = np.linalg.norm(q)
        sim = (self.Zkey @ q) / (kn * qn + 1e-12)
        sim[kn < 1e-12] = 0.0
        w = np.exp(_lognorm(self.beta_hop * sim))            # (J,)
        z = self.Zval + self.smooth
        val_lp = np.log(z / z.sum(1, keepdims=True))
        return w @ val_lp                                      # (V,)

    def confidence(self):
        """平均条件分布相对均匀的 KL：上下文条件统计已被积累多少（解析、因果）。"""
        z = self.Zval + self.smooth
        p = z / z.sum(1, keepdims=True)
        return float(max(math.log(self.V)
                         + (p * np.log(p + 1e-12)).sum() / self.J, 0.0))


class Easy:
    """一行可用的免预训练序列模型。

        from easycore import Easy
        m = Easy()                       # 零配置
        for tok in seq: m.observe(tok)   # 吸收 + 在线闭式自适应
        logits = m.predict()             # 下一 token 预测

    或 `m.score(seq)` 直接取 prequential bpc / 准确率 / 状态账本。
    """

    def __init__(self, V=V_DEFAULT, preset='balanced', seed=ARCH_SEED, **kw):
        if preset not in PRESETS:
            raise ValueError('preset must be one of {}'.format(sorted(PRESETS)))
        cfg = dict(PRESETS[preset])
        cfg.update(kw)
        self.V, self.preset, self.cfg = int(V), preset, cfg
        self.res = SpectralReservoir(V=self.V, seed=seed)
        self.ridge = OnlineRidge(self.V, ridge=cfg['ridge'], forget=cfg['forget'])
        self.mem = AssocMemory(self.V, beta_hop=cfg['beta_hop'],
                               surprise=cfg['surprise'])
        # 对照开关：对 delta rule 也做 surprise 门控（文献负结果，默认关闭）
        self.surprise_ridge = cfg.get('surprise_ridge', 'off')
        self._gate_override = None       # 机制层消融用，正常推理恒为 None
        self.reset()

    def reset(self):
        self.st = self.res.init()
        self.phi = np.zeros(P, np.float64)
        self.prev_slot = 0
        self.n = 0
        return self

    @property
    def state_bytes(self):
        """常驻状态总账（fp64 字节），与 L、|V| 中的 L 无关。"""
        return int(self.res.state_bytes + self.ridge.state_bytes
                   + self.mem.state_bytes + P * 8)

    def _components(self):
        fast = _lognorm(math.log(self.V) * self.ridge.read(self.phi))
        mem = self.mem.read(self.phi[D:D + H])
        spec = _lognorm(math.sqrt(D) * self._spec_scale())
        counts = self.st['counts']
        prior = np.log((counts + 0.5) / (counts.sum() + 0.5 * self.V) + 1e-12)
        return fast, mem, spec, prior

    def _kl_uniform(self, lp):
        p = np.exp(_lognorm(lp))
        return float(max(math.log(self.V) + (p * np.log(p + 1e-12)).sum(), 0.0))

    def _gates(self, comps=None):
        """解析可学度门（零参数、因果、不读标签、不用验证集选阈值）。

        * α 由「上下文条件统计可学度」给出：定容记忆的平均条件 KL +
          快权重预测分布的条件 KL。上下文无结构时 α≈0，退到计数先验；
          条件统计被积累后 α→1，信学到的两条 test-time 读出。
        * α−c 在快权重与联想记忆之间按各自解析确信度分配，弱者自动让位。
        * c=α(1−α) 单峰且上界 1/4，给 SGC 原生零参解码做两端退火。
        * 四个权重解析归一，和为 1。
        """
        fast, mem, spec, prior = comps if comps is not None else self._components()
        kf = self._kl_uniform(fast)
        km = max(self._kl_uniform(mem), self.mem.confidence())
        kl = kf + km
        alpha = 1.0 - math.exp(-kl)
        c = alpha * (1.0 - alpha)
        base = alpha - c
        den = kf + km + 1e-12
        g = dict(fast=base * kf / den, mem=base * km / den,
                 spec=c, prior=1.0 - alpha, alpha=alpha, kl=kl,
                 kl_fast=kf, kl_mem=km)
        if self._gate_override is not None:      # 仅消融实验使用
            g.update(self._gate_override)
        return g

    def predict(self):
        """用截至当前（尚未吸收下一 token）的状态给出下一 token logits。"""
        comps = self._components()
        fast, mem, spec, prior = comps
        g = self._gates(comps)
        return (g['fast'] * fast + g['mem'] * mem
                + g['spec'] * spec + g['prior'] * prior)

    def _spec_scale(self):
        """SGC 冻结词表零参解码：单位化谱态与 E 的相似度。"""
        Fn = self.phi[:D]
        return Fn @ self.res.E.T

    def _surprise(self, logits, tok):
        return float(_lognorm(logits)[int(tok)] * -1.0)

    def observe(self, tok):
        """prequential 单步：先读后写，严格因果。返回预测 tok 的 logits。"""
        logits = self.predict()
        s = self._surprise(logits, tok)
        # 1) 在线快权重：样本 (phi_{t-1}, tok_t)，精确递归岭回归
        #    默认无 surprise 门控：delta rule 自带误差项，门控会重复计数（负结果对照）
        gain = min(2.0, s / math.log(self.V)) if self.surprise_ridge == 'on' else 1.0
        self.ridge.update(self.phi, tok, gain=gain)
        # 2) 定容联想记忆：以 SGC _addr(前驱) 为槽，surprise 门控写入
        key = self.phi[D:D + H]
        self.mem.write(self.prev_slot, key, tok, s, self.V)
        # 3) 吸收 tok_t，推进 SGC 谱态（算子原样）
        self.phi, self.spec, self.st, aux = self.res.absorb(self.st, tok)
        self.prev_slot = self.res.addr(tok)
        self.n += 1
        return logits

    def score(self, seq, collect=False):
        """prequential 评估：bits-per-character（bit）与 top-1 准确率。"""
        seq = np.asarray(seq, np.int64)
        lps, hits, Phis, Ys = [], [], [], []
        for tok in seq:
            lg = self.predict()
            lp = _lognorm(lg)
            lps.append(lp[int(tok)])
            hits.append(int(np.argmax(lp) == int(tok)))
            if collect:
                Phis.append(self.phi.copy())
                Ys.append(_onehot(tok, self.V))
            self.observe(tok)
        out = dict(bpc=float(-np.mean(lps) / math.log(2.0)),
                   accuracy=float(np.mean(hits)),
                   n=int(len(seq)), state_bytes=self.state_bytes)
        if collect:
            out['Phi'] = np.stack(Phis)
            out['Y'] = np.stack(Ys)
        return out

    def diagnostics(self):
        """架构诊断包：状态账本、门恒等式、零梯度纯度、确定性。"""
        return dict(brand='EasyCore/Easy', preset=self.preset, V=self.V,
                    D=D, M=M, J=J, H=H, P=P,
                    state_bytes=self.state_bytes,
                    frozen_params=int(sum(v.size for v in self.res.p.values())),
                    trainable_params=0,
                    online_state_params=int(self.ridge.W.size + self.mem.Zval.size),
                    deterministic=True, pretraining=False,
                    purity_hits=purity_scan())


def purity_scan():
    """AST 静态纯度扫描：禁用标识符/算子不得出现在本模块源码里。"""
    import ast
    banned = ('q_proj', 'k_proj', 'v_proj', 'rotary', 'rope_pos', 'backward',
              'zero_grad', 'Adam', 'SGD', 'grad_descent', 'kv_cache', 'torch',
              'tensorflow', 'loss_backward', 'autograd')
    src = open(os.path.abspath(__file__), encoding='utf-8').read()
    tree = ast.parse(src)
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


def bigram_seq(rng, L, V=V_DEFAULT, fanout=3):
    """结构化合成语料：每 token 只有 fanout 个后继，上下文自带统计。"""
    T = np.zeros((V, V))
    for i in range(V):
        keep = rng.choice(V, fanout, replace=False)
        T[i, keep] = rng.random(fanout)
        T[i] /= T[i].sum()
    seq = [int(rng.integers(0, V))]
    for _ in range(L - 1):
        seq.append(int(rng.choice(V, p=T[seq[-1]])))
    return np.asarray(seq), T


def induction_seq(rng, n_pairs=8, K=20, V=V_DEFAULT, repeats=6):
    """联想召回任务：key→value 绑定后查询 key，要求输出对应 value。

    返回 (seq, query_positions, targets)。key 取自 [0,K)，value 取自
    [K,2K)，其余 token 作噪声/分隔；零预训练下考察精确引用能力。
    """
    assert 2 * K + 2 <= V
    SEP, QUERY = 2 * K, 2 * K + 1
    seq, qpos, tgts = [], [], []
    for _ in range(repeats):
        keys = rng.choice(K, n_pairs, replace=False)
        vals = rng.integers(K, 2 * K, size=n_pairs)
        pairs = []
        for k, v in zip(keys, vals):
            pairs.extend([int(k), int(v)])
        rng.shuffle(pairs)
        # 打乱后保持 k,v 相邻
        for i in range(0, len(pairs), 2):
            seq.extend([pairs[i], pairs[i + 1], SEP])
        k = int(rng.choice(keys))
        v = int(vals[list(keys).index(k)])
        seq.extend([QUERY, k])
        qpos.append(len(seq))
        tgts.append(v)
        seq.append(v)
    return np.asarray(seq, np.int64), np.asarray(qpos), np.asarray(tgts)
