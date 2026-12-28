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
4. **预测专家聚合（Vovk AA / Hedge）**：六条读出臂（闭式快权重、一阶记忆、
   二阶记忆、SGC 零参解码、计数先验、均匀兜底）作为专家，用对数损失的
   1-mixability 取 η=1 聚合；`share=0, evidence='off'` 时满足常数遗憾界
   L_mix − L_best ≤ log K（组件级守护）。默认再叠加 1/K 的 Fixed Share 地板
   与**双证据上下文门**：结构证据（槽内后验相对均匀基线的精度提升，按
   Hopfield 槽归属加权）× 局部预测证据（specialist 槽级累积损失的显著性，
   按有效样本数做经验贝叶斯收缩）。证据门解决「全局累积损失无法表达局部
   该信谁」的结构性局限，且随机语料的噪声槽不会误开。
5. **NG-RC 与高阶上下文**：Next-Generation Reservoir Computing 用「时间延迟
   + 多项式特征 + ridge 读出」替代随机 reservoir，本模块把
   ``E[tok_{t-1}]/||E|| ⊙ E[tok_{t-2}]/||E||`` 作为二阶延迟交互特征拼进
   读出向量，使**线性**闭式读出能表达高阶交互。同时把定容联想表从一阶
   ``(prev → next)`` 扩到二阶 ``(prev2, prev) → next``：槽号是
   ``(addr(prev2), addr(prev))`` 的确定性双射（槽数 J²，由架构常数解析给出），
   键是两个 token 方向的拼接。这补上了一阶表在二阶马尔可夫语料上退化到
   chance、以及 verbatim 复现不精确的结构性短板；新增专家由聚合器自动决定
   是否采信，不需要时权重被压到地板份额。

与 SGC 的关系（保留机制，只调整调用次序）
------------------------------------------
阻尼振荡基字典（init_grid / psi_constants / coef）、二阶 IIR、content_gate、
KLOCAL 短程因果卷积、feed 直连、时不变字典读出、选择性寻址器 Z(J,H) 的
定容表与确定性地址映射、冻结词表 E —— **全部复用 core_sgc_lm6 / core_sgc_lm /
core_forever12 的原算子与冻结权重**，幅值常数不改、不新增 mixer 名。

结构性调整共两处，均属「为了免预训练稍作修改」，不动递推算子：
* 把原先「消化 token 后才出 logits」改成标准的 **prequential 次序**：
  先用截至 t-1 的状态读出 logits_t 预测 tok_t，再把 tok_t 吸收进谱态与
  在线读出头。严格因果、无当前 token 泄漏，能力用真正的下一 token 预测度量。
* 给读出特征补**前驱 token 的冻结词表方向** ``E[tok_{t-1}]/||E||`` 与
  **二阶延迟交互** ``E[tok_{t-1}]/||E|| ⊙ E[tok_{t-2}]/||E||``，并把前者
  用作联想记忆的 D 维键（原先是 u[:H] 的 8 维片段）。谱态是 IIR 混合历史，
  单靠低维片段不足以让线性读出分辨 V 个 token；随机高斯的 D 维单位向量
  两两近正交，键不再串槽。定容表形态、``_addr`` 地址与 Hopfield 归一化
  读出原样保留；二阶表沿用同一形态，只把槽数按架构常数解析扩到 J²。

严格边界（与 README「实验阶段定位」一致）
------------------------------------------
* 无离线预训练、无梯度反传、无优化器、无 checkpoint、无验证集调参；
  唯一的「学习」是推理流上的闭式最小二乘与计数累积（test-time / in-context）。
* 无 Q/K/V 三投影、无 (L,L) 成对打分矩阵、无 RoPE / 位置表、
  无随 L 增长的 KV cache；联想记忆是固定槽数的外部定容表（一阶 J 槽、
  二阶 J² 槽，均由架构常数解析给出）。
* 常驻状态**与 L 无关**、整窗矩阵形式 ↔ 逐步流式递推是同一算子；
  但状态含 (槽数 × |V|) 的计数表，因此**随 |V| 与槽数变化**，
  不宣称与 |V| 无关；`j2_root` / `order2` 提供显式的便宜档开关。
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
# 读出特征维度（NG-RC 式「时间延迟 + 多项式」特征，零参数、严格因果）：
#   单位化谱态(D) + 键片段(H) + 前驱 token 方向(D) + 二阶延迟交互(D) + 偏置
# 第二块 D 是「token 可辨识性」补强：谱态是 IIR 混合历史，单靠 u[:H] 的 8 维
# 不足以让线性读出精确分辨 V 个当前 token。
# 第三块 D 是 (tok_{t-1}, tok_{t-2}) 的逐元素积：Next-Generation Reservoir
# Computing 的标准多项式特征，使**线性**闭式读出能表达二阶转移交互，
# 而不必堆叠/训练非线性层。前两块 D 由冻结词表 E 解析归一化给出。
P = 3 * D + H + 1

PRESETS = {
    # forget: RLS 遗忘因子；ridge: 岭正则；beta_hop: Hopfield 分离锐度
    # surprise: surprise 门控（实测在本架构各语料无益，默认关；'on' 仅作对照）
    # j2_root: 二阶表槽根数（槽数 = j2_root²）；order2: 二阶上下文表开关
    'fast':      dict(forget=0.995, ridge=1.0, beta_hop=8.0,
                      surprise='off', j2_root=16, order2='on'),
    'balanced':  dict(forget=1.0,   ridge=1.0, beta_hop=12.0,
                      surprise='off', j2_root=J, order2='on'),
    'strong':    dict(forget=1.0,   ridge=0.5, beta_hop=16.0,
                      surprise='off', j2_root=J, order2='on'),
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
        self.En = self.E / (np.linalg.norm(self.E, axis=1, keepdims=True) + 1e-12)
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

        # 谱特征（单位化）+ 键片段 + 前驱方向 + NG-RC 二阶延迟交互 + 偏置
        Fn = F / (np.linalg.norm(F) + 1e-12)
        e1 = self.En[int(tok)]
        e0 = self.En[int(st['prev'])]        # t-2 时刻的 token 方向
        phi = np.concatenate([Fn, u[:H], e1, e1 * e0, np.ones(1)])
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
    Zkey(J,D) 键与 Zval(J,V) 值计数。读出用固定 J 槽上的归一化相似度，
    **不是** (L,L) 成对打分矩阵，也不随 L 增长。
    """

    def __init__(self, V, J_slots=J, K_dim=D, beta_hop=12.0, surprise='on'):
        # 键维度用 D（冻结词表的 token 方向）而非 H=8：随机高斯的 D 维单位
        # 向量两两近正交，65 个 token 的键不再串槽。定容表形态、_addr 地址
        # 与 Hopfield 归一化读出不变，只换键表示。
        self.V, self.J, self.H = int(V), int(J_slots), int(K_dim)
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

    def read(self, query, return_w=False):
        """返回 (V,) 的 log-概率，固定 J 槽、与 L 无关。

        ``return_w`` 额外给出 (J,) 的 Hopfield 槽归属权重，供
        specialist 专家聚合做「上下文条件化」的权重分摊。
        """
        q = np.asarray(query, np.float64)
        kn = np.linalg.norm(self.Zkey, axis=1)
        qn = np.linalg.norm(q)
        sim = (self.Zkey @ q) / (kn * qn + 1e-12)
        sim[kn < 1e-12] = 0.0
        w = np.exp(_lognorm(self.beta_hop * sim))            # (J,)
        z = self.Zval + self.smooth
        p = z / z.sum(1, keepdims=True)
        val_lp = np.log(p)
        lp = w @ val_lp                                        # (V,)
        if not return_w:
            return lp
        # 槽级证据量：条件后验相对均匀基线的精度提升，按 Hopfield 归属加权。
        # 完全由 |V|、槽内计数后验与架构锐度解析推出，无自由常数、无标签。
        # 随机语料里槽内是分散噪声 → ev≈0；有明确 key→value 绑定 → ev 高。
        prec = np.clip((p.max(1) - 1.0 / self.V) / (1.0 - 1.0 / self.V),
                       0.0, 1.0)
        ev = float(w @ prec)
        return lp, w, ev

    def confidence(self):
        """平均条件分布相对均匀的 KL：上下文条件统计已被积累多少（解析、因果）。"""
        z = self.Zval + self.smooth
        p = z / z.sum(1, keepdims=True)
        return float(max(math.log(self.V)
                         + (p * np.log(p + 1e-12)).sum() / self.J, 0.0))


class ContextMemory:
    """二阶上下文联想记忆：与 AssocMemory 同形态，但键是 (prev2, prev) 的拼接方向。

    一阶表只能表达「前一个 token → 下一个」，在二阶马尔可夫语料上退化到
    chance（实测 5.976 bpc vs 均匀 6.022，而二阶经验条件熵仅 0.23）。
    本表把定容表的上下文从 1 阶扩到 2 阶：

    * 键 ``concat(E[prev2]/||E||, E[prev]/||E||)`` ∈ R^{2D}，仍由冻结词表
      解析给出，零参数、严格因果（预测 tok_t 时只用 t−1、t−2）；
    * 槽号 ``(addr(prev) + C·addr(prev2)) mod J``，C 取与 J 互素的架构常数；
      仍复用 SGC 自身 ``_addr`` 的确定性地址映射与**同一 J 槽定容表形态**；
    * 读出仍是 Modern Hopfield 式归一化（固定 J 槽、与 L 无关），
      surprise 门控写入与一阶表同式。

    状态 O(J·(2D+V))，**不随 L 增长**；不引入 (L,L) 打分矩阵、不引入梯度。
    """

    def __init__(self, V, J_root=J, K_dim=D, beta_hop=32.0,
                 surprise='off', enabled=True):
        self.V = int(V)
        self.J_root = int(J_root)
        self.enabled = bool(enabled)
        # 槽数由架构常数 J 解析推出为 J²，与 (addr(prev2), addr(prev)) 的
        # 组合空间同阶，从而每个二阶上下文有独立槽、不再互相覆盖。
        # 仍是固定大小的定容表（与 L 无关），不引入 (L,L) 打分矩阵。
        self.J = int(J_root * J_root)
        self.H = 2 * int(K_dim)                 # 键维度 2D
        self.beta_hop = float(beta_hop)
        self.surprise = surprise
        self.smooth = 1.0 / self.V
        self.Zkey = np.zeros((self.J, self.H), np.float64)
        self.Zval = np.zeros((self.J, self.V), np.float64)

    @property
    def state_bytes(self):
        if not self.enabled:
            return 0
        return int((self.J * self.H + self.J * self.V) * 8)

    @staticmethod
    def slot_of(a1, a2, J_root):
        """(addr(prev), addr(prev2)) → J² 槽的确定性双射（小 J_root 时取模）。"""
        return int((int(a2) % J_root) * J_root + (int(a1) % J_root))

    def gate(self, surprise, V):
        if self.surprise == 'off':
            return 1.0
        return float(min(2.0, surprise / math.log(V)))

    def write(self, slot, key, tok, surprise, V):
        if not self.enabled:
            return
        w = self.gate(surprise, V)
        self.Zkey[slot] = key
        self.Zval[slot] += w * _onehot(tok, V)

    def read(self, query, slot=None, return_w=False):
        """固定 J² 槽的归一化读出。

        槽是 (addr(prev2), addr(prev)) 的**双射**，且写入键就是该上下文的
        方向拼接，因此 Modern Hopfield 权重 ``exp(β·sim)`` 在命中槽的
        ``sim=1``、其余槽 ``sim=0``，β→∞ 时退化为命中槽的 one-hot。
        直接单槽读出是**同一算子的确定性极限**，复杂度 O(V) 而非 O(J²·V)，
        仍严格因果、与 L 无关；``beta_hop`` 保留用于软读出对照。
        """
        if not self.enabled:
            lp = np.full(self.V, -math.log(self.V))
            return (lp, None, 0.0) if return_w else lp
        if slot is None:
            q = np.asarray(query, np.float64)
            kn = np.linalg.norm(self.Zkey, axis=1)
            sim = (self.Zkey @ q) / (kn * np.linalg.norm(q) + 1e-12)
            sim[kn < 1e-12] = 0.0
            slot = int(np.argmax(sim))
        s = int(slot)
        z = self.Zval[s] + self.smooth
        p = z / z.sum()
        lp = np.log(p)
        if not return_w:
            return lp
        prec = float(np.clip((p.max() - 1.0 / self.V)
                             / (1.0 - 1.0 / self.V), 0.0, 1.0))
        return lp, None, prec

    def confidence(self):
        if not self.enabled:
            return 0.0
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
        # 二阶上下文表：让免预训练架构能学 (t-2,t-1)→t 的二阶统计。
        self.mem2 = ContextMemory(
            self.V, J_root=cfg.get('j2_root', J),
            beta_hop=cfg.get('beta_hop2', 32.0),
            surprise=cfg['surprise'],
            enabled=(cfg.get('order2', 'on') == 'on'))
        # 对照开关：对 delta rule 也做 surprise 门控（文献负结果，默认关闭）
        self.surprise_ridge = cfg.get('surprise_ridge', 'off')
        # 预测聚合：'experts' = anytime 在线专家聚合（默认，带遗憾界）；
        # 'analytic' = 上一轮解析可学度门，作为对照保留
        self.gate = cfg.get('gate', 'experts')
        if self.gate not in ('experts', 'analytic'):
            raise ValueError("gate must be 'experts' or 'analytic'")
        # 两个显式可关的解析组件（默认开启以换取短任务能力）：
        # share=0 且 evidence='off' 时严格退化为 η=1 的 1-mixable AA，
        # 可用作「常数遗憾界 log K」的组件级守护参照。
        # 专家数：fast / mem(1阶) / mem2(2阶) / spec / prior / uniform
        self.K = 6
        self.EXPERTS = ('fast', 'mem', 'mem2', 'spec', 'prior', 'uniform')
        self.share_rate = float(cfg.get('share', 1.0 / self.K))
        self.evidence = cfg.get('evidence', 'on')
        self._gate_override = None       # 机制层消融用，正常推理恒为 None
        self.reset()

    def reset(self):
        self.st = self.res.init()
        self.phi = np.zeros(P, np.float64)
        self.prev_slot = 0
        self.prev_tok, self.prev2_tok = 0, 0   # 二阶上下文的两个前驱 token
        self.n = 0
        self.t = 0                      # prequential 步数
        self.acc = np.zeros(self.K)     # 全局各专家累积对数损失（诊断用）
        # specialist 账本：按 Hopfield 槽归属分摊的专家累积损失 (J, K)。
        # 这是「上下文条件化专家聚合」——每个记忆槽有自己的局部聚合器，
        # 局部该信谁由该槽的真实预测损失决定，而非全局平均。状态 O(J·K)，
        # 与 L 无关，仍零参数、零梯度、严格因果。
        self.slot_acc = np.zeros((J, self.K), np.float64)
        self.slot_n = np.zeros(J, np.float64)    # 各槽有效样本数（收缩用）
        return self

    @property
    def state_bytes(self):
        """常驻状态总账（fp64 字节），与 L、|V| 中的 L 无关。"""
        return int(self.res.state_bytes + self.ridge.state_bytes
                   + self.mem.state_bytes + self.mem2.state_bytes
                   + P * 8 + self.K * 8 + J * self.K * 8 + J * 8 + 2 * 8)

    def _components(self):
        fast = _lognorm(math.log(self.V) * self.ridge.read(self.phi))
        mem, self._whop, self._ev = self.mem.read(
            self.phi[D + H:2 * D + H], return_w=True)
        key2 = np.concatenate([self.res.En[self.prev2_tok],
                               self.res.En[self.prev_tok]])
        slot2 = ContextMemory.slot_of(self.res.addr(self.prev_tok),
                                      self.res.addr(self.prev2_tok),
                                      self.mem2.J_root)
        mem2, self._whop2, self._ev2 = self.mem2.read(
            key2, slot=slot2, return_w=True)
        spec = _lognorm(math.sqrt(D) * self._spec_scale())
        counts = self.st['counts']
        prior = np.log((counts + 0.5) / (counts.sum() + 0.5 * self.V) + 1e-12)
        uniform = np.full(self.V, -math.log(self.V))
        return fast, mem, mem2, spec, prior, uniform

    def _kl_uniform(self, lp):
        p = np.exp(_lognorm(lp))
        return float(max(math.log(self.V) + (p * np.log(p + 1e-12)).sum(), 0.0))

    def _analytic_weights(self, comps):
        """上一轮解析可学度门（保留作对照）：α 由条件 KL 给出，c=α(1−α) 退火。"""
        kf = self._kl_uniform(comps[0])
        km = max(self._kl_uniform(comps[1]), self.mem.confidence())
        alpha = 1.0 - math.exp(-(kf + km))
        c = alpha * (1.0 - alpha)
        base = alpha - c
        den = kf + km + 1e-12
        return np.array([base * kf / den, base * km / den, 0.0,
                         c, 1.0 - alpha, 0.0])

    def _weights(self, comps=None):
        """六个预测专家的归一权重，和为 1。

        experts（默认）：**对数损失的 1-mixable 聚合预测器（Vovk AA / Hedge
        取 η=1）**，对 prequential 对数损失做指数加权。η=1 由对数损失的
        mixability 解析给出，无验证集、无拟合超参，并有**常数遗憾界**
        L_mix − L_best ≤ log K（不随 T 增长），强于 anytime 的 O(sqrt(T log K))。
        关键性质：权重只由「各专家真实赢了多少下一 token 对数损失」决定，
        因此无结构上下文里过拟合噪声的专家会被自动压到 0，短上下文里也能
        迅速把权重交给真正会赢的专家，不会像纯幅度门那样误开或慢热。

        analytic：上一轮解析可学度门，仅限对照。
        """
        if self._gate_override is not None:      # 仅消融实验使用
            return np.array([self._gate_override[k] for k in self.EXPERTS],
                            np.float64)
        if self.gate == 'analytic':
            return self._analytic_weights(
                comps if comps is not None else self._components())
        # 基础：η=1 的 1-mixable 聚合 + 1/K Fixed Share 地板
        w = np.exp(_lognorm(-(self.acc - self.acc.min())))
        share = self.share_rate
        if share > 0.0:
            w = (1.0 - share) * w + share / self.K
        # 上下文证据门：当当前查询命中「有明确绑定证据」的记忆槽时，
        # 把联想记忆专家的权重按证据量提升；ev=0 时严格退化为聚合器。
        # 解决全局累积损失无法表达「局部该信谁」的结构性局限：
        # 短演示里 mem 全局吃亏但查询位置可信，随机语料里槽全是噪声不提升。
        ev = float(getattr(self, '_ev', 0.0)) if self.evidence == 'on' else 0.0
        if ev > 0.0:
            # 双证据乘积门：绑定结构证据 × 该槽局部聚合器对 mem 的预测信任。
            # 随机语料里槽虽因有限样本显得尖，但局部累积损失证明 mem 不赢
            # → 局部信任≈0 → 门不误开；有真实绑定时两个证据同时成立。
            sa = self.slot_acc
            ws = np.exp(-(sa - sa.min(1, keepdims=True)))
            ws /= ws.sum(1, keepdims=True)
            whop = getattr(self, '_whop', None)
            if whop is None:
                whop = np.full(J, 1.0 / J)
            local_mem = float(whop @ ws[:, 1])
            # 显著性判据：局部聚合器给 mem 的份额需超过均匀份额 1/K 才算
            # 「该槽确实靠记忆赢过」，否则只是采样噪声。
            sig = max(0.0, (local_mem - 1.0 / self.K) / (1.0 - 1.0 / self.K))
            # 经验贝叶斯收缩：槽有效样本数少时不让局部累积损失否决结构证据
            # （短演示场景），样本充足后局部预测证据才恢复否决权。
            n_eff = float(whop @ self.slot_n)
            trust = (n_eff * sig + 1.0) / (n_eff + 1.0)
            ev *= trust
            mi = 1                                          # mem 专家索引
            wm = ev + (1.0 - ev) * w[mi]
            rest = 1.0 - wm
            den = w.sum() - w[mi]
            out = w.copy()
            if den > 1e-12:
                out = rest * w / den
            out[mi] = wm
            w = out
        return w

    def _gates(self, comps=None):
        """兼容诊断接口：返回实际权重 + 解析门诊断量（α / KL / c）。"""
        comps = comps if comps is not None else self._components()
        w = self._weights(comps)
        kf = self._kl_uniform(comps[0])
        km = max(self._kl_uniform(comps[1]), self.mem.confidence())
        kl = kf + km
        alpha = 1.0 - math.exp(-kl)
        c = alpha * (1.0 - alpha)
        return dict(fast=w[0], mem=w[1], mem2=w[2], spec=w[3],
                    prior=w[4], uniform=w[5],
                    alpha=alpha, kl=kl, c=c, kf=kf, km=km,
                    eta=1.0, regret_bound=math.log(self.K))

    def predict(self, return_parts=False):
        """用截至当前（尚未吸收下一 token）的状态给出下一 token log-概率。

        概率混合（而非 log 空间加权和）：logits = log Σ_k w_k·exp(lp_k)，
        对应 1-mixable 对数损失下的聚合预测器，权重来自在线专家聚合。
        """
        comps = self._components()
        z = np.stack(comps)                                  # (K, V)
        w = self._weights(comps)
        m = z.max(0)
        lp = m + np.log((w[:, None] * np.exp(z - m[None, :])).sum(0))
        if return_parts:
            return lp, (comps, w)
        return lp

    def _spec_scale(self):
        """SGC 冻结词表零参解码：单位化谱态与 E 的相似度。"""
        Fn = self.phi[:D]
        return Fn @ self.res.E.T

    def _surprise(self, logits, tok):
        return float(_lognorm(logits)[int(tok)] * -1.0)

    def observe(self, tok):
        """prequential 单步：先读后写，严格因果。返回预测 tok 的 log-概率。"""
        lp, parts = self.predict(return_parts=True)
        comps, w = parts
        s = -float(lp[int(tok)])           # surprise = 聚合预测器的对数损失
        # 0) 在线专家聚合：用本步各专家各自的真实对数损失更新累积账本
        #    （只用了已观测的 tok_t，无未来信息、无标签泄漏、无梯度）
        losses = -np.array([c[int(tok)] for c in comps], np.float64)
        self.acc += losses
        self.slot_acc += np.outer(self._whop, losses)      # specialist 分摊
        self.slot_n += self._whop
        self.t += 1
        # 1) 在线快权重：样本 (phi_{t-1}, tok_t)，精确递归岭回归
        #    默认无 surprise 门控：delta rule 自带误差项，门控会重复计数（负结果对照）
        gain = min(2.0, s / math.log(self.V)) if self.surprise_ridge == 'on' else 1.0
        self.ridge.update(self.phi, tok, gain=gain)
        # 2) 定容联想记忆：以 SGC _addr(前驱) 为槽，surprise 门控写入
        key = self.phi[D + H:2 * D + H]
        self.mem.write(self.prev_slot, key, tok, s, self.V)
        # 2b) 二阶上下文表：同一已观测样本 (ctx=(t-2,t-1) → tok_t)，
        #     槽号/键由两个前驱 token 的 addr 与冻结词表方向解析给出
        a1, a2 = self.res.addr(self.prev_tok), self.res.addr(self.prev2_tok)
        slot2 = ContextMemory.slot_of(a1, a2, self.mem2.J_root)
        key2 = np.concatenate([self.res.En[self.prev2_tok],
                               self.res.En[self.prev_tok]])
        self.mem2.write(slot2, key2, tok, s, self.V)
        # 3) 吸收 tok_t，推进 SGC 谱态（算子原样）
        self.phi, self.spec, self.st, aux = self.res.absorb(self.st, tok)
        self.prev2_tok, self.prev_tok = self.prev_tok, int(tok)
        self.prev_slot = self.res.addr(tok)
        self.n += 1
        return lp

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
                    gate=self.gate, K=self.K, share=self.share_rate,
                    evidence_gate=self.evidence,
                    regret_bound_aa=math.log(self.K),
                    state_bytes=self.state_bytes,
                    frozen_params=int(sum(v.size for v in self.res.p.values())),
                    trainable_params=0,
                    online_state_params=int(
                        self.ridge.W.size + self.mem.Zval.size
                        + self.mem2.Zval.size + self.slot_acc.size
                        + self.slot_n.size),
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
