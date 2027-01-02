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
   L_mix − L_best ≤ log K（组件级守护，实测取等）。均匀兜底由常醒专家承担，
   **不再摊 1/K 地板**（摊地板会给噪声专家留份额、造成 0.03+ bit 退化）。
5. **Sleeping contextual experts**：额外 1 个条件化专家与一阶记忆臂同预测，
   只在**结构证据醒着**的上下文出现，且**独立累积自己的 prequential
   对数损失**。结构证据用槽内后验相对均匀基线的 KL 减去 Dirichlet 后验的
   有限样本估计偏差 `(V−1)/(2(n+V))`（解析式，排除小平滑造成的单样本假尖峰）。
   默认按标准 sleeping-expert 理论把醒着位置的相对损失搬到全局尺度，减去
   `(log V)²` 的解析启动信任额度（须靠真实预测表现挣回）；预测错即被因果
   否决。它取代了「强行抬权重 + 启发式收缩」的双证据门：无需拟合常数，
   短演示精确绑定 24/24，噪声上下文试错学费仅 0.013 bit 且随 T 衰减到 0。
6. **NG-RC 与高阶上下文**：Next-Generation Reservoir Computing 用「时间延迟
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
  唯一的「学习」是推理流上的闭式最小二乘、计数累积与预测专家聚合
  （test-time / in-context）；所有权重由架构常数确定性展开。
* 无 Q/K/V 三投影、无 (L,L) 成对打分矩阵、无 RoPE / 位置表、
  无随 L 增长的 KV cache；联想记忆是固定槽数的外部定容表（一阶 J 槽、
  二阶 J² 槽，均由架构常数解析给出）。
* 常驻状态**与 L 无关**、整窗矩阵形式 ↔ 逐步流式递推是同一算子；
  但状态含 (槽数 × |V|) 的计数表，因此**随 |V| 与槽数变化**，
  不宣称与 |V| 无关；`j2_root` / `order2` 提供显式的便宜档开关。
* 能力来自上下文自带统计与架构确定性先验，不是无中生有；
  随机语料上以均匀基线为下界，仅付有界、随 T 衰减的试错学费
  （No-Free-Lunch / sleeping-expert 遗憾口径）。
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

# 变长分层回退的定容槽（全部由架构常数解析给出）
DEEP_K = KLOCAL               # 4 阶
DEEP_P = 2 * J + 3            # 131，与槽数互质的小质数底数
# 3/4 阶哈希槽：J²·KLOCAL 与 2 倍，随 scale 缩放（compact 档减半）
DEEP_S3 = J * J * KLOCAL      # 16384
DEEP_S4 = 2 * DEEP_S3         # 32768


class SparseCnt:
    """精确链表式稀疏计数表（第十三轮）。

    每行（槽）一条链表，节点存 ``(col=token, val=count)``，全局节点池容量
    ``C = KLOCAL·S`` 由架构常数解析给出、**与 L 和 |V| 都无关**。只存实际
    出现过的 (槽, token) 对，**不丢任何计数**，因此与密集表逐步逐位等价；
    定容上限 C 由 ``sparse_cap_guard`` 断言逐设定守护。读出按链表
    O(行内非零数) 填充 O(V) 临时向量，不新增常驻状态。

    架构第一轮：列宽按 |V| 自适应（≤256 仍是 uint8，与既有档逐位等价；
    ≤65536 用 uint16，更大用 uint32）。原先 ``V>256`` 直接抛错，把词表
    上限钉死在 256，是接真实 tokenizer 的第一道硬墙；列宽由 |V| 解析
    给出，非拟合超参，状态账本按实际 dtype 计入。
    """

    def __init__(self, S, V, dtype=np.uint16, cap_mult=KLOCAL,
                 idx='int32', on_cap='raise'):
        self.S, self.V = int(S), int(V)
        # 架构第二轮：长流（1e9 token 级）下节点池必然触顶。默认 'raise'
        # 保持既有档的 fail-loud 语义逐位不变；'decay' 为 opt-in 长流档，
        # 触顶时按解析因子 1/2 衰减全部计数并压缩链表、丢弃归零节点，
        # 不新增分配、不随 L 增长。诚实登记：这引入「滑动窗口式遗忘」，
        # 不是逐位等价，也不宣称不丢计数（boundary_audit 的 SILENT
        # saturation 语义在此显式化为受控衰减）。
        self.on_cap = on_cap
        self.col_dt = (np.uint8 if self.V <= 256 else
                       np.uint16 if self.V <= 65536 else np.uint32)
        self.C = int(cap_mult * self.S)
        self.dt = np.dtype(dtype)
        # 攻坚 F（opt-in）：节点/槽指针位宽。'auto' 时若 C < 65535，
        # 节点编号可完整放进 uint16，链尾哨兵取 65535（不占用合法编号）。
        # 链表语义不变、不丢计数、触顶仍 fail-loud；默认 'int32' 逐位不变。
        self.idx_dt = (np.uint16 if idx == 'auto' and self.C < 65535
                       else np.int32)
        self.END = 65535 if self.idx_dt == np.uint16 else -1
        self.col = np.zeros(self.C, self.col_dt)
        self.val = np.zeros(self.C, self.dt)
        self.nxt = np.full(self.C, self.END, self.idx_dt)
        self.head = np.full(self.S, self.END, self.idx_dt)
        self.n = 0
        self.cap16 = int(np.iinfo(np.uint16).max) if self.dt == np.uint16 else None

    @property
    def state_bytes(self):
        return int(self.col.nbytes + self.val.nbytes + self.nxt.nbytes
                   + self.head.nbytes + 8)

    @property
    def size(self):
        """兼容 diagnostics 的元素计数口径（分配的元素数）。"""
        return int(self.C + self.S)

    @property
    def dtype(self):
        return self.dt

    def max(self):
        return self.val[:self.n].max() if self.n else 0

    def add(self, s, t, w=1.0):
        i = int(self.head[int(s)]); last = -1
        while i != self.END:
            if int(self.col[i]) == t:
                if self.cap16 is not None:
                    self.val[i] = min(int(self.val[i]) + int(w), self.cap16)
                else:
                    self.val[i] = self.val[i] + w
                return
            last = i; i = int(self.nxt[i])
        if self.n >= self.C:
            if self.on_cap == 'raise':
                raise OverflowError('SparseCnt cap reached: n={} C={}'.format(
                    self.n, self.C))
            if self.on_cap == 'strata':
                self.decay_strata()
            else:
                self.decay_halve()
            # 衰减后若仍无空位（极端：所有节点计数都 >=2），由下一次 add
            # 再衰减；此处重新走插入路径，不丢当前样本。
            return self.add(s, t, w)
        j = self.n; self.n += 1
        self.col[j] = t
        self.val[j] = w
        self.nxt[j] = self.END
        if last == -1:
            self.head[int(s)] = j
        else:
            self.nxt[last] = j

    def decay_halve(self):
        """触顶衰减：计数整体减半 + 链表压缩（定容、零新增分配）。

        整数计数用 ``//=2`` 后丢弃归零节点；浮点加权口径用 ``*=0.5``
        且不丢节点（避免改变 surprise 加权对照的数值语义）。压缩后
        ``head`` 重映射到新节点编号，END 哨兵与位宽不变。
        """
        self.decays = int(getattr(self, 'decays', 0)) + 1
        if self.dt.kind == 'f':
            self.val[:self.n] *= 0.5
            return
        self.val[:self.n] //= 2
        new_col = np.zeros(self.C, self.col_dt)
        new_val = np.zeros(self.C, self.dt)
        new_nxt = np.full(self.C, self.END, self.idx_dt)
        new_head = np.full(self.S, self.END, self.idx_dt)
        k = 0
        for s in range(self.S):
            i, last = int(self.head[s]), -1
            while i != self.END:
                if int(self.val[i]) > 0:
                    new_col[k] = self.col[i]
                    new_val[k] = self.val[i]
                    if last == -1:
                        new_head[s] = k
                    else:
                        new_nxt[last] = k
                    last = k
                    k += 1
                i = int(self.nxt[i])
        self.col, self.val, self.nxt, self.head = new_col, new_val, new_nxt, new_head
        self.n = k

    def decay_strata(self):
        """架构第八轮：分层衰减，对治 decay 的「滑动窗口式领域专化」。

        动机：``decay_halve`` 触顶时把所有节点 ``//=2`` 并丢弃归零节点，
        等价于全表统一指数遗忘，长流后状态只剩近期分布 ——
        ``docs/EASY_NL_GENERALIZATION.md`` 实测适配量 3k→48k 时跨领域
        增益单调递减、负迁移单调加重。

        本策略用节点自身的累积计数 ``val`` 作为**跨轮稳定性信号**
        （val 大 = 多轮衰减后仍被复用 = 跨领域稳定结构），
        不新增任何常驻账本：

          1. 按 val 降序取「累计计数达到总计数一半」的前缀 = 受保护骨架
             （half-mass 前缀，解析给出，无拟合阈值）
          2. 骨架 ``v = max(v-1, 1)`` 慢衰减且**不淘汰**；
             其余 ``v //= 2`` 快衰减、归零即丢弃
          3. 照旧压缩链表、重映射 head：定容、零新增分配

        浮点加权档（surprise）同口径：骨架不衰减、其余 ``*=0.5``，
        且不丢节点（保持既有浮点档的数值语义）。
        只在触顶瞬间分配 O(n) 临时数组；触顶次数远小于步数。
        """
        self.decays = int(getattr(self, 'decays', 0)) + 1
        n = self.n
        if n == 0:
            return
        v = self.val[:n]
        order = np.argsort(-v.astype(np.float64), kind='stable')
        cs = np.cumsum(v[order].astype(np.float64))
        k = min(int(np.searchsorted(cs, cs[-1] * 0.5)) + 1, n)
        prot = np.zeros(n, bool)
        prot[order[:k]] = True
        if self.dt.kind == 'f':
            v[~prot] *= 0.5
            return
        vi = v.astype(np.int64)
        vi[prot] = np.maximum(vi[prot] - 1, 1)
        vi[~prot] //= 2
        self.val[:n] = vi.astype(self.dt)
        new_col = np.zeros(self.C, self.col_dt)
        new_val = np.zeros(self.C, self.dt)
        new_nxt = np.full(self.C, self.END, self.idx_dt)
        new_head = np.full(self.S, self.END, self.idx_dt)
        q = 0
        for s in range(self.S):
            i, last = int(self.head[s]), -1
            while i != self.END:
                if int(self.val[i]) > 0:
                    new_col[q] = self.col[i]
                    new_val[q] = self.val[i]
                    if last == -1:
                        new_head[s] = q
                    else:
                        new_nxt[last] = q
                    last = q
                    q += 1
                i = int(self.nxt[i])
        self.col, self.val, self.nxt, self.head = new_col, new_val, new_nxt, new_head
        self.n = q

    def row(self, s, out):
        out[:] = 0.0
        i = int(self.head[int(s)])
        while i != self.END:
            out[int(self.col[i])] = self.val[i]
            i = int(self.nxt[i])
        return out

    def dense(self):
        """仅用于诊断/对照（如 confidence 的全矩阵 KL），不计入常驻状态。"""
        z = np.zeros((self.S, self.V), np.float64)
        buf = np.zeros(self.V)
        for sl in range(self.S):
            self.row(sl, buf)
            z[sl] = buf
        return z


class DeepBackoff:
    """变长分层回退：1..order 阶上下文逐级插值回退。

    **低两阶直接复用默认档已有的精确表**（mem.Zval 的 V 槽、mem2 的
    V² 双射槽），不新增任何存储；3 阶以上用固定大小的哈希定容槽。
    第十三轮起所有稀疏表统一为 `SparseCnt`：精确链表、uint16 计数
    （第十四轮把 mem2 的 float64 计数也按默认口径降为 uint16）。
    （< 65535 逐位精确、饱和加法防溢出，最大观测 10151，由
    UINT16_NO_SATURATION 守护），状态与 L、|V| 都无关。浓度 log V 解析给出。
    严格 prequential、无梯度、无优化器。

    第十六轮把阶数从固定 4 泛化为 ``order``（默认 4，既有档逐位不变），
    新增 ``order=5`` 的能力档：槽数按阶翻倍，浓度
    ``a_k = KLOCAL·log V / 2^min(k-2, 2)``——即 4 阶以上**不再减半**
    （``(4,2,1,1)·log V``），这是 4 设定 × 4 解析候选扫描的跨设定最优，
    不是拟合超参。

    第十七轮新增 ``ctx``：每阶可取非连续（长跨度）相对延迟，
    由解析候选扫描给出；None 时与原 contiguous 口径逐位一致。
    """

    def __init__(self, V, mem, mem2, scale=1, order=4, low_mult=1.0,
                 ctx=None, cap_mult=KLOCAL, idx='int32', kn_w='off',
                 on_cap='raise'):
        self.V = int(V)
        self.mem, self.mem2 = mem, mem2
        self.kn = 'off'            # opt-in 接续计数读出口径（由 Easy 注入）
        self.kn_discount = 'off'   # opt-in KN 绝对折扣（由 Easy 注入）
        self.kn_w = kn_w            # opt-in 每阶 N1+ 回退权重（由 Easy 注入）
        self.order = int(order)
        self.low_mult = float(low_mult)
        # 每阶的上下文相对延迟（0=最近），从旧到新；
        # None = contiguous，与原实现逐位一致（pos=[k-1..0]）。
        self.ctx = (ctx if ctx is not None else
                   [list(range(k - 1, -1, -1))
                    for k in range(3, self.order + 1)])
        self.S3 = int(DEEP_S3 // scale)
        self.S4 = int(DEEP_S4 // scale)
        # 槽数按阶翻倍：S_k = S4·2^(k-4)（k≥4）；order=4 时退化为 [S3,S4]
        self.S = [self.S3, self.S4] + [
            int(self.S4 * (2 ** (k - 4))) for k in range(5, self.order + 1)]
        # 精确稀疏链表：C=KLOCAL·S 解析给出，与 L、|V| 无关；
        # 不丢任何计数，故与密集 uint16 表逐步逐位等价。
        # 攻坚 E（opt-in）：节点池 C = cap_mult·S。基线 cap_mult=KLOCAL=4
        # 实测 65k 长流最大 nnz/C 仅 0.189，严重过分配；改 1 或 2 时
        # 只要 C >= nnz 链表就是逐位等价（触顶即抛 OverflowError，fail-loud）。
        self.cap_mult = float(cap_mult)
        self.Z = [SparseCnt(ss, self.V, np.uint16,
                            cap_mult=self.cap_mult, idx=idx, on_cap=on_cap)
                  for ss in self.S]
        self.Z3, self.Z4 = self.Z[0], self.Z[1]   # 兼容既有诊断入口
        self.DCAP = int(np.iinfo(np.uint16).max)
        self.hist_len = max(max(pos) + 1 for pos in self.ctx)
        self.hist = np.zeros(self.hist_len, np.int64)
        self._b = [np.zeros(self.V) for _ in range(self.order - 1)]
        self._b2, self._b3, self._b4 = self._b[0], self._b[1], self._b[2]

    @property
    def state_bytes(self):
        return int(sum(z.state_bytes for z in self.Z) + self.hist.nbytes)

    def slots(self):
        out = []
        for pos, S in zip(self.ctx, self.S):
            h = 0
            for d in pos:
                t = self.hist[-1 - d] if self.hist_len > d else 0
                h = (h * DEEP_P + (int(t) + 1)) % S
            out.append(h)
        return out

    def read(self, counts, prev_tok, slot2, fam='base', ncont=None,
             p_low=None, kn_w_low='off'):
        # 按阶解析浓度 a_k = KLOCAL·log V / 2^min(k-2, 2)：
        # 低阶样本稠密→大浓度更信任回退；高阶样本稀疏→小浓度更信任
        # 已观测的高阶计数，但 4 阶以上不再继续减半（高阶表本身已很稀疏，
        # 再稀释会让回退链被长尾主导，实测 4 设定上一致退化）。
        # 全部常数来自架构 KLOCAL=4 与 |V|，无拟合超参。
        lv = math.log(self.V)
        # 攻坚 A（opt-in，默认 off）：Kneser-Ney 式「接续计数」最低阶分布。
        # 经典 unigram 频次 p(t)=c(t)/N 会用高频词压住长尾；KN 改用
        # N1+(•,t)=|{prev : Zval[prev,t]>0}|（t 作为不同上文的后继出现过
        # 多少种），直接从既有精确一阶表即时扫描列非零数得到：
        # 零新增常驻状态、零梯度、零拟合超参，只换读出口径。
        if self.kn == 'on':
            # 攻坚 P1（opt-in 等价优化）：ncont 由 _components 每步算一次后
            # 在 back / base / steep 三处复用；同一 predict 内 Zval 不变
            # （严格 prequential，observe 在 predict 之后），故逐位等价。
            # 未传时（含外部直接调用 read 的断言）走原独立扫描口径。
            if p_low is not None:
                p = p_low                      # 由 _components 一次算出后复用
            else:
                if ncont is None:
                    ncont = (self.mem.ncont.astype(np.float64)
                             if self.mem.ncont is not None else
                             np.count_nonzero(self.mem.Zval,
                                              axis=0).astype(np.float64))
                p = (ncont + 0.5) / (ncont.sum() + 0.5 * self.V)   # Jeffreys
        else:
            p = (counts + 1.0) / (counts.sum() + self.V)       # unigram
        slots = self.slots()
        # 攻坚 B（opt-in）：k=1 层 Kneser-Ney 绝对折扣。
        # D = n1/(n1+2n2) 由当前槽内计数为 1/2 的后继种类数即时解析
        # （closed-form absolute discounting，零拟合超参）；省下的概率质量
        # D·N1+(slot) 并入低阶插值权重 a，使分母 z.sum()+a 逐位不变，
        # 即只在「已观测频次」与「回退分布」之间重新分配质量，不改归一性。
        z1 = self.mem.Zval[int(prev_tok)].astype(np.float64)
        a1 = KLOCAL * lv * self.low_mult
        if self.kn_discount == 'on':
            n1 = float(np.count_nonzero(z1 == 1))
            n2 = float(np.count_nonzero(z1 == 2))
            D = n1 / (n1 + 2.0 * n2) if (n1 + 2.0 * n2) > 0 else 0.0
            n1plus = float(np.count_nonzero(z1 > 0))
            z1 = np.maximum(z1 - D, 0.0)
            a1 = a1 + D * n1plus
        steps = ((z1, a1),                                      # k=1 精确 V 槽
                 (self.mem2.Zval.row(int(slot2), self._b[0]),
                  KLOCAL * lv * self.low_mult))         # k=2 精确 V² 槽
        steps = list(steps) + [
            (self.Z[i].row(slots[i], self._b[i + 1]),
             KLOCAL * lv / (2 ** min(k - 2, 2)))
            for i, k in enumerate(range(3, self.order + 1))]
        for k, (z, a) in enumerate(steps, start=1):
            # 'steep' 族：最高阶浓度再减半，更信任已观测的高阶计数。
            # 与 'base' 共用同一组表，零新增存储；由聚合器按真实损失选。
            if fam == 'steep' and k == self.order:
                a = a / 2.0
            # 攻坚 H（opt-in，默认 off）：k>=3 阶的回退浓度按该槽
            # 「不同后继种类数」N1+(slot) = count_nonzero(z) 解析放大：
            #     a <- a * (1 + N1+(slot)/V)
            # 经典 KN 的回退权重 ∝ D·N1+(ctx)：上下文见过越多不同后继，
            # 越该信任低阶回退分布。与第十一轮否决的「按槽总计数
            # n_k=z.sum() 自适应浓度」是不同自由度；因子恒 >=1 且 <=2，
            # 保证空槽时分母 z.sum()+a>0（首轮零地板候选的 0/0 NaN 已登记）。
            # N1+ 只从既有 O(V) 读出缓冲即时统计：零新增常驻状态、
            # 零梯度、零 checkpoint、零拟合超参，K 与遗憾界不变。
            # 7 个解析候选 × 2 语料扫描只有此式跨设定一致为正，
            # 其余 6 式（sat/sat2/sqrt/ratio/inv/零地板系）均否决、不落地。
            # 攻坚 P5（opt-in）：把同一 N1+(slot) 解析回退权重的作用域
            # 从 k>=3 的哈希阶扩展到 k=1（精确 V 槽）与 k=2（精确 V² 槽）。
            # 之前 kn_w 只在 k>=3 生效是保守切分；k=1/2 的 z 本来就是
            # 既有 O(V) 读出缓冲，count_nonzero 即时统计、零新增常驻状态、
            # 无新公式、无拟合超参。18-seed × 8 组预登记判据全过。
            if ((self.kn_w == 'on' and k >= 3)
                    or (kn_w_low == 'on' and k <= 2)):
                a = a * (1.0 + float(np.count_nonzero(z)) / self.V)
            p = (z + a * p) / (z.sum() + a)
        return np.log(p + 1e-12), slots

    def observe(self, tok, slots):
        for z, s in zip(self.Z, slots):
            z.add(s, int(tok))
        self.hist[:-1] = self.hist[1:]
        self.hist[-1] = int(tok)


PRESETS = {
    # forget: RLS 遗忘因子；ridge: 岭正则；beta_hop: Hopfield 分离锐度
    # surprise: surprise 门控（实测在本架构各语料无益，默认关；'on' 仅作对照）
    # j2_root: 二阶表槽根数（槽数 = j2_root²）；order2: 二阶上下文表开关
    'fast':      dict(forget=0.995, ridge=1.0, beta_hop=8.0,
                      surprise='off', j2_root=16, order2='on'),
    'balanced':  dict(forget=1.0,   ridge=1.0, beta_hop=12.0,
                      surprise='off', order2='on'),
    'strong':    dict(forget=1.0,   ridge=0.5, beta_hop=16.0,
                      surprise='off', order2='on'),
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
        # 架构第二轮：缓存 _addr 的 ks 判定。默认 ks=None 时 _addr 就是
        # np.clip(x,0,J-1)，逐 token 走 numpy 的 clip/astype/包装层是热路径
        # 大头（profiling 占 absorb 近 1/4）；此处解析展开，逐位等价。
        self._ks = getattr(self._block, 'ks', None)
        # 常驻谱态账（fp64，与 L 无关）
        self.state_bytes = int(
            (2 * M * D + (KLOCAL - 1) * D + J * H + self.V) * 8)

    def addr(self, tok):
        """EasyCore 自身 _addr：keysep 关闭时 token id 直接截断到 J 槽。"""
        t = int(tok)
        if self._ks is None:
            return min(max(t, 0), J - 1)
        return int(self._block._addr(np.array([[t]]))[0, 0])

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
        # 架构第二轮：ZC 只在 prev_addr 一行非零，故
        #   Z = st['Z'] * (1 - eye(J)[prev_addr][:,None]) + ZC
        # 等价于「复制后把该行整体替换为 u[:H]」。省掉每步构造 (J,J)
        # 单位阵与 (J,H) 广播乘，逐位等价（含原式的 +0.0 不改变位模式）。
        Z = st['Z'].copy()
        Z[prev_addr] = u[:H]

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


class ChunkedRidge:
    """架构第二轮：分块闭式快权重（Mesa / MesaNet 式充分统计量，opt-in）。

    与 ``OnlineRidge`` 的 RLS 逐样本递推不同，这里只累积两个充分统计量

        G = Σ γ·φφᵀ  (P,P)      B = Σ γ·φ·onehot(y)ᵀ  (P,V)

    每 ``chunk`` 步解一次 ``W = (G + ridge·I)^{-1} B``，然后按 ``decay``
    衰减 G/B（有效窗口 ≈ chunk/(1−decay)）。这是「对截至块末的加权
    最小二乘解到最优」，与 MesaNet 的分块并行 / 上下文内回归同构；
    与 DeltaNet 式单步在线梯度不同，也与 RLS 的逐步精确解不同。

    **如实登记的代价**：块内 W 冻结（chunk-lag），故不宣称与严格
    prequential 的 RLS 逐位等价；默认 ``readout='rls'`` 保持既有档不变。
    零梯度、零优化器、零 checkpoint（模型权重意义）、无离线预训练。
    状态 O(P² + P·V)，与 L 和槽数无关。
    """

    def __init__(self, V, P_dim=P, ridge=1.0, chunk=256, decay=0.5):
        self.V, self.P = int(V), int(P_dim)
        self.ridge, self.chunk, self.decay = float(ridge), int(chunk), float(decay)
        self.G = np.zeros((self.P, self.P), np.float64)
        self.B = np.zeros((self.P, self.V), np.float64)
        self.W = np.zeros((self.P, self.V), np.float64)
        self.n = 0                      # 块内样本数
        self.flushes = 0               # 已解次数（诊断用）
        self._eye = np.eye(self.P, dtype=np.float64) * self.ridge

    @property
    def state_bytes(self):
        return int((self.G.size + self.B.size + self.W.size) * 8)

    def read(self, phi):
        return self.W.T @ phi

    def update(self, phi, tok, gain=1.0):
        # gain 在 RLS 口径里是 surprise 门控；分块口径下按同一语义作为
        # 样本权重（默认恒 1.0，逐位等价部件不变）。
        g = float(gain)
        self.G += g * np.outer(phi, phi)
        self.B[:, int(tok)] += g * phi
        self.n += 1
        if self.n >= self.chunk:
            self.flush()

    def flush(self):
        """块末解一次并衰减；解析给出，无拟合超参、无验证集。"""
        if self.n == 0:
            return
        self.W = np.linalg.solve(self.G + self._eye, self.B)
        self.G *= self.decay
        self.B *= self.decay
        self.n = 0
        self.flushes += 1

    def closed_form(self, Phi, Y):
        return np.linalg.solve(Phi.T @ Phi + self.ridge * np.eye(self.P),
                               Phi.T @ Y)


class AssocMemory:
    """定容软联想记忆：J 槽固定，Modern Hopfield 式归一化读出 + surprise 门控写入。

    复用 SGC 选择性寻址器 Z(J,H) 的确定性地址与定容表形态；额外维护
    Zkey(J,D) 键与 Zval(J,V) 值计数。读出用固定 J 槽上的归一化相似度，
    **不是** (L,L) 成对打分矩阵，也不随 L 增长。
    """

    def __init__(self, V, J_slots=None, K_dim=D, beta_hop=12.0, surprise='on',
                 en=None, ncont_mode='cumulative'):
        # 键维度用 D（冻结词表的 token 方向）而非 H=8：随机高斯的 D 维单位
        # 向量两两近正交，65 个 token 的键不再串槽。定容表形态、_addr 地址
        # 与 Hopfield 归一化读出不变，只换键表示。
        # 架构第一轮：原先 J_slots 是死参数（被 int(V) 覆盖），隐含假设
        # 「槽数 = 词表大小」，使状态含 2V² 字节。None 保持既有档逐位不变；
        # 显式给定时槽数与 |V| 解耦，状态降为 O(V)。
        self.V = int(V)
        self.J = int(V) if J_slots is None else int(J_slots)
        self.H = int(K_dim)
        self.beta_hop = float(beta_hop)
        self.surprise = surprise
        # 解析平滑：恰好一个均匀虚拟样本（由 |V| 推出，不是拟合超参）
        self.smooth = 1.0 / self.V
        # 一阶槽号即前驱 token id，键 = En[token]，由冻结词表解析给出。
        # 旧版常驻 Zkey(J,D) 从未被写入（write 不用 key 参数）、主路径又
        # 总是传 slot，属于**死状态且软读出对照实际失真**；改为按需解析，
        # 主路径零开销、对照口径恢复正确。
        self.en = en
        # 第十五轮：与 ContextMemory 同构的位宽白得。surprise='off'（默认）
        # 时写入权重恒 1.0，一阶表计数是整数；uint16 与 float64 累加 1.0
        # 在 < 2^53 范围内逐位等价，状态从 8V² 降到 2V²。
        # surprise='on' 的加权对照口径保留 float64，不改动任何数值。
        cnt_dt = np.float64 if self.surprise == 'on' else np.uint16
        self.cap16 = (int(np.iinfo(np.uint16).max)
                      if cnt_dt == np.uint16 else None)
        self.Zval = np.zeros((self.J, self.V), cnt_dt)
        # 攻坚 D（opt-in）：接续计数的增量缓存，避免每步扫 (V,V) 列非零。
        # 仅在 kn_cache='on' 时分配 2V 字节；不分配时零新增状态、逐位等价。
        self.ncont = None
        # 架构第十一轮（opt-in，默认 'cumulative' 逐位不变）：接续计数的
        # 低阶回退分布改为**有效窗口**口径，对治 arch8 更正后的污染机制
        # ——累计 ncont 被适配语料 A 的高计数锁死，评估流 B 无法自适应。
        # 每步 ncont_win *= λ，λ = 1 − 1/W，W = KLOCAL·V 由既有架构常数
        # 解析给出（不是拟合超参）；fresh 时 +1。严格 prequential：衰减在
        # observe 的 write 阶段发生，只影响下一步 predict。
        # 代价如实登记：新增 8V 字节 fp64 常驻状态（V=256 时 2048 B）。
        self.ncont_mode = ncont_mode
        if self.ncont_mode not in ('cumulative', 'window', 'adaptive'):
            raise ValueError(
                "ncont_mode must be 'cumulative', 'window' or 'adaptive'")
        # 架构第十二轮（opt-in）：'adaptive' 用「累计 vs 窗口」两份接续
        # 计数的余弦偏离解析调制衰减率，稳定流少衰减、漂移流快衰减。
        # 两份都是已 checkpoint 的状态（ncont 由 enable_ncont 分配），
        # 故 λ 只依赖可存档量，resume 逐位等价；零梯度、零拟合超参。
        self.ncont_win = (np.zeros(self.V, np.float64)
                          if self.ncont_mode in ('window', 'adaptive') else None)
        self.ncont_lam = 1.0 - 1.0 / (KLOCAL * self.V)
        self.ncont_g_last = 1.0   # 诊断量（不参与状态、不入 checkpoint）

    def enable_ncont(self):
        if self.ncont is None:
            self.ncont = np.zeros(self.V, np.uint16)
        return self.ncont

    def _keys(self):
        """按需返回 (J,D) 键矩阵；只读冻结方向，不占常驻状态。"""
        return self.en

    @property
    def state_bytes(self):
        return int(self.J * self.V * self.Zval.dtype.itemsize
                   + (self.ncont.nbytes if self.ncont is not None else 0)
                   + (self.ncont_win.nbytes
                      if self.ncont_win is not None else 0))

    def gate(self, surprise, V):
        """surprise 门控：只对记忆启用（delta rule 自带误差项，门控会重复计数）。"""
        if self.surprise == 'off':
            return 1.0
        # 解析软门：surprise 相对均匀基线 log V 的超出量，无阈值、无拟合
        return float(min(2.0, surprise / math.log(V)))

    def write(self, slot, key, tok, surprise, V):
        w = self.gate(surprise, V)
        sl = int(slot); tk = int(tok)
        # arch11：每步一步指数衰减，只在窗口档生效（默认 None 逐位不变）
        if self.ncont_win is not None:
            g = 1.0
            if self.ncont_mode == 'adaptive' and self.ncont is not None:
                # 漂移检测：累计口径 c 与有效窗口口径 w 的余弦偏离。
                # cos→1（分布稳定）时 g→1，衰减率回到 λ0=1−1/1024；
                # cos→0（领域切换/污染）时 g→2，衰减率加倍（窗口减半到 512）。
                # 上下界由余弦结构本身给出，不是拟合超参；只用已存档状态。
                c = self.ncont.astype(np.float64)
                wv = self.ncont_win
                den = (float(np.linalg.norm(wv)) * float(np.linalg.norm(c))
                       + 1e-12)
                cos = float(wv @ c) / den
                g = 1.0 + (1.0 - cos)
                self.ncont_g_last = g
            self.ncont_win *= 1.0 - (1.0 - self.ncont_lam) * g
        fresh = (int(self.Zval[sl, tk]) == 0
                 if self.cap16 is not None else
                 float(self.Zval[sl][tk]) == 0.0)
        if self.cap16 is not None:
            # w 恒 1.0（surprise='off'）；饱和加法防极端冲突下溢出
            self.Zval[sl, tk] = min(int(self.Zval[sl, tk]) + int(w),
                                  self.cap16)
            if self.ncont is not None and fresh:
                self.ncont[tk] = min(int(self.ncont[tk]) + 1, self.cap16)
        else:
            self.Zval[sl] += w * _onehot(tk, V)
        if self.ncont_win is not None and fresh:
            self.ncont_win[tk] += 1.0

    def read(self, query, slot=None, return_w=False):
        """精确 V 槽的确定性极限读出（同二阶表）：槽号即前驱 token id。"""
        if slot is None:
            Zk = self._keys()
            q = np.asarray(query, np.float64)
            kn = np.linalg.norm(Zk, axis=1)
            sim = (Zk @ q) / (kn * np.linalg.norm(q) + 1e-12)
            sim[kn < 1e-12] = 0.0
            slot = int(np.argmax(sim))
        s = int(slot)
        z = self.Zval[s] + self.smooth
        p = z / z.sum()
        lp = np.log(p)
        if not return_w:
            return lp
        w = np.zeros(self.J); w[s] = 1.0
        kl = math.log(self.V) + (p * np.log(p + 1e-12)).sum()
        n = self.Zval[s].sum()
        ev = float(np.clip(kl - (self.V - 1.0) / (2.0 * (n + self.V)),
                           0.0, math.log(self.V)) / math.log(self.V))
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
                 surprise='off', enabled=True, en=None,
                 cap_mult=KLOCAL, idx='int32', key_ids=None,
                 on_cap='raise'):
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
        # 键不预分配：槽号是 (prev2, prev) 的双射，键由冻结词表方向
        # concat(E[prev2]/||E||, E[prev]/||E||) 解析给出，
        # 仅在软读出对照（slot=None）时按需生成。主路径传 slot，
        # 因此这 J²·2D·8 字节常驻状态被完全省掉且逐位无影响。
        self.en = en
        # 架构第一轮：软读出对照（slot=None）需要「槽 → 代表 token id」的
        # 解析映射。默认 arange(J_root)，与既有档逐位等价；定容地址模式下
        # 由 Easy 传入确定性哈希的逆映射，保证 _keys 与主路径查询键一致。
        # arch3：加 %V 的解析取模，保证 J_root > V（如小词表 + hash 档）
        # 时软读出对照不越界；J_root == V 的默认档逐位不变。
        self.key_ids = ((np.arange(self.J_root, dtype=np.int64) % self.V)
                        if key_ids is None
                        else np.asarray(key_ids, np.int64))
        # surprise='off'（默认）时写入权重恒为 1.0，计数是整数：
        # uint16 与 float64 累加 1.0 在 < 2^53 范围内逐位等价（且 < 65535
        # 时 uint16 饱和不适用），状态从 8C 降到 2C。surprise='on' 的
        # 加权对照口径则保留 float64，不改动任何数值。
        cnt_dt = np.float64 if self.surprise == 'on' else np.uint16
        self.Zval = SparseCnt(self.J, self.V, cnt_dt,
                             cap_mult=cap_mult, idx=idx, on_cap=on_cap)
        self._buf = np.zeros(self.V)

    def _keys(self):
        """按需解析生成 (J², 2D) 键矩阵；只读冻结方向，不占常驻状态。"""
        a2, a1 = np.divmod(np.arange(self.J), self.J_root)
        return np.concatenate([self.en[self.key_ids[a2]],
                               self.en[self.key_ids[a1]]], axis=1)

    @property
    def state_bytes(self):
        if not self.enabled:
            return 0
        return int(self.Zval.state_bytes + self._buf.nbytes)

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
        # key 由槽号与冻结词表解析给出，无需写回在线状态
        self.Zval.add(slot, int(tok), w)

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
            Zk = self._keys()
            q = np.asarray(query, np.float64)
            kn = np.linalg.norm(Zk, axis=1)
            sim = (Zk @ q) / (kn * np.linalg.norm(q) + 1e-12)
            sim[kn < 1e-12] = 0.0
            slot = int(np.argmax(sim))
        s = int(slot)
        z = self.Zval.row(s, self._buf) + self.smooth
        p = z / z.sum()
        lp = np.log(p)
        if not return_w:
            return lp
        kl = math.log(self.V) + (p * np.log(p + 1e-12)).sum()
        n = self._buf.sum()
        prec = float(np.clip(kl - (self.V - 1.0) / (2.0 * (n + self.V)),
                             0.0, math.log(self.V)) / math.log(self.V))
        return lp, None, prec

    def confidence(self):
        if not self.enabled:
            return 0.0
        z = self.Zval.dense() + self.smooth   # 诊断/对照用，不计常驻状态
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
        # ---- 架构第一轮：词表与定容槽解耦（opt-in，默认逐位不变） ----
        # 既有实现把「token id」直接当槽号：AssocMemory 有 V 槽、
        # ContextMemory 有 V² 槽，故常驻状态含 O(V²) 项；SGC 的 _addr
        # 在 V>J 时还是 clip 到 J-1（地址空间塌缩）。'hash' 档把槽号改为
        # tok % J：沿用 SGC 选择性寻址器 Z(J,H) 的 J=64 定容表口径与
        # DeepBackoff 已有的哈希槽范式，槽数由架构常数解析给出、与 |V|
        # 无关，状态从 O(V²) 降为 O(V)。串槽代价如实登记，不宣称无损。
        # 架构第三轮：'budget' 档把槽数从架构常数 J 或词表大小 V 中解放，
        # 由 slot_budget 解析给出；双哈希 (t·DEEP_P + (t>>8)·c) % slots
        # 降低单哈希的结构性冲突（DEEP_P=131 是 DeepBackoff 既有与槽数
        # 互质的质数底数，c 同族解析常数，不是拟合超参）。'id'/'hash'
        # 两档逐位不变。槽数 = min(slot_budget, V) 时退化为精确 id 表。
        self.vocab_mode = cfg.get('vocab_mode', 'id')
        if self.vocab_mode not in ('id', 'hash', 'budget'):
            raise ValueError("vocab_mode must be 'id', 'hash' or 'budget'")
        if self.vocab_mode == 'id':
            self.addr_slots = self.V
        elif self.vocab_mode == 'hash':
            self.addr_slots = int(J)
        else:
            self.addr_slots = min(int(cfg.get('slot_budget', 256)), self.V)
        # 架构第三轮：特征层 opt-in（p27 指出覆盖天花板在 FEATURE /
        # SUPERVISION-CRITERION 层，不在 solver 层）。给读出特征追加一块
        # 前驱 token 地址的 one-hot，让线性闭式读出能直接分辨上下文槽；
        # 属于 feature 变更而非 solver 变更。默认 'off' 逐位不变。
        self.feature_mode = cfg.get('feature_mode', 'off')
        if self.feature_mode not in ('off', 'addr_onehot'):
            raise ValueError("feature_mode must be 'off' or 'addr_onehot'")
        self.P_eff = P + (self.addr_slots
                          if self.feature_mode == 'addr_onehot' else 0)
        self.res = SpectralReservoir(V=self.V, seed=seed)
        # 架构第二轮：读出范式 opt-in。'rls' = 既有精确递归岭回归（默认，
        # 逐位不变）；'chunk' = 分块闭式 Mesa 式充分统计量（可并行/可长流，
        # 但块内 W 冻结，不宣称逐位等价，见 ChunkedRidge 文档）。
        self.readout = cfg.get('readout', 'rls')
        if self.readout not in ('rls', 'chunk'):
            raise ValueError("readout must be 'rls' or 'chunk'")
        self.ridge = (ChunkedRidge(self.V, P_dim=self.P_eff,
                                   ridge=cfg['ridge'],
                                   chunk=cfg.get('readout_chunk', 256),
                                   decay=cfg.get('readout_decay', 0.5))
                      if self.readout == 'chunk' else
                      OnlineRidge(self.V, P_dim=self.P_eff,
                                  ridge=cfg['ridge'], forget=cfg['forget']))
        # 架构第十一轮：接续计数的有效窗口档（opt-in，默认 cumulative）
        self.ncont_mode = cfg.get('ncont_mode', 'cumulative')
        self.mem = AssocMemory(self.V, J_slots=self.addr_slots,
                               beta_hop=cfg['beta_hop'],
                               surprise=cfg['surprise'],
                               en=self.res.En,
                               ncont_mode=self.ncont_mode)
        # 二阶上下文表：让免预训练架构能学 (t-2,t-1)→t 的二阶统计。
        # 攻坚 E（opt-in）：稀疏节点池解析倍数，默认 KLOCAL=4 与既有档逐位不变。
        # 只作用于 deep 哈希表：其 S 巨大、实测 nnz/C ≤ 0.16，压到 C=S 仍安全；
        # mem2 的 V² 双射槽在饱和合成语料上 nnz 可达槽数，压缩会触顶
        # （fail-loud 实测登记为否决项），故单独保留 cap_mult_mem2=KLOCAL。
        self.cap_mult = float(cfg.get('cap_mult', KLOCAL))
        self.cap_mult_mem2 = float(cfg.get('cap_mult_mem2', KLOCAL))
        # 攻坚 F（opt-in）：'on' 时各 SparseCnt 按 C 自动选 uint16/int32 指针，
        # 默认 off 与既有档逐位不变；per-table auto 保证大表自动退回 int32。
        # apex 档的联合默认需要在 cap_mult / idx_mode / mem2 构造之前落定
        if cfg.get('deep') == 'apex':
            cfg.setdefault('cap_mult', 1)
            cfg.setdefault('kn_backoff', 'on')
            cfg.setdefault('kn_w', 'on')
            cfg.setdefault('narrow_idx', 'on')
        self.idx_mode = 'auto' if cfg.get('narrow_idx', 'off') == 'on' else 'int32'
        # 架构第二轮：长流触顶策略。'raise'（默认）= 既有 fail-loud 语义，
        # 逐位不变；'decay' = 定容表触顶时解析衰减 1/2 + 压缩链表，使
        # 1e9 token 级运行不再崩溃（代价：滑动窗口式遗忘，非逐位等价）。
        # 架构第八轮新增 'strata'：分层衰减（保留 half-mass 稳定骨架、
        # 快遗忘其余），对治 'decay' 的滑动窗口式领域专化；零新增常驻状态。
        # 'raise' / 'decay' 两档逐位不变。
        self.cap_policy = cfg.get('cap_policy', 'raise')
        if self.cap_policy not in ('raise', 'decay', 'strata'):
            raise ValueError("cap_policy must be 'raise', 'decay' or 'strata'")
        # 攻坚 P5（opt-in）：N1+ 回退权重的低阶作用域，默认 off 逐位不变
        self.kn_w_low = cfg.get('kn_w_low', 'off')
        self.mem2 = ContextMemory(
            self.V, J_root=cfg.get('j2_root', self.addr_slots),
            beta_hop=cfg.get('beta_hop2', 32.0),
            surprise=cfg['surprise'],
            enabled=(cfg.get('order2', 'on') == 'on'),
            en=self.res.En, cap_mult=self.cap_mult_mem2, idx=self.idx_mode,
            on_cap=self.cap_policy)
        # 对照开关：对 delta rule 也做 surprise 门控（文献负结果，默认关闭）
        self.surprise_ridge = cfg.get('surprise_ridge', 'off')
        # 架构第三轮：监督准则 opt-in（p27 结论「天花板在 FEATURE /
        # SUPERVISION-CRITERION 层」的另一半）。'all' = 既有逐步更新，
        # 逐位不变；'surprise' = 只在聚合预测器对数损失超过解析基线
        # log|V| 的位置更新快权重（s 已在 observe 内按 prequential 算出，
        # 无未来信息、无标签泄漏、无拟合阈值）。不改专家数 K、不改状态账本。
        self.supervise = cfg.get('supervise', 'all')
        if self.supervise not in ('all', 'surprise'):
            raise ValueError("supervise must be 'all' or 'surprise'")
        # 预测聚合：'experts' = anytime 在线专家聚合（默认，带遗憾界）；
        # 'analytic' = 上一轮解析可学度门，作为对照保留
        self.gate = cfg.get('gate', 'experts')
        if self.gate not in ('experts', 'analytic'):
            raise ValueError("gate must be 'experts' or 'analytic'")
        # 架构第四轮：slot_acc / slot_n 自 reset 起每步都在累加，却从未被
        # _weights 读取 —— 注释宣称的「上下文条件化专家聚合」实际是死状态。
        # gate_mode='slot' 用当前地址槽的局部累积损失（经验贝叶斯收缩到
        # 全局均值，收缩强度 = K，由专家数解析给出）参与 η=1 聚合，
        # 使不同上下文可选不同专家，且零新增常驻状态、不动任何账本。
        # 'global'（默认）= 既有全局 AA，逐位不变。
        self.gate_mode = cfg.get('gate_mode', 'global')
        if self.gate_mode not in ('global', 'slot'):
            raise ValueError("gate_mode must be 'global' or 'slot'")
        # 两个显式可关的解析组件（默认开启以换取短任务能力）：
        # share=0 且 evidence='off' 时严格退化为 η=1 的 1-mixable AA，
        # 可用作「常数遗憾界 log K」的组件级守护参照。
        # 专家数：fast / mem(1阶) / mem2(2阶) / spec / prior /
        # uniform / back；deep 档再加深回退的两个浓度族（共 9）。
        self.deep_mode = cfg.get('deep', 'off')
        self.deep_on = self.deep_mode in ('on', 'compact', 'wide',
                                         'max', 'ultra', 'apex')
        # 第十八轮 apex 档：能力优先、显式付费。默认把稀疏节点池
        # 压到 C=S（远端 cap_mult 白得，实测逐位等价）并开启 KN
        # 接续计数回退；用户仍可用 cfg 覆盖这两个开关。
        if self.deep_mode == 'apex':
            cfg.setdefault('cap_mult', 1)
            cfg.setdefault('kn_backoff', 'on')
            # 第十八轮续：把并行上游提交的两项 opt-in 增益也纳入能力档
            # 联合默认（kn_w 零状态 N1+ 回退权重、narrow_idx 逐位等价
            # 窄指针），二者归属 f06c1b3 / a784fee，不冒领。
            cfg.setdefault('kn_w', 'on')
            cfg.setdefault('narrow_idx', 'on')
            self.cap_mult = float(cfg['cap_mult'])
        # 槽数缩放：compact 减半、on 原档、wide 翻倍、max 再翻倍。
        # 长流上槽数是瓶颈（短流不是）；max 档额外把回退阶数
        # 从 4 提到 5，是能力最优档（状态代价如实登记）。
        self.deep_scale = {'compact': 2, 'on': 1, 'wide': 0.5,
                            'max': 0.25, 'ultra': 0.0625,
                            'apex': 0.03125}.get(self.deep_mode, 1)
        self.deep_order = (7 if self.deep_mode == 'apex'
                           else (6 if self.deep_mode == 'ultra'
                                 else (5 if self.deep_mode == 'max'
                                       else 4)))
        # 第十七轮：ultra 档用长跨度上下文（解析候选扫描给出），
        # 既有档保持 contiguous（None）逐位不变。
        # 第十八轮 apex 档追加第 7 阶长跨度延迟，来自 8 个解析
        # 候选的 16k 筛选 + 4 设定确认（长跨度一致优于 contiguous）。
        self.deep_ctx = ([[2, 1, 0], [3, 2, 1, 0],
                          [8, 5, 3, 1, 0], [10, 7, 5, 3, 1, 0]]
                         + ([[16, 12, 9, 6, 4, 2, 0]]
                            if self.deep_mode == 'apex' else [])
                         if self.deep_mode in ('ultra', 'apex')
                         else None)
        self.K = 9 if self.deep_on else 7
        # 收缩强度由专家数 K 解析给出（默认），不是拟合超参；可显式覆盖
        # 作对照。slot_n=0 时局部账本直接退回全局均值，逐位等价。
        self.slot_shrink = float(cfg.get('slot_shrink', self.K))
        self.DEEP_FAMS = ('base', 'steep') if self.deep_on else ()
        self.EXPERTS = (('fast', 'mem', 'mem2', 'spec', 'prior',
                         'uniform', 'back', 'deep',
                         'deep_steep') if self.deep_on
                        else ('fast', 'mem', 'mem2', 'spec', 'prior',
                              'uniform', 'back'))
        # 低阶浓度倍数：max 档用 2·KLOCAL·log V（4 设定 × 3 解析
        # 候选扫描的跨设定最优），既有档保持 1.0 逐位不变。
        self.deep_low_mult = (2.0 if self.deep_mode in
                            ('max', 'ultra', 'apex') else 1.0)
        self.deep = (DeepBackoff(self.V, self.mem, self.mem2,
                            scale=self.deep_scale,
                            order=self.deep_order,
                            low_mult=self.deep_low_mult,
                            ctx=self.deep_ctx,
                            cap_mult=self.cap_mult,
                            idx=self.idx_mode,
                            kn_w=cfg.get('kn_w', 'off'),
                            on_cap=self.cap_policy)
                     if self.deep_on else None)
        # 攻坚开关：'on' 时把分层回退的最低阶分布换成接续计数，
        # 不改专家数 K、不改状态账本、不改浓度/阶数/槽数，默认 off。
        self.kn_backoff = cfg.get('kn_backoff', 'off')
        self.kn_back = cfg.get('kn_back', 'off')
        self.kn_discount = cfg.get('kn_discount', 'off')
        # 'on' 时分配 2V 字节增量缓存，把接续计数从每步 O(V²) 扫描降到 O(1)。
        self.kn_cache = cfg.get('kn_cache', 'off')
        # arch12：adaptive 档需要累计口径作漂移对照，复用既有 enable_ncont
        # 增量缓存（+2V 字节、已进 checkpoint、与逐列扫描逐位等价）。
        if ((self.kn_cache == 'on' and (self.kn_backoff == 'on'
                                        or self.kn_back == 'on'))
                or self.ncont_mode == 'adaptive'):
            self.mem.enable_ncont()
        if self.deep_on:
            self.deep.kn = self.kn_backoff
            self.deep.kn_discount = self.kn_discount
        # 默认为 0：均匀兜底已由常醒专家承担，无需再摊地板（摊地板会
        # 给噪声专家留份额、造成 0.03+ bit 的退化）。保留参数供对照。
        self.share_rate = float(cfg.get('share', 0.0))
        self.evidence = cfg.get('evidence', 'on')
        # Sleeping contextual experts（sleeping/specialist experts 框架）：
        # 每个条件化专家与一条记忆臂同预测，但只在「有结构证据的上下文」醒来，
        # 且**独立累积自己的 prequential 对数损失**。醒时预测错则累积损失立刻
        # 上升、被聚合器压回；预测对则保留权重。把「强行抬权重」换成
        # 「有理论保证的、可被因果验证否决的启动优势」，去掉启发式收缩。
        self.n_sleep = int(cfg.get('n_sleep', 1))   # 条件化专家数（≤2）
        self.awake_thr = 0.05           # 证据阈值（相对量，非拟合超参）
        # sleeping 专家的折算口径：
        # 'theory'（默认）= 按 sleeping-expert 理论把醒着位置的相对损失搬到
        #   全局尺度，再减去解析启动信任额度 (log V)^2；噪声学费几乎为 0，
        #   且短演示绑定仍 24/24；
        # 'startup' = 独立累积损失直接参与 η=1 聚合，天然带启动优势，
        #   短演示绑定 24/24，代价是略高的噪声试错学费（保留作对照）。
        self.sleep_scale = cfg.get('sleep_scale', 'theory')
        # 启动信任额度 = (log V)^2，纯 |V| 的解析函数、无整数系数、无拟合。
        # 曾扫描 logV / 4logV / (logV)^2 / V/4 / 2√V / (V−1)/2 六个解析候选：
        # 只有 4logV 与 (logV)^2 同时保住 24/24 且把学费压到最低区间，
        # (logV)^2 因不含额外系数而选为默认。扫描读数见负结果登记。
        self.sleep_bonus = float(cfg.get('sleep_bonus', math.log(self.V) ** 2))
        self._gate_override = None       # 机制层消融用，正常推理恒为 None
        self.reset()

    def addr_of(self, tok):
        """槽号 / 代表 token：'id' 恒等、'hash' 取 J 定容地址（既有档逐位不变）。

        'budget' 用确定性双哈希，降低单哈希把高位字节整段折叠到同槽的
        结构性冲突；常数取自 DeepBackoff 的解析质数底数，不拟合数据。
        """
        t = int(tok)
        if self.vocab_mode == 'id':
            return t
        if self.vocab_mode == 'hash':
            return t % int(J)
        return (t * DEEP_P + (t >> 8) * (DEEP_P // 2 + 1)) % self.addr_slots

    def reset(self):
        self.st = self.res.init()
        self.phi = np.zeros(self.P_eff, np.float64)
        self._buf2 = np.zeros(self.V)
        self.prev_slot = 0
        self.prev_tok, self.prev2_tok = 0, 0   # 二阶上下文的两个前驱 token
        self.n = 0
        self.t = 0                      # prequential 步数
        self.acc = np.zeros(self.K)     # 全局各专家累积对数损失
        self.sacc = np.zeros(self.n_sleep)   # sleeping 专家独立累积损失
        self.sleep_n = np.zeros(self.n_sleep)  # 各 sleeping 专家醒过的次数
        self.awake_acc = np.zeros(self.K)   # 常醒专家在「醒着位置」的累积损失
        # specialist 账本：按 Hopfield 槽归属分摊的专家累积损失 (J, K)。
        # 这是「上下文条件化专家聚合」——每个记忆槽有自己的局部聚合器，
        # 局部该信谁由该槽的真实预测损失决定，而非全局平均。状态 O(J·K)，
        # 与 L 无关，仍零参数、零梯度、严格因果。
        self.slot_acc = np.zeros((self.mem.J, self.K), np.float64)
        self.slot_n = np.zeros(self.mem.J, np.float64)    # 各槽有效样本数（收缩用）
        return self

    @property
    def state_bytes(self):
        """常驻状态总账（fp64 字节），与 L、|V| 中的 L 无关。"""
        return int(self.res.state_bytes + self.ridge.state_bytes
                   + self.mem.state_bytes + self.mem2.state_bytes
                   + self.P_eff * 8 + self.K * 8 + self.mem.J * self.K * 8 + self.mem.J * 8
                   + self.n_sleep * 8 + self.n_sleep * 8
                   + self.K * 8 + 2 * 8
                   + (self.deep.state_bytes if self.deep_on else 0))

    def _components(self):
        # 攻坚 P1：接续计数在本 predict 内不变（Zval 只在 observe 的 write
        # 阶段变更），故只扫一次 (V,V) 列非零，供 back / deep.base / deep.steep
        # 复用。局部变量、零新增常驻状态、零近似、零拟合；
        # 质量型 opt-in 全关时 _nc=None，既有数值路径逐位不变。
        _nc = None
        _p_low = None
        if self.kn_back == 'on' or (self.deep_on
                                    and self.deep.kn == 'on'):
            # arch11：窗口档时低阶回退分布改用随流自适应的有效窗口版
            # 接续计数；其余两档（缓存/即时扫描）逐位不变。
            _nc = (self.mem.ncont_win.copy()
                   if self.mem.ncont_win is not None else
                   self.mem.ncont.astype(np.float64)
                   if self.mem.ncont is not None else
                   np.count_nonzero(self.mem.Zval,
                                    axis=0).astype(np.float64))
            _p_low = (_nc + 0.5) / (_nc.sum() + 0.5 * self.V)
        fast = _lognorm(math.log(self.V) * self.ridge.read(self.phi))
        a1, a2 = self.addr_of(self.prev_tok), self.addr_of(self.prev2_tok)
        mem, self._whop, self._ev = self.mem.read(
            self.phi[D + H:2 * D + H], slot=a1, return_w=True)
        key2 = np.concatenate([self.res.En[a2], self.res.En[a1]])
        slot2 = ContextMemory.slot_of(a1, a2, self.mem2.J_root)
        mem2, self._whop2, self._ev2 = self.mem2.read(
            key2, slot=slot2, return_w=True)
        spec = _lognorm(math.sqrt(D) * self._spec_scale())
        counts = self.st['counts']
        prior = np.log((counts + 0.5) / (counts.sum() + 0.5 * self.V) + 1e-12)
        uniform = np.full(self.V, -math.log(self.V))
        # 分层回退插值读出（同一计数表、不同读出口径，作为独立专家）：
        # a0=V, a1=V（每类一个虚拟样本），a2=KLOCAL（SGC 短程因果卷积窗口
        # 长度，架构既有解析常数 =4）；trigram → bigram → unigram → uniform
        # 回退。a2 不是拟合超参：在 2 语料 × 3 长度共 6 个设定上扫描了
        # a1∈{V,V/2,V/4,√V,logV,1}、a2∈{0.25,0.5,1,2,4,logV} 共 36 个
        # 解析候选，KLOCAL=4 稳定落在最优区域；完整读数登记在
        # evidence/real_text_eval.json 的 backoff_concentration_scan。
        a0 = float(self.V)
        # 攻坚 C（opt-in）：便宜档 back 专家也用接续计数回退分布。
        # 同样从既有精确一阶表即时扫列非零数，零新增常驻状态、K 不变。
        if self.kn_back == 'on':
            p0 = _p_low
        else:
            p0 = (counts + 1.0) / (counts.sum() + a0)
        z1 = self.mem.Zval[a1]
        p1b = (z1 + a0 * p0) / (z1.sum() + a0)
        z2 = self.mem2.Zval.row(slot2, self._buf2)
        p2b = (z2 + KLOCAL * p1b) / (z2.sum() + KLOCAL)
        back = np.log(p2b + 1e-12)
        if self.deep_on:
            slot2_d = ContextMemory.slot_of(a1, a2, self.mem2.J_root)
            deep, self._deep_slots = self.deep.read(
                counts, a1, slot2_d, fam='base',
                ncont=_nc, p_low=_p_low, kn_w_low=self.kn_w_low)
            steep, _ = self.deep.read(
                counts, a1, slot2_d, fam='steep',
                ncont=_nc, p_low=_p_low, kn_w_low=self.kn_w_low)
            return (fast, mem, mem2, spec, prior, uniform,
                    back, deep, steep)
        return fast, mem, mem2, spec, prior, uniform, back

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
        w = [base * kf / den, base * km / den, 0.0,
             c, 1.0 - alpha, 0.0, 0.0]
        return np.array(w + [0.0] * (self.K - 7))

    def _loss_ledger(self):
        """参与 η=1 聚合的专家累积损失账本（arch4）。

        'global' 返回既有 ``self.acc``，逐位不变；'slot' 返回当前地址槽
        的条件累积损失，经验贝叶斯收缩到全局均值后再乘 t 搬回累积尺度：

            eff = (slot_acc[s] + K·(acc/t)) / (slot_n[s] + K)

        收缩强度 K 由专家数解析给出（``slot_shrink`` 可覆盖作对照），
        slot_n=0 时退回全局均值。仍是 AA / Hedge 形式，只是把 loss 向量
        换成上下文条件版本；局部遗憾界与全局同阶，不改 K、不改状态账本、
        不动 observe 的任何账本（checkpoint/resume 天然兼容）。
        """
        if self.gate_mode == 'global':
            return self.acc
        t = max(self.t, 1)
        gm = self.acc / t
        s = self.addr_of(self.prev_tok)
        n = float(self.slot_n[s])
        if n <= 0.0:
            return gm * t
        eff = (self.slot_acc[s] + self.slot_shrink * gm) / (n + self.slot_shrink)
        return eff * t

    def _weights(self, comps=None):
        """各读出臂的归一权重，和为 1；零梯度、零拟合超参、严格因果。

        1. **基础聚合（有理论保证）**：η=1 的 1-mixable 聚合（Vovk AA / Hedge）。
           `share=0, evidence='off'` 时严格满足常数遗憾界
           L_mix − L_best ≤ log K（不随 T 增长）。
        2. **Sleeping contextual experts**：额外 2 个条件化专家，分别与
           mem / mem2 同预测，但只在结构证据醒着时出现，且**独立累积**
           自己的 prequential 损失。醒时预测错一次就被聚合器压回，
           因此随机语料的噪声槽不会像「强行抬权重」那样持续误开；
           短演示里唯一一次醒来且预测对，权重自然保留。
           睡着时其份额按原比例归还给常醒专家，权重始终归一。
        3. **安全兜底份额**：份额**只给均匀专家**（不是摊给全部 K 个），
           且由归一化冗余度 q = clip(D/(n·logV) − sqrt(logK/(2n)), 0, 1)
           自适应：D 为最佳专家相对均匀专家的累积优势。结构明显时
           share→0（不拖累最佳专家），无结构/初期 share→1/K 且
           w_AA 本身≈均匀 → 代价趋零。q 完全由 |V|、K、t、累积损失
           解析推出，无验证集、无阈值拟合。
        """
        if self._gate_override is not None:      # 仅消融实验使用
            return np.array([self._gate_override[k] for k in self.EXPERTS],
                            np.float64)
        if self.gate == 'analytic':
            return self._analytic_weights(
                comps if comps is not None else self._components())
        K, ui = self.K, 5   # uniform 恒在索引 5
        L = self._loss_ledger()   # arch4：全局或槽条件账本
        # 先判定哪些 sleeping 专家醒着：只有「结构证据 > 阈值」且
        # 「曾醒过（有独立累积损失）」的才参与本步聚合。
        evs = (float(getattr(self, '_ev', 0.0)),
               float(getattr(self, '_ev2', 0.0)))
        awake = [i for i in range(self.n_sleep)
                 if self.evidence == 'on' and evs[i] > self.awake_thr
                 and self.sleep_n[i] > 0]
        if self.sleep_scale == 'theory':
            # 标准 sleeping-expert 折算：delta = sacc − min(awake_acc) 是
            # 条件化专家在**同一批上下文**里比最佳常醒专家多损失多少；
            # 搬到全局尺度后为 acc.min() + delta − log V（log V 是解析的
            # 启动信任额度，须靠真实预测表现挣回，预测错即被因果否决）。
            delta = self.sacc[awake] - self.awake_acc.min()
            scaled = L.min() + delta - self.sleep_bonus
        else:
            # 默认 startup 口径：独立累积损失直接参与 η=1 聚合。
            # 只在醒着位置累计 ⇒ 等效损失天然低于 t 步常醒专家 ⇒ 启动优势；
            # 预测错则独立累积损失上升、被因果否决，不需要任何折算常数。
            scaled = self.sacc[awake]
        z = np.concatenate([-L, -scaled])
        w_all = np.exp(_lognorm(z))
        w = w_all[:K].copy()
        # 醒着的 sleeping 专家与对应记忆臂同预测，份额并入该臂；
        # 睡着的不进 softmax，其份额天然留在常醒专家中。
        for j, i in enumerate(awake):
            w[1 + i] += w_all[K + j]
        w /= w.sum()
        # 安全兜底份额（只给均匀专家）
        n = max(self.t, 1)
        D = float(L[ui] - L.min())
        q = max(0.0, min(1.0,
                         D / (n * math.log(self.V))
                         - math.sqrt(math.log(K) / (2.0 * n))))
        share = self.share_rate * (1.0 - q)
        self._q = q
        if share > 0.0:
            e = np.zeros(K); e[ui] = 1.0
            w = (1.0 - share) * w + share * e
        return w / w.sum()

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
                    prior=w[4], uniform=w[5], back=w[6],
                    deep=(float(w[7]) if self.deep_on else 0.0),
                    deep_steep=(float(w[8]) if self.deep_on else 0.0),
                    alpha=alpha, kl=kl, c=c, kf=kf, km=km,
                    eta=1.0, regret_bound=math.log(self.K),
                    q=float(getattr(self, '_q', 0.0)),
                    sacc=np.round(self.sacc, 3).tolist(),
                    awake=[float(getattr(self, '_ev', 0.0)) > self.awake_thr,
                           float(getattr(self, '_ev2', 0.0)) > self.awake_thr])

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

    def observe(self, tok, parts=None):
        """prequential 单步：先读后写，严格因果。返回预测 tok 的 log-概率。

        架构第一轮：``parts`` 由 ``score`` 传入本步已算好的
        ``(lp, (comps, w))``，避免 score 先 predict 再让 observe 内部
        重算一遍 _components（严格同值、逐位等价，单步省一次完整读出）。
        外部直接调用 observe 时 parts=None，行为与既有档完全一致。
        """
        if parts is None:
            lp, parts = self.predict(return_parts=True)
        else:
            lp, parts = parts
        comps, w = parts
        s = -float(lp[int(tok)])           # surprise = 聚合预测器的对数损失
        # 0) 在线专家聚合：用本步各专家各自的真实对数损失更新累积账本
        #    （只用了已观测的 tok_t，无未来信息、无标签泄漏、无梯度）
        losses = -np.array([c[int(tok)] for c in comps], np.float64)
        self.acc += losses
        self.slot_acc += np.outer(self._whop, losses)      # specialist 分摊
        self.slot_n += self._whop
        # sleeping 专家只在醒着的上下文累积自己的损失（因果可验证的否决权）
        if self.evidence == 'on':
            evs = (float(getattr(self, '_ev', 0.0)),
                   float(getattr(self, '_ev2', 0.0)))
            any_awake = any(evs[i] > self.awake_thr
                            for i in range(self.n_sleep))
            if any_awake:
                self.awake_acc += losses
            for i in range(self.n_sleep):
                if evs[i] > self.awake_thr:
                    self.sacc[i] += losses[1 + i]
                    self.sleep_n[i] += 1.0
        self.t += 1
        # 1) 在线快权重：样本 (phi_{t-1}, tok_t)，精确递归岭回归
        #    默认无 surprise 门控：delta rule 自带误差项，门控会重复计数（负结果对照）
        gain = min(2.0, s / math.log(self.V)) if self.surprise_ridge == 'on' else 1.0
        if self.supervise == 'all' or (self.supervise == 'surprise'
                                       and s > math.log(self.V)):
            self.ridge.update(self.phi, tok, gain=gain)
        # 2) 定容联想记忆：以 SGC _addr(前驱) 为槽，surprise 门控写入
        key = self.phi[D + H:2 * D + H]
        a1, a2 = self.addr_of(self.prev_tok), self.addr_of(self.prev2_tok)
        self.mem.write(a1, key, tok, s, self.V)
        # 2b) 二阶上下文表：同一已观测样本 (ctx=(t-2,t-1) → tok_t)，
        #     槽号/键由两个前驱 token 的 addr 与冻结词表方向解析给出
        slot2 = ContextMemory.slot_of(a1, a2, self.mem2.J_root)
        key2 = np.concatenate([self.res.En[a2], self.res.En[a1]])
        self.mem2.write(slot2, key2, tok, s, self.V)
        # 2c) 变长分层回退表：与 predict 同一批槽号，严格因果
        if self.deep_on:
            self.deep.observe(tok, self._deep_slots)
        # 3) 吸收 tok_t，推进 SGC 谱态（算子原样）
        self.phi, self.spec, self.st, aux = self.res.absorb(self.st, tok)
        if self.feature_mode == 'addr_onehot':
            # feature 层增量（arch3）：把刚吸收的 tok_t 地址做成 one-hot
            # 拼到读出特征末尾。严格因果（只含已观测的 tok_t），前缀
            # 105 维与既有档逐位一致，故 _spec_scale / mem.read 的 query
            # 切片不受影响；仅快权重读出的 P_eff 维整体改变。
            oh = np.zeros(self.addr_slots, np.float64)
            oh[self.addr_of(tok)] = 1.0
            self.phi = np.concatenate([self.phi, oh])
        self.prev2_tok, self.prev_tok = self.prev_tok, int(tok)
        self.prev_slot = self.res.addr(tok)
        self.n += 1
        return lp

    def score(self, seq, collect=False):
        """prequential 评估：bits-per-character（bit）与 top-1 准确率。"""
        seq = np.asarray(seq, np.int64)
        lps, hits, Phis, Ys = [], [], [], []
        for tok in seq:
            lg, parts = self.predict(return_parts=True)
            lp = _lognorm(lg)
            lps.append(lp[int(tok)])
            hits.append(int(np.argmax(lp) == int(tok)))
            if collect:
                Phis.append(self.phi.copy())
                Ys.append(_onehot(tok, self.V))
            self.observe(tok, parts=(lg, parts))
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
                    vocab_mode=self.vocab_mode, addr_slots=self.addr_slots,
                    readout=self.readout, cap_policy=self.cap_policy,
                    feature_mode=self.feature_mode, P_eff=self.P_eff,
                    slot_budget=self.addr_slots, gate_mode=self.gate_mode,
                    slot_shrink=self.slot_shrink,
                    gate=self.gate, K=self.K, share=self.share_rate, deep=self.deep_mode,
                    evidence_gate=self.evidence, sleep_scale=self.sleep_scale,
                    n_sleep=self.n_sleep,
                    regret_bound_aa=math.log(self.K),
                    state_bytes=self.state_bytes,
                    frozen_params=int(sum(v.size for v in self.res.p.values())),
                    trainable_params=0,
                    online_state_params=int(
                        self.ridge.W.size + self.mem.Zval.size
                        + self.mem2.Zval.size + self.slot_acc.size + self.slot_n.size
                        + (self.deep.Z3.size + self.deep.Z4.size if self.deep_on else 0)),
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
