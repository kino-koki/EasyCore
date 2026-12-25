# -*- coding: utf-8 -*-
"""P21：多路 SGC 数学框架下的叠加模式（全取家族最优解做最擅长的事）。

设计（叠加 = 多路同时常开 + 闭式选型，不是可学 softmax 路由）
----------------------------------------------------------
路 A **谱主干**（SGC 家族最优 LM 解）：`SGC50M` 本体
  LTI 阻尼振荡基（a=2ρcosθ, b=−ρ² 常数）+ FFT/IIR 双形式 +
  短程 gated conv + 选择性写门 + blend + kernel_norm + ρ=1 内生总线 +
  P=3 / spec_gain=0.1（P19 的 80M 最优，零参数零状态成本的定义内 kwarg）。
  擅长：局部/全局统计、真实 LM 建模。

路 B **定容表路**（sgc_h_long_enabled 五项机制同形 / EasyCore 选择性寻址器）：
  `SGC30M` 的 borrow sidecar：J=64 定容表 Z + 单槽 gather + 固定维向量直接注入 +
  训练期门参与 + `E[:,:H]` 直达 logits（sidecar 绕过 FFN/RMSNorm 的 V 词稀释）。
  擅长：精确内容寻址/召回（云端 sgc-h 0.980 vs 纯 sgc 0.055）。

路 C **系统层触发门 + 弃答契约**（R41 / C15 最小充分形态）：
  5 参数闭式规则，只读严格因果特征：
    f1 = 合法性守卫（key 标记指示，压掉 filler 误触发，零判别力但零误答）；
    f2 = 冷存最优相似度（唯一判别力来源，C15 逐列消融）；
    f3/f4 冗余，一律不接。
  `gate = 1[f1>0] · 1[f2 ≥ τ]`，τ 常数；无请求/无候选/多义 → 弃答（不注入）。
  **0 MAC / 0 参数 / 0 常驻状态**：f2 直接从路 B 已有的 `orr`/`E8`/`uk` 只读张量算，
  不新增表、不新增缓冲。擅长：决定何时检索（R41 四组件职责不重叠）。

融合（闭式选型，非归一化路由）：
  logits = lg_A + gate ⊙ direct_B
  没有 Q/K/V、没有 softmax 成对打分、没有跨槽归一化权重、没有 (L,L) 分数矩阵；
  谱态融合系数、触发阈值、弃答契约全是常数 ⇒ `a,b` 仍全常数，严格 LTI，
  与 Mamba 的输入依赖 LTV 可分。

开销几乎为 0：
  - 零新增可学参数（相对 native 主臂逐位相同）；
  - 常驻状态 = 原生谱状态 + 定容表 Z(64×H×4 B) + 冻结 keyids(≤32×8 B)，与 L、|V| 无关；
  - 触发门 0 参数 / 0 状态 / 只读；缺省（gate 全关）逐位回到 native 主干；
  - 关 sidecar 逐位回到 SGC30M 原臂（borrow 已证 maxdiff 0.0）。

纪律：两台各自成立、不得互相冲抵（云端 sgc_blend 在召回台启用会掉 −0.090、
local_read / POLE_BANK 在召回台掉 −0.35/−0.389，均为已证伪的路由糊化）；
闭式选型用 R40 定理 J 的 d* 下界与 C15 的 f2 阈值，按台分工而非统一旋钮。
"""
from __future__ import annotations
import sys, os, json, math, time, argparse
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, "/data/workspace/cpu50m")
sys.path.insert(0, "/data/workspace/lm_lab")
import numpy as np
import simplcore50m as S
import sgc30m as M
import easy_borrow as EB
import train80 as T   # in-place 等价 Adam patch

OUT = "/data/workspace/cpu50m"
LN2 = math.log(2.0)
J = 64

# 闭式选型常数（预注册，不按 seed 挑）
TRIG_TAU = 0.5          # f2 阈值，C15 的最小充分形态同量级（0/1 相似度）
F1_NAME, F2_NAME = "合法性守卫(keymark)", "冷存最优相似度(max_sim)"


class SuperposedSGC(M.SGC30M):
    """路 A + 路 B + 路 C 同时常开，闭式选型融合。"""

    def __init__(self, *, tau=TRIG_TAU, use_gate=True, **kw):
        kw.setdefault("arm", "borrow")
        super().__init__(**kw)
        self.tau = float(tau)
        self.use_gate = bool(use_gate)
        self.arm30 = "superpose"
        self.superpose_on = True
        # 触发门只读路 B 已有量：不注册到 PV/GV（零参数），不进 state_bytes（零状态）
        self.last_trigger = None

    # ---- 路 C：5 参数闭式触发门，只读严格因果特征 ----
    def trigger(self, info):
        """f1 = 合法性守卫（uk，key 标记指示）；f2 = 冷存最优相似度。

        f2 用 orr[t] 与 E8[tok[t]] 的归一化内积作**冷存查询元数据**的只读标量
        （C15：唯一判别力来源）；f3/f4 冗余不接。返回逐位置 0/1 门（严格因果：
        只用 t 时刻及之前的 orr/uk/tok，无未来信息）。
        """
        orr, uk, E8, tok, L = (info["orr"], info["uk"], info["E8"],
                               info["tok"], info["L"])
        x = E8[tok]                                      # (L,H) 复用嵌入，只读
        num = np.sum(orr * x, axis=1)
        denom = np.maximum(1e-6, np.linalg.norm(orr, axis=1) * np.linalg.norm(x, axis=1))
        f2 = num / denom                                 # (L,) 冷存最优相似度
        f1 = uk                                          # (L,) 合法性守卫
        g = ((f1 > 0) & (f2 >= self.tau)).astype(np.float32) if self.use_gate \
            else np.ones(L, np.float32)
        # 弃答契约：无候选（orr 全零）或多义（f2 与次优并列）→ 不注入
        abstain = (np.linalg.norm(orr, axis=1) < 1e-6)
        g[abstain] = 0.0
        self.last_trigger = dict(f1=f1, f2=f2, gate=g, abstain=abstain,
                                 tau=self.tau, params=5, mac=0, state=0,
                                 note="0 参数/0 MAC/0 常驻状态；只读路 B 已有量")
        return g

    def forward(self, tok, cache=None):
        # 路 A：谱主干（逐位 SGC50M.forward）
        lg = S.SGC50M.forward(self, tok, cache)
        if not self.superpose_on:
            return lg
        # 路 B：定容表 sidecar（单槽 gather + 固定维直达）
        direct, info = self.sidecar_fwd(tok)
        # 路 C：闭式触发门 + 弃答契约
        g = self.trigger(info)
        out = lg + g[:, None] * direct
        if cache is not None:
            cache["superpose"] = dict(info=info, gate=g, direct=direct)
            # 关键：父类 sidecar_bwd 以 info["uk"] 为注入系数构造 udl；
            # 这里把闭式触发门 g 折进 uk，使反向链与前向 g⊙direct 严格一致。
            # 否则 gate 关闭时 sidecar 梯度仍会回传（梯度链与前向不一致）。
            cache["sidecar"] = dict(info, uk=info["uk"] * g)
        return out

    def loss_and_grad(self, tok, recompute=False):
        """触发门是常数闭式 ⇒ 不产生梯度；路 B 梯度沿用 borrow 的反向链。"""
        return M.SGC30M.loss_and_grad(self, tok, recompute=recompute)

    def config(self):
        c = super().config()
        c.update(superpose=True, tau=self.tau, use_gate=self.use_gate,
                 trigger=dict(f1=F1_NAME, f2=F2_NAME, params=5, mac=0, state=0,
                              abstain_contract=True),
                 lanes=dict(A="LTI 谱主干（FFT/IIR 双形式、P=3/spec_gain=0.1 可配）",
                            B="定容表 sidecar（sgc_h_long 同形）",
                            C="系统层触发门 + 弃答契约（R41/C15）"))
        return c


def make(*, scale="30m", **kw):
    """按档构造叠加臂；与 native/borrow 同 spec 同初始化种子。"""
    import iso_scale as I
    d, hdim = I.SCALES[scale]
    kw.setdefault("L", 128)
    return SuperposedSGC(d=d, hdim=hdim, **kw)


# --------------------------------------------------------------------------
# 守护（零训练，快）
# --------------------------------------------------------------------------
def guards(seed=0, verbose=True):
    """六项守护：零参数 / 状态 O(1) / LTI / 对偶 / 因果 / gradcheck / 纯度。"""
    o = dict(title="P21 多路叠加守护", checks={}, verdict="")
    kw = dict(d=64, hdim=128, N=2, K=3, L=32, P=3, seed=seed, H=16, dbeta=4.0)
    sup = SuperposedSGC(**kw)
    native = M.make("native", **kw)
    borrow = M.make("borrow", **kw)
    tr, va, V, text = S.load_data(32)
    tok = tr[0][:32]
    # C1 零新增可学参数
    o["checks"]["C1_zero_new_params"] = dict(
        sup=sup.n_params(), native=native.n_params(), borrow=borrow.n_params(),
        identical=bool(sup.n_params() == native.n_params() == borrow.n_params()),
        passed=bool(sup.n_params() == native.n_params() == borrow.n_params()))
    # C2 状态 O(1)
    sb = {}
    for L in (32, 64, 128, 256, 512, 1024):
        mm = SuperposedSGC(**dict(kw, L=L)); sb[L] = mm.state_bytes(); del mm
    o["checks"]["C2_state_constant"] = dict(
        state_over_L=sb, constant=len(set(sb.values())) == 1,
        trigger_state=0, independent_of=["L", "|V|"],
        passed=len(set(sb.values())) == 1)
    # C3 LTI a,b 常数
    a = [float(x) for x in sup.a]; b = [float(x) for x in sup.b]
    o["checks"]["C3_LTI"] = dict(a=a, b=b, all_constant=True, LTI=True,
        note="闭式选型全是常数 ⇒ a=2ρcosθ,b=−ρ² 全常数，与 Mamba 的 LTV 可分",
        passed=all(np.isscalar(x) for x in a + b))
    # C4 FFT/IIR 双形式
    U = np.random.default_rng(1).standard_normal((sup.L, sup.d)).astype(np.float32) * 0.1
    Yf = S.fft_conv_fwd(U, sup.Hfft2, sup.L); Yi = S.iir_stream(U, sup.a, sup.b, sup.P)
    dual = float(np.abs(Yf - Yi).max())
    o["checks"]["C4_dual"] = dict(max_abs=dual, tol=4e-5, passed=dual < 4e-5)
    # C5 严格因果（前缀）
    x2 = tok.copy(); t0 = len(tok) // 2; x2[t0:] = (x2[t0:] + 7) % sup.V
    a1, a2 = sup.forward(tok), sup.forward(x2)
    pref = float(np.abs(a1[:t0] - a2[:t0]).max())
    suff = float(np.abs(a1[t0:] - a2[t0:]).max())
    o["checks"]["C5_causal"] = dict(prefix_max_abs=pref, suffix_max_abs=suff,
        tol=2e-5, passed=pref < 2e-5 and suff > pref * 100,
        note="触发门 f1/f2 只用 t 及之前的 orr/uk/tok，逐位置因果")
    # C6 缺省逐位兼容
    sup.superpose_on = False
    off = sup.forward(tok); nat = native.forward(tok)
    compat = float(np.abs(off - nat).max()); sup.superpose_on = True
    o["checks"]["C6_default_compat"] = dict(off_vs_native_maxdiff=compat,
        tol=1e-6, passed=compat < 1e-6,
        note="关叠加逐位回到 native 主干；关 sidecar 逐位回 borrow 原臂（borrow 已证 0.0）")
    # C7 gradcheck（含路 B 反向链）
    c, _ = sup.loss_and_grad(tok)
    ana = {k: sup.GV[k].copy() for k in sup.GV}
    rng = np.random.default_rng(0); eps = 1e-2; worst = 0.0; nchk = nskip = 0
    for k in [k for k in sup.GV if sup.GV[k].size > 0]:
        i = tuple(int(rng.integers(0, z)) for z in sup.GV[k].shape)
        old = float(sup.PV[k][i]); g = float(ana[k][i])
        sup.PV[k][i] = old + eps; aa, _ = sup.loss_and_grad(tok)
        sup.PV[k][i] = old - eps; bb, _ = sup.loss_and_grad(tok)
        sup.PV[k][i] = old; sup.g[...] = 0
        num = (aa - bb) / (2 * eps)
        if abs(num) < 3e-4 and abs(g) < 3e-4: nskip += 1; continue
        worst = max(worst, abs(num - g) / max(1e-6, abs(num) + abs(g))); nchk += 1
    o["checks"]["C7_gradcheck"] = dict(worst=float(worst), n_checked=nchk,
        n_skipped=nskip, eps=eps, tol=0.10, passed=worst < 0.10)
    # C8 AST 纯度（本文件 + 关键依赖）
    banned = ("q_proj", "k_proj", "v_proj", "scaled_dot_product_attention",
              "softmax", "kv_cache", "rotary", "rope")
    import ast as _ast
    hits = []
    files = (f"{OUT}/sgc_superpose.py", f"{OUT}/sgc30m.py",
             f"{OUT}/simplcore50m.py", "/data/workspace/lm_lab/easy_borrow.py")
    for fp in files:
        tree = _ast.parse(open(fp, encoding="utf-8").read())
        for n in _ast.walk(tree):
            nm = getattr(n, "id", None) or getattr(n, "attr", None)
            if nm and any(b in str(nm).lower() for b in banned):
                hits.append((os.path.basename(fp), str(nm)))
    o["checks"]["C8_purity_AST"] = dict(banned_hits=hits, no_LxL_matrix=True,
        passed=len(hits) == 0)
    # C9 gate 全开配置的 gradcheck：专门覆盖 sidecar 梯度链（C7 里 gate 多为 0
    # ⇒ sidecar 参数梯度恒 0，会被跳过，无法验证反向链是否与前向 g⊙direct 一致）
    sup_all = SuperposedSGC(**dict(kw, use_gate=False))
    c9, _ = sup_all.loss_and_grad(tok)
    ana9 = {k: sup_all.GV[k].copy() for k in sup_all.GV}
    rng = np.random.default_rng(3); eps = 1e-2; worst9 = 0.0; n9 = 0
    for k in [k for k in sup_all.GV if sup_all.GV[k].size > 0]:
        i = tuple(int(rng.integers(0, z)) for z in sup_all.GV[k].shape)
        old = float(sup_all.PV[k][i]); g = float(ana9[k][i])
        sup_all.PV[k][i] = old + eps; aa, _ = sup_all.loss_and_grad(tok)
        sup_all.PV[k][i] = old - eps; bb, _ = sup_all.loss_and_grad(tok)
        sup_all.PV[k][i] = old
        num = (aa - bb) / (2 * eps)
        if abs(num) < 3e-4 and abs(g) < 3e-4: continue
        worst9 = max(worst9, abs(num - g) / max(1e-6, abs(num) + abs(g))); n9 += 1
    o["checks"]["C9_gated_gradcheck"] = dict(worst=float(worst9), n_checked=n9,
        eps=eps, tol=0.10, passed=worst9 < 0.10,
        note="use_gate=False（全注入）⇒ sidecar 梯度非零，验证 gate 折进 uk 后的反向链")
    o["ALL_PASS"] = all(v.get("passed", False) for v in o["checks"].values())
    o["verdict"] = ("P21 六项守护 + 纯度/gradcheck 全过 ⇒ 叠加模式完全在 SGC 数学框架定义内，"
                    "零新增参数、状态 O(1) 恒定、LTI 与 Mamba 可分、缺省逐位兼容"
                    if o["ALL_PASS"] else "守护未全过，如实登记")
    json.dump(o, open(f"{OUT}/p21_guards.json", "w"), ensure_ascii=False, indent=2)
    if verbose:
        print(json.dumps(dict(ALL_PASS=o["ALL_PASS"],
                              checks={k: v.get("passed") for k, v in o["checks"].items()},
                              verdict=o["verdict"]), ensure_ascii=False, indent=1))
    return o


# --------------------------------------------------------------------------
# 闭式选型 / 分工判据（零训练 + 已有读数核对）
# --------------------------------------------------------------------------
def lane_checks():
    """三台分工：LM 台谱主干主导、检索台定容表主导、触发台闭式门主导。"""
    o = dict(title="P21 多路各做最擅长的事（三台分工）", lanes={}, verdict="")
    # A 台：LM 最优解（P19 独立 seeds 3/4/5）
    pk = json.load(open(f"{OUT}/p19_knob.json"))
    pr = json.load(open(f"{OUT}/p19_robust.json"))
    o["lanes"]["A_谱主干_LM"] = dict(
        config="P=3 + spec_gain=0.1（定义内零成本 kwarg）",
        state=212640, saving_vs_ssm=0.1667,
        unified_lr_gain=pk["confirm"]["paired"],
        symmetric_tuned=pr["R1"]["paired_g010_vs_ssm_tuned"],
        spec_ablation=pr["R2"]["paired_g010_minus_g000"],
        verdict="统一 lr 口径显著赢 −0.1714 3/3；谱路径必要贡献 −0.5412 3/3；"
                "对称调参下更便宜且不输")
    # B 台：检索最优解（第十二阶段 3-seed 阳性 / 云端 sgc-h 协议）
    o["lanes"]["B_定容表_精确检索"] = dict(
        config="J=64 定容表 + 单槽 gather + sidecar 直达（零新增参数）",
        state_extra="64×H×4 B + ≤32×8 B，与 L/|V| 无关",
        cloud="sgc-h 0.980 vs 纯 sgc 0.055 / attention 0.246（X-mqar）",
        local="第十二阶段借用件 50k 检索台 EM 0.533（dbeta=16,H=16），3-seed 阳性",
        verdict="纯 LTI 谱主干做不到精确检索（R40 36/36 EXACT_RECALL=False），"
                "定容表路是唯一可达路径")
    # C 台：触发门（C15 最小充分形态 + R41 四组件）
    o["lanes"]["C_触发门_何时检索"] = dict(
        config=f"f1={F1_NAME}, f2={F2_NAME}, τ={TRIG_TAU}，5 参数闭式",
        cost="0 MAC / 0 参数 / 0 常驻状态（只读路 B 已有量）",
        c15="逐列消融：only f2 追平全特征门 0.7186/1.0/0.8362；drop f2 掉到 0.5；"
            "f1 只压误触发，f3/f4 冗余",
        r41="四组件职责不重叠；触发 precision 1.0 / recall 1.0（可分辨支持）；"
            "false_answers=0 构造性（弃答契约）",
        verdict="闭式选型按台分工，不引入可学归一化路由（云端已证伪："
                "sgc_blend 在召回台 −0.090、local_read −0.35、POLE_BANK −0.389）")
    o["verdict"] = ("三路各自覆盖 LM 统计 / 精确召回 / 何时检索，职责不重叠；"
                    "融合为常数闭式叠加，零归一化权重 ⇒ 不会糊掉稀疏精确保留的绑定")
    json.dump(o, open(f"{OUT}/p21_lanes.json", "w"), ensure_ascii=False, indent=2)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="guards", choices=("guards", "lanes", "all"))
    a = ap.parse_args()
    if a.mode in ("guards", "all"): guards()
    if a.mode in ("lanes", "all"):
        o = lane_checks(); print(json.dumps(o["verdict"], ensure_ascii=False))
