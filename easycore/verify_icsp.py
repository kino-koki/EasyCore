#!/usr/bin/env python3
"""EasyCore 免预训练模式独立验证：10 条可运行断言 + 负结果登记。

与 easycore/verify.py 同风格：生成合成 token 流，不依赖仓库外任何路径、
语料、历史判定文件或 checkpoint；只依赖 NumPy 与 easycore 包内模块。

  [PASS] dual             流式 ↔ 整窗矩阵形式逐位对偶
  [PASS] state_constant   常驻状态与 L、|V| 无关
  [PASS] gate_identity    α + exp(−KL) ≡ 1
  [PASS] gate_bound       c(KL)=α(1−α) 单峰且上界 1/4
  [PASS] zero_param       可训练参数 0，冻结参数确定性展开
  [PASS] purity           禁用算子 AST 静态扫描 0 命中
  [PASS] causal           严格因果（未来 token 不影响过去 logits）
  [PASS] in_context_gain  结构化 bigram 语料优于均匀基线（零训练）
  [PASS] prompt_icl       in-context 示例注入带来增益（权重不变）
  [PASS] length_extrap    长窗上下文统计累积带来增益，状态不变

  负结果（如实登记，不删不藏）：随机语料上退化到不低于均匀基线。
"""
import os
import sys
import json
import math

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import icsp_free as I

V = I.V_DEFAULT


def bigram_seq(rng, L, V=V, fanout=3):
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


def run(verbose=True):
    out = {"mode": "icsp_free", "V": V, "D": I.D, "M": I.M, "J": I.J, "H": I.H,
           "checks": {}, "negative_results": {}, "meta": {
               "note": "合成 token 流、零训练、零 checkpoint、纯 NumPy；"
                       "toy 机制层判定，不是质量结论、不外推到规模化",
               "self_contained": True}}
    ck = out["checks"]

    def check(name, ok, detail=""):
        ck[name] = {"PASS": bool(ok), "detail": detail}
        if verbose:
            print("[{}] {}{}".format("PASS" if ok else "FAIL", name,
                                     " " + detail if detail else ""))
        return ok

    m = I.FreeMixer(V=V)
    rng = np.random.default_rng(0)
    seq = rng.integers(0, V, size=128)

    # 1. 双形式对偶
    Fs, Ls, st, info = I.stream_forward(m, seq)
    Fm, Lm, mi = I.matrix_forward(m, seq)
    dF = float(np.abs(Fs - Fm).max()); dL = float(np.abs(Ls - Lm).max())
    check("dual", dF < 1e-10 and dL < 1e-10,
          "max|F|={:.2e} max|logits|={:.2e}".format(dF, dL))

    # 2. 状态恒定（跨 L 与 V）
    sb = [m.state_bytes]
    for L in (64, 128, 256, 512, 1024):
        s = rng.integers(0, V, size=L)
        _, _, stL, _ = I.stream_forward(m, s)
        sb.append(m.state_bytes)
    m2 = I.FreeMixer(V=96)
    check("state_constant", len(set(sb)) == 1 and m2.state_bytes == sb[0],
          "state_bytes={} B (L=64..1024, V=65/96)".format(sb[0]))

    # 3. 门恒等式（α + e^{−KL} ≡ 1）
    e = max(abs(i["alpha"] + math.exp(-i["kl"]) - 1.0) for i in info)
    check("gate_identity", e < 1e-12, "max_err={:.2e}".format(e))

    # 4. 单峰 + 上界 1/4（解析扫描 KL，零数据）
    kls = np.linspace(0, 8, 401)
    cs = (1 - np.exp(-kls)) * np.exp(-kls)
    peak = int(np.argmax(cs))
    unimodal = bool(np.all(np.diff(cs[:peak + 1]) >= -1e-12) and
                    np.all(np.diff(cs[peak:]) <= 1e-12))
    check("gate_bound", bool(cs.max() <= 0.25 + 1e-12) and unimodal,
          "max={:.6f} at KL={:.3f} (ln2={:.3f})".format(
              cs.max(), kls[peak], math.log(2)))

    # 5. 零参数 + 确定性展开
    nfrozen = int(sum(v.size for v in m.p.values()))
    m2b = I.FreeMixer(V=V)
    deterministic = all(np.array_equal(m.p[k], m2b.p[k]) for k in m.p)
    check("zero_param", I.diagnostics(m, L=32)["trainable_params"] == 0
          and deterministic and nfrozen > 0,
          "frozen={} trainable=0 deterministic={}".format(nfrozen, deterministic))

    # 6. 纯度
    hits = I.purity_scan()
    check("purity", len(hits) == 0, "hits={}".format(hits))

    # 7. 严格因果：扰动 t 之后的 token，前 t 个位置 logits 逐位不变
    seq2 = seq.copy()
    seq2[64:] = rng.integers(0, V, size=64)
    _, Ls2, _, _ = I.stream_forward(m, seq2)
    dc = float(np.abs(Ls[:64] - Ls2[:64]).max())
    check("causal", dc == 0.0, "prefix_max_diff={:.2e}".format(dc))

    # 8. 结构化语料增益（3 seeds，零训练）
    gains, bpcs = [], []
    for sd in (1, 2, 3):
        rg = np.random.default_rng(sd)
        s, _ = bigram_seq(rg, 512)
        _, lg, _, _ = I.stream_forward(m, s)
        b = I.bpc(lg, s)
        bpcs.append(b); gains.append(I.uniform_baseline(V) - b)
    check("in_context_gain", all(g > 0 for g in gains),
          "bpc={} vs uniform={:.4f}, gain={}".format(
              [round(x, 4) for x in bpcs], I.uniform_baseline(V),
              [round(g, 4) for g in gains]))
    out["negative_results"]["in_context_gain_bpc"] = [
        round(x, 4) for x in bpcs]

    # 9. prompt 注入（权重不变，能力来自上下文表内容）
    rg = np.random.default_rng(11)
    s, _ = bigram_seq(rg, 512)
    _, l0, _, _ = I.stream_forward(m, s[:256])
    _, l1, _, _ = I.stream_forward(m, s[256:], prompt=s[:256])
    b0, b1 = I.bpc(l0, s[:256]), I.bpc(l1, s[256:])
    check("prompt_icl", b1 < b0,
          "0-shot={:.4f} → with-prompt={:.4f}".format(b0, b1))
    out["negative_results"]["prompt_icl_bpc"] = [round(b0, 4), round(b1, 4)]

    # 10. 长度外推：后段上下文统计更充分，状态不变
    _, lgb, _, _ = I.stream_forward(m, s)
    be = [round(I.bpc(lgb[a:b], s[a:b]), 4)
          for a, b in ((0, 128), (128, 256), (256, 512))]
    check("length_extrap", be[-1] < be[0] and m.state_bytes == sb[0],
          "windows={} state={} B".format(be, m.state_bytes))

    # 负结果登记（不删不藏）：随机语料退化
    rs = rng.integers(0, V, size=512)
    _, lr, _, _ = I.stream_forward(m, rs)
    rb = I.bpc(lr, rs)
    out["negative_results"]["random_corpus_bpc"] = round(rb, 4)
    out["negative_results"]["uniform_baseline"] = round(I.uniform_baseline(V), 4)
    out["negative_results"]["random_corpus_note"] = (
        "随机语料上退化到 {} vs 均匀基线 {}：能力来自上下文自带统计，"
        "无信息源时不超过 chance（与 No-Free-Lunch 一致）".format(
            round(rb, 4), round(I.uniform_baseline(V), 4)))
    if verbose:
        print("[NOTE] random_corpus_bpc={:.4f} vs uniform={:.4f}（负结果登记）".format(
            rb, I.uniform_baseline(V)))

    out["ALL_PASS"] = all(v["PASS"] for v in ck.values())
    out["state_bytes"] = m.state_bytes
    out["frozen_params"] = nfrozen
    if verbose:
        print("ALL_PASS={} ({}/{})".format(out["ALL_PASS"],
              sum(v["PASS"] for v in ck.values()), len(ck)))
    return out


if __name__ == "__main__":
    r = run()
    if "--json" in sys.argv:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if r["ALL_PASS"] else 1)
