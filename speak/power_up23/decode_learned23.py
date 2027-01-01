#!/usr/bin/env python3
"""第二十三轮：梯度训练语言模型作提议分布 + 联合门控。

复制 B4.decode 逐字节结构；唯一新增：新词首字节决策点以 p_prop 触发
"从 bridge 分布采完整词 → 未见但可组合闸 → 强制 emit 字节序列并验收"。
tau=None 与第十九轮 p_prop=0.5 逐位等价；p_prop=0 与原 B4.decode 逐位等价。

    python decode_compose19.py
"""
import os
import sys
import json
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up20', '/data/workspace/power_up19', '/data/workspace/power_up18', '/data/workspace/power_up17',
           '/data/workspace/power_up16', '/data/workspace/power_up15',
           '/data/workspace/power_up14', '/data/workspace/power_up13',
           '/data/workspace/power_up12', '/data/workspace/power_up11',
           '/data/workspace/power_up10', '/data/workspace/power_up9',
           '/data/workspace/power_up8', '/data/workspace/power_up7',
           '/data/workspace/power_up6', '/data/workspace/power_up5',
           '/data/workspace/power_up4', '/data/workspace/power_up3',
           '/data/workspace/power_up2', '/data/workspace/power_up',
           '/data/workspace/makes_it_speak', '/data/workspace/easy_land',
           '/data/workspace/easy_land/easycore'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import byte_power4 as B4         # noqa: E402
import power_judge2 as PJ        # noqa: E402
import speak_words as W          # noqa: E402
import generalize as G           # noqa: E402
import data_axis as DA           # noqa: E402

EVID = os.path.join(HERE, 'evidence')
SPECIAL = {0, 1, 2}


class Composer:
    """训练流 C1/C2 + 词级 train3/bigram；闭式，无梯度。"""

    def __init__(self, wd, d, train3):
        seq = list(map(int, wd['train']))
        self.C1 = Counter(seq)
        self.C2 = Counter(zip(seq, seq[1:]))
        self.bigram = set(self.C2)
        self.train3 = set(train3)
        self.WV = wd['V']
        self.BV = d['V']
        self.inv = wd['inv']
        self.idx = d['idx']
        self.vocab = [v for v in range(self.WV)
                      if v not in SPECIAL and self.C1[v] > 0]
        # 词 -> 字节 token 序列
        self.wbytes = {}
        for c in self.vocab:
            raw = str(self.inv[c]).encode('utf-8')
            self.wbytes[c] = [self.idx[b] for b in raw]
        self.by_b = defaultdict(dict)
        for (a, b), v in self.C2.items():
            self.by_b[b][a] = v
        self.state_bytes = 4 * (len(self.C1) + len(self.C2))
        self.qcache = {}

    def q(self, a, b, lam):
        """q(c) ∝ exp(lam·bridge(a,b,c))，只引用训练流。"""
        k = (a, b, lam)
        if k in self.qcache:
            return self.qcache[k]
        nb = self.C1[b] + 1
        const = float(np.log1p(self.C2[(a, b)] / nb))
        bb = self.by_b.get(b, {})
        z = np.array([const + float(np.log1p(bb.get(c, 0) / nb))
                      for c in self.vocab], np.float64)
        z = lam * z
        z -= z.max()
        p = np.exp(z); p /= p.sum()
        self.qcache[k] = p
        return p


def decode_joint(m, d, C, prompt_words, p_prop=0.0, lam=4.0,
                  tau=None, seed=0, cfg=None, rng_mode='split',
                  ridge=None, beta=20.0, learned=None):
    """与 B4.decode 同结构；只多提议-验收阶段。

    learned=TinyLM 时提议分布改为 q(c)∝exp(β·logsoftmax(a,b))；ridge=RidgeReadout 时改为 q(c)∝exp(β·ridge_score)；p_prop=0 时与原解码逐位等价（同 rng 调用顺序）；rng_mode='split' 下提议用独立 rng，拒绝不扰动主轨迹。
    """
    c = cfg or dict(max_len=240, temp=0.85, topk=12,
                    no_repeat_ngram=6, eos_bonus=1.2,
                    target_words=12, stop_on_eos=True)
    rng = np.random.default_rng(seed)
    # split 模式：提议决策用独立 rng，主 rng 只服务原 decode 的
    # 字节采样。这样'提议被拒'不消耗主 rng，τ 网格才是
    # '同一基础轨迹上只改是否强制 emit'的干净单变量实验。
    rng_p = (rng if rng_mode == 'shared'
            else np.random.default_rng(seed + 987654321))
    out = []
    punct = {d['idx'][b] for b in b'.!?' if b in d['idx']}
    nl = d['idx'].get(ord('\n'))
    space = d['idx'].get(ord(' '))
    done = list(prompt_words)
    cur = []
    forced = []          # 待强制 emit 的字节 token
    n_prop = n_accept = n_gate = 0
    verify_logp = []
    for step in range(c['max_len']):
        lp = m.predict().copy()
        if nl is not None:
            lp[nl] -= 30.0
        n_words = out.count(space) if space is not None else 0
        if c['eos_bonus'] and n_words >= 5:
            for t in punct:
                lp[t] += c['eos_bonus'] * (1.0 + 0.22 * (n_words - 5))
        if c['no_repeat_ngram'] and len(out) >= c['no_repeat_ngram'] - 1:
            n = c['no_repeat_ngram']; key = tuple(out[-(n - 1):])
            for i in range(len(out) - n + 1):
                if tuple(out[i:i + n - 1]) == key:
                    lp[out[i + n - 1]] -= 50.0

        # === 唯一新增：提议-验收 ===
        if (not forced and p_prop and len(done) >= 2 and len(cur) == 0
                and rng_p.random() < p_prop):
            a, b = done[-2], done[-1]
            if a not in SPECIAL and b not in SPECIAL and (a, b) in C.bigram:
                n_prop += 1
                vv = np.array(C.vocab, int)
                if learned is not None:
                    z = beta * learned.score(a, b)[vv]
                    z = z - z.max()
                    p = np.exp(z); p /= p.sum()
                elif ridge is not None:
                    p = ridge.q(a, b, beta, vv)
                else:
                    p = C.q(a, b, lam)
                cc = int(rng_p.choice(len(C.vocab), p=p))
                cword = C.vocab[cc]
                g = (a, b, cword)
                if (g not in C.train3
                        and (b, cword) in C.bigram
                        and cword in C.wbytes):
                    # === 第二十轮唯一新增：语言概率门控 ===
                    # 与第十九轮 verify_logP 完全同口径（lp 已含
                    # eos/norepeat/nl，softmax(lp/temp)），但这里
                    # 参与**接受决策**，而不是事后记录。
                    fbyte = C.wbytes[cword][0]
                    zz = np.exp(lp / c['temp'] - (lp / c['temp']).max())
                    zz /= zz.sum()
                    logp = float(np.log(max(zz[fbyte], 1e-12)))
                    if tau is None or logp >= tau:
                        n_accept += 1
                        n_gate += 1
                        forced = list(C.wbytes[cword])
                        verify_logp.append(logp)

        if forced:
            tok = forced.pop(0)
            # 验收：predict() 的 log-prob 只记录，不参与选择
            z = lp / c['temp']
            pass  # 验收 logP 已在门控处记录（同口径）
        else:
            z = lp / c['temp']
            if c['topk'] and c['topk'] < d['V']:
                th = np.partition(z, -c['topk'])[-c['topk']]
                z = np.where(z >= th, z, -np.inf)
            zz = z[np.isfinite(z)]
            if not len(zz):
                z = lp
            p = np.exp(z - z.max()); p /= p.sum()
            tok = int(rng.choice(d['V'], p=p))

        out.append(tok); m.observe(tok)
        if tok == space:
            if cur:
                w = bytes(d['inv'][t] for t in cur).decode('utf-8', 'ignore')
                done.append(W_token_id(w))
                cur = []
        else:
            cur.append(tok)
        if c['stop_on_eos'] and n_words >= 5 and tok in punct:
            break
        if n_words >= c['target_words'] * 2:
            break
    raw = bytes(d['inv'][t] for t in out)
    text = raw.decode('utf-8', errors='ignore')
    return dict(text=text, tokens=out, n_bytes=len(out),
                ended=bool(out and out[-1] in punct),
                n_prop=n_prop, n_accept=n_accept, n_gate=n_gate,
                mean_verify_logp=(float(np.mean(verify_logp))
                                  if verify_logp else None))


_WID = None
def W_token_id(w):
    global _WID
    if _WID is None:
        _WID = W.load_words()['idx']
    return _WID.get(w.lower(), 0)


def verify_bitexact(d, C, n=24):
    import copy
    from easy_adapt import Easy
    m0 = Easy(V=d['V'], **dict(B4.CFG))
    for t in d['train']:
        m0.observe(int(t))
    bad = 0
    for i in range(n):
        m1, m2 = copy.deepcopy(m0), copy.deepcopy(m0)
        B4.prime(m1, d, 'the namespace for a ')
        B4.prime(m2, d, 'the namespace for a ')
        s1 = B4.decode(m1, d, seed=51000 + i * 7)
        s2 = decode_joint(m2, d, C, [0], p_prop=0.0,
                          seed=51000 + i * 7)
        if s1['tokens'] != s2['tokens']:
            bad += 1
    # tau=None 对照第十九轮 p_prop=0.5：逐位等价
    import decode_compose19 as DC19
    bad2 = 0
    for i in range(n):
        m1, m2 = copy.deepcopy(m0), copy.deepcopy(m0)
        B4.prime(m1, d, 'the namespace for a ')
        B4.prime(m2, d, 'the namespace for a ')
        sa = DC19.decode_compose(m1, d, C, [0], p_prop=0.5,
                                 lam=4.0, seed=51000 + i * 7)
        sb = decode_joint(m2, d, C, [0], p_prop=0.5, lam=4.0,
                          tau=None, seed=51000 + i * 7,
                          rng_mode='shared')
        if sa['tokens'] != sb['tokens']:
            bad2 += 1
    # ridge=None 时与 r20 (shared, tau=None, p=0.5) 逐位等价
    import decode_joint20 as DJ20
    bad3 = 0
    for i in range(n):
        m1, m2 = copy.deepcopy(m0), copy.deepcopy(m0)
        B4.prime(m1, d, 'the namespace for a ')
        B4.prime(m2, d, 'the namespace for a ')
        sa = DJ20.decode_joint(m1, d, C, [0], p_prop=0.5, lam=4.0,
                               tau=None, seed=51000 + i * 7)
        sb = decode_joint(m2, d, C, [0], p_prop=0.5, lam=4.0,
                          tau=None, seed=51000 + i * 7,
                          rng_mode='shared', ridge=None, learned=None)
        if sa['tokens'] != sb['tokens']:
            bad3 += 1
    return dict(n=n, mismatches=bad, bitexact=(bad == 0),
                r19_equiv_mismatches=bad2, r19_equiv=(bad2 == 0),
                r20_equiv_mismatches=bad3, r20_equiv=(bad3 == 0))


if __name__ == '__main__':
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    d = DA.byte_corpus5(py_ratio=1 / 3)
    dd = dict(d); dd['train'] = d['train'][:50000]
    sets = G.build_sets(d, wd, eval3, held4)
    C = Composer(wd, dd, sets['train3'])
    print('[Composer] vocab={} wbytes={} bigram={} train3={} state={}B'.format(
        len(C.vocab), len(C.wbytes), len(C.bigram), len(C.train3),
        C.state_bytes), flush=True)
    r = verify_bitexact(dd, C)
    print('[bitexact gate]', r, flush=True)
    json.dump(dict(mode='decode_learned23_gate',
                   composer_state_bytes=C.state_bytes,
                   n_vocab=len(C.vocab), n_wbytes=len(C.wbytes),
                   n_bigram=len(C.bigram), n_train3=len(C.train3),
                   bitexact=r),
              open(os.path.join(EVID, 'gate23.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
