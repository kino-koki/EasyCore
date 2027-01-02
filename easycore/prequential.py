#!/usr/bin/env python3
"""架构第二轮：Prequential Adaptation 的可运行入口（1B-token 级长流）。

术语见 ``docs/EASY_ARCH_ROUND2.md``。这里把「喂语料让 Easy 变得可用」
实现成可断点续跑、有界内存、可观测饱和点的流式过程，而不是离线预训练。

三件事：
  ByteTokenizer   真实文本 → token id 流（UTF-8 字节级，词表由 |V| 解析给出）
  PrequentialRunner  逐 token prequential、窗口日志、npz checkpoint / resume
  saturation_guard   长流下计数饱和、专家权重锁定、bpc 收敛的诚实登记

严格边界：无梯度、无优化器、无 checkpoint（模型权重意义）、无离线预训练、
无外部语料依赖；常驻状态与 L 无关；toy 机制层，不作规模质量/SOTA 声明。
"""
import json
import math
import os
import time

import numpy as np

import easy_adapt as EA

# 需要随 checkpoint 保存的 Easy 标量字段（都是 prequential 账本，不是权重）
_SCALARS = ('n', 't', 'prev_tok', 'prev2_tok', 'prev_slot')


class ByteTokenizer:
    """UTF-8 字节级 tokenizer：零训练、零外部依赖、词表由 |V| 解析给出。

    V=256 时是恒等映射（一个字节一个 token）；V<256 时 ``b % V``。
    不引入 BPE/词表文件，避免把「小模型验证」变成另一个预训练问题。
    """

    def __init__(self, V=256):
        self.V = int(V)

    def encode(self, text):
        b = np.frombuffer(text.encode('utf-8'), dtype=np.uint8).astype(np.int64)
        return b % self.V if self.V < 256 else b

    def encode_bytes(self, data):
        b = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        return b % self.V if self.V < 256 else b


class PrequentialRunner:
    """把 Easy 当成「在线适配的序列预测器」来跑长流。

    与 ``Easy.score`` 相同口径：先预测 tok_t、再吸收 tok_t（prequential）；
    但支持 checkpoint/resume、窗口日志与饱和守护，使 1e9 token 级运行
    可以分次完成、可以观测「什么时候不再学了」。
    """

    def __init__(self, model=None, **kw):
        self.model = model if model is not None else EA.Easy(**kw)
        self.loss_sum = 0.0        # 累积 -log2 p（bpc 分子）
        self.hits = 0
        self.seen = 0
        self.windows = []          # 窗口日志
        self._win_loss = 0.0
        self._win_hits = 0
        self._win_n = 0
        self._t0 = time.time()
        self._cfg = dict(V=self.model.V, preset=self.model.preset,
                         cfg=self.model.cfg)

    # ---------- 主循环 ----------
    def run(self, tokens, window=100000, log=True):
        """逐 token prequential；window 步长记一次窗口日志。"""
        m = self.model
        for tok in np.asarray(tokens, np.int64).ravel():
            lg, parts = m.predict(return_parts=True)
            lp = EA._lognorm(lg)
            t = int(tok)
            loss = -float(lp[t]) / math.log(2.0)
            hit = int(np.argmax(lp) == t)
            self.loss_sum += loss
            self.hits += hit
            self.seen += 1
            self._win_loss += loss
            self._win_hits += hit
            self._win_n += 1
            m.observe(t, parts=(lg, parts))
            if self._win_n >= window:
                self._flush_window(log)
        if self._win_n > 0 and log:
            self._flush_window(log)
        return self.summary()

    def _flush_window(self, log):
        m = self.model
        w = self._weights()
        rec = dict(
            seen=self.seen,
            bpc=round(self._win_loss / self._win_n, 4),
            accuracy=round(self._win_hits / self._win_n, 4),
            expert_weights={k: round(float(v), 4)
                            for k, v in zip(m.EXPERTS, w)},
            max_assoc_count=int(m.mem.Zval.max()),
            max_mem2_count=int(m.mem2.Zval.max()),
            state_bytes=m.state_bytes,
        )
        self.windows.append(rec)
        if log:
            print('[win] seen={seen} bpc={bpc} acc={accuracy} '
                  'top={top} maxcnt={max_assoc_count} '
                  'state={state_bytes}B'.format(
                      top=max(rec['expert_weights'],
                              key=rec['expert_weights'].get), **rec),
                  flush=True)
        self._win_loss = 0.0
        self._win_hits = 0
        self._win_n = 0

    def _weights(self):
        return self.model._weights()

    def summary(self):
        m = self.model
        return dict(
            seen=self.seen,
            bpc=round(self.loss_sum / max(self.seen, 1), 4),
            accuracy=round(self.hits / max(self.seen, 1), 4),
            uniform_bpc=round(math.log(m.V, 2), 4),
            state_bytes=m.state_bytes,
            elapsed_s=round(time.time() - self._t0, 2),
            tok_per_s=round(self.seen / max(time.time() - self._t0, 1e-9), 1),
            readout=m.readout,
            vocab_mode=m.vocab_mode,
            windows=self.windows,
        )

    # ---------- 长流饱和守护 ----------
    def saturation_guard(self, tail=4, eps=0.01):
        """诚实登记「跑得久 ≠ 学得多」：后 tail 窗的 bpc 是否还在改善。

        返回字典，不做任何自动停止/调参，仅作证据。判定口径：
        后 tail 窗 bpc 极差 <= eps 视为平台期；专家权重已单极独占；
        计数是否逼近 uint16 上限。
        """
        ws = self.windows[-tail:] if self.windows else []
        if len(ws) < 2:
            return dict(verdict='insufficient_windows', windows=len(ws))
        bp = [w['bpc'] for w in ws]
        plateau = (max(bp) - min(bp)) <= eps
        tops = [max(w['expert_weights'], key=w['expert_weights'].get)
                for w in ws]
        locked = len(set(tops)) == 1
        sat = any(w['max_assoc_count'] >= 65000 or
                  w['max_mem2_count'] >= 65000 for w in ws)
        return dict(verdict=('plateau' if plateau else 'still_improving'),
                    bpc_tail=bp, bpc_spread=round(max(bp) - min(bp), 4),
                    expert_locked=locked, top_expert=tops[-1],
                    uint16_saturated=sat, windows=len(ws),
                    note='plateau is a ledger fact, not a capability claim')

    # ---------- checkpoint / resume ----------
    def save(self, path):
        """把可变的在线状态存成 npz（不是模型权重 checkpoint）。"""
        m = self.model
        a = {}
        for k, v in m.st.items():
            a['st_' + k] = np.asarray(v)
        a['phi'] = m.phi
        for k in ('acc', 'sacc', 'sleep_n', 'awake_acc', 'slot_acc', 'slot_n'):
            a[k] = getattr(m, k)
        a['_buf2'] = m._buf2
        r = m.ridge
        a['ridge_W'] = r.W
        if m.readout == 'chunk':
            a['ridge_G'] = r.G
            a['ridge_B'] = r.B
            a['ridge_n'] = np.asarray(r.n)
            a['ridge_flushes'] = np.asarray(r.flushes)
        else:
            a['ridge_Pinv'] = r.Pinv
        a['mem_Zval'] = m.mem.Zval
        if m.mem.ncont is not None:
            a['mem_ncont'] = m.mem.ncont
        # 架构第十一轮：窗口式接续计数须随 checkpoint 走，否则 resume 不等价
        if m.mem.ncont_win is not None:
            a['mem_ncont_win'] = m.mem.ncont_win
        z = m.mem2.Zval
        for k in ('col', 'val', 'nxt', 'head', 'n'):
            a['mem2_' + k] = np.asarray(getattr(z, k))
        if m.deep_on:
            a['deep_hist'] = m.deep.hist
            for i, zz in enumerate(m.deep.Z):
                for k in ('col', 'val', 'nxt', 'head', 'n'):
                    a['deep{}_{}'.format(i, k)] = np.asarray(getattr(zz, k))
        scalars = {k: getattr(m, k) for k in _SCALARS}
        scalars.update(loss_sum=self.loss_sum, hits=self.hits, seen=self.seen,
                       win_loss=self._win_loss, win_hits=self._win_hits,
                       win_n=self._win_n)
        a['meta'] = np.asarray(json.dumps(
            dict(scalars=scalars, cfg=self._cfg, windows=self.windows,
                 readout=m.readout, vocab_mode=m.vocab_mode,
                 deep_on=m.deep_on, deep_n_z=len(m.deep.Z) if m.deep_on else 0),
            ensure_ascii=False))
        np.savez_compressed(path, **a)
        return path

    @classmethod
    def load(cls, path, **kw):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d['meta']))
        cfg = meta['cfg']
        # Easy.__init__ 把 kwargs 全并入 cfg（含 V/preset），故从存档 cfg
        # 复原时要剔除这两个构造参数，避免与显式 V=/preset= 重复。
        kw2 = {k: v for k, v in cfg['cfg'].items()
               if k not in ('V', 'preset')}
        kw2.update({k: v for k, v in kw.items()
                    if k not in ('V', 'preset')})
        m = EA.Easy(V=cfg['V'], preset=cfg['preset'], **kw2)
        for k, v in m.st.items():
            m.st[k] = d['st_' + k].copy() if d['st_' + k].ndim else int(d['st_' + k])
        m.phi = d['phi'].copy()
        for k in ('acc', 'sacc', 'sleep_n', 'awake_acc', 'slot_acc', 'slot_n'):
            setattr(m, k, d[k].copy())
        m._buf2 = d['_buf2'].copy()
        r = m.ridge
        r.W = d['ridge_W'].copy()
        if meta['readout'] == 'chunk':
            r.G = d['ridge_G'].copy()
            r.B = d['ridge_B'].copy()
            r.n = int(d['ridge_n'])
            r.flushes = int(d['ridge_flushes'])
        else:
            r.Pinv = d['ridge_Pinv'].copy()
        m.mem.Zval[...] = d['mem_Zval']
        if 'mem_ncont' in d:
            m.mem.ncont = d['mem_ncont'].copy()
        if 'mem_ncont_win' in d and m.mem.ncont_win is not None:
            m.mem.ncont_win[...] = d['mem_ncont_win']
        z = m.mem2.Zval
        for k in ('col', 'val', 'nxt'):
            getattr(z, k)[...] = d['mem2_' + k]
        z.head[...] = d['mem2_head']
        z.n = int(d['mem2_n'])
        if meta['deep_on']:
            m.deep.hist[...] = d['deep_hist']
            for i, zz in enumerate(m.deep.Z):
                for k in ('col', 'val', 'nxt'):
                    getattr(zz, k)[...] = d['deep{}_{}'.format(i, k)]
                zz.head[...] = d['deep{}_head'.format(i)]
                zz.n = int(d['deep{}_n'.format(i)])
        for k in _SCALARS:
            setattr(m, k, meta['scalars'][k])
        r = cls(model=m)
        r._cfg = cfg
        r.loss_sum = meta['scalars']['loss_sum']
        r.hits = meta['scalars']['hits']
        r.seen = meta['scalars']['seen']
        r.windows = meta['windows']
        r._win_loss = meta['scalars']['win_loss']
        r._win_hits = meta['scalars']['win_hits']
        r._win_n = meta['scalars']['win_n']
        r._t0 = time.time()
        return r
