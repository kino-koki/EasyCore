#!/usr/bin/env python3
"""第二十三轮：numpy 手写梯度的最小词级神经语言模型 + 训练流内部验证选 epoch。

这是用户显式拍板「放宽红线做真训练」后的最小实现。
V=256、上下文 2、d=32、h=64、Adam、mini-batch CE，参数约 29k。

    python train23.py
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, '/data/workspace/power_up22', '/data/workspace/power_up21',
           '/data/workspace/power_up20', '/data/workspace/power_up19',
           '/data/workspace/power_up18', '/data/workspace/power_up17',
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

import power_judge2 as PJ       # noqa: E402

EVID = os.path.join(HERE, 'evidence')
D, H, LR, BATCH, V = 32, 64, 0.01, 256, 256
EPOCHS = 12
SEED = 20270101


class TinyLM:
    """h=tanh(concat(E[a],E[b])@W1+b1); z=h@W2+b2; p=softmax(z)."""

    def __init__(self, V=256, d=D, h=H, seed=SEED):
        rng = np.random.default_rng(seed)
        s = 0.08
        self.V, self.d, self.h = V, d, h
        self.E = rng.normal(0, s, (V, d)).astype(np.float64)
        self.W1 = rng.normal(0, s, (2 * d, h)).astype(np.float64)
        self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, s, (h, V)).astype(np.float64)
        self.b2 = np.zeros(V)
        self.params = ['E', 'W1', 'b1', 'W2', 'b2']
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def state_bytes(self):
        return int(sum(getattr(self, k).nbytes for k in self.params))

    def fwd(self, a, b):
        """a,b: (B,) int -> (z, cache)"""
        x = np.concatenate([self.E[a], self.E[b]], axis=1)   # (B,2d)
        u = x @ self.W1 + self.b1
        h = np.tanh(u)
        z = h @ self.W2 + self.b2
        return z, dict(a=a, b=b, x=x, u=u, h=h)

    def softmax(self, z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def loss_grad(self, a, b, c):
        z, ca = self.fwd(a, b)
        p = self.softmax(z)
        B = len(c)
        nll = -np.log(np.maximum(p[np.arange(B), c], 1e-12)).mean()
        gz = p.copy()
        gz[np.arange(B), c] -= 1.
        gz /= B
        gW2 = ca['h'].T @ gz
        gb2 = gz.sum(0)
        gh = gz @ self.W2.T
        gu = gh * (1 - ca['h'] ** 2)
        gW1 = ca['x'].T @ gu
        gb1 = gu.sum(0)
        gx = gu @ self.W1.T
        gE = np.zeros_like(self.E)
        np.add.at(gE, ca['a'], gx[:, :self.d])
        np.add.at(gE, ca['b'], gx[:, self.d:])
        G = dict(E=gE, W1=gW1, b1=gb1, W2=gW2, b2=gb2)
        return float(nll), G

    def step(self, a, b, c, clip=5.0):
        _, G = self.loss_grad(a, b, c)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            g = np.clip(G[k], -clip, clip)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            setattr(self, k, getattr(self, k)
                    - LR * mh / (np.sqrt(vh) + eps))

    def score(self, a, b, c=None):
        """log softmax(z)[c]；c=None 返回整行 logp。"""
        z, _ = self.fwd(np.asarray([a], int), np.asarray([b], int))
        z = z[0] - z[0].max()
        lp = z - np.log(np.exp(z).sum())
        return float(lp[c]) if c is not None else lp

    def score_batch(self, triples):
        a = np.array([t[0] for t in triples], int)
        b = np.array([t[1] for t in triples], int)
        c = np.array([t[2] for t in triples], int)
        out = np.empty(len(triples))
        for i in range(0, len(triples), 512):
            s = slice(i, min(i + 512, len(triples)))
            z, _ = self.fwd(a[s], b[s])
            z = z - z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            out[s] = lp[np.arange(len(lp)), c[s]]
        return out


def triples(seq):
    return (np.array(seq[:-2], int),
            np.array(seq[1:-1], int),
            np.array(seq[2:], int))


def main():
    wd, eval3, held4, rank3, bl, ps = PJ.eval_setup()
    seq = list(map(int, wd['train']))
    n = int(len(seq) * .8)
    fit, hold = seq[:n], seq[n:]
    a, b, c = triples(fit)
    ha, hb, hc = triples(hold)
    fit3 = set(zip(a.tolist(), b.tolist(), c.tolist()))
    # 内部 held-out 只看**未见三元组**（与 select21 同口径）
    mask = np.array([g not in fit3 for g in
                     zip(ha.tolist(), hb.tolist(), hc.tolist())])
    ha, hb, hc = ha[mask], hb[mask], hc[mask]
    print('[train] fit={} internal_novel_hold={} V={} params≈{}B'.format(
        len(a), len(ha), V, 0), flush=True)

    rng = np.random.default_rng(SEED)
    M = TinyLM()
    print('[model] params_bytes={} (float64)'.format(M.state_bytes()),
          flush=True)
    rows = []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        te = time.time()
        idx = rng.permutation(len(a))
        for s in range(0, len(idx), BATCH):
            j = idx[s:s + BATCH]
            M.step(a[j], b[j], c[j])
        # 训练流内部验证（评估集未参与）
        ilp = M.score_batch(list(zip(ha.tolist(), hb.tolist(),
                                    hc.tolist())))
        fl = float(ilp.mean())
        rows.append(dict(epoch=ep, internal_mean_logp=round(fl, 6),
                         epoch_wall_s=round(time.time() - te, 2),
                         cumulative_wall_s=round(time.time() - t0, 2)))
        print('  ep{:02d} internal mean logP(novel hold)={:.6f} '
              '({:.1f}s)'.format(ep, fl, time.time() - te), flush=True)
    best = max(rows, key=lambda x: x['internal_mean_logp'])
    print('[epoch selected by TRAIN-STREAM INTERNAL validation]',
          best['epoch'], flush=True)

    # 用选定 epoch 重新训练到该点，保存权重（可复现）
    M2 = TinyLM()
    rng2 = np.random.default_rng(SEED)
    for ep in range(best['epoch']):
        idx = rng2.permutation(len(a))
        for s in range(0, len(idx), BATCH):
            j = idx[s:s + BATCH]
            M2.step(a[j], b[j], c[j])
    np.savez(os.path.join(EVID, 'weights23.npz'),
             **{k: getattr(M2, k) for k in M2.params})
    out = dict(mode='train23', arch=dict(V=V, d=D, h=H, lr=LR,
                                        batch=BATCH, epochs_grid=EPOCHS),
               params_bytes=M2.state_bytes(), epoch_selected=best['epoch'],
               selection='训练流前80%拟合 / 后20%内部未见三元组 mean logP；'
                         '评估集未参与（与 select18/select21 同准则）',
               epochs=rows, total_train_s=round(time.time() - t0, 2),
               note='numpy 手写前向/反向/Adam；无外部框架；'
                    '这是用户拍板放宽「梯度训练/多epoch自监督」红线后的'
                    '最小形态预训练；免预训练定位自此作废但只在本轮对照内')
    json.dump(out, open(os.path.join(EVID, 'select23.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    print('[saved] select23.json + weights23.npz')
    return out


if __name__ == '__main__':
    main()
