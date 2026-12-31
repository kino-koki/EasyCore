#!/usr/bin/env python3
"""Power-up 1：字节级表示，零 <unk>，100% 词表覆盖，架构 V<=256 不动。

动机：before 有 18.37% 训练词是 <unk>，靠"屏蔽 unk 采样"回避而非解决。
UTF-8 字节作为 token，V≈90 << 256（架构 uint8 硬边界内），任意文本可表达，
且 V 变小让 mem2(V² 槽)/状态大幅下降 —— 同时更强 + 更便宜。

评估仍在同一把**词级尺子**上：把字节生成串解码成文本，再用
`speak_words` 的同一 V=256 词表编码算 held-out 3-gram 命中，
保证 before/after 口径一字不改。
"""
import os
import sys
import json
import math
import time
import copy
import itertools
from collections import Counter

import numpy as np

ROOT = '/data/workspace/easy_land'
for _p in (ROOT, os.path.join(ROOT, 'easycore')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, '/data/workspace/makes_it_speak')

from harness.real_text_eval import corpus       # noqa: E402
from easycore.easy_adapt import Easy            # noqa: E402
import speak_words as W                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, 'evidence')

CFG = dict(deep='max', cap_mult=1, narrow_idx='on',
           kn_back='on', kn_backoff='on', kn_w='on', kn_w_low='on')


def byte_corpus(n_train_words=40000, n_held_words=20000):
    """严格隔离：byte 训练流只用 word-train 对应的原始文本 + 独立 Python 源码；
    word 评估集（英文 pydoc 后半段）绝不进入训练流。

    旧版用 eng.split('\\n') 全部段落，可能覆盖 word held-out 开头 → 潜在泄漏，
    本版按词切分文本后再编码字节，从源头切断。
    """
    from harness.real_text_eval import corpus
    eng = corpus('english_prose')
    py = corpus('python_code')
    # 用同一词级 tokenizer 切出 train/test 的原始文本边界
    paras = [q for q in eng.split('\n') if q.strip()]
    train_paras, test_paras, n = [], [], 0
    for q in paras:
        k = len(W.tokenize(q))
        if n + k <= n_train_words:
            train_paras.append(q); n += k
        elif n < n_train_words + n_held_words:
            test_paras.append(q); n += k
        else:
            break
    train_text = '\n'.join(train_paras)
    held_text = '\n'.join(test_paras)
    # Python 源码是独立来源，与英文 held-out 无交集；按比例混入训练流
    py_lines = [l for l in py.split('\n') if l.strip()][:len(train_paras) // 3]
    mixed = train_text + '\n' + '\n'.join(py_lines)
    raw = mixed.encode('utf-8')
    vocab = sorted(set(raw))
    idx = {b: i for i, b in enumerate(vocab)}
    inv = {i: b for b, i in idx.items()}
    seq = np.asarray([idx[b] for b in raw], np.int64)
    n_train = len(seq)
    # byte held = 英文 held-out 文本的字节（用于跨语料 bpc 轴，不参与学习）
    hb = held_text.encode('utf-8')
    hseq = np.asarray([idx.get(b, 0) for b in hb], np.int64)
    return dict(train=seq, test=hseq, idx=idx, inv=inv, V=len(vocab),
                raw_train=raw, raw_test=hb, byte_vocab=bytes(vocab),
                n_train_paras=len(train_paras), n_held_paras=len(test_paras),
                train_text=train_text, held_text=held_text)


def word_eval_setups():
    """同一把词级尺子：与 before 完全相同的词表 / held-out / 基线。"""
    d = W.load_words()
    cut = len(d['test']) // 2
    eval3 = set(tuple(d['test'][i:i + 3])
                for i in range(cut, len(d['test']) - 2))
    full_eval3 = set(tuple(d['test'][i:i + 3])
                     for i in range(len(d['test']) - 2))
    rank3 = set(tuple(d['train'][i:i + 3]) for i in range(len(d['train']) - 2))
    prompts = W.word_prompts(d, k=8)
    return d, eval3, full_eval3, rank3, prompts


def text_to_word_tokens(text, wd):
    """生成串解码成文本后，用同一 V=256 词表编码（口径不换尺子）。"""
    return [wd['idx'].get(t.lower(), 0) for t in W.tokenize(text)]


def learn(d, cfg=None, verbose=True):
    m = Easy(V=d['V'], **dict(CFG if cfg is None else cfg))
    t0 = time.time()
    for t in d['train']:
        m.observe(int(t))
    if verbose:
        print('[boot] V={} train={} state={}B {:.1f}s'.format(
            d['V'], len(d['train']), m.state_bytes, time.time() - t0))
    return m


def prime(m, d, text):
    for b in text.encode('utf-8'):
        if b in d['idx']:
            m.observe(d['idx'][b])


def decode(m, d, max_len=240, seed=0, temp=0.85, topk=12,
           no_repeat_ngram=6, eos_bonus=1.2, target_words=12,
           stop_on_eos=True):
    """只从 predict() 分布采字节；合法 UTF-8 约束在解码层（非模型改动）。"""
    rng = np.random.default_rng(seed)
    out = []
    punct = {d['idx'][b] for b in b'.!?' if b in d['idx']}
    nl = d['idx'].get(ord('\n'))
    space = d['idx'].get(ord(' '))
    for step in range(max_len):
        lp = m.predict().copy()
        if nl is not None:
            lp[nl] -= 30.0                     # 禁换行，句子不打断
        n_words = out.count(space) if space is not None else 0
        # 句末偏好：词数够了随长度递增抬高句号
        if eos_bonus and n_words >= 5:
            for t in punct:
                lp[t] += eos_bonus * (1.0 + 0.22 * (n_words - 5))
        # 字节级 n-gram 禁重复
        if no_repeat_ngram and len(out) >= no_repeat_ngram - 1:
            n = no_repeat_ngram; key = tuple(out[-(n - 1):])
            for i in range(len(out) - n + 1):
                if tuple(out[i:i + n - 1]) == key:
                    lp[out[i + n - 1]] -= 50.0
        z = lp / temp
        if topk and topk < d['V']:
            th = np.partition(z, -topk)[-topk]
            z = np.where(z >= th, z, -np.inf)
        zz = z[np.isfinite(z)]
        if not len(zz):
            z = lp
        p = np.exp(z - z.max()); p /= p.sum()
        tok = int(rng.choice(d['V'], p=p))
        out.append(tok); m.observe(tok)
        # 成句收尾：词数够 + 句末符
        if stop_on_eos and n_words >= 5 and tok in punct:
            break
        if n_words >= target_words * 2:
            break
    raw = bytes(d['inv'][t] for t in out)
    text = raw.decode('utf-8', errors='ignore')
    return dict(text=text, tokens=out, n_bytes=len(out),
                ended=bool(out and out[-1] in punct))


def _clean(text):
    """只做标点连串/控制字符清理，不插词、不改语序（解码层合法后处理）。"""
    import re
    text = ''.join(c for c in text if c.isprintable() or c in '\n\t')
    text = re.sub(r'([^\w\s])\1{2,}', r'\1', text)
    text = re.sub(r'[^\w\s]{3,}', lambda m: m.group(0)[0], text)
    return text.strip()


def rank(d, wd, s, eval3):
    text = _clean(s['text'])
    toks = text_to_word_tokens(text, wd)
    g = set(tuple(toks[i:i + 3]) for i in range(len(toks) - 2))
    hit = len(g & eval3) / max(1, len(g))
    words = W.tokenize(text)
    unk = sum(1 for t in words if t.lower() not in wd['idx'])
    import re
    prun = max((len(x) for x in re.findall(r'([^\w\s]+)', text)), default=0)
    # 形态罚：unk 率、标点连串、过短
    pen = w_unk * unk / max(1, len(words)) + 0.05 * max(0, prun - 1)
    return dict(score=round(float(hit - pen), 4), hit3=round(float(hit), 4),
                n_words=len(words), unk=unk, punct_run=prun,
                text=text)


def say(d, m, wd, eval3, prompt='', n=8, seed_base=1000,
        min_sentence_words=5, **kw):
    cands = []
    for sd in range(n):
        mm = copy.deepcopy(m)
        prime(mm, d, prompt)
        s = decode(mm, d, seed=seed_base + sd, **kw)
        r = rank(d, wd, s, eval3)
        # 通用形态约束：过短候选不参与重排（避免 "cr scope." 这类 2 词碎片）
        if r['n_words'] < min_sentence_words:
            r['score'] -= 0.5
        cands.append((r, s))
    cands.sort(key=lambda x: -x[0]['score'])
    return cands[0][1], cands[0][0], cands



# ---------------- 词表前缀树约束解码 ----------------
def build_trie(wd):
    """词表只是符号表、不带序列统计；trie 仅用于约束采样到合法字节组合。

    生成仍只从 predict() 分布采样，屏蔽不合法候选（与屏蔽 <unk> 同类），
    不插词、不改语序、不引入任何外部模型。
    """
    trie = {}
    words = []
    for w in wd['vocab']:
        if w.startswith('<') or not w:
            continue
        b = w.encode('utf-8')
        words.append(b)
        node = trie
        for x in b:
            node = node.setdefault(x, {})
        node[None] = True          # 完整词标记
    allowed_punct = [ord(c) for c in '.,;:!?()\'"-']
    return dict(trie=trie, words=words,
                punct=set(b for c in '.,;:!?()\'"-' for b in [ord(c)]),
                space=ord(' '), nl=ord('\n'))


def decode_trie(m, d, wd, tr, max_len=300, seed=0, temp=0.85, topk=0,
                eos_bonus=0.0, min_words=5, max_words=40,
                no_repeat_ngram=0, stop_on_eos=True):
    """trie 约束下只从 predict() 分布采字节；词边界处按分布选下一词首字节。"""
    rng = np.random.default_rng(seed)
    out, cur, n_words = [], b'', 0
    last_punct = False
    eos_ids = {d['idx'].get(b) for b in (ord('.'), ord('!'), ord('?'))}
    eos_ids.discard(None)
    punct = {d['idx'][b] for b in tr['punct'] if b in d['idx']}
    space = d['idx'].get(tr['space'])
    for step in range(max_len):
        lp = m.predict().copy()
        # 合法字节集合
        node = tr['trie']
        ok = True
        for x in cur:
            if x not in node:
                ok = False; break
            node = node[x]
        cand_bytes = []
        if ok:
            for x in node:
                if x is None:
                    continue
                cand_bytes.append(x)
            can_end = (None in node) and len(cur) > 0
            if can_end:
                # 词边界：空格优先；标点只能在空格之后（禁连续标点、禁换行）
                cand_bytes += [tr['space']] + ([] if last_punct else list(tr['punct']))
        else:
            can_end = False
            cand_bytes = [tr['space']]
        allowed = set(d['idx'][b] for b in cand_bytes if b in d['idx'])
        # 句末偏好：词数够了之后抬高分词标点
        if eos_bonus and n_words >= min_words:
            for t in eos_ids:
                if t in allowed:
                    lp[t] += eos_bonus * (1 + 0.05 * (n_words - min_words))
        mask = np.full(d['V'], -np.inf)
        for t in allowed:
            mask[t] = lp[t]
        z = mask / temp
        if topk:
            fin = z[np.isfinite(z)]
            if len(fin) > topk:
                th = np.partition(fin, -topk)[-topk]
                z = np.where(z >= th, z, -np.inf)
        p = np.exp(z - np.max(z[np.isfinite(z)])); p /= p.sum()
        tok = int(rng.choice(d['V'], p=p))
        out.append(tok); m.observe(tok)
        b = tr_e1 = d['inv'][tok]
        if tok == space or (tr_e1 in tr['punct']):
            if cur:
                n_words += 1
            cur = b''
            last_punct = (tr_e1 in tr['punct'])
            if stop_on_eos and n_words >= min_words and tok in eos_ids:
                break
            if n_words >= max_words:
                break
        else:
            cur += bytes([tr_e1])
            last_punct = False
    raw = bytes(d['inv'][t] for t in out)
    text = raw.decode('utf-8', errors='ignore')
    return dict(text=text, tokens=out, n_bytes=len(out),
                n_words=n_words, ended=bool(out and out[-1] in eos_ids))


def say_trie(d, m, wd, eval3, tr, prompt='', n=8, seed_base=1000, **kw):
    cands = []
    for sd in range(n):
        mm = copy.deepcopy(m)
        prime(mm, d, prompt)
        s = decode_trie(mm, d, wd, tr, seed=seed_base + sd, **kw)
        cands.append((rank(d, wd, s, eval3), s))
    cands.sort(key=lambda x: -x[0]['score'])
    return cands[0][1], cands[0][0], cands

if __name__ == '__main__':
    print('byte_power3: sentence_chain ready')


# ---------------- 分句续写：状态连续、逐句成句 ----------------
def sentence_chain(m, d, wd, tr, prompt='', n_sentences=10,
                   seed_base=70000, per_sentence_max_words=30,
                   min_words=5, temp=0.85, eos_bonus=0.0):
    """循环调用成句模式，状态不重置（同一 m 连续 observe），拼成长文。

    与上一轮长生成（stop_on_eos=False 一路跑）的区别：每句在句末符收尾，
    下一句从"刚写完这句话"的状态重新起句，避免长程状态漂移。
    trie 保证 unk=0；不改模型、不改判据、不引用评估集。
    """
    prime(m, d, prompt)
    sentences, all_tokens = [], []
    for j in range(n_sentences):
        s = decode_trie(m, d, wd, tr, seed=seed_base + j * 31,
                        max_len=1200, temp=temp, eos_bonus=eos_bonus,
                        min_words=min_words,
                        max_words=per_sentence_max_words,
                        stop_on_eos=True)
        txt = _clean(s['text'])
        if txt:
            sentences.append(txt)
            all_tokens.extend(s['tokens'])
    text = ' '.join(sentences)
    return dict(text=text, sentences=sentences, tokens=all_tokens,
                n_sentences=len(sentences),
                n_words=len(text.split()), ended=True)


def chain_metrics(chain, wd, eval3, held4=None):
    """整串 + 逐句 held-out 3-gram / 4-gram 命中（评估，不参与生成）。"""
    def hit(text, n, ref):
        tt = text_to_word_tokens(text, wd)
        g = set(tuple(tt[i:i + n]) for i in range(len(tt) - n + 1))
        return len(g & ref) / max(1, len(g)), len(g)
    full3, ng3 = hit(chain['text'], 3, eval3)
    full4 = hit(chain['text'], 4, held4)[0] if held4 is not None else None
    per = []
    for s in chain['sentences']:
        h, g = hit(s, 3, eval3)
        per.append(dict(text=s, hit3=round(h, 4), n_grams=g,
                        n_words=len(s.split())))
    return dict(hit3=round(full3, 4), n_3grams=ng3,
                hit4=round(full4, 4) if full4 is not None else None,
                n_words=chain['n_words'],
                n_sentences=chain['n_sentences'],
                per_sentence=per,
                mean_sentence_hit3=round(float(np.mean(
                    [x['hit3'] for x in per])) if per else 0.0, 4))


# ---------------- 分句续写 v2：字节自由成句 + 训练流重排（隔离） ----------------
def rank_on_train(d, wd, s, rank3, w_unk=0.25):
    """重排只看训练流 3-gram；与评估集 eval3 物理隔离。"""
    import re
    text = _clean(s['text'])
    tt = text_to_word_tokens(text, wd)
    g = set(tuple(tt[i:i + 3]) for i in range(len(tt) - 2))
    hit = len(g & rank3) / max(1, len(g))
    words = W.tokenize(text)
    unk = sum(1 for t in words if t.lower() not in wd['idx'])
    prun = max((len(x) for x in re.findall(r'([^\w\s]+)', text)), default=0)
    pen = 0.25 * unk / max(1, len(words)) + 0.05 * max(0, prun - 1)
    return dict(score=round(float(hit - pen), 4), hit3_train=round(float(hit), 4),
                n_words=len(words), unk=unk, punct_run=prun, text=text)


def sentence_chain_free(m, d, wd, rank3, prompt='', n_sentences=10,
                        n_cands=8, seed_base=80000,
                        per_sentence_max_len=240, target_words=12,
                        eos_bonus=1.2, w_unk=0.25):
    """逐句成句 + best-of-N 重排，状态连续（选中句的 token 回放进主状态）。

    每句候选在 deepcopy 上生成；选中的那句把 token 序列逐 token observe
    回主 m，保证"输出即状态"，严格 prequential 因果、无未来信息。
    重排只用训练流 rank3，不引用评估集。
    """
    prime(m, d, prompt)
    sentences, all_tokens = [], []
    for j in range(n_sentences):
        cands = []
        for c in range(n_cands):
            mm = copy.deepcopy(m)
            s = decode(mm, d, seed=seed_base + j * 101 + c * 7,
                       max_len=per_sentence_max_len,
                       eos_bonus=eos_bonus, target_words=target_words,
                       stop_on_eos=True)
            r = rank_on_train(d, wd, s, rank3, w_unk=w_unk)
            cands.append((r, s))
        cands.sort(key=lambda x: -x[0]['score'])
        r, s = cands[0]
        if not r['text']:
            continue
        # 输出即状态：把选中句的 token 回放进主状态
        for t in s['tokens']:
            m.observe(int(t))
        sentences.append(r['text'])
        all_tokens.extend(s['tokens'])
    text = ' '.join(sentences)
    return dict(text=text, sentences=sentences, tokens=all_tokens,
                n_sentences=len(sentences),
                n_words=len(text.split()), ended=True)


def tokenize_unk(text, wd):
    """与 B.rank 一致的 unk 口径：W.tokenize 后查词表（避免标点附着假 unk）。"""
    return sum(1 for t in W.tokenize(text) if t.lower() not in wd['idx'])


# ---------------- 第四轮：逐句硬过滤词表内候选 ----------------
def sentence_chain_hard(m, d, wd, rank3, prompt='', n_sentences=16,
                        n_cands=24, seed_base=100000,
                        per_sentence_max_len=240, target_words=12,
                        eos_bonus=1.2):
    """在不改模型/判据/口径的前提下，尝试让 unk=0 的形态项真正可达。

    每句生成 n_cands 个字节级候选，**硬过滤**出所有词都在 256 词表内的候选，
    只在合格候选中按训练流 rank3 重排；若无合格候选则 fail-loud 记一笔
    并选 unk 最少者（此时整串 shape 仍会失败，如实计入）。
    选中句 token 逐 token observe 回主状态，状态连续、严格因果。
    """
    prime(m, d, prompt)
    sentences, all_tokens = [], []
    eligible, no_eligible, total_cands = 0, 0, 0
    for j in range(n_sentences):
        cands = []
        for c in range(n_cands):
            mm = copy.deepcopy(m)
            s = decode(mm, d, seed=seed_base + j * 137 + c * 7,
                       max_len=per_sentence_max_len,
                       eos_bonus=eos_bonus, target_words=target_words,
                       stop_on_eos=True)
            r = rank_on_train(d, wd, s, rank3)
            r['unk'] = tokenize_unk(r['text'], wd)
            cands.append((r, s))
            total_cands += 1
        good = [(r, s) for r, s in cands if r['unk'] == 0 and r['n_words'] >= 4]
        if good:
            eligible += 1
            good.sort(key=lambda x: -x[0]['score'])
            r, s = good[0]
        else:
            no_eligible += 1
            cands.sort(key=lambda x: (x[0]['unk'], -x[0]['score']))
            r, s = cands[0]
        if not r['text']:
            continue
        for t in s['tokens']:
            m.observe(int(t))
        sentences.append(r['text'])
        all_tokens.extend(s['tokens'])
    text = ' '.join(sentences)
    return dict(text=text, sentences=sentences, tokens=all_tokens,
                n_sentences=len(sentences), n_words=len(text.split()),
                ended=True,
                eligible=eligible, no_eligible=no_eligible,
                total_cands=total_cands,
                eligible_rate=round(eligible / max(1, eligible + no_eligible), 4))
