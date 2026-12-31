#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""契约判定口径索引（第二十四轮，feat/sgc-revival 分支开发）。

补上上一轮审计发现的缺口：**16 个预注册契约在 README + docs/INDEX 中
引用数为 0**。它们是历轮实验前立下的可证伪判据，是判断"赢/平/输"
的法定来源，却比 docs/ 里的结果报告更难被找到。

本模块只读 ``contracts/*.md``，把它们解析成可查询的结构化索引：

    python -m easycore.contract_index                 # 摘要 + 清单
    python -m easycore.contract_index --json          # 机器可读
    python -m easycore.contract_index --find CI95     # 关键词检索
    python -m easycore.contract_index --axis bpc      # 判定轴检索

不做判定、不重算实验、不改任何契约文件。
"""
from __future__ import annotations

import argparse
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTRACT_DIR = os.path.join(ROOT, 'contracts')

# 判定口径关键词：从契约文本中抽取"什么算达成"的可证伪要素
CRITERIA = (
    'CI95', 'bootstrap', '配对', '6 seeds', '6-seed', 'ALL=', 'ALL=True',
    'ALL_PASS', 'gradcheck', 'Holm', 'Bonferroni', '安慰剂', '负控',
    '状态', 'O(1)', '参数', 'state_bytes', '不显著', '显著赢',
    '预注册', '判据', '预注册判据', '不放宽', '如实',
)
# 判定轴（契约里成对出现的行为/资源轴）
AXES = (
    'bpc_mix', 'bpc_pure_full', 'bpc', 'em_main', 'em_gen',
    'em_noprior', 'em_leak', 'nll_main', 'params',
    'state_bytes', 'wall_mean', 'collapsed', '检索 EM',
    '去先验 EM', '查询 nll', '纯 bpc', 'bpc 混',
)

__all__ = ['CONTRACT_DIR', 'CRITERIA', 'AXES', 'index', 'find',
           'by_axis', 'summary', 'parse_contract']


def _title(text, path):
    """契约标题：优先 Markdown 一级标题，其次 docstring 首行。"""
    # CONTRACT.md 以 python docstring 开头，其首行才是契约名
    m = re.search(r'^\"\"\"(.+)$', text, re.M)
    if m:
        return m.group(1).strip()
    m = re.search(r'^#\s+(.+)$', text, re.M)
    if m:
        return m.group(1).strip()
    return os.path.basename(path)


def parse_contract(path):
    """解析单个契约，返回结构化条目。"""
    text = open(path, encoding='utf-8').read()
    name = os.path.basename(path)
    lines = text.splitlines()
    # 轮次 / 日期（契约抬头常见 "第X轮" / "2026-12-12"）
    rounds = sorted(set(re.findall(r'第\s*([0-9]+|[一二三四五六七八九十]+)\s*轮', text)))
    dates = sorted(set(re.findall(r'20\d\d-\d\d-\d\d', text)))
    crit = [c for c in CRITERIA if c in text]
    axes = [a for a in AXES if a in text]
    # 显式判据条目：P1.. / Ω1, Ω2 / G1.. / A. / B.
    labelled = sorted(set(re.findall(
        r'(?m)^\s*(?:[-*]\s*)?([POGZ][0-9]+|Ω[0-9]+|Ψ[0-9]*|A\.|B\.)\s*[:：]?',
        text)))
    verdict = []
    for pat in (r'ALL\s*=\s*True', r'ALL\s*=\s*False', r'ALL_ANY\s*=\s*True',
                r'FULL_WIN', r'达成', r'未达成', r'如实判失败', r'不放宽'):
        if re.search(pat, text):
            verdict.append(pat.replace('\\s*', ' '))
    return dict(path='contracts/' + name,
                name=name,
                title=_title(text, path),
                n_lines=len(lines),
                n_bytes=os.path.getsize(path),
                rounds=rounds,
                dates=dates,
                criteria=crit,
                axes=axes,
                labels=labelled,
                verdict_markers=verdict,
                quote=' '.join(lines[0].strip()[:100].split())
                if lines else '')


def index():
    """返回全部 16 个契约的索引列表（按文件名排序）。"""
    out = []
    for f in sorted(os.listdir(CONTRACT_DIR)):
        if f.endswith('.md'):
            out.append(parse_contract(os.path.join(CONTRACT_DIR, f)))
    return out


def find(keyword):
    """按关键词检索契约（标题/路径/判据/轴/抬头行，大小写不敏感）。"""
    k = keyword.lower()
    return [e for e in index()
            if k in e['name'].lower() or k in e['title'].lower()
            or any(k in c.lower() for c in e['criteria'] + e['axes'])
            or k in e['quote'].lower()]


def by_axis(axis):
    """返回显式提到某个判定轴的契约。"""
    k = axis.lower()
    return [e for e in index() if any(k in a.lower() for a in e['axes'])]


def summary():
    """汇总统计，用于审计与断言。"""
    ix = index()
    return dict(n_contracts=len(ix),
                n_contract_files=len(ix),
                n_with_criteria=sum(bool(e['criteria']) for e in ix),
                n_with_axes=sum(bool(e['axes']) for e in ix),
                n_with_verdict_marker=sum(bool(e['verdict_markers']) for e in ix),
                n_total_lines=sum(e['n_lines'] for e in ix),
                n_total_bytes=sum(e['n_bytes'] for e in ix),
                criteria_coverage={c: sum(c in e['criteria'] for e in ix)
                                   for c in CRITERIA},
                axes_coverage={a: sum(a in e['axes'] for e in ix)
                               for a in AXES},
                all_names=[e['name'] for e in ix])


def main():
    ap = argparse.ArgumentParser(description='契约判定口径索引')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--find', default=None, help='关键词检索')
    ap.add_argument('--axis', default=None, help='判定轴检索')
    a = ap.parse_args()
    if a.find:
        out = find(a.find)
        print('find "{}" -> {} contracts'.format(a.find, len(out)))
        for e in out:
            print('  {:28s} {}'.format(e['name'], e['title'][:70]))
        return 0
    if a.axis:
        out = by_axis(a.axis)
        print('axis "{}" -> {} contracts'.format(a.axis, len(out)))
        for e in out:
            print('  {:28s} axes={}'.format(e['name'], e['axes']))
        return 0
    s = summary()
    if a.json:
        print(json.dumps(dict(summary=s, contracts=index()),
                         indent=1, ensure_ascii=False))
        return 0
    print('EasyCore 契约判定口径索引  {} 份 / {} 行 / {} B'.format(
        s['n_contracts'], s['n_total_lines'], s['n_total_bytes']))
    for e in index():
        print('  {:26s} {:5d}行  {:2d}判据 {:2d}轴  {}'.format(
            e['name'], e['n_lines'], len(e['criteria']), len(e['axes']),
            e['title'][:60]))
    print('  判据覆盖: CI95={} bootstrap={} gradcheck={} 负控={}'.format(
        s['criteria_coverage']['CI95'],
        s['criteria_coverage']['bootstrap'],
        s['criteria_coverage']['gradcheck'],
        s['criteria_coverage']['负控']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
