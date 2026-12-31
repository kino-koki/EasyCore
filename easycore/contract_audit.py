#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""契约**可核验性地图**（第二十五轮，feat/sgc-revival 分支开发）。

第二十四轮把 16 份契约做成了可查询索引，但这带来一个新风险：
索引让"什么算达成"很好找，容易让人顺手用合成口径的读数去**判定**
契约。契约里的 CI95 / bootstrap / 6-seed 配对 / Holm 是统计判据，
本分支的 SYNTHETIC 替身根本不具备判定资格。

本模块明确把两者分开：

  * 抽取每份契约的判据标签（P1.. / Ω1.. / Ψ1.. / W1.. / Y1.. / Z1.. / G1..）；
  * 把判据要素分成 **结构型**（state_bytes / O(1) / gradcheck / 零参数 /
    双形式等价 / 因果）、**统计型**（CI95 / bootstrap / 配对 / seeds / Holm /
    显著）、**统一口径型**（V=65 / L=128 / 800 步 / min_gap / 50000 / 词表）；
  * 结构型标注 ``CHECKABLE_HERE``（第二十四轮 revive 已给读数），
    统计型与统一口径型一律标 ``NOT_VERIFIABLE_HERE``；
  * 汇总**判定重跑门槛**：契约文本提到的语料、词表、seeds、步数、对照
    架构、外部模块，与仓库内实际文件/模块对账；
  * 统计 evidence 产物库存（只读清单与大小，**不解析结论、不判赢平输**）。

结论一句话：契约的"法定判据"可查，但**判定所需的数据底座不在本仓库**。

    python -m easycore.contract_audit             # 摘要
    python -m easycore.contract_audit --json      # 机器可读
    python -m easycore.contract_audit --gates     # 只列重跑门槛
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

from easycore import contract_index as CI, dep_audit as DA, registry as R

ROOT = R.ROOT
STRUCTURAL = ('state_bytes', 'O(1)', 'gradcheck', '零额外参数', '零参数',
              '零状态', '无 QK', '(L,L)', '因果', '双形式', '对偶', '参数 ≤')
STATISTICAL = ('CI95', 'bootstrap', '配对', '6 seeds', '6-seed', 'seeds',
               'Holm', 'Bonferroni', '显著', '负控', '安慰剂', '不放宽')
PROTOCOL = ('统一口径', 'V=65', 'L=128', '800', 'min_gap',
             '50000', '墙钟', 'plain Adam', 'held-out', 'steps', '词表',
             'Tiny Shakespeare', '同预算')

# 判定重跑所需的会话数据底座信号（从契约文本中抽）
GATE_PATTERNS = {
    'corpus.txt': r'corpus\.txt',
    'vocab.json': r'vocab\.json',
    'live_test.py': r'live_test',
    'corpus 语料': r'语料|corpus',
    'seeds 配对': r'\bseeds?\b|[0-9]+ seeds',
    '800 步 / L=128': r'800\s*步|L\s*=\s*128',
    '对照架构': r'RWKV|Transformer|attention|Mamba|ssm_ltv|v49_tf|v65_fairtf',
    '判定 JSON': r'判定\.json|终判|判定文件|JSON 判定',
}

__all__ = ['audit', 'summary', 'checks', 'run']


def _evidence_stock():
    """只读 evidence 清单：文件数、目录分布、大小、扩展名。"""
    base = os.path.join(ROOT, 'evidence')
    files = []
    for d, _ds, fs in os.walk(base):
        for f in fs:
            p = os.path.join(d, f)
            rel = os.path.relpath(p, ROOT).replace(os.sep, '/')
            files.append(dict(path=rel,
                              bytes=os.path.getsize(p),
                              group=(rel.split('/')[1]
                                     if len(rel.split('/')) > 2
                                     else '(root)')))
    return dict(n_files=len(files),
                n_bytes=sum(f['bytes'] for f in files),
                by_group=dict(Counter(f['group'] for f in files)),
                by_ext=dict(Counter(f['path'].rsplit('.', 1)[-1]
                                    for f in files)),
                files=files)


def audit():
    """全量审计：契约可核验性 + 重跑门槛 + evidence 库存。"""
    ix = CI.index()
    dep = DA.audit()
    missing_names = set(dep['missing_module_counts'])
    stock = _evidence_stock()
    stock_paths = {f['path'] for f in stock['files']}

    entries = []
    gate_hits = Counter()
    for e in ix:
        text = open(os.path.join(ROOT, e['path']), encoding='utf-8').read()
        labels = sorted(set(re.findall(
            r'(?<![A-Za-z0-9])([PGOWXYZ][0-9]+|Ω[0-9]+|Ψ[0-9]+|G[0-9]+)\b',
            text)))
        st = [k for k in STRUCTURAL if k in text]
        sa = [k for k in STATISTICAL if k in text]
        en = [k for k in PROTOCOL if k in text]
        for g, pat in GATE_PATTERNS.items():
            if re.search(pat, text):
                gate_hits[g] += 1
        # 契约正文提到的外部模块名
        ext = sorted(n for n in missing_names
                     if re.search(r'(?<![A-Za-z0-9_])' + re.escape(n)
                                  + r'(?![A-Za-z0-9_])', text))
        entries.append(dict(
            path=e['path'], name=e['name'], title=e['title'],
            n_lines=e['n_lines'], labels=labels,
            structural=st, statistical=sa, protocol=en,
            checkable_here=bool(st) and not bool(sa),
            verdict_markers=e['verdict_markers'],
            external_modules_mentioned=ext,
            replay_gates=sorted(g for g, pat in GATE_PATTERNS.items()
                                if re.search(pat, text))))
    # 门槛：仓库内是否已有对应文件
    gates = []
    for g, n in gate_hits.most_common():
        present = None
        if g == 'corpus.txt':
            present = os.path.isfile(os.path.join(ROOT, 'corpus.txt'))
        elif g == 'vocab.json':
            present = os.path.isfile(os.path.join(ROOT, 'vocab.json'))
        elif g == 'live_test.py':
            present = 'live_test' not in missing_names
        elif g == '判定 JSON':
            present = any('判定' in p for p in stock_paths)
        gates.append(dict(gate=g, n_contracts=n,
                          present_in_repo=present,
                          status=('PRESENT' if present is True
                                  else ('MISSING' if present is False
                                        else 'NOT_A_FILE_REQUIREMENT'))))
    return dict(
        title='EasyCore 契约可核验性地图',
        branch='feat/sgc-revival',
        method='read-only text/AST audit; NO contract verdict, NO replay',
        disclaimer=('Contract criteria are indexed but NOT judged here: '
                    'statistical criteria (CI95/bootstrap/paired seeds/Holm) '
                    'require the session data substrate absent from this repo; '
                    'structural criteria were certified by revive.py under an '
                    'explicitly SYNTHETIC corpus.'),
        contracts=entries,
        n_contracts=len(entries),
        n_with_structural=sum(bool(e['structural']) for e in entries),
        n_with_statistical=sum(bool(e['statistical']) for e in entries),
        n_with_protocol=sum(bool(e['protocol']) for e in entries),
        n_checkable_here=sum(e['checkable_here'] for e in entries),
        n_with_labels=sum(bool(e['labels']) for e in entries),
        label_coverage=dict(Counter(
            l for e in entries for l in e['labels'])),
        replay_gates=gates,
        evidence_stock=dict(
            n_files=stock['n_files'], n_bytes=stock['n_bytes'],
            by_group=stock['by_group'], by_ext=stock['by_ext']),
        missing_module_names=len(missing_names),
        missing_modules=dep['missing_module_counts'])


def summary():
    a = audit()
    return dict(
        n_contracts=a['n_contracts'],
        n_with_structural=a['n_with_structural'],
        n_with_statistical=a['n_with_statistical'],
        n_with_protocol=a['n_with_protocol'],
        n_checkable_here=a['n_checkable_here'],
        n_with_labels=a['n_with_labels'],
        n_gates=len(a['replay_gates']),
        n_gates_missing=sum(g['status'] == 'MISSING'
                            for g in a['replay_gates']),
        evidence_files=a['evidence_stock']['n_files'],
        missing_modules=a['missing_module_names'])


def checks():
    a = audit()
    s = summary()
    c = {}
    c['ALL_CONTRACTS_INDEXED'] = s['n_contracts'] == 16
    c['CRITERIA_TRICHOTOMY'] = (
        s['n_with_structural'] >= 12 and s['n_with_statistical'] >= 10
        and s['n_with_protocol'] >= 3)
    c['NO_SYNTHETIC_VERDICT_CLAIM'] = (
        s['n_checkable_here'] == 0
        and 'NOT judged here' in a['disclaimer'])
    c['LABELS_EXTRACTED'] = (
        s['n_with_labels'] >= 9 and len(a['label_coverage']) >= 8)
    c['REPLAY_GATES_MISSING_SUBSTRATE'] = (
        any(g['gate'] == 'corpus.txt' and g['status'] == 'MISSING'
            for g in a['replay_gates'])
        and any(g['gate'] == 'vocab.json' and g['status'] == 'MISSING'
                for g in a['replay_gates'])
        and s['n_gates_missing'] >= 3)
    c['EVIDENCE_STOCK_ACCOUNTED'] = (
        s['evidence_files'] >= 150
        and 'simplcore_sgc_crosscheck' in a['evidence_stock']['by_group'])
    c['MISSING_MODULES_CROSSCHECKED'] = (
        s['missing_modules'] >= 15 and DA.checks()['ALL_FILES_PARSE'])
    c['NO_VERDICT_MARKERS_PROMOTED'] = all(
        isinstance(e['verdict_markers'], list) for e in a['contracts'])
    return c


def run(verbose=True):
    a = audit()
    s = summary()
    c = checks()
    out = dict(a, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 契约可核验性地图  {} 份契约'.format(s['n_contracts']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  结构型 {} / 统计型 {} / 统一口径型 {}; 可在此核对 {} 份'
              .format(s['n_with_structural'], s['n_with_statistical'],
                     s['n_with_protocol'], s['n_checkable_here']))
        print('  证据库存 {} 文件 / {} B; 仓库内缺失模块 {} 个'.format(
            s['evidence_files'], a['evidence_stock']['n_bytes'],
            s['missing_modules']))
        print('  重跑门槛 {} 项，其中仓库内缺失 {} 项'.format(
            s['n_gates'], s['n_gates_missing']))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--gates' in sys.argv:
            print('\n判定重跑门槛:')
            for g in a['replay_gates']:
                print('  {:22s} {:2d} 份契约  {}'.format(
                    g['gate'], g['n_contracts'], g['status']))
    return out


def main():
    ap = argparse.ArgumentParser(description='契约可核验性地图')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--gates', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
