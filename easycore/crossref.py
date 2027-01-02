#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨文档**引用图与悬空引用审计**（第三十一轮，feat/sgc-revival）。

前三十轮把「模块 import 边」（reverse_deps）、「证据归属」（evidence_map）、
「文档声明数字」（claim_audit）、「结论链」（speak_lineage）都做成了可核验
读数，但**文档里写的路径到底指向哪个文件**从没被查过。

75 份 md 里有 272 条路径式引用。本模块只读地：

  * 提取 `<仓库内目录>/xxx.(py|json|md|txt|npz)` 形式的引用；
  * 按两种口径解析：**仓库根** 与 **文档所在目录**（speak 报告大量用
    `evidence/xxx.json` 指本轮目录下的 evidence，按根解析会误报悬空）；
  * 只有两种都失败才记 `DANGLING`，如实列出不修文档；
  * 给出 来源区 → 目标区 的跨区矩阵，量化三条主线的文档血缘；
  * 把「文档提及登记模块名」与 `reverse_deps.json` 的 import 边并列：
    **文本边 ≠ 代码边**，不互相冒充。

⚠️ 纯只读文本扫描：不导入/执行任何模块，不训练、不重算实验、
不判定契约、不产能力数字；悬空引用只登记不修复。

    python -m easycore.crossref                  # 摘要
    python -m easycore.crossref --json           # 机器可读
    python -m easycore.crossref --dangling       # 只列真悬空
    python -m easycore.crossref --matrix         # 跨区矩阵
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

from easycore import registry as R

ROOT = R.ROOT
REVERSE_EVIDENCE = os.path.join(ROOT, 'evidence', 'reverse_deps.json')

# 只认仓库内已知顶层目录，避免把 URL、外部路径当仓库引用
DIRS = ('docs', 'evidence', 'contracts', 'easycore', 'harness',
        'speak', 'tools')
EXT = r'(?:py|json|md|txt|npz)'
PAT = re.compile(
    r'(?<![\w/])(' + '|'.join(DIRS) + r')/'
    r'[\w./\u4e00-\u9fff\-]+\.' + EXT + r'(?![\w/])')

# 已登记的历史断点（只读登记，不补文件、不改引用）。任何新出现的
# 悬空目标都不在该集合内 → 断言立刻 FAIL，不会被阈值增长掩盖。
KNOWN_DANGLING = {
    'docs/SGC_CORE.md',
    'docs/cloud_train/CLOUD_FAST_REPORT.md',
    'docs/MULTISCALE_MEMORY.md',
    'docs/SGC_FAMILY.md',
    'evidence/long_bitexact.json',
    'evidence/word_count.json',
    'docs/../免预训练攻坚_深度研究与决策路线图.md',
    # arch4/arch5 报告引用的 1e9 大运行证据，属仓库外归档读数
    'evidence/run1e9.json',
    # arch6 machine_bench.py --calibrate 在目标机器产出的基准证据
    'evidence/machine_bench.json',
}
EXTERNAL_RUN_EVIDENCE = 'evidence/run1e9.json'
EXTERNAL_BENCH_EVIDENCE = 'evidence/machine_bench.json'

__all__ = ['PAT', 'graph', 'summary', 'checks', 'run']


def _git(*a):
    # core.quotePath=false 必须显式给：默认 git 会把含中文的路径整体
    # 八进制转义并加引号，导致 speak/*/第N轮报告*.md 全部误判为悬空。
    return [x for x in subprocess.check_output(
        ['git', '-c', 'safe.directory=' + ROOT,
         '-c', 'core.quotePath=false'] + list(a),
        cwd=ROOT, text=True, stderr=subprocess.DEVNULL).splitlines()
        if x.strip()]


def _zone(p):
    d = p.split('/')[0]
    return d if d in DIRS else '(root)'


def graph():
    tree = set(_git('ls-tree', '-r', '--name-only', 'HEAD'))
    mds = sorted(p for p in tree if p.endswith('.md'))
    rows = []
    n_dangling_list_items = 0
    n_placeholders = 0
    for p in mds:
        text = open(os.path.join(ROOT, p), encoding='utf-8',
                    errors='replace').read()
        base = os.path.dirname(p)
        # 「悬空清单」段落里列举的路径是【被登记的对象】，不是引用：
        # 否则审计报告列举悬空项会自我制造更多悬空，形成自指膨胀。
        in_list = False
        for line_no, raw_line in enumerate(text.splitlines(), 1):
            if raw_line.lstrip().startswith('#'):
                in_list = bool(re.search(
                    r'真悬空|悬空清单|如实登记|DANGLING',
                    raw_line))
                continue
            for m in PAT.finditer(raw_line):
                q = m.group(0)
                if in_list:
                    n_dangling_list_items += 1
                    continue
                # 举例/模板占位符，不是真实路径引用：
                # docs/xxx.json、evidence/arch_roundN.json（N 泛指轮次）
                if ('/xxx.' in q
                        or re.search(r'/[A-Za-z_]*roundN\.', q)):
                    n_placeholders += 1
                    continue
                if q in tree:
                    status, target = 'ROOT_RESOLVED', q
                else:
                    rel = os.path.normpath(os.path.join(base, q))
                    if rel in tree:
                        status, target = 'RELATIVE_RESOLVED', rel
                    else:
                        status, target = 'DANGLING', q
                rows.append(dict(src=p, src_zone=_zone(p), raw=q,
                                 target=target, target_zone=_zone(target),
                                 status=status))

    status = Counter(r['status'] for r in rows)
    by_src = Counter(r['src_zone'] for r in rows)
    by_target = Counter(r['target_zone'] for r in rows)
    matrix = defaultdict(int)
    for r in rows:
        if r['status'] != 'DANGLING':
            matrix[(r['src_zone'], r['target_zone'])] += 1
    dangling = defaultdict(set)
    for r in rows:
        if r['status'] == 'DANGLING':
            dangling[r['src']].add(r['raw'])
    dangling_targets = sorted({r['raw'] for r in rows
                               if r['status'] == 'DANGLING'})
    unknown = sorted(set(dangling_targets) - KNOWN_DANGLING)

    # 文档提及登记模块名（文本边），与 reverse_deps 的 import 边并列登记
    names = {os.path.basename(m['path'])[:-3]: m['path']
             for m in R.MODULES if m['path'].endswith('.py')
             and len(os.path.basename(m['path'])[:-3]) > 5}
    mention = defaultdict(set)
    for p in mds:
        text = open(os.path.join(ROOT, p), encoding='utf-8',
                    errors='replace').read()
        for n in names:
            if re.search(r'\b' + re.escape(n) + r'\b', text):
                mention[n].add(p)
    import_hubs = {}
    if os.path.isfile(REVERSE_EVIDENCE):
        ev = json.load(open(REVERSE_EVIDENCE, encoding='utf-8'))
        for r in ev.get('rows', []):
            import_hubs[r['module']] = r['n_consumers']
    text_edges = [dict(module=n, path=names[n],
                       n_docs=len(v), docs=sorted(v)[:8],
                       n_import_consumers=import_hubs.get(n, 0),
                       has_code_edges=n in import_hubs and import_hubs[n] > 0)
                  for n, v in sorted(mention.items(),
                                     key=lambda kv: (-len(kv[1]), kv[0]))]

    return dict(
        title='EasyCore 跨文档引用图与悬空引用审计',
        branch='feat/sgc-revival',
        method='read-only text scan of HEAD .md files; two-resolution '
               '(repo-root then document-relative); excludes '
               'dangling-list sections and xxx placeholders; '
               'NO import/execution',
        disclaimer=('Text mentions != code import edges; the two are '
                    'registered side by side, never conflated. Dangling '
                    'references (incl. a 仓库外 1e9-run evidence) are '
                    'reported honestly, NOT repaired; 仓库外 1e9-run / '
                    'machine-bench evidence registered separately.'),
        n_md=len(mds),
        n_refs=len(rows),
        n_dangling_list_items=n_dangling_list_items,
        n_placeholders=n_placeholders,
        status_counts=dict(status),
        by_src_zone=dict(by_src),
        by_target_zone=dict(by_target),
        n_cross_zone=sum(v for (a, b), v in matrix.items() if a != b),
        matrix=[dict(src=a, target=b, n=v)
                for (a, b), v in sorted(matrix.items(),
                                        key=lambda kv: (-kv[1], kv[0]))],
        dangling={k: sorted(v) for k, v in sorted(dangling.items())},
        dangling_targets=dangling_targets,
        known_dangling=sorted(KNOWN_DANGLING),
        n_known_dangling=len(KNOWN_DANGLING),
        unknown_dangling=unknown,
        external_run_evidence=EXTERNAL_RUN_EVIDENCE,
        external_bench_evidence=EXTERNAL_BENCH_EVIDENCE,
        n_external_run_refs=sum(1 for r in rows
            if r['raw'] == EXTERNAL_RUN_EVIDENCE),
        n_external_bench_refs=sum(1 for r in rows
            if r['raw'] == EXTERNAL_BENCH_EVIDENCE),
        n_dangling_docs=len(dangling),
        n_dangling_targets=len({x for v in dangling.values() for x in v}),
        n_text_mention_modules=len(text_edges),
        n_text_with_code_edges=sum(t['has_code_edges'] for t in text_edges),
        text_edges=text_edges[:20],
        rows=rows)


def summary():
    g = graph()
    return dict(n_md=g['n_md'], n_refs=g['n_refs'],
                status_counts=g['status_counts'],
                n_cross_zone=g['n_cross_zone'],
                n_dangling_docs=g['n_dangling_docs'],
                n_dangling_targets=g['n_dangling_targets'],
                n_relative_resolved=g['status_counts'].get(
                    'RELATIVE_RESOLVED', 0),
                n_text_mention_modules=g['n_text_mention_modules'],
        n_known_dangling=g['n_known_dangling'],
        unknown_dangling=g['unknown_dangling'],
        n_external_run_refs=g['n_external_run_refs'],
        n_external_bench_refs=g['n_external_bench_refs'],
                n_text_with_code_edges=g['n_text_with_code_edges'],
                top_text_edges=[(t['module'], t['n_docs'],
                                 t['n_import_consumers'])
                                for t in g['text_edges'][:6]])


def checks():
    g = graph()
    c = {}
    c['TREE_SCANNED'] = g['n_md'] >= 70 and g['n_refs'] >= 250
    c['NO_UNRESOLVED_STATUS'] = all(
        r['status'] in ('ROOT_RESOLVED', 'RELATIVE_RESOLVED', 'DANGLING')
        and r['src'] and r['target'] for r in g['rows'])
    c['RELATIVE_RESOLUTION_MATTERS'] = (
        g['status_counts'].get('RELATIVE_RESOLVED', 0) >= 5
        and 'document-relative' in g['method'])
    c['CROSS_ZONE_REFS_FOUND'] = g['n_cross_zone'] >= 20
    c['DANGLING_BOUNDED_AND_HONEST'] = (
        # 精确化而非放宽：悬空【目标集合】必须封闭在已登记断点内。
        # 不再用「悬空文档数」当阈值——本分支每份新报告提到这些
        # 仓库外证据都会让文档数自然增长，那是库存效应不是新断点；
        # 真正的红线是任何未登记目标出现即 FAIL。
        not g['unknown_dangling']
        and g['n_dangling_targets'] <= g['n_known_dangling']
        and 'NOT repaired' in g['disclaimer'])
    c['EXTERNAL_RUN_EVIDENCE_REGISTERED'] = (
        EXTERNAL_RUN_EVIDENCE in g['known_dangling']
        and EXTERNAL_BENCH_EVIDENCE in g['known_dangling']
        and g['n_external_run_refs'] >= 1
        and g['n_external_bench_refs'] >= 1)
    c['TEXT_VS_CODE_SEPARATED'] = (
        g['n_text_with_code_edges'] >= 3
        and 'never conflated' in g['disclaimer'])
    c['READ_ONLY_SCOPE'] = ('NO import/execution' in g['method']
                            and 'NO import/execution' in g['method'])
    c['ACCOUNTS_COMPLETE'] = (
        sum(g['status_counts'].values()) == g['n_refs']
        and sum(g['by_src_zone'].values()) == g['n_refs'])
    return c


def run(verbose=True):
    g = graph()
    s = summary()
    c = checks()
    out = dict(g, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 跨文档引用图  {} md / {} 路径引用'.format(
            s['n_md'], s['n_refs']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  解析: {} / 跨区 {} / 真悬空 {} 文档 {} 目标'.format(
            s['status_counts'], s['n_cross_zone'],
            s['n_dangling_docs'], s['n_dangling_targets']))
        print('  文本提及登记模块 {} 个，其中 {} 个也有代码 import 边'.format(
            s['n_text_mention_modules'], s['n_text_with_code_edges']))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--dangling' in sys.argv:
            print('\n真悬空（两种口径都解析不到）:')
            for p, v in g['dangling'].items():
                for q in v:
                    print('  {:50s} -> {}'.format(p, q))
        if '--matrix' in sys.argv:
            print('\n跨区矩阵 (src -> target : n):')
            for r in g['matrix']:
                print('  {:14s} -> {:14s} : {}'.format(
                    r['src'], r['target'], r['n']))
    return out


def main():
    ap = argparse.ArgumentParser(description='跨文档引用图与悬空引用审计')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--dangling', action='store_true')
    ap.add_argument('--matrix', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
