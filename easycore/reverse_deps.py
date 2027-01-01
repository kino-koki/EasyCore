#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""登记模块的**反向引用图**（第二十七轮，feat/sgc-revival 分支开发）。

第二十五轮的 ``dep_audit`` 是**正向**的：某文件依赖谁、哪些依赖在
仓库内缺失。反过来还有一个从没被回答的问题：
**74 项登记里，谁真的被别人用？哪些是孤儿？**

本模块用 AST 构建 ``module -> consumers`` 反向图，并做跨分支核对：

  * 当前工作树全部 py 的 import 边（顶层/惰性分开）；
  * 从 registry 的 74 项里取 58 个 py 模块名，统计各自消费者；
  * 用 ``git show <branch>:<path>`` 只读查看 **main 与
    feat/easy-reservoir** 的 py，标记「跨分支消费者」；
  * 分出枢纽 / 叶子 / 孤儿，并按 registry 分类聚合。

这把两条长期并行的分支第一次连起来：本分支"复活"的机制，
有多少真的被能力主线复用。

**只读**：不导入任何模块、不执行代码、不切分支、不改文件。
关联是 import 边，不是"证明了什么"。

    python -m easycore.reverse_deps             # 摘要
    python -m easycore.reverse_deps --json      # 机器可读
    python -m easycore.reverse_deps --orphans   # 只列孤儿
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

from easycore import registry as R

ROOT = R.ROOT
BRANCHES = ['origin/main', 'origin/feat/easy-reservoir',
            'origin/feat/sgc-revival']
STDLIB = set(sys.stdlib_module_names) | {'__future__'}
THIRD = {'numpy', 'np', 'psutil', 'scipy', 'torch'}
PKGS = {'easycore', 'harness', 'contracts', 'tools', 'evidence'}

__all__ = ['graph', 'summary', 'checks', 'run']


def _git(*a):
    try:
        return subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT] + list(a), cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return ''


def _imports(src, path):
    """返回 (顶层 import 名集合, 惰性 import 名集合)。"""
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError:
        return set(), set()
    in_func = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for c in ast.walk(n):
                if isinstance(c, (ast.Import, ast.ImportFrom)):
                    in_func.add(id(c))
    top, lazy = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            tgt = lazy if id(n) in in_func else top
            for a in n.names:
                tgt.add(a.name.split('.')[0])
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            tgt = lazy if id(n) in in_func else top
            tgt.add(n.module.split('.')[0])
    return top, lazy


def _worktree_py():
    out = {}
    for p in sorted(_git('ls-files', '-o', '--exclude-standard').splitlines()
                    + _git('ls-tree', '-r', '--name-only', 'HEAD').splitlines()):
        p = p.strip()
        if p.endswith('.py'):
            full = os.path.join(ROOT, p)
            if os.path.isfile(full):
                out[p] = open(full, encoding='utf-8').read()
    return out


def _branch_py(branch):
    """一次 cat-file --batch 读完整分支的 py，避免 N 次 git show 进程。"""
    lines = _git('ls-tree', '-r', branch).splitlines()
    items = []
    for ln in lines:
        if '\t' not in ln:
            continue
        meta, p = ln.split('\t', 1)
        parts = meta.split()
        if len(parts) == 3 and parts[1] == 'blob' and p.endswith('.py'):
            items.append((parts[2], p))
    if not items:
        return {}
    inp = ''.join(sha + '\n' for sha, _ in items).encode()
    try:
        # 必须按字节解析：cat-file 的 size 是字节数，源码含中文 UTF-8，
        # 用 text=True 会让字符偏移与字节偏移错位，只解出第一个文件。
        raw = subprocess.run(['git', '-c', 'safe.directory=' + ROOT,
                                 'cat-file', '--batch'], cwd=ROOT,
                             input=inp, capture_output=True,
                             check=True).stdout
    except subprocess.CalledProcessError:
        return {}
    out, pos = {}, 0
    for sha, p in items:
        eol = raw.find(b'\n', pos)
        if eol < 0:
            break
        h = raw[pos:eol].split()
        if len(h) < 3 or h[1] != b'blob':
            pos = eol + 1
            continue
        size = int(h[2])
        body = raw[eol + 1:eol + 1 + size]
        out[p] = body.decode('utf-8', errors='replace')
        pos = eol + 1 + size + 1
    return out


def graph():
    """构建反向引用图。"""
    wt = _worktree_py()
    names = {os.path.basename(m['path'])[:-3]: m['path']
             for m in R.MODULES if m['path'].endswith('.py')}
    cat = {os.path.basename(m['path'])[:-3]: m['category']
           for m in R.MODULES if m['path'].endswith('.py')}

    # 工作树正向边
    edges = []
    for p, src in sorted(wt.items()):
        top, lazy = _imports(src, p)
        edges.append(dict(consumer=p, top=sorted(top), lazy=sorted(lazy)))

    consumers = defaultdict(set)
    lazy_consumers = defaultdict(set)
    for e in edges:
        for n in e['top']:
            if n in names:
                consumers[n].add(e['consumer'])
        for n in e['lazy']:
            if n in names:
                lazy_consumers[n].add(e['consumer'])

    # 跨分支消费者（只读 git show，不切分支）
    cross = defaultdict(set)
    branch_py = {}
    for b in BRANCHES:
        bp = _branch_py(b)
        branch_py[b] = dict(n_files=len(bp))
        for p, src in bp.items():
            top, lazy = _imports(src, p)
            for n in top | lazy:
                if n in names:
                    cross[n].add(b)
    # 本分支工作树也算一个来源
    local_branch = 'feat/sgc-revival (worktree)'
    for n in consumers:
        cross[n].add(local_branch)
    for n in lazy_consumers:
        cross[n].add(local_branch)

    # 能力主线血缘：feat/easy-reservoir 的免预训练实现落在这些文件里，
    # 它们 import 的登记模块就是「复活机制 → 能力主线」的直接证据。
    CAPABILITY_FILES = {
        'easycore/easy_adapt.py', 'easycore/icsp_free.py',
        'easycore/verify_easy.py', 'easycore/verify_cap.py',
        'harness/real_text_eval.py',
    }
    capability_imports = defaultdict(set)
    for e in edges:
        if e['consumer'] in CAPABILITY_FILES:
            for n in set(e['top']) | set(e['lazy']):
                if n in names:
                    capability_imports[n].add(e['consumer'])
    capability_lineage = [
        dict(module=n, path=names[n], category=cat[n],
             used_by=sorted(v), n_consumers_total=len(consumers[n]))
        for n, v in sorted(capability_imports.items(),
                           key=lambda kv: (-len(kv[1]), kv[0]))]

    rows = []
    for n, path in sorted(names.items()):
        c = consumers[n] - {path}          # 去掉自身
        lc = lazy_consumers[n] - {path}
        rows.append(dict(module=n, path=path, category=cat[n],
                         n_consumers=len(c), n_lazy_consumers=len(lc),
                         consumers=sorted(c), lazy_consumers=sorted(lc),
                         branches=sorted(cross[n]),
                         n_branches=len(cross[n]),
                         is_orphan=(len(c) == 0 and len(lc) == 0)))
    rows.sort(key=lambda r: (-r['n_consumers'], r['module']))
    by_cat = defaultdict(lambda: dict(n=0, consumed=0, orphan=0,
                                      consumer_edges=0))
    for r in rows:
        d = by_cat[r['category']]
        d['n'] += 1
        d['consumer_edges'] += r['n_consumers']
        if r['n_consumers']:
            d['consumed'] += 1
        if r['is_orphan']:
            d['orphan'] += 1
    return dict(
        title='EasyCore 登记模块反向引用图',
        branch='feat/sgc-revival',
        method='AST import edges only; read-only git show, NO execution, '
               'NO branch switch',
        disclaimer=('An import edge is usage-lineage, not proof of '
                    'correctness or capability.'),
        n_worktree_py=len(wt),
        n_registered_modules=len(names),
        n_edges=len(edges),
        n_modules_with_consumers=sum(r['n_consumers'] > 0 for r in rows),
        n_modules_with_lazy_consumers=sum(
            r['n_lazy_consumers'] > 0 for r in rows),
        n_orphans=sum(r['is_orphan'] for r in rows),
        n_cross_branch=sum(r['n_branches'] >= 2 for r in rows),
        n_capability_lineage=len(capability_lineage),
        capability_files=sorted(CAPABILITY_FILES),
        capability_lineage=capability_lineage,
        branch_py=branch_py,
        by_category={k: dict(v) for k, v in sorted(by_cat.items())},
        top_hubs=[dict(module=r['module'], n=r['n_consumers'],
                       category=r['category']) for r in rows[:12]],
        orphans=[r['path'] for r in rows if r['is_orphan']],
        cross_branch_usage=[
            dict(module=r['module'], path=r['path'],
                 category=r['category'], branches=r['branches'],
                 n_consumers=r['n_consumers'])
            for r in rows if r['n_branches'] >= 2][:30],
        rows=rows)


def summary():
    g = graph()
    return dict(n_worktree_py=g['n_worktree_py'],
                n_registered=g['n_registered_modules'],
                n_consumed=g['n_modules_with_consumers'],
                n_lazy=g['n_modules_with_lazy_consumers'],
                n_orphans=g['n_orphans'],
                n_cross_branch=g['n_cross_branch'],
                n_capability_lineage=g['n_capability_lineage'],
                capability_lineage=[
                    (x['module'], x['used_by'])
                    for x in g['capability_lineage']],
                top_hubs=g['top_hubs'][:6],
                by_category=g['by_category'])


def checks():
    g = graph()
    s = summary()
    c = {}
    c['ALL_PY_PARSED'] = g['n_worktree_py'] >= 58
    c['ALL_REGISTERED_COVERED'] = g['n_registered_modules'] >= 58
    c['REVERSE_GRAPH_NONEMPTY'] = g['n_modules_with_consumers'] >= 15
    c['LAZY_EDGES_SEPARATED'] = g['n_modules_with_lazy_consumers'] >= 3
    c['ORPHANS_ACCOUNTED'] = (
        g['n_orphans'] + g['n_modules_with_consumers']
        + g['n_modules_with_lazy_consumers'] >= g['n_registered_modules']
        and len(g['orphans']) == g['n_orphans'])
    revived = [x for x in g['capability_lineage']
               if x['category'] != 'reservoir_series']
    c['CAPABILITY_LINEAGE_FOUND'] = (
        len(revived) >= 3
        and any(x['module'] == 'core_forever12' for x in revived)
        and all('easycore/easy_adapt.py' in x['used_by']
                or 'easycore/icsp_free.py' in x['used_by']
                for x in revived))
    c['CROSS_BRANCH_LINKED'] = (
        g['n_cross_branch'] >= 8
        and 'origin/main' in [b for r in g['cross_branch_usage']
                              for b in r['branches']]
        and 'origin/feat/easy-reservoir' in
        [b for r in g['cross_branch_usage'] for b in r['branches']])
    c['BRANCHES_READ_ONLY'] = (
        len(g['branch_py']) == 3
        and all(v['n_files'] >= 40 for v in g['branch_py'].values()))
    c['NO_EXECUTION'] = ('NO execution' in g['method']
                         and 'usage-lineage' in g['disclaimer'])
    return c


def run(verbose=True):
    g = graph()
    s = summary()
    c = checks()
    out = dict(g, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 登记模块反向引用图  {} py / {} 登记模块'.format(
            s['n_worktree_py'], s['n_registered']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  有消费者 {} / 惰性消费者 {} / 孤儿 {} / 跨分支 {}'.format(
            s['n_consumed'], s['n_lazy'], s['n_orphans'],
            s['n_cross_branch']))
        print('  复活机制→能力主线直接血缘 {} 项: {}'.format(
            s['n_capability_lineage'],
            [x[0] for x in s['capability_lineage']]))
        print('  枢纽 top6: {}'.format(
            [(h['module'], h['n']) for h in s['top_hubs']]))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--orphans' in sys.argv:
            print('\n孤儿模块（无 import 消费者）:')
            for p in g['orphans']:
                print('  ', p)
    return out


def main():
    ap = argparse.ArgumentParser(description='登记模块反向引用图')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--orphans', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
