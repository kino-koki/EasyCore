#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""登记依赖的**自动审计**（第二十五轮，feat/sgc-revival 分支开发）。

第二十三轮把 66→69 项模块登记进 ``registry.py``，其中
``external_deps`` / ``compat_required`` / ``runnable`` 是**手写**的。
手写的会漂移：源码改了、import 加了、登记没跟上，清单就失去可信度。

本模块用 AST 从源码重新解析一遍，让登记变成可验证的：

  * 收集每个登记 .py 的 import（区分**顶层**与**函数内惰性**）；
  * 解析 ``sys.path.insert`` 的字符串常量（绝对路径注入 / 会话工作区）；
  * 把每个被导入名分类为 stdlib / 仓库内模块 / 第三方 / **仓库内缺失**；
  * 与 registry 的手写 ``external_deps`` / ``compat_required`` /
    ``runnable`` 对账，报出漂移。

这解释了一个长期只靠口头说明的现象：那 9 个 50M 脚本与会话 harness
不是"路径没配好"，而是 import 了一批**仓库里根本不存在的模块**。
本轮把这句话变成可复现的机器读数。

**只读**：不导入任何被审计模块、不执行代码、不改文件、不产实验数字。

    python -m easycore.dep_audit                # 摘要
    python -m easycore.dep_audit --json         # 机器可读
    python -m easycore.dep_audit --missing      # 只列仓库内缺失模块
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from collections import Counter

from easycore import registry as R

ROOT = R.ROOT
STDLIB = set(sys.stdlib_module_names) | {'__future__'}
THIRD_PARTY = {'numpy', 'np', 'psutil', 'scipy', 'torch'}
PKG_NAMES = {'easycore', 'harness', 'contracts', 'tools', 'evidence'}

__all__ = ['audit_file', 'audit', 'summary', 'missing_modules',
           'checks', 'run']


def audit_file(path):
    """解析单个 py：imports（顶层/惰性）、sys.path 注入、状态。"""
    full = os.path.join(ROOT, path)
    src = open(full, encoding='utf-8').read()
    tree = ast.parse(src, filename=path)
    top, lazy = set(), set()
    injections = []
    path_refs = set()

    # 函数/类体内的 import 视为惰性（顶层导入成功不代表调用成功）
    func_nodes = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for c in ast.walk(n):
                if isinstance(c, (ast.Import, ast.ImportFrom)):
                    func_nodes.add(id(c))

    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            target = lazy if id(n) in func_nodes else top
            for a in n.names:
                target.add(a.name.split('.')[0])
        elif isinstance(n, ast.ImportFrom):
            target = lazy if id(n) in func_nodes else top
            if n.module and n.level == 0:
                target.add(n.module.split('.')[0])
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if (n.func.attr == 'insert'
                    and isinstance(n.func.value, ast.Attribute)
                    and n.func.value.attr == 'path'):
                for a in n.args[1:] if len(n.args) > 1 else []:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        injections.append(a.value)
                    elif isinstance(a, ast.Call):
                        injections.append('<computed: ' +
                                          ast.unparse(a)[:70] + '>')
                    else:
                        injections.append('<expr: ' + ast.unparse(a)[:70] + '>')
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            v = n.value
            if v.startswith('/data/workspace') or v.startswith('/opt/'):
                path_refs.add(v)
    return dict(path=path, n_lines=len(src.splitlines()),
                top_imports=sorted(top), lazy_imports=sorted(lazy),
                path_injections=injections,
                absolute_path_refs=sorted(path_refs),
                has_absolute_path_injection=any(
                    s.startswith('/') for s in injections),
                parse_ok=True)


def _classify(name, in_repo):
    if name in STDLIB or name in PKG_NAMES:
        return 'stdlib_or_pkg'
    if name in in_repo:
        return 'in_repo'
    if name in THIRD_PARTY:
        return 'third_party'
    return 'missing_in_repo'


def audit():
    """全量审计，返回逐文件读数 + 分类汇总 + 与 registry 的对账。"""
    in_repo = {os.path.basename(m['path'])[:-3]
               for m in R.MODULES if m['path'].endswith('.py')}
    files = []
    for m in R.MODULES:
        p = m['path']
        if not p.endswith('.py'):
            continue
        try:
            a = audit_file(p)
        except (SyntaxError, OSError) as exc:
            a = dict(path=p, parse_ok=False,
                     error='{}: {}'.format(type(exc).__name__, exc),
                     top_imports=[], lazy_imports=[], path_injections=[],
                     absolute_path_refs=[])
        a['registry'] = dict(category=m['category'],
                             runnable=m['runnable'],
                             compat_required=m['compat_required'],
                             external_deps=m['external_deps'],
                             scope=m['scope'])
        names = set(a['top_imports']) | set(a['lazy_imports'])
        a['classified'] = {n: _classify(n, in_repo) for n in sorted(names)}
        a['missing'] = sorted(n for n, c in a['classified'].items()
                              if c == 'missing_in_repo')
        a['external_signals'] = dict(
            missing_imports=a['missing'],
            path_injections=[x for x in a['path_injections']
                             if x.startswith('/')],
            absolute_path_refs=a['absolute_path_refs'])
        a['is_external'] = any(
            bool(v) for v in a['external_signals'].values())
        files.append(a)

    cnt = Counter(n for a in files for n in a['missing'])
    injects = sorted({s for a in files for s in a['path_injections']
                      if s.startswith('/')})

    # 与手写登记对账
    drift = []
    by_path = {m['path']: m for m in R.MODULES}
    for a in files:
        r = a['registry']
        reason_any = ('run_psi2' in a['top_imports']
                      or 'run_psi2' in a['lazy_imports'])
        err = by_path[a['path']].get('import_error', '')
        reason_any = reason_any or 'NameError' in err
        if r['compat_required'] and not reason_any:
            drift.append(dict(path=a['path'], kind='compat_without_source_reason'))
        if r['compat_required'] is False and 'run_psi2' in a['top_imports'] \
                and r['scope'] == 'core' and a['path'].startswith('easycore/'):
            drift.append(dict(path=a['path'], kind='top_run_psi2_not_marked'))
        if r['runnable'] is False and not a['is_external'] \
                and not r['external_deps']:
            drift.append(dict(path=a['path'], kind='nonrunnable_without_reason'))
    # external_deps 里写的名字是否能在源码/注入里找到依据
    unverified = []
    for a in files:
        blob = ' '.join(a['top_imports'] + a['lazy_imports']
                        + a['path_injections'] + a['registry']['external_deps'])
        for d in a['registry']['external_deps']:
            key = d.split()[0].split('/')[-1].replace('.py', '')
            if len(key) > 3 and key not in blob:
                unverified.append(dict(path=a['path'], dep=d))
    return dict(title='EasyCore 登记依赖自动审计',
                branch='feat/sgc-revival',
                method='AST-only, read-only; no module execution',
                n_files=len(files),
                in_repo_module_names=len(in_repo),
                files=files,
                missing_module_counts=dict(cnt.most_common()),
                n_missing_names=len(cnt),
                absolute_path_injections=injects,
                registry_drift=drift,
                unverified_deps=unverified)


def missing_modules():
    return audit()['missing_module_counts']


def summary():
    a = audit()
    return dict(n_files=a['n_files'],
                n_in_repo_names=a['in_repo_module_names'],
                n_missing_names=a['n_missing_names'],
                n_absolute_injections=len(a['absolute_path_injections']),
                n_drift=len(a['registry_drift']),
                n_unverified_deps=len(a['unverified_deps']),
                n_files_with_missing=sum(bool(f['missing']) for f in a['files']),
                n_files_with_lazy_imports=sum(
                    bool(f['lazy_imports']) for f in a['files']),
                n_files_with_path_refs=sum(
                    bool(f['absolute_path_refs']) for f in a['files']),
                n_core_lazy_external=len(
                    [f for f in a['files'] if f['registry']['scope'] == 'core'
                     and f['path'].startswith('easycore/')
                     and any(n in ('run_psi2', 'live_test')
                             for n in f['lazy_imports'])]),
                missing_module_counts=a['missing_module_counts'],
                registry_drift_types=sorted({d['kind'] for d in
                                             a['registry_drift']}))


def checks():
    """可运行断言：把审计结果变成守护条件。"""
    a = audit()
    s = summary()
    c = {}
    c['ALL_FILES_PARSE'] = all(f['parse_ok'] for f in a['files'])
    c['NO_REGISTRY_DRIFT'] = not a['registry_drift']
    c['NO_UNVERIFIED_DEPS'] = not a['unverified_deps']
    c['MISSING_NAMES_DETECTED'] = (
        s['n_missing_names'] >= 15
        and 'core_forever14' in a['missing_module_counts']
        and 'core_sgc_lm4' in a['missing_module_counts']
        and 'sgc_superpose' not in a['missing_module_counts'])
    bp = {m['path']: m for m in R.MODULES}
    core_pkg = [f for f in a['files']
                if f['registry']['scope'] == 'core'
                and f['path'].startswith('easycore/')]
    c['COMPAT_MARKED_MATCHES_AST'] = all(
        ('run_psi2' in f['top_imports']
         or 'NameError' in bp[f['path']].get('import_error', ''))
        == f['registry']['compat_required']
        for f in core_pkg)
    # 导入成功 != 调用成功：惰性 import 的外部依赖必须被登记
    lazy_ext = [f for f in core_pkg
                if any(n in ('run_psi2', 'live_test', 'sgc_fft_dual',
                             'sgc_stream_dual', 'sgcv6_verify')
                       for n in f['lazy_imports'])]
    c['CALL_DEPS_REGISTERED'] = (
        len(lazy_ext) >= 2
        and all(bp[f['path']]['call_deps'] for f in lazy_ext))
    c['CALL_DEPS_DISTINCT_FROM_IMPORT'] = all(
        f['registry']['compat_required'] is False
        for f in lazy_ext if f['path'] == 'easycore/sgc_real_cost.py')
    c['BURRIED_SCRIPTS_EXTERNAL'] = all(
        f['is_external'] for f in a['files']
        if f['registry']['category'] == 'buried_executable')
    c['DYNAMIC_EXTERNAL_REFS_DETECTED'] = (
        s['n_files_with_path_refs'] >= 6
        and any(not f['missing'] and f['is_external']
                for f in a['files']))
    c['ABSOLUTE_INJECTIONS_FOUND'] = (
        s['n_absolute_injections'] >= 3
        and any('/data/workspace' in x for x in a['absolute_path_injections']))
    c['LAZY_IMPORT_DISTINGUISHED'] = s['n_files_with_lazy_imports'] >= 4
    return c


def run(verbose=True):
    a = audit()
    s = summary()
    c = checks()
    out = dict(a, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 登记依赖自动审计  {} py / {} 仓库内模块名'.format(
            s['n_files'], s['n_in_repo_names']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  仓库内缺失名 {} 个（top 12）: {}'.format(
            s['n_missing_names'],
            list(a['missing_module_counts'].items())[:12]))
        print('  绝对路径注入 {} 条; 路径常量文件 {} 个; '
              '惰性 import 文件 {} 个'.format(
                  s['n_absolute_injections'],
                  s['n_files_with_path_refs'],
                  s['n_files_with_lazy_imports']))
        print('  登记漂移 {}; 未核实依赖 {}'.format(
            s['n_drift'], s['n_unverified_deps']))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--missing' in sys.argv:
            print('\n仓库内缺失模块（按引用文件数）:')
            for k, v in a['missing_module_counts'].items():
                print('  {:24s} {}'.format(k, v))
    return out


def main():
    ap = argparse.ArgumentParser(description='登记依赖自动审计')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--missing', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
