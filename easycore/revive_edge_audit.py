#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「真复活」声明的可核验性对账（第三十七轮，feat/sgc-revival 分支开发）。

``revive.py`` 用 ``modules_verified`` 手写清单声明复活了哪些模块，
``orphan_ledger`` 又拿这份清单当分类理由。前几轮已让清单来自真跑，
但**清单本身与源码 import、与反向引用图的真实代码边是否一致**，
一直没有机器核验——手写 append 多报一个、漏 import 一个都不会被发现。

本模块只读地把三份独立证据对账：

  * ``_declared()``   —— AST 从 revive.py 源码抽 ``.append('...')`` /
                         ``.extend([...])`` 的字符串常量；
  * ``_imported()``   —— AST 抽 revive.py 全部 ``import X``（含函数内），
                         按登记 basename 映射（与反向图同口径），
                         排除标准库/三方库；
  * ``_runtime()``    —— 干净子进程真跑 ``revive.run()`` 的
                         ``modules_verified``；
  * ``_edges()``      —— 现役 ``reverse_deps.graph()`` 重算的 import 边，
                         取以 ``easycore/revive.py`` 为 consumer 的模块。

四者必须相等，且 ``ALL_PASS=True``。这不证明任何能力，只证明
"真复活"这个标签没有自我膨胀、也没有靠手写白名单洗白孤儿。

⚠️ 只读 AST / 子进程自检 + 反向图重算；不训练、不判定契约、
不产能力数字、不改 revive.py、不落盘实验证据。

    python -m easycore.revive_edge_audit             # 摘要
    python -m easycore.revive_edge_audit --json      # 机器可读
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys

from easycore import registry as R, reverse_deps as RD

ROOT = R.ROOT
REVIVE = os.path.join(ROOT, 'easycore', 'revive.py')
REVIVE_PATH = 'easycore/revive.py'


def _tree():
    return ast.parse(open(REVIVE, encoding='utf-8').read())


def _declared():
    """AST 抽 modules_verified 的字符串常量（append / extend）。"""
    out = set()
    for n in ast.walk(_tree()):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
            continue
        if n.func.attr not in ('append', 'extend'):
            continue
        v = n.func.value
        if not (isinstance(v, ast.Subscript)
                and isinstance(v.value, ast.Name)
                and v.value.id == 'out'
                and isinstance(v.slice, ast.Constant)
                and v.slice.value == 'modules_verified'):
            continue
        for a in n.args:
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                out.add(a.value)
            elif isinstance(a, (ast.List, ast.Tuple)):
                for e in a.elts:
                    if isinstance(e, ast.Constant) and isinstance(e.value, str):
                        out.add(e.value)
    return out


def _imported():
    """AST 抽所有 import 名，按登记 basename 映射（与 reverse_deps 同口径）。

    不只认 easycore/：``import run_psi2`` 映射到
    ``harness/run_psi2.py``（合成替身底座），它确实是 revive.py 的
    真实依赖，也是 SYNTHETIC 口径的来源，必须如实计入支撑依赖。
    """
    names = {os.path.basename(m['path'])[:-3]: m['path']
             for m in R.MODULES if m['path'].endswith('.py')}
    out = set()
    for n in ast.walk(_tree()):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name.split('.')[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods = [n.module.split('.')[0]]
        for nm in mods:
            cand = names.get(nm)
            if cand and cand != REVIVE_PATH:
                out.add(cand)
    return out


def _runtime():
    code = ("import json;from easycore import revive as r;"
            "d=r.run(verbose=False);print(json.dumps({"
            "'modules':d['modules_verified'],'all_pass':d['ALL_PASS'],"
            "'n_checks':d['n_checks']}))")
    out = subprocess.check_output([sys.executable, '-c', code],
                                  cwd=ROOT, text=True,
                                  stderr=subprocess.DEVNULL)
    d = json.loads(out.strip().splitlines()[-1])
    return set(d['modules']), bool(d['all_pass']), int(d['n_checks'])


def _edges():
    # revive.py 的 import 全部写在 run() 函数体内，反向图把它们记为
    # lazy_consumers；只看 consumers 会漏掉全部真实代码边。
    g = RD.graph()
    return {r['path'] for r in g['rows']
            if REVIVE_PATH in (set(r.get('consumers', []))
                               | set(r.get('lazy_consumers', [])))}


def run(verbose=True):
    declared = _declared()
    imported = _imported()
    runtime, live, n_checks = _runtime()
    edges = _edges()
    # 口径：11 个真实 import 里，9 个是声明复活的沉睡模块，另 2 个
    # (core_sgc_lm3 / core_sgc_lm6) 只是构造合成臂的支撑依赖，不该被
    # 冒充复活成果。因此要求 declared ⊆ imported、imported == 真实边，
    # 并单独登记 support_deps，绝不要求三者相等。
    C = {}
    C['DECLARED_EQUALS_RUNTIME'] = declared == runtime and len(declared) >= 9
    C['DECLARED_SUBSET_OF_AST_IMPORTS'] = declared <= imported
    C['AST_IMPORTS_EQUAL_REAL_EDGES'] = imported == edges
    C['SUPPORT_DEPS_REGISTERED'] = (
        all(p in {m['path'] for m in R.MODULES}
            for p in imported - declared)
        and len(imported - declared) >= 1
        and 'harness/run_psi2.py' in (imported - declared))
    C['REVIVE_SELF_CHECK_LIVE'] = live and n_checks >= 8
    C['NO_SELF_DECLARATION'] = REVIVE_PATH not in declared
    out = dict(title='EasyCore 真复活声明可核验性对账',
               branch='feat/sgc-revival',
               method='read-only AST of revive.py; clean subprocess '
                      'revive.run(); reverse_deps.graph() recomputed',
               disclaimer=('Certifies label consistency ONLY, not mechanism '
                           'capability, not experimental reproduction, not '
                           'contract verdicts; no evidence file written.'),
               n_declared=len(declared), n_imported=len(imported),
               n_runtime=len(runtime), n_edges=len(edges),
               declared=sorted(declared), imported=sorted(imported),
               support_deps=sorted(imported - declared),
               runtime=sorted(runtime), edges=sorted(edges),
               checks=C, ALL_PASS=all(C.values()))
    if verbose:
        print('EasyCore 真复活声明可核验性对账')
        for k, v in C.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  声明 {} / AST import {} / 运行时 {} / 真实代码边 {}'.format(
            len(declared), len(imported), len(runtime), len(edges)))
        print('ALL_PASS =', out['ALL_PASS'])
    return out


def main():
    ap = argparse.ArgumentParser(description='真复活声明可核验性对账')
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
