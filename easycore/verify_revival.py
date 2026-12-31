#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""feat/sgc-revival 分支开发的统一验收（第二十四轮）。

    python -m easycore.verify_revival            # 摘要
    python -m easycore.verify_revival --json     # 机器可读（写入 evidence）

把三件事一次验完：
  1. 上一轮的登记/兼容层仍然成立（66 项清单、compat 20/20）；
  2. 本轮新增的**机制真复活**与**契约判定口径索引**可用；
  3. main 既有文件零改动、核心 9 项 --verify 不受影响。

口径红线同 ``easycore.revive``：合成替身只证明机制恒等式与结构属性，
不是实验复现、不是能力数字、不判契约赢平输。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from easycore import compat, contract_index as CI, registry as R, revive

ROOT = R.ROOT
CHECKS = {}
DETAILS = {}


def check(name, ok, detail=''):
    CHECKS[name] = bool(ok)
    DETAILS[name] = detail
    if '--json' not in sys.argv:
        print('  [{}] {} {}'.format('PASS' if ok else 'FAIL', name, detail),
              flush=True)


def _git(*a):
    return subprocess.check_output(['git'] + list(a), cwd=ROOT,
                                   text=True).strip()


def main():
    if '--json' not in sys.argv:
        print('EasyCore 分支开发统一验收  (feat/sgc-revival, round 24)')

    # --- 1. 机制真复活 ---------------------------------------------------
    rv = revive.run(verbose=False)
    for k, v in rv['checks'].items():
        check('REVIVE_' + k.upper(), v)
    check('REVIVE_SYNTHETIC_HONEST',
          rv['synthetic'] is True and 'not experimental reproduction'
          in rv['disclaimer'],
          'disclaimer explicitly forbids capability claims')
    check('REVIVE_ALL_MODULES',
          rv['n_modules_verified'] == 8 and rv['ALL_PASS'],
          '{} modules / {} checks / {}s'.format(
              rv['n_modules_verified'], rv['n_checks'], rv['elapsed_s']))

    # --- 2. 契约判定口径索引 ---------------------------------------------
    s = CI.summary()
    ix = CI.index()
    check('CONTRACT_INDEX_COMPLETE',
          s['n_contracts'] == 16 and s['n_total_lines'] > 600
          and all(e['criteria'] for e in ix if e['name'] != 'INDEX.md'),
          '{} contracts / {} lines / {} B'.format(
              s['n_contracts'], s['n_total_lines'], s['n_total_bytes']))
    check('CONTRACT_INDEX_CRITERIA',
          s['criteria_coverage']['gradcheck'] >= 10
          and s['criteria_coverage']['CI95'] >= 3
          and s['criteria_coverage']['bootstrap'] >= 3
          and s['criteria_coverage']['负控'] >= 1,
          'gradcheck={} CI95={} bootstrap={}'.format(
              s['criteria_coverage']['gradcheck'],
              s['criteria_coverage']['CI95'],
              s['criteria_coverage']['bootstrap']))
    f = CI.find('bootstrap')
    a = CI.by_axis('bpc')
    check('CONTRACT_INDEX_QUERYABLE',
          len(f) >= 3 and len(a) >= 10
          and all('CONTRACT_' in e['name'] or e['name'] == 'CONTRACT.md'
                  for e in f),
          'find("bootstrap")={}, by_axis("bpc")={}'.format(len(f), len(a)))
    DETAILS['contract_index'] = s

    # --- 3. 上一轮登记/兼容层未退化 --------------------------------------
    inv = R.inventory()
    py = {p for p in (_git('ls-tree', '-r', '--name-only', 'HEAD').splitlines()
                      + _git('ls-files', '-o', '--exclude-standard').splitlines())
          if p.endswith('.py')}
    reg_py = {m['path'] for m in R.MODULES if m['path'].endswith('.py')}
    check('REGISTRY_COVERS_BRANCH', py == reg_py,
          '{} py / {} registered'.format(len(py), len(reg_py)))
    compat.install()
    full = R.doctor_all(compat=True)
    check('COMPAT_FULL_IMPORT',
          sum(v is True for v in full.values()) == 20 and len(full) == 20,
          '20/20 core modules importable')
    check('REGISTRY_EXTENDED',
          len(R.MODULES) == 69 and inv['n_compat_required'] == 6,
          '{} entries / {} compat_required'.format(
              len(R.MODULES), inv['n_compat_required']))

    # --- 4. 不冲突与核心不变 ---------------------------------------------
    diff = _git('diff', '--name-status', 'origin/main').splitlines()
    bad = [x for x in diff if not x.startswith('A\t')]
    check('MAIN_FILES_UNTOUCHED', len(bad) == 0,
          '{} added / {} modified-deleted vs origin/main'.format(
              len(diff) - len(bad), len(bad)))
    from easycore import verify
    v = verify.run(verbose=False)
    check('CORE_VERIFY_UNCHANGED', v['ALL_PASS'],
          '{}/{} core checks'.format(sum(v['checks'].values()),
                                     len(v['checks'])))

    out = dict(
        title='feat/sgc-revival 分支开发统一验收（第二十四轮）',
        branch='feat/sgc-revival',
        base=_git('rev-parse', '--short', 'origin/main'),
        synthetic=True,
        disclaimer=revive.DISCLAIMER,
        revive=rv,
        contract_index=s,
        registry_summary=dict(n_modules=len(R.MODULES),
                              categories=inv['category_counts']),
        checks=CHECKS, details=DETAILS,
        ALL_PASS=all(CHECKS.values()), n_checks=len(CHECKS))
    if '--json' in sys.argv:
        print(json.dumps(out, indent=1, ensure_ascii=False))
    else:
        print('ALL_PASS = {} ({}/{})'.format(
            out['ALL_PASS'], sum(CHECKS.values()), len(CHECKS)))
    return 0 if out['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
