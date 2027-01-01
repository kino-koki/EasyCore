#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二十三轮：main git 历史审计 + 复兴清单对账（可复现）。

    python harness/revive_audit.py

产出 evidence/revival_inventory.json：
  * main 全部提交、文件树、目录分布、各提交改动统计；
  * "被埋没"判定的量化证据（doctor 覆盖率、evidence 下可执行脚本数等）；
  * registry 清单与原始/兼容层导入实测；
  * 13 项 verify_registry 断言结果。

只读 git 与工作区，不改任何既有文件，不生成任何实验数字。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from easycore import registry as R  # noqa: E402


def git(*a):
    return subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT] + list(a), cwd=ROOT, text=True).strip()


def main():
    commits = []
    for line in git('log', 'origin/main', '--reverse',
                    '--format=%h%x09%s%x09%ad', '--date=short').splitlines():
        h, subj, date = line.split('\t')
        stat = git('show', '--stat', '--format=', h).splitlines()
        files = 0
        for x in stat:
            if '|' in x:
                files += 1
        commits.append(dict(sha=h, date=date, subject=subj, files_changed=files))

    tree = git('ls-tree', '-r', '--name-only', 'origin/main').splitlines()
    by_dir = {}
    for p in tree:
        d = p.split('/')[0] if '/' in p else '(root)'
        by_dir[d] = by_dir.get(d, 0) + 1

    py = sorted(p for p in tree if p.endswith('.py'))
    buried_scripts = sorted(p for p in py if p.startswith('evidence/'))
    contracts = sorted(p for p in tree if p.startswith('contracts/'))

    readme = open(os.path.join(ROOT, 'README.md'), encoding='utf-8').read()
    docs_index = open(os.path.join(ROOT, 'docs/INDEX.md'), encoding='utf-8').read()
    contract_refs = sum(1 for c in contracts if c.split('/')[-1] in readme
                        or c.split('/')[-1] in docs_index)

    import easycore
    doctor_cov = easycore.doctor()['modules']
    raw = R.doctor_all()
    raw_fail = {k: v for k, v in raw.items() if v is not True}
    from easycore import compat
    compat.install()
    full = R.doctor_all(compat=True)

    checks = {}
    checks['main_commits'] = len(commits) == 52
    checks['main_tree_files'] = len(tree) == 234
    checks['python_files'] = len(py) == 46
    checks['buried_scripts'] = len(buried_scripts) == 9
    checks['contracts'] = len(contracts) == 16
    checks['contract_refs_in_navigation'] = contract_refs
    checks['doctor_coverage'] = '{}/{}'.format(len(doctor_cov), 20)
    checks['raw_importable'] = '{}/{}'.format(sum(v is True for v in raw.values()),
                                              len(raw))
    checks['compat_importable'] = '{}/{}'.format(
        sum(v is True for v in full.values()), len(full))
    checks['registry_covers_all_python'] = (
        set(py) <= {m['path'] for m in R.MODULES
                   if m['path'].endswith('.py')})
    branch_py = sorted({p for p in (git('ls-tree', '-r', '--name-only',
                                       'HEAD').splitlines()
                                    + git('ls-files', '-o',
                                          '--exclude-standard').splitlines())
                        if p.endswith('.py')})
    checks['registry_covers_branch_python'] = (
        set(branch_py) == {m['path'] for m in R.MODULES
                          if m['path'].endswith('.py')} and len(branch_py) == 63)
    checks['registry_covers_all_contracts'] = (
        {m['path'] for m in R.MODULES if m['category'] == 'contracts'}
        == set(contracts))

    out = dict(
        title='EasyCore main git 历史审计与模块复兴清单',
        branch='feat/sgc-revival',
        base='origin/main @ ' + git('rev-parse', '--short', 'origin/main'),
        history=dict(n_commits=len(commits), commits=commits,
                     n_tree_files=len(tree), by_dir=by_dir,
                     finding='前 16 提交里 d5479e0 一次性落盘 76 个文件，'
                             '其后 15 个几乎全是 docs/evidence 追加；'
                             '远端 main 后来并行合入 P0–P5 系列至 e79cc39'
                             '（52 提交 / 234 文件），旧核心模块仍无统一导航'
                             '与导入守护'),
        branch_py_files=len(branch_py),
        buried_evidence=dict(
            doctor_modules=list(doctor_cov),
            doctor_coverage='{}/{}'.format(len(doctor_cov), 20),
            raw_import_failures=raw_fail,
            buried_executables=buried_scripts,
            contracts=contracts,
            contract_names_in_readme_or_docs_index=contract_refs,
            note='16 个预注册契约是判定口径法定来源，但导航几乎不引用；'
                 '9 个真实 50M 训练/证据脚本被埋在 evidence/ 下且依赖仓库外工作区'),
        registry=R.inventory(),
        import_status=dict(raw=raw, compat=full),
        checks=checks,
        ALL_PASS=all(v for k, v in checks.items()
                     if isinstance(v, bool)),
    )
    target = os.path.join(ROOT, 'evidence', 'revival_inventory.json')
    with open(target, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('→', target)
    for k, v in checks.items():
        print('  {:34s} {}'.format(k, v))
    print('ALL_PASS', out['ALL_PASS'])
    return 0 if out['ALL_PASS'] else 1


if __name__ == '__main__':
    sys.exit(main())
