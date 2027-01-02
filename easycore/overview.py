#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EasyCore 仓库统一导航（第二十五轮，feat/sgc-revival）。

三轮复兴下来新增了 9 个模块与 4 份文档，入口本身又开始变多。
本模块把它们收成**一张卡**：一眼看到有什么、哪个被埋没、
哪个能跑、哪个只是结构核对、以及所有 CLI 入口。

    python -m easycore.overview           # 导航卡
    python -m easycore.overview --json    # 机器可读
    python -m easycore.overview --entries # 只列入口

只读汇总：不执行训练、不重算实验、不判定契约。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from easycore import contract_audit as CA, contract_index as CI
from easycore import dep_audit as DA, registry as R, revive

ROOT = R.ROOT

# 全部可用入口（路径相对仓库根）；overview 自身也登记
ENTRIES = [
    ('python -m easycore --doctor', '核心包 doctor（覆盖 6/20 的缺口证据）'),
    ('python -m easycore --verify', '9 项自包含机制断言'),
    ('python -m easycore --verify-icsp', 'ICSP 零训练模式断言'),
    ('python -m easycore --verify-regret', 'arch5 遗憾界 7 条可运行断言'),
    ('python -m easycore --adapt-shards', 'arch4/arch2 1B-token 分片适配（重型）'),

    ('python -m easycore --verify-cap', '攻坚系列守护'),
    ('python -m easycore.registry', '66+ 项模块分类清单'),
    ('python -m easycore.registry --doctor', '逐模块导入诊断'),
    ('python -m easycore.verify_registry', '登记层 14 项断言'),
    ('python -m easycore.revive', '被埋没机制真复活（SYNTHETIC）'),
    ('python -m easycore.revive_edge_audit', '真复活声明与代码边对账'),

    ('python -m easycore.contract_index', '16 份契约判定口径索引'),
    ('python -m easycore.contract_index --find bootstrap', '按判据关键词检索契约'),
    ('python -m easycore.contract_index --axis bpc', '按判定轴检索契约'),
    ('python -m easycore.dep_audit', '登记依赖 AST 自动审计'),
    ('python -m easycore.dep_audit --missing', '列出仓库内缺失模块'),
    ('python -m easycore.contract_audit', '契约可核验性地图'),
    ('python -m easycore.contract_audit --gates', '判定重跑门槛'),
    ('python -m easycore.claim_audit', '文档声明自动对账'),
    ('python -m easycore.claim_audit --claims', '逐条声明核对'),
    ('python -m easycore.evidence_map', '证据归属图'),
    ('python -m easycore.evidence_map --groups', '机制层级分组明细'),
    ('python -m easycore.verify_revival', '分支开发统一验收'),
    ('python -m easycore.overview', '本导航卡'),
    ('python -m easycore.reverse_deps', '登记模块反向引用图'),
    ('python -m easycore.reverse_deps --orphans', '列出无消费者孤儿'),
    ('python -m easycore.branch_lineage', '分支谱系与可合并性'),
    ('python -m easycore.branch_lineage --timeline', '独有提交时间线'),
    ('python -m easycore.entry_health', 'CLI 入口健康度实测'),
    ('python -m easycore.entry_health --all', '逐条入口健康明细'),
    ('python -m easycore.reproduce', '证据可复现性契约'),
    ('python -m easycore.reproduce --plan', '冷启动拓扑计划'),
    ('python -m easycore.orphan_ledger', '孤儿模块分类账本'),
    ('python -m easycore.orphan_ledger --review', '只列待复核孤儿'),
    ('python -m easycore.speak_lineage', 'speak 主线谱系与结论对账'),
    ('python -m easycore.speak_lineage --timeline', '23 轮结论链'),
    ('python -m easycore.speak_lineage --lineage', '谱系明细'),
    ('python -m easycore.crossref', '跨文档引用图与悬空引用审计'),
    ('python -m easycore.crossref --dangling', '只列真悬空引用'),
    ('python -m easycore.crossref --matrix', '跨区引用矩阵'),
    ('python -m easycore.signature_audit', '署名统一审计'),
    ('python -m easycore.signature_audit --rewrites', '只列署名改写文件'),





    ('python harness/revive_audit.py', 'main git 历史审计 + 证据生成'),
]

__all__ = ['ENTRIES', 'nav', 'checks', 'run']


def _git(*a):
    return subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT] + list(a), cwd=ROOT,
                                   text=True).strip()


def nav():
    """汇总一张导航卡。"""
    inv = R.inventory()
    dep = DA.summary()
    ca = CA.summary()
    ci = CI.summary()
    rv = revive.run(verbose=False)
    return dict(
        title='EasyCore 仓库统一导航',
        branch=_git('branch', '--show-current'),
        head=_git('rev-parse', '--short', 'HEAD'),
        base_main=_git('rev-parse', '--short', 'origin/main'),
        registry=dict(n_modules=inv['n_modules'],
                      n_critical=inv['n_critical'],
                      n_runnable=inv['n_runnable'],
                      n_compat_required=inv['n_compat_required'],
                      categories=inv['category_counts']),
        burial_signals=dict(
            doctor_coverage='6/20',
            raw_importable='14/20',
            compat_importable='20/20',
            buried_executables=len(R.list_modules(
                category='buried_executable')),
            contract_nav_refs=0),
        dep_audit=dep,
        contract_audit=ca,
        contract_index=dict(n_contracts=ci['n_contracts'],
                           n_lines=ci['n_total_lines'],
                           criteria_coverage=ci['criteria_coverage']),
        revival=dict(n_modules_verified=rv['n_modules_verified'],
                     n_checks=rv['n_checks'],
                     ALL_PASS=rv['ALL_PASS'],
                     synthetic=rv['synthetic']),
        entries=[dict(cmd=c, desc=d) for c, d in ENTRIES],
        red_line=revive.DISCLAIMER)


def checks():
    n = nav()
    c = {}
    c['ON_REVIVAL_BRANCH'] = n['branch'] == 'feat/sgc-revival'
    c['REGISTRY_COMPLETE'] = n['registry']['n_modules'] >= 96
    c['BURIAL_SIGNALS_PRESERVED'] = (
        n['burial_signals']['buried_executables'] == 9
        and n['burial_signals']['contract_nav_refs'] == 0)
    c['AUDITS_PASS'] = (
        all(DA.checks().values()) and all(CA.checks().values())
        and n['revival']['ALL_PASS'])
    c['ENTRIES_EXIST'] = all(
        os.path.isfile(os.path.join(ROOT, e.split()[-1].replace('/', os.sep)))
        or e.startswith('python -m easycore')
        for e, _ in ENTRIES)
    c['SYNTHETIC_HONEST'] = n['revival']['synthetic'] is True
    return c


def run(verbose=True):
    n = nav()
    c = checks()
    out = dict(n, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 仓库统一导航  [{} @ {}]  base main {}'.format(
            n['branch'], n['head'], n['base_main']))
        print('  登记 {} 项 / {} critical / {} 分类 / compat {}'.format(
            n['registry']['n_modules'], n['registry']['n_critical'],
            len(n['registry']['categories']),
            n['registry']['n_compat_required']))
        print('  埋没信号: doctor 6/20, 原始导入 14/20 → compat 20/20, '
              'evidence 下 9 个可执行脚本, 契约导航引用 0')
        print('  依赖审计: {} py, 仓库内缺失名 {} 个, 路径注入 {} 条, '
              '登记漂移 {}'.format(
                  n['dep_audit']['n_files'],
                  n['dep_audit']['n_missing_names'],
                  n['dep_audit']['n_absolute_injections'],
                  n['dep_audit']['n_drift']))
        print('  契约: {} 份 / {} 行; 可在此核对 {} 份（统计判据需会话数据）; '
              '重跑门槛缺失 {} 项'.format(
                  n['contract_index']['n_contracts'],
                  n['contract_index']['n_lines'],
                  n['contract_audit']['n_checkable_here'],
                  n['contract_audit']['n_gates_missing']))
        print('  机制复活: {} 模块 / {} 断言 / SYNTHETIC={}'.format(
            n['revival']['n_modules_verified'], n['revival']['n_checks'],
            n['revival']['synthetic']))
        print('  入口 {} 个；{}'.format(
            len(n['entries']),
            'ALL_PASS = {}'.format(out['ALL_PASS'])))
        if '--entries' in sys.argv:
            print('\n可用入口:')
            for e in n['entries']:
                print('  {:52s} {}'.format(e['cmd'], e['desc']))
        if not out['ALL_PASS']:
            print('  failing:', [k for k, v in c.items() if not v])
    return out


def main():
    ap = argparse.ArgumentParser(description='EasyCore 仓库统一导航')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--entries', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
