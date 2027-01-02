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

from easycore import (claim_audit as CL, compat,
                     contract_audit as CA, contract_index as CI,
                     dep_audit as DA, evidence_map as EM,
                     overview as OV, registry as R, revive)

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
    return subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT,
                                  '-c', 'core.quotePath=false'] + list(a), cwd=ROOT,
                                   text=True).strip()


def main():
    if '--json' not in sys.argv:
        print('EasyCore 分支开发统一验收  (feat/sgc-revival, round 37)')

    # --- 1. 机制真复活 ---------------------------------------------------
    rv = revive.run(verbose=False)
    for k, v in rv['checks'].items():
        check('REVIVE_' + k.upper(), v)
    check('REVIVE_SYNTHETIC_HONEST',
          rv['synthetic'] is True and 'not experimental reproduction'
          in rv['disclaimer'],
          'disclaimer explicitly forbids capability claims')
    check('REVIVE_ALL_MODULES',
          rv['n_modules_verified'] == 9 and rv['ALL_PASS'],
          '{} modules / {} checks / {}s'.format(
              rv['n_modules_verified'], rv['n_checks'], rv['elapsed_s']))

    # --- 1b. 真复活声明可核验性对账（第三十七轮） -------------------------
    import easycore.revive_edge_audit as REA
    rea = REA.run(verbose=False)
    for k, v in rea['checks'].items():
        check('REA_' + k.upper(), v)
    check('REA_READ_ONLY',
          'no evidence file written' in rea['disclaimer']
          and rea['ALL_PASS'],
          '{} declared / {} imports / {} edges'.format(
              rea['n_declared'], rea['n_imported'], rea['n_edges']))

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
    # 合并 origin/main 后 speak/ 是独立主线（89 py），
    # 由 easycore/speak_lineage.py 单独审计，不塞进核心区登记层。
    core_py = {p for p in py if not p.startswith('speak/')}
    speak_py = py - core_py
    check('REGISTRY_COVERS_CORE_PY', core_py == reg_py,
          '{} core py / {} registered'.format(len(core_py), len(reg_py)))
    check('SPEAK_TREE_SEPARATE',
          len(speak_py) >= 80 and not (speak_py & reg_py),
          '{} speak py audited separately'.format(len(speak_py)))
    compat.install()
    full = R.doctor_all(compat=True)
    check('COMPAT_FULL_IMPORT',
          len(full) >= 20
          and sum(v is True for v in full.values()) == len(full),
          '{}/{} core modules importable'.format(
              sum(v is True for v in full.values()), len(full)))
    check('REGISTRY_EXTENDED',
          len(R.MODULES) == 96 and inv['n_compat_required'] == 6,
          '{} entries / {} compat_required'.format(
              len(R.MODULES), inv['n_compat_required']))

    # --- 3.5 第二十六轮：文档声明对账 / 证据归属图 ---------------------
    for k, v in CL.checks().items():
        check('CLAIMAUDIT_' + k.upper(), v)
    cls = CL.summary()
    check('CLAIMAUDIT_SUBSTANCE',
          cls['n_exact'] >= 5 and cls['n_stale'] == 0
          and cls['n_historical'] >= 10 and cls['n_point_in_time'] >= 1,
          '{} exact / {} stale / {} historical / {} snapshots'.format(
              cls['n_exact'], cls['n_stale'], cls['n_historical'],
              cls['n_point_in_time']))
    DETAILS['claim_audit'] = cls
    for k, v in EM.checks().items():
        check('EVMAP_' + k.upper(), v)
    ems = EM.summary()
    check('EVMAP_SUBSTANCE',
          ems['n_unclassified'] == 0 and ems['n_groups'] >= 15
          and ems['n_crossdir_links'] >= 4,
          '{} files / {} groups / {} crossdir links'.format(
              ems['n_files'], ems['n_groups'], ems['n_crossdir_links']))
    DETAILS['evidence_map'] = ems

    # --- 3.6 第二十七轮：跨分支/反向引用/入口健康（证据对账） -----------
    # 这三项审计本身耗时较长（分支谱系 ~40s、入口实测 ~270s），
    # 统一验收读其落盘证据的 checks 展开，避免把重型审计再跑一遍。
    AUDIT_EVIDENCE = {
        'RD': 'reverse_deps.json',
        'BL': 'branch_lineage.json',
        'EH': 'entry_health.json',
        'RP': 'reproducibility.json',
        'OL': 'orphan_ledger.json',
        'SL': 'speak_lineage.json',
        'CR': 'crossref.json',
        'SA': 'signature.json',
    }
    for prefix, fn in AUDIT_EVIDENCE.items():
        p = os.path.join(ROOT, 'evidence', fn)
        ok = os.path.isfile(p)
        ev = json.load(open(p, encoding='utf-8')) if ok else {}
        check('{}_EVIDENCE_PRESENT'.format(prefix),
              ok and ev.get('ALL_PASS') is True,
              fn)
        for k, v in (ev.get('checks') or {}).items():
            check('{}_{}'.format(prefix, k), v)
        DETAILS[prefix.lower() + '_audit'] = ev.get('summary', {})
    rd = DETAILS.get('rd_audit', {})
    bl = DETAILS.get('bl_audit', {})
    eh = DETAILS.get('eh_audit', {})
    check('REVERSE_DEPS_SUBSTANCE',
          rd.get('n_capability_lineage', 0) >= 3
          and rd.get('n_cross_branch', 0) >= 8
          and rd.get('n_orphans', 0) >= 20,
          '{} capability-lineage / {} cross-branch / {} orphans'.format(
              rd.get('n_capability_lineage'), rd.get('n_cross_branch'),
              rd.get('n_orphans')))
    check('BRANCH_LINEAGE_SUBSTANCE',
          bl.get('merge_compatible') is True
          and bl.get('n_added_overlap') == 0
          and bl.get('n_rev_added', 0) >= 20,
          'merge_compatible={}, rev added {}'.format(
              bl.get('merge_compatible'), bl.get('n_rev_added')))
    rp = DETAILS.get('rp_audit', {})
    ol = DETAILS.get('ol_audit', {})
    sl = DETAILS.get('sl_audit', {})
    cr = DETAILS.get('cr_audit', {})
    sa = DETAILS.get('sa_audit', {})
    check('SIGNATURE_UNIFIED_SUBSTANCE',
          sa.get('n_residual_old', 99) == 0
          and sa.get('n_new_signature_files', 0) >= 40
          and sa.get('n_path_refs', 0) >= 30,
          '{} old residual / {} files / {} path refs'.format(
              sa.get('n_residual_old'),
              sa.get('n_new_signature_files'), sa.get('n_path_refs')))

    check('CROSSREF_SUBSTANCE',
          cr.get('n_md', 0) >= 120
          and cr.get('n_refs', 0) >= 350
          and cr.get('n_relative_resolved', 0) >= 50
          and cr.get('n_cross_zone', 0) >= 200
          and cr.get('n_dangling_targets', 0) <= 10,
          '{} md / {} refs / {} relative / {} cross-zone / {} dangling'.format(
              cr.get('n_md'), cr.get('n_refs'),
              cr.get('n_relative_resolved'), cr.get('n_cross_zone'),
              cr.get('n_dangling_targets')))

    check('SPEAK_LINEAGE_SUBSTANCE',
          sl.get('n_speak_files', 0) >= 200
          and sl.get('n_freeze', 0) >= 23
          and sl.get('n_shared_edges', 0) >= 20
          and sl.get('n_key_turns', 0) >= 5,
          '{} files / {} FREEZE / {} shared edges / {} turns'.format(
              sl.get('n_speak_files'), sl.get('n_freeze'),
              sl.get('n_shared_edges'), sl.get('n_key_turns')))

    check('REPRODUCIBILITY_SUBSTANCE',
          rp.get('n_reproducible', 0) >= 10
          and rp.get('n_archive', 0) >= 3
          and rp.get('n_external', 0) >= 30,
          '{} reproducible / {} archive / {} external'.format(
              rp.get('n_reproducible'), rp.get('n_archive'),
              rp.get('n_external')))
    check('ORPHAN_LEDGER_SUBSTANCE',
          ol.get('n_needs_review', 99) <= 2
          and ol.get('n_orphans', 0) >= 30
          and len(ol.get('reason_counts', {})) >= 5,
          '{} orphans / {} needs_review / {} reasons'.format(
              ol.get('n_orphans'), ol.get('n_needs_review'),
              len(ol.get('reason_counts', {}))))

    check('ENTRY_HEALTH_SUBSTANCE',
          eh.get('n_executed', 0) >= 20 and eh.get('n_unhealthy', 0) == 0
          and eh.get('n_excluded', 0) >= 3,
          '{} executed / {} unhealthy / {} excluded'.format(
              eh.get('n_executed'), eh.get('n_unhealthy'),
              eh.get('n_excluded')))

    # --- 4. 第二十五轮：依赖审计 / 契约可核验性 / 统一导航 ---------------
    for k, v in DA.checks().items():
        check('DEPAUDIT_' + k.upper(), v)
    ds = DA.summary()
    check('DEPAUDIT_SUBSTANCE',
          ds['n_missing_names'] >= 15 and ds['n_drift'] == 0
          and ds['n_files_with_path_refs'] >= 6,
          '{} missing names / {} drift / {} path-ref files'.format(
              ds['n_missing_names'], ds['n_drift'],
              ds['n_files_with_path_refs']))
    DETAILS['dep_audit'] = ds
    for k, v in CA.checks().items():
        check('CONTRACTAUDIT_' + k.upper(), v)
    cs = CA.summary()
    check('CONTRACTAUDIT_SUBSTANCE',
          cs['n_checkable_here'] == 0 and cs['n_gates_missing'] >= 3,
          '0 contracts judgeable here, {} replay gates missing'.format(
              cs['n_gates_missing']))
    DETAILS['contract_audit'] = cs
    for k, v in OV.checks().items():
        check('OVERVIEW_' + k.upper(), v)
    check('OVERVIEW_ENTRIES',
          len(OV.ENTRIES) >= 18 and OV.nav()['revival']['ALL_PASS'],
          '{} CLI entries'.format(len(OV.ENTRIES)))
    DETAILS['overview'] = OV.nav()

    # --- 4. 不冲突与核心不变 ---------------------------------------------
    diff = _git('diff', '--name-status', 'origin/main').splitlines()
    bad = [x for x in diff if not x.startswith('A\t')]
    # 用户显式授权：仅本分支统一署名字符串。精确核验每个 M 文件
    # 「把新署名还原成旧署名后 == origin/main 版本」，
    # 只含该 token 改写才算授权例外，任何实质改动仍算未授权。
    from easycore import signature_audit as SA
    rw = SA.pure_signature_rewrite(
        [x.split('\t', 1)[1] for x in bad if x.startswith('M\t')])
    unexplained = [q for q, v in rw.items() if not v]
    check('MAIN_FILES_UNTOUCHED', len(unexplained) == 0
          and not [x for x in bad if not x.startswith('M\t')],
          '{} added / {} modified ({} pure signature rewrite, '
          '{} unexplained) vs origin/main'.format(
              len(diff) - len(bad), len(bad),
              sum(rw.values()), len(unexplained)))
    from easycore import verify
    v = verify.run(verbose=False)
    check('CORE_VERIFY_UNCHANGED', v['ALL_PASS'],
          '{}/{} core checks'.format(sum(v['checks'].values()),
                                     len(v['checks'])))

    out = dict(
        title='feat/sgc-revival 分支开发统一验收（第三十七轮）',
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
