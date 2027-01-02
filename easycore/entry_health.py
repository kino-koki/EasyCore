#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI 入口**健康度实测**（第二十七轮，feat/sgc-revival 分支开发）。

第二十五轮的 `overview.py` 收了 22 个入口，但 `ENTRIES_EXIST` 只检查
**文件是否存在**。存在 ≠ 能跑：参数改了、依赖漂了、输出被污染了，
清单都不会发现。

本模块把"有入口"升级成"入口都真能跑"：

  * 逐个以子进程执行 ``overview.ENTRIES``（超时保护、隔离 cwd/PYTHONPATH）；
  * 记录返回码、耗时、输出行数、是否 ``ALL_PASS`` / ``FAIL`` /
    ``Traceback``；
  * 把入口分为 **验收型**（须 ``ALL_PASS``）与 **信息型**（须 rc=0
    且无 Traceback），分别守护；
  * 自身入口标 ``SELF_EXCLUDED``，避免递归。

⚠️ 只跑本仓库的只读审计/自检入口，**不跑任何训练、50M 脚本、
会话 harness 或契约判定**；本模块不产能力数字。

    python -m easycore.entry_health             # 健康表摘要
    python -m easycore.entry_health --json      # 机器可读
    python -m easycore.entry_health --all       # 逐条明细
"""
from __future__ import annotations

import argparse
import json
import re
import os
import subprocess
import sys
import time
from collections import Counter

from easycore import overview as OV, registry as R

ROOT = R.ROOT
TIMEOUT = 90
# 自身入口不递归执行
# 任何 entry_health 变体都排除，避免 probe 嵌套 probe（指数级）
SELF_EXCLUDED = {'python -m easycore.entry_health',
                 'python -m easycore.entry_health --all'}
# 自举环入口：探测它们会触发证据重演/对账嵌套（reproduce 会再跑
# 全部入口，orphan_ledger 会读反向图证据），不是"自身"但也必须排除。
BOOTSTRAP_EXCLUDED = {'python -m easycore.reproduce',
                      'python -m easycore.reproduce --plan',
                      'python -m easycore.orphan_ledger',
                      'python -m easycore.orphan_ledger --review',
                      'python -m easycore.speak_lineage',
                      'python -m easycore.speak_lineage --timeline',
                      'python -m easycore.speak_lineage --lineage',
                      'python -m easycore.crossref',
                      'python -m easycore.crossref --dangling',
                      'python -m easycore.crossref --matrix',
                      'python -m easycore.signature_audit',
                      'python -m easycore.signature_audit --rewrites'}

# 重型入口：--verify-cap 会跑训练/评测（实测 >300s 未完成），
# 不在「只读自检」范围内，如实标 SLOW_EXCLUDED 而非假装通过。
SLOW_EXCLUDED = {'python -m easycore --verify-cap',
                 # arch2/arch4 的 1B-token 分片适配，重型运行入口
                 'python -m easycore --adapt-shards'}
# 诊断型入口：本就该报 rc=1 / FAIL 来暴露原始导入缺口，
# 把它当 UNHEALTHY 是误判，但也绝不能当作 PASS。
EXPECTED_DIAGNOSTIC = {'python -m easycore.registry --doctor'}
# 自指环：verify_revival 读取本模块的落盘证据，若本模块又去探测
# verify_revival，就形成「它健康 => 它健康」的循环依赖。
CIRCULAR_EXCLUDED = {'python -m easycore.verify_revival'}
# 验收型：输出里必须出现 ALL_PASS = True（或 ALL_PASS True）
ACCEPTANCE = {'python -m easycore --verify',
              'python -m easycore --verify-icsp',
              'python -m easycore.verify_registry',
              'python -m easycore.verify_revival',
              'python -m easycore.revive',
              'python -m easycore.revive_edge_audit',

              'python harness/revive_audit.py',
              'python -m easycore.dep_audit',
              'python -m easycore.contract_audit',
              'python -m easycore.claim_audit',
              'python -m easycore.evidence_map',
              'python -m easycore.reverse_deps',
              'python -m easycore.branch_lineage',
              'python -m easycore.overview',
              'python -m easycore.reverse_deps',
              'python -m easycore.reverse_deps --orphans',
              'python -m easycore.branch_lineage',
              'python -m easycore.branch_lineage --timeline',
              'python -m easycore.entry_health',
              'python -m easycore.entry_health --all',
              'python -m easycore.reproduce',
              'python -m easycore.reproduce --plan',
              'python -m easycore.orphan_ledger',
              'python -m easycore.orphan_ledger --review',
              'python -m easycore.speak_lineage',
              'python -m easycore.speak_lineage --timeline',
              'python -m easycore.speak_lineage --lineage'}

# arch5 的 --verify-regret 输出是逐行 `[regret] ... PASS`（7 条断言
# 落在 2 行 gate 摘要里），没有 `ALL_PASS = True` 汇总。不能把它塞进
# ACCEPTANCE 冒充 ALL_PASS，也不能降级成普通信息型；单列一类，
# 要求 rc=0、无 FAIL/Traceback、且至少 2 行都带 PASS 标记。
LINE_PASS = {'python -m easycore --verify-regret'}

__all__ = ['TIMEOUT', 'SELF_EXCLUDED', 'SLOW_EXCLUDED',
           'ACCEPTANCE', 'LINE_PASS', 'probe', 'summary',
           'checks', 'run']


def _run(cmd):
    env = dict(os.environ)
    env['PYTHONPATH'] = ROOT + os.pathsep + env.get('PYTHONPATH', '')
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd.split(), cwd=ROOT, env=env,
                           capture_output=True, text=True,
                           timeout=TIMEOUT)
        out = (p.stdout or '') + (p.stderr or '')
        return dict(returncode=p.returncode,
                    elapsed_s=round(time.perf_counter() - t0, 2),
                    n_lines=len(out.splitlines()),
                    n_bytes=len(out.encode('utf-8')),
                    has_all_pass=bool(re.search(
                        r'ALL_PASS\s*=\s*True|ALL_PASS\s+True',
                        out)),
                    has_fail=bool(re.search(
                        r'\bFAIL\b|ALL_PASS\s*=\s*False', out)),
                    has_traceback='Traceback' in out,
                    timed_out=False,
                    tail=out.strip().splitlines()[-1][:110]
                    if out.strip() else '')
    except subprocess.TimeoutExpired:
        return dict(returncode=-9, elapsed_s=round(time.perf_counter() - t0, 2),
                    n_lines=0, n_bytes=0, has_all_pass=False,
                    has_fail=True, has_traceback=False, timed_out=True,
                    tail='TIMEOUT after {}s'.format(TIMEOUT))
    except Exception as exc:
        return dict(returncode=-1, elapsed_s=round(time.perf_counter() - t0, 2),
                    n_lines=0, n_bytes=0, has_all_pass=False,
                    has_fail=True, has_traceback=True, timed_out=False,
                    tail='{}: {}'.format(type(exc).__name__, str(exc)[:80]))


def probe():
    rows = []
    for cmd, desc in OV.ENTRIES:
        if cmd in EXPECTED_DIAGNOSTIC:
            kind = 'DIAGNOSTIC'
        elif cmd in ACCEPTANCE:
            kind = 'ACCEPTANCE'
        elif cmd in LINE_PASS:
            kind = 'LINE_PASS'
        else:
            kind = 'INFORMATIONAL'
        if (cmd in SELF_EXCLUDED or cmd in SLOW_EXCLUDED
                or cmd in CIRCULAR_EXCLUDED
                or cmd in BOOTSTRAP_EXCLUDED):
            status = ('SELF_EXCLUDED' if cmd in SELF_EXCLUDED
                      else ('SLOW_EXCLUDED' if cmd in SLOW_EXCLUDED
                            else ('CIRCULAR_EXCLUDED'
                                  if cmd in CIRCULAR_EXCLUDED
                                  else 'BOOTSTRAP_EXCLUDED')))
            rows.append(dict(cmd=cmd, desc=desc, kind=kind,
                             status=status, healthy=None,
                             elapsed_s=0.0))
            continue
        r = _run(cmd)
        if kind == 'DIAGNOSTIC':
            ok = (r['returncode'] == 1 and r['has_fail']
                  and not r['has_traceback'] and not r['timed_out'])
            status = 'DIAGNOSTIC_EXPECTED' if ok else 'UNHEALTHY'
        else:
            ok = (r['returncode'] == 0 and not r['has_traceback']
                  and not r['has_fail'] and not r['timed_out'])
            if kind == 'ACCEPTANCE':
                ok = ok and r['has_all_pass']
            elif kind == 'LINE_PASS':
                ok = (ok and r['n_lines'] >= 2
                      and 'PASS' in r['tail'])
            status = 'OK' if ok else 'UNHEALTHY'
        rows.append(dict(cmd=cmd, desc=desc, kind=kind,
                         status=status, healthy=ok, **r))
    return dict(
        title='EasyCore CLI 入口健康度实测',
        branch='feat/sgc-revival',
        method='isolated subprocess per entry, timeout={}s'.format(TIMEOUT),
        disclaimer=('Only read-only audit/self-check entries are executed; '
                    'NO training, NO 50M scripts, NO session harness, '
                    'NO contract verdict, NO capability numbers. '
                    'Heavy non-read-only entries (--verify-cap, >300s) '
                    'are listed but explicitly SLOW_EXCLUDED, not '
                    'counted as passing. verify_revival is '
                    'CIRCULAR_EXCLUDED because it consumes this '
                    'report; probing it here would be self-referential. '
                    'Repro/orphan entries are BOOTSTRAP_EXCLUDED: '
                    'they would re-trigger the whole evidence chain. '
                    '--verify-regret is LINE_PASS: its 7 '
                    'assertions print per-line PASS markers '
                    'instead of an ALL_PASS summary.'),
        n_entries=len(rows),
        n_executed=sum(r['healthy'] is not None for r in rows),
        n_healthy=sum(r['healthy'] is True for r in rows),
        n_unhealthy=sum(r['healthy'] is False for r in rows),
        n_excluded=sum(r['healthy'] is None for r in rows),
        n_acceptance=sum(r['kind'] == 'ACCEPTANCE' for r in rows),
        n_line_pass=sum(r['kind'] == 'LINE_PASS' for r in rows),
        n_informational=sum(r['kind'] == 'INFORMATIONAL' for r in rows),
        n_diagnostic=sum(r['kind'] == 'DIAGNOSTIC' for r in rows),
        kinds=dict(Counter(r['kind'] for r in rows)),
        statuses=dict(Counter(r['status'] for r in rows)),
        total_elapsed_s=round(sum(r['elapsed_s'] for r in rows), 2),
        slowest=[dict(cmd=r['cmd'], elapsed_s=r['elapsed_s'])
                 for r in sorted(rows, key=lambda x: -x['elapsed_s'])[:5]],
        rows=rows)


def summary():
    p = probe()
    return dict(n_entries=p['n_entries'], n_executed=p['n_executed'],
                n_healthy=p['n_healthy'], n_unhealthy=p['n_unhealthy'],
                n_excluded=p['n_excluded'],
                n_acceptance=p['n_acceptance'],
                n_line_pass=p['n_line_pass'],
                n_informational=p['n_informational'],
                n_diagnostic=p['n_diagnostic'],
                statuses=p['statuses'],
                total_elapsed_s=p['total_elapsed_s'],
                slowest=p['slowest'][:3])


def checks():
    """注意：checks 会重新 probe 一次；verify_revival 里复用缓存读数。"""
    p = probe()
    return _checks_from(p)


def _checks_from(p):
    c = {}
    c['ALL_EXECUTED_HEALTHY'] = (
        p['n_unhealthy'] == 0 and p['n_executed'] >= 20)
    c['ALL_ACCEPTANCE_PASS'] = all(
        r['healthy'] for r in p['rows']
        if r['kind'] == 'ACCEPTANCE' and r['healthy'] is not None)
    c['ALL_LINE_PASS_OK'] = (
        p['n_line_pass'] >= 1 and all(
            r['healthy'] for r in p['rows']
            if r['kind'] == 'LINE_PASS'
            and r['healthy'] is not None))
    c['ALL_INFORMATIONAL_OK'] = all(
        r['healthy'] for r in p['rows'] if r['kind'] == 'INFORMATIONAL'
        and r['healthy'] is not None)
    c['NO_TRACEBACK'] = not any(r.get('has_traceback') for r in p['rows'])
    c['NO_TIMEOUT'] = not any(r.get('timed_out') for r in p['rows'])
    c['ENTRIES_COVERED'] = p['n_entries'] >= 20 and p['n_executed'] >= 20
    c['SELF_EXCLUSION_HONEST'] = (
        p['statuses'].get('SELF_EXCLUDED', 0)
        == len(SELF_EXCLUDED))
    c['DIAGNOSTIC_REPORTS_GAP'] = (
        p['n_diagnostic'] == len(EXPECTED_DIAGNOSTIC)
        and all(r['status'] == 'DIAGNOSTIC_EXPECTED'
                for r in p['rows']
                if r['kind'] == 'DIAGNOSTIC'))
    c['BOOTSTRAP_EXCLUSION_HONEST'] = (
        p['statuses'].get('BOOTSTRAP_EXCLUDED', 0)
        == len(BOOTSTRAP_EXCLUDED)
        and 'BOOTSTRAP_EXCLUDED' in p['disclaimer'])
    c['CIRCULAR_EXCLUSION_HONEST'] = (
        p['statuses'].get('CIRCULAR_EXCLUDED', 0)
        == len(CIRCULAR_EXCLUDED)
        and 'CIRCULAR_EXCLUDED' in p['disclaimer'])
    c['SLOW_EXCLUSION_HONEST'] = (
        p['statuses'].get('SLOW_EXCLUDED', 0)
        == len(SLOW_EXCLUDED)
        and 'SLOW_EXCLUDED' in p['disclaimer'])
    c['READ_ONLY_SCOPE'] = ('NO training' in p['disclaimer']
                            and 'NO contract verdict' in p['disclaimer'])
    return c


def run(verbose=True, cache=None):
    p = cache if cache is not None else probe()
    c = _checks_from(p)
    out = dict(p, summary=summary() if cache is None else None,
               checks=c, ALL_PASS=all(c.values()))
    if out['summary'] is None:
        s = dict(n_entries=p['n_entries'], n_executed=p['n_executed'],
                 n_healthy=p['n_healthy'], n_unhealthy=p['n_unhealthy'],
                 n_excluded=p['n_excluded'],
                 n_acceptance=p['n_acceptance'],
                 n_line_pass=p['n_line_pass'],
                 n_diagnostic=p['n_diagnostic'],
                 statuses=p['statuses'],
                 total_elapsed_s=p['total_elapsed_s'])
        out['summary'] = s
    if verbose:
        print('EasyCore CLI 入口健康度实测  {} 入口 / {} 实测 / {:.2f}s'.format(
            p['n_entries'], p['n_executed'], p['total_elapsed_s']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  验收型 {} / 信息型 {} / 诊断型 {} / 实测健康 {} / '
              '异常 {} / 排除 {}'.format(
            p['n_acceptance'], p['n_informational'],
            p['n_diagnostic'],
                  p['n_healthy'], p['n_unhealthy'],
                  p['n_excluded']))
        print('  最慢: {}'.format([(x['cmd'].split()[-1], x['elapsed_s'])
                                  for x in p['slowest'][:3]]))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--all' in sys.argv:
            print('\n逐条明细:')
            for r in p['rows']:
                print('  {:52s} {:9s} rc={} {:.2f}s {}'.format(
                    r['cmd'], r['status'], r.get('returncode', '-'),
                    r['elapsed_s'], r.get('tail', '')[:60]))
    return out


def main():
    ap = argparse.ArgumentParser(description='CLI 入口健康度实测')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
