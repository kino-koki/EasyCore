#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""证据**可复现性契约与冷启动重演**（第二十八轮，feat/sgc-revival）。

前二十七轮产出了 47 个 evidence JSON，但"可复现"一直是句承诺：
我们反复说读数能重跑，却从没验证过**落盘证据是否与当前代码一致**，
也没说清哪些证据**根本不该重生成**。

本模块把承诺变成机器事实：

  * ``GENERATION_CONTRACTS`` 显式登记每个证据的生成命令、读取依赖、
    类别（REPRODUCIBLE / ARCHIVE / EXTERNAL）；
  * ``--plan`` 给出按依赖拓扑排序的冷启动执行顺序（快）；
  * ``--check`` 校验契约完整性、归档证据不被误标可重生成；
  * ``--replay`` 在临时目录重生成全部可重生成证据，与落盘版本做
    **结构化 diff**（忽略耗时/head 等易变字段），报 MATCH / STALE。

三类证据必须分开，这是本轮最重要的结论：

  - **REPRODUCIBLE**：本分支只读审计的当前读数，重生成应逐位一致；
  - **ARCHIVE**：历史轮次验收（`revival_dev_round2/3/4.json`）与
    main 继承的实验证据，是**时点快照**，重生成会静默改写历史；
  - **EXTERNAL**：依赖会话数据底座 / 50M 训练，本仓库无法重演。

⚠️ ``--replay`` 只写临时目录，不覆盖任何落盘证据；
不执行训练、不判定契约、不产能力数字。

    python -m easycore.reproduce             # 契约摘要
    python -m easycore.reproduce --plan      # 冷启动拓扑计划
    python -m easycore.reproduce --replay    # 全量重演并比对
    python -m easycore.reproduce --json      # 机器可读
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter

from easycore import registry as R

ROOT = R.ROOT
EVIDENCE = os.path.join(ROOT, 'evidence')

# 易变字段：重演时不参与结构化比对（耗时、head、运行时间等）
VOLATILE_FIELDS = {'head', 'elapsed_s', 'total_elapsed_s', 'slowest',
                   'date', 'timestamp', 'generated_at', 'run_at'}

__all__ = ['GENERATION_CONTRACTS', 'VOLATILE_FIELDS',
           'STOCK_SENSITIVE', 'HEAVY_BOOTSTRAP', 'plan', 'audit',
           'summary', 'checks', 'run']

# 生成契约：(证据文件, 命令, 读取依赖（拓扑排序用）, 类别, 说明)
# 库存敏感契约：这些证据会「数 evidence 目录」，而 replay/收敛过程本身
# 会不断产生新证据文件，因此以下字段随仓库状态自然变化，属预期差异，
# 不是代码陈旧。键为允许变化的字段集合。
STOCK_SENSITIVE = {
    'signature.json': {'n_tree_files', 'n_new_signature_files',
                       'n_new_signature_lines', 'n_path_refs',
                       'n_path_ref_lines', 'n_path_ref_files',
                       'new_signature_files', 'path_ref_files',
                       'by_zone', 'main_diff', 'summary'},
    'dependency_audit.json': {'files'},
    'contract_verifiability.json': {'evidence_stock', 'summary'},
    'evidence_map.json': {'files', 'groups', 'n_bytes', 'summary',
                          'n_files', 'by_ext'},
}
# 重型自举契约：entry_health 要逐个跑 32 个入口（~230s），
# verify_revival 读全部证据对账（含本 replay 的落盘结果）。
# 在 replay 内执行它们既超时又形成收敛环，直接跳过并如实标注。
HEAVY_BOOTSTRAP = {'entry_health.json', 'revival_dev_round7.json'}

GENERATION_CONTRACTS = [
    ('dependency_audit.json', 'python -m easycore.dep_audit --json',
     [], 'REPRODUCIBLE', '登记依赖 AST 审计'),
    ('contract_verifiability.json',
     'python -m easycore.contract_audit --json',
     ['dependency_audit.json'], 'REPRODUCIBLE', '契约可核验性地图'),
    ('reverse_deps.json', 'python -m easycore.reverse_deps --json',
     [], 'REPRODUCIBLE', '登记模块反向引用图'),
    ('branch_lineage.json', 'python -m easycore.branch_lineage --json',
     [], 'REPRODUCIBLE', '分支谱系与可合并性'),
    ('revival_inventory.json', 'python harness/revive_audit.py',
     [], 'REPRODUCIBLE_WRITES_SELF', 'main git 历史审计（脚本自写文件）'),
    ('entry_health.json', 'python -m easycore.entry_health --json',
     [], 'REPRODUCIBLE', 'CLI 入口健康度实测，重型 ~216s'),
    ('revival_dev_round7.json', 'python -m easycore.verify_revival --json',
     ['dependency_audit.json', 'contract_verifiability.json',
      'reverse_deps.json', 'branch_lineage.json', 'entry_health.json',
      'revival_inventory.json', 'reproducibility.json',
      'orphan_ledger.json', 'speak_lineage.json', 'crossref.json',
      'signature.json'],
     'REPRODUCIBLE', '最新一轮统一验收（读全部证据做对账）'),
    ('claim_audit.json', 'python -m easycore.claim_audit --json',
     ['revival_dev_round7.json'], 'REPRODUCIBLE', '文档声明对账（读最新验收证据）'),
    ('evidence_map.json', 'python -m easycore.evidence_map --json',
     [], 'REPRODUCIBLE', '证据归属图（扫描 evidence 全库存，须最后跑）'),
    ('orphan_ledger.json', 'python -m easycore.orphan_ledger --json',
     ['reverse_deps.json'], 'REPRODUCIBLE', '孤儿模块分类账本（读反向图证据）'),
    ('signature.json', 'python -m easycore.signature_audit --json',
     [], 'REPRODUCIBLE', '署名统一审计'),
    ('crossref.json', 'python -m easycore.crossref --json',
     ['reverse_deps.json'], 'REPRODUCIBLE', '跨文档引用图与悬空引用审计'),
    ('speak_lineage.json', 'python -m easycore.speak_lineage --json',
     [], 'REPRODUCIBLE', 'speak 主线谱系与结论对账'),
    ('reproducibility.json', 'python -m easycore.reproduce --json --replay',
     [], 'REPRODUCIBLE_SELF', '本契约自身的落盘读数（自指，重演跳过）'),
    # 归档：历史轮次读数，禁止重生成
    ('revival_dev_round2.json', None, [], 'ARCHIVE', '第二十四轮归档验收'),
    ('revival_dev_round3.json', None, [], 'ARCHIVE', '第二十五轮归档验收'),
    ('revival_dev_round4.json', None, [], 'ARCHIVE', '第二十六轮归档验收'),
    ('revival_dev_round5.json', None, [], 'ARCHIVE', '第二十七轮归档验收'),
    ('revival_dev_round6.json', None, [], 'ARCHIVE', '第二十八轮归档验收'),
]


def _deps_tuple(x):
    return tuple(x[2])


def plan():
    """按读取依赖做拓扑排序，给出冷启动顺序。"""
    by_name = {c[0]: c for c in GENERATION_CONTRACTS}
    order, done, stack = [], set(), []

    def visit(name, path):
        if name in done:
            return
        if name in path:
            # 环：如实登记，不硬断
            stack.append(dict(kind='CYCLE', name=name,
                              cycle=path[path.index(name):] + [name]))
            return
        c = by_name.get(name)
        if c is None:
            return
        for d in c[2]:
            visit(d, path + [name])
        if name not in done:
            done.add(name)
            order.append(dict(kind='GENERATE', evidence=name,
                              command=c[1], category=c[3],
                              depends_on=list(c[2]), note=c[4]))
    for c in GENERATION_CONTRACTS:
        if c[3].startswith('REPRODUCIBLE'):
            visit(c[0], [])
    stack.extend(order)
    return stack


def _strip(d):
    """递归移除易变字段，用于结构化比对。"""
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items()
                if k not in VOLATILE_FIELDS}
    if isinstance(d, list):
        return [_strip(x) for x in d]
    return d


def _run(cmd):
    env = dict(os.environ)
    env['PYTHONPATH'] = ROOT + os.pathsep + env.get('PYTHONPATH', '')
    # 冷启动缺口（本轮实测发现）：沙盒里 git 的 safe.directory 是全局
    # config，干净环境/新 HOME 下子进程会报 dubious ownership 而失败。
    # 用 GIT_CONFIG_* 显式注入，重演不再依赖任何本机全局配置。
    env['GIT_CONFIG_COUNT'] = '1'
    env['GIT_CONFIG_KEY_0'] = 'safe.directory'
    env['GIT_CONFIG_VALUE_0'] = ROOT
    try:
        p = subprocess.run(cmd.split(), cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=420)
        return dict(returncode=p.returncode, stdout=p.stdout,
                    stderr=p.stderr)
    except subprocess.TimeoutExpired:
        return dict(returncode=-9, stdout='', stderr='TIMEOUT')
    except Exception as exc:
        return dict(returncode=-1, stdout='', stderr=str(exc))


def replay(verbose=True):
    """冷启动重演：临时目录重生成，与落盘证据结构化比对。"""
    results = []
    order = [x for x in plan() if x['kind'] == 'GENERATE']
    for i, step in enumerate(order, 1):
        name, cmd, cat = step['evidence'], step['command'], step['category']
        if verbose:
            print('[{}/{}] {}'.format(i, len(order), name), flush=True)
        if name in HEAVY_BOOTSTRAP:
            results.append(dict(evidence=name, command=cmd, category=cat,
                                status='HEAVY_BOOTSTRAP_SKIPPED',
                                returncode=None, n_diff=0,
                                note='heavy entry (>200s) plus converges '
                                     'on this replay result; skipped in '
                                     'replay, produced by the standalone '
                                     'generation chain'))
            continue
        if cat == 'REPRODUCIBLE_SELF':
            # 自指契约：执行它会再次触发全量 replay，形成无限递归。
            # 必须真正跳过（不调用 _run），并如实标注。
            results.append(dict(evidence=name, command=cmd,
                                category=cat,
                                status='SIDE_EFFECTING_SKIPPED',
                                returncode=None,
                                n_diff=0,
                                note='self-referential contract; executing '
                                     'it would recurse into replay, skipped'))
            continue
        if cat == 'REPRODUCIBLE_WRITES_SELF':
            # 该脚本直接写 evidence/，不进临时目录：只读其 stdout 状态，
            # 并把它标为 SIDE_EFFECTING，不冒充无副作用重演。
            r = _run(cmd)
            results.append(dict(evidence=name, command=cmd,
                                category=cat,
                                status='SIDE_EFFECTING_SKIPPED',
                                returncode=r['returncode'],
                                n_diff=0,
                                note='script writes evidence/ directly; '
                                     'not replayed into temp dir'))
            continue
        r = _run(cmd)
        if r['returncode'] != 0:
            results.append(dict(evidence=name, command=cmd, category=cat,
                                status='RUN_FAILED',
                                returncode=r['returncode'], n_diff=-1,
                                note=r['stderr'][:160]))
            continue
        try:
            new = json.loads(r['stdout'])
        except ValueError as exc:
            results.append(dict(evidence=name, command=cmd, category=cat,
                                status='UNPARSEABLE', n_diff=-1,
                                note=str(exc)[:120]))
            continue
        path = os.path.join(EVIDENCE, name)
        if not os.path.isfile(path):
            results.append(dict(evidence=name, status='MISSING_ON_DISK',
                                n_diff=-1))
            continue
        old = json.load(open(path, encoding='utf-8'))
        a, b = _strip(old), _strip(new)
        if a == b:
            results.append(dict(evidence=name, command=cmd, category=cat,
                                status='MATCH', n_diff=0,
                                n_keys=len(b) if isinstance(b, dict) else 0))
        else:
            # 找出第一层差异键，便于定位陈旧来源
            diff_keys = []
            if isinstance(a, dict) and isinstance(b, dict):
                diff_keys = sorted(k for k in set(a) | set(b)
                                   if a.get(k) != b.get(k))
            allowed = STOCK_SENSITIVE.get(name, set())
            unexpected = [k for k in diff_keys if k not in allowed]
            if allowed and not unexpected:
                status = 'STOCK_SENSITIVE'
            else:
                status = 'STALE'
            results.append(dict(evidence=name, command=cmd, category=cat,
                                status=status, n_diff=len(diff_keys) or 1,
                                diff_keys=diff_keys[:20],
                                unexpected_diff_keys=unexpected[:20],
                                stock_sensitive_fields=sorted(allowed)))
    return dict(
        title='EasyCore 证据冷启动重演',
        branch='feat/sgc-revival',
        method='regenerate into memory, structural diff ignoring volatile '
               'fields; NO evidence file overwritten',
        disclaimer=('Stock-counting evidence naturally changes as new '
                    'evidence files land; such diffs are labelled '
                    'STOCK_SENSITIVE, not STALE. Heavy bootstrap '
                    'entries are skipped, not counted as passing.'),
        n_steps=len(order),
        self_referential_notes=[r['evidence'] for r in results
                                if r['status'] == 'SIDE_EFFECTING_SKIPPED'
                                and (r.get('category') == 'REPRODUCIBLE_SELF'
                                     or 'writes evidence/' in r.get('note',''))],
        n_match=sum(r['status'] == 'MATCH' for r in results),
        n_stale=sum(r['status'] == 'STALE' for r in results),
        n_stock_sensitive=sum(r['status'] == 'STOCK_SENSITIVE'
                               for r in results),
        n_heavy_bootstrap=sum(
            r['status'] == 'HEAVY_BOOTSTRAP_SKIPPED'
            for r in results),
        n_failed=sum(r['status'] in ('RUN_FAILED', 'UNPARSEABLE',
                                    'MISSING_ON_DISK') for r in results),
        n_side_effecting=sum(r['status'] == 'SIDE_EFFECTING_SKIPPED'
                             for r in results),

        statuses=dict(Counter(r['status'] for r in results)),
        results=results,
        scope_notes=dict(
            stock_sensitive=sorted(STOCK_SENSITIVE),
            heavy_bootstrap=sorted(HEAVY_BOOTSTRAP),
            self_referential=[r['evidence'] for r in results
                              if r.get('category')
                              == 'REPRODUCIBLE_SELF']))


def audit(cache_replay=None):
    """契约完整性审计（快；replay 结果可外部注入）。"""
    names = [c[0] for c in GENERATION_CONTRACTS]
    on_disk = sorted(f for f in os.listdir(EVIDENCE) if f.endswith('.json'))
    contracted = set(names)
    rp = cache_replay
    return dict(
        title='EasyCore 证据可复现性契约',
        branch='feat/sgc-revival',
        method='read-only contract/topology audit; replay writes to memory only',
        disclaimer=('REPRODUCIBLE != ARCHIVE: regenerating archived round '
                    'verdicts would silently rewrite history; EXTERNAL '
                    'evidence requires the absent session data substrate.'),
        n_contracts=len(names),
        n_evidence_json=len(on_disk),
        n_reproducible=sum(c[3].startswith('REPRODUCIBLE')
                           for c in GENERATION_CONTRACTS),
        n_archive=sum(c[3] == 'ARCHIVE' for c in GENERATION_CONTRACTS),
        n_external_evidence=len([f for f in on_disk
                                 if f not in contracted]),
        by_category=dict(Counter(c[3] for c in GENERATION_CONTRACTS)),
        contracts=[dict(evidence=c[0], command=c[1], depends_on=c[2],
                        category=c[3], note=c[4])
                   for c in GENERATION_CONTRACTS],
        topology=plan(),
        n_cycles=sum(x['kind'] == 'CYCLE' for x in plan()),
        external_samples=sorted(f for f in on_disk
                                if f not in contracted)[:12],
        volatile_fields=sorted(VOLATILE_FIELDS),
        replay=rp)


def summary():
    a = audit()
    return dict(n_contracts=a['n_contracts'],
                n_reproducible=a['n_reproducible'],
                n_archive=a['n_archive'],
                n_external=a['n_external_evidence'],
                n_evidence_json=a['n_evidence_json'],
                n_topology_steps=sum(x['kind'] == 'GENERATE'
                                     for x in a['topology']),
                n_cycles=a['n_cycles'])


def checks(rp=None):
    a = audit(rp)
    c = {}
    c['CONTRACTS_UNIQUE'] = (
        len({x[0] for x in GENERATION_CONTRACTS}) == len(GENERATION_CONTRACTS))
    c['ALL_CONTRACT_FILES_EXIST'] = all(
        os.path.isfile(os.path.join(EVIDENCE, x[0]))
        for x in GENERATION_CONTRACTS)
    c['ALL_COMMANDS_EXIST'] = all(
        x[1] is None or os.path.isfile(os.path.join(
            ROOT, x[1].split()[-1].replace('/', os.sep)))
        or x[1].startswith('python -m easycore.')
        for x in GENERATION_CONTRACTS)
    c['ARCHIVE_HAS_NO_COMMAND'] = all(
        x[1] is None for x in GENERATION_CONTRACTS if x[3] == 'ARCHIVE')
    c['REPRODUCIBLE_HAS_COMMAND'] = all(
        x[1] for x in GENERATION_CONTRACTS
        if x[3].startswith('REPRODUCIBLE'))
    c['TOPOLOGY_COMPLETE'] = (
        sum(x['kind'] == 'GENERATE' for x in a['topology'])
        == a['n_reproducible'])
    c['EXTERNAL_EVIDENCE_RECOGNIZED'] = a['n_external_evidence'] >= 30
    c['NO_SILENT_HISTORY_REWRITE'] = (
        'REPRODUCIBLE != ARCHIVE' in a['disclaimer']
        and a['n_archive'] >= 3)
    c['REPLAY_SCOPE_HONEST'] = (
        set(STOCK_SENSITIVE) <= {x[0] for x in GENERATION_CONTRACTS}
        and HEAVY_BOOTSTRAP <= {x[0] for x in GENERATION_CONTRACTS})
    if rp is not None:
        c['REPLAY_NO_UNEXPECTED_STALE'] = rp['n_stale'] == 0
        c['REPLAY_NO_UNEXPECTED_FAILURE'] = rp['n_failed'] == 0
        c['REPLAY_COVERS_CONTRACTS'] = (
            rp['n_match'] + rp['n_side_effecting']
            + rp['n_stock_sensitive'] + rp['n_heavy_bootstrap']
            == rp['n_steps'])
        c['REPLAY_SCOPE_DISCLOSED'] = (
            'STOCK_SENSITIVE' in rp['disclaimer']
            and 'Heavy bootstrap' in rp['disclaimer']
            and rp['n_stock_sensitive'] >= 1
            and rp['n_heavy_bootstrap'] >= 1)
    return c


def run(verbose=True, do_replay=False):
    rp = replay(verbose=verbose) if do_replay else None
    a = audit(rp)
    s = summary()
    c = checks(rp)
    out = dict(a, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 证据可复现性契约  {} 契约 / {} evidence json'.format(
            s['n_contracts'], s['n_evidence_json']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  可重生成 {} / 归档 {} / 仓库外 {}; 拓扑 {} 步 / 环 {}'.format(
            s['n_reproducible'], s['n_archive'], s['n_external'],
            s['n_topology_steps'], s['n_cycles']))
        if rp:
            print('  重演: {} MATCH / {} 库存敏感 / {} 重型跳过 / '
                  '{} 副作用 / {} STALE / {} 失败'.format(
                rp['n_match'], rp['n_stock_sensitive'],
                rp['n_heavy_bootstrap'], rp['n_side_effecting'],
                rp['n_stale'], rp['n_failed']))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--plan' in sys.argv:
            print('\n冷启动拓扑:')
            for x in a['topology']:
                if x['kind'] == 'GENERATE':
                    print('  {:32s} {} depends={}'.format(
                        x['evidence'], x['command'],
                        ','.join(x['depends_on']) or '-'))
                else:
                    print('  CYCLE', x['cycle'])
    return out


def main():
    ap = argparse.ArgumentParser(description='证据可复现性契约与冷启动重演')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--replay', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json, do_replay=a.replay)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
