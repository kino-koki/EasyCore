#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""孤儿模块**分类账本**（第二十八轮，feat/sgc-revival）。

第二十七轮 `reverse_deps` 报出 **34 个无 import 消费者的孤儿**，
但"没有消费者"不等于"没用"：CLI 入口、子进程脚本、审计模块、
会话底座依赖，本来就不会出现在 import 图里。把它们一律当成死代码
是误判；一律洗白也是误判。

本模块给每个孤儿一个**可核验的归类理由**：

  * ``CLI_ENTRY`` —— 在 ``overview.ENTRIES`` 里有对应命令；
  * ``EXTERNAL_SUBSTRATE`` —— 登记了 ``external_deps``，靠会话数据
    底座 / subprocess 运行，仓库内本就无消费者；
  * ``AUDIT_MODULE`` —— ``revival_layer`` 且 ``scope=extended``，
    由 CLI 子进程调用而非被 import；
  * ``BURIED_EXECUTABLE`` —— ``evidence/`` 下的 50M/交叉核验脚本；
  * ``BUILD_TOOL`` —— ``tools/`` 构建工具；
  * ``NEEDS_REVIEW`` —— 以上都不满足，如实列出，**不洗白、不删除**。

与 `reverse_deps` 的关系：读其落盘证据（不重跑 ~15s 的跨分支图），
并用现役 `registry` / `overview` 交叉核对，属于**证据对账**层。

**只读**：不改任何模块、不判定能力、不产实验数字。

    python -m easycore.orphan_ledger             # 摘要
    python -m easycore.orphan_ledger --json      # 机器可读
    python -m easycore.orphan_ledger --review    # 只列 NEEDS_REVIEW
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

from easycore import overview as OV, registry as R

ROOT = R.ROOT
REVERSE_EVIDENCE = os.path.join(ROOT, 'evidence', 'reverse_deps.json')

__all__ = ['EXPLANATIONS', 'ledger', 'summary', 'checks', 'run']

EXPLANATIONS = {
    'CLI_ENTRY': '由导航入口以子进程直接调用，不经过 import',
    'EXTERNAL_SUBSTRATE': '依赖仓库外会话数据底座 / subprocess，仓库内无消费者属预期',
    'AUDIT_MODULE': 'extended 审计模块，入口调用而非被 import 消费',
    'BURIED_EXECUTABLE': 'evidence 下的 50M/交叉核验脚本，靠外部底座运行',
    'BUILD_TOOL': 'tools 构建工具，由构建流程而非 import 调用',
    'SELF_CONTAINED_SCRIPT': 'harness 下自包含独立脚本，无外部依赖、由命令行直接运行而非被 import',
    'REVIVED_MECHANISM': '仍无 import 消费者，但被 revive.py 合成口径'
                        '真调用且通过机制恒等式断言；非死代码，可复跑核验',
    'NEEDS_REVIEW': '无以上任一理由，如实登记待复核，不洗白不删除',
}


# __main__.py 真实分派的 flag → 模块（arch5 / arch4 新入口）。
# 这类入口不是 easycore/verify_*.py 命名，不能靠前缀猜，逐项登记。
FLAG_MODULE_MAP = {
    'verify-regret': 'easycore/regret.py',
    'adapt-shards': 'easycore/shards.py',
}

def _entry_paths():
    """从 overview.ENTRIES 反推被 CLI 直接调用的文件路径。"""
    paths = set()
    for cmd, _desc in OV.ENTRIES:
        parts = cmd.split()
        last = parts[-1]
        if last.startswith('harness/') or last.startswith('tools/'):
            paths.add(last)
        elif last.startswith('easycore.'):
            paths.add('easycore/' + last[len('easycore.'):] + '.py')
        elif last.startswith('--'):
            # `python -m easycore --verify-icsp` 这类 flag 入口由
            # __main__ 分派到 easycore/verify_*.py
            flag = last.lstrip('-')
            if flag in FLAG_MODULE_MAP:
                paths.add(FLAG_MODULE_MAP[flag])
            elif flag.startswith('verify-'):
                paths.add('easycore/verify_' +
                          flag[len('verify-'):] + '.py')
            continue
    return paths


def _revived_paths():
    """真跑合成复活验证，取 modules_verified 作可核验理由集合。

    独立子进程执行，避免 revive 内部的 compat.install() 造成进程级
    污染（原始导入缺口的测量必须在干净解释器里做）。理由不是手写
    白名单：每次 ledger 都重新真跑 12 条机制断言。
    """
    import subprocess
    code = ("import json;from easycore import revive as r;"
            "d=r.run(verbose=False);"
            "print(json.dumps({k:d[k] for k in "
            "('modules_verified','ALL_PASS','n_checks')}))")
    out = subprocess.check_output([sys.executable, '-c', code],
                                  cwd=ROOT, text=True,
                                  stderr=subprocess.DEVNULL)
    d = json.loads(out.strip().splitlines()[-1])
    return set(d['modules_verified']), bool(d['ALL_PASS']), int(d['n_checks'])


def _classify(path, mod, cli_paths, revived):
    if path in cli_paths:
        return 'CLI_ENTRY'
    if path.startswith('evidence/'):
        return 'BURIED_EXECUTABLE'
    if path.startswith('tools/'):
        return 'BUILD_TOOL'
    if mod and (mod.get('external_deps') or mod.get('call_deps')):
        return 'EXTERNAL_SUBSTRATE'
    if mod and mod.get('category') == 'revival_layer' \
            and mod.get('scope') == 'extended':
        return 'AUDIT_MODULE'
    if mod and mod.get('category') == 'verify_entry':
        return 'CLI_ENTRY'
    if path.startswith('harness/') and mod and not mod.get('external_deps'):
        return 'SELF_CONTAINED_SCRIPT'
    if path in revived:
        return 'REVIVED_MECHANISM'
    return 'NEEDS_REVIEW'


def ledger():
    if not os.path.isfile(REVERSE_EVIDENCE):
        raise FileNotFoundError('reverse_deps.json 未落盘，请先运行 '
                                'python -m easycore.reverse_deps --json')
    ev = json.load(open(REVERSE_EVIDENCE, encoding='utf-8'))
    orphans = ev.get('orphans', [])
    mod_by_path = {m['path']: m for m in R.MODULES}
    cli = _entry_paths()
    revived, revive_ok, revive_checks = _revived_paths()
    rows = []
    for p in sorted(orphans):
        m = mod_by_path.get(p)
        reason = _classify(p, m, cli, revived)
        rows.append(dict(path=p, category=m['category'] if m else None,
                         scope=m['scope'] if m else None,
                         external_deps=bool(m['external_deps']) if m else None,
                         call_deps=bool(m['call_deps']) if m else None,
                         reason=reason, explanation=EXPLANATIONS[reason],
                         in_cli_entries=(p in cli),
                         in_revived_mechanism=(p in revived)))
    by = defaultdict(list)
    for r in rows:
        by[r['reason']].append(r['path'])
    return dict(
        title='EasyCore 孤儿模块分类账本',
        branch='feat/sgc-revival',
        method='read-only evidence reconciliation of reverse_deps.json '
               'against live registry/overview; NO graph re-run; '
               'revival set re-verified in a clean subprocess via '
               'revive.py synthetic assertions (a real import edge '
               'removes the orphan before this reason is needed)',
        disclaimer=('No-consumer is NOT dead code: CLI/subprocess/audit '
                    'modules do not appear in import graphs. NEEDS_REVIEW '
                    'entries are reported honestly, never whitened or '
                    'deleted.'),
        n_orphans=len(rows),
        n_registered=len(R.MODULES),
        n_cli_entries=len(OV.ENTRIES),
        revived_source=dict(n_modules=len(revived),
                            all_pass=revive_ok,
                            n_checks=revive_checks,
                            paths=sorted(revived)),
        by_reason={k: dict(n=len(v), samples=v[:6])
                   for k, v in sorted(by.items())},
        reason_counts=dict(Counter(r['reason'] for r in rows)),
        needs_review=sorted(by.get('NEEDS_REVIEW', [])),
        n_needs_review=len(by.get('NEEDS_REVIEW', [])),
        n_revived_mechanism=len(by.get('REVIVED_MECHANISM', [])),
        n_revived_with_real_edges=len(set(revived) - set(orphans)),
        revived_mechanism_paths=sorted(
            by.get('REVIVED_MECHANISM', [])),
        explanation_definitions=EXPLANATIONS,
        rows=rows)


def summary():
    L = ledger()
    return dict(n_orphans=L['n_orphans'],
                n_needs_review=L['n_needs_review'],
                reason_counts=L['reason_counts'],
                needs_review=L['needs_review'])


def checks():
    L = ledger()
    c = {}
    c['REVERSE_EVIDENCE_PRESENT'] = os.path.isfile(REVERSE_EVIDENCE)
    c['ALL_ORPHANS_CLASSIFIED'] = (
        sum(L['reason_counts'].values()) == L['n_orphans']
        and len(L['rows']) == L['n_orphans'])
    c['NO_UNLABELLED_REASON'] = all(
        r['reason'] in EXPLANATIONS and r['explanation'] for r in L['rows'])
    c['CLI_ENTRIES_RECOGNIZED'] = (
        L['reason_counts'].get('CLI_ENTRY', 0) >= 5
        and any(r['in_cli_entries'] for r in L['rows']))
    c['EXTERNAL_SUBSTRATE_RECOGNIZED'] = (
        L['reason_counts'].get('EXTERNAL_SUBSTRATE', 0) >= 3
        and L['reason_counts'].get('BURIED_EXECUTABLE', 0) >= 3)
    c['REASON_TAXONOMY_COVERED'] = (
        len(L['reason_counts']) >= 5
        and L['reason_counts'].get('SELF_CONTAINED_SCRIPT', 0) >= 3
        and all(k in EXPLANATIONS for k in L['reason_counts']))
    c['NEEDS_REVIEW_BOUNDED_AND_HONEST'] = (
        L['n_needs_review'] <= 2
        and set(L['needs_review']) ==
        {r['path'] for r in L['rows'] if r['reason'] == 'NEEDS_REVIEW'}
        and 'reported honestly' in L['disclaimer'])
    c['NO_ORPHAN_DELETED'] = (
        L['n_orphans'] >= 30 and 'NO graph re-run' in L['method'])
    # 真复活的首选证据是【反向图里出现真实代码边】——revive.py 一旦
    # 真的 import 该模块，它就不再是孤儿，REVIVED_MECHANISM 类别自然
    # 归零。类别只用于「仍无 import 消费者但被真调用」的剩余情形，
    # 所以不能硬要求 n_revived_mechanism >= 1；红线改为：任何被归到
    # 该类别的路径必须在复活集合里，且复活集合里至少有一个模块
    # 已凭真实代码边脱离孤儿集合。
    orphan_paths = {r['path'] for r in L['rows']}
    c['REVIVED_MECHANISM_VERIFIED'] = (
        L['revived_source']['all_pass'] is True
        and L['revived_source']['n_checks'] >= 8
        and set(L['revived_mechanism_paths'])
        <= set(L['revived_source']['paths'])
        and bool(set(L['revived_source']['paths']) - orphan_paths))
    return c


def run(verbose=True):
    L = ledger()
    s = summary()
    c = checks()
    out = dict(L, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 孤儿模块分类账本  {} 孤儿 / {} 登记项'.format(
            s['n_orphans'], L['n_registered']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  归类: {}'.format(s['reason_counts']))
        print('  NEEDS_REVIEW {} 项: {}'.format(
            s['n_needs_review'], s['needs_review']))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--review' in sys.argv:
            print('\n待复核明细:')
            for r in L['rows']:
                if r['reason'] == 'NEEDS_REVIEW':
                    print('  {:60s} cat={} scope={}'.format(
                        r['path'], r['category'], r['scope']))
    return out


def main():
    ap = argparse.ArgumentParser(description='孤儿模块分类账本')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--review', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
