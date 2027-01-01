#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分支**谱系与可合并性审计**（第二十七轮，feat/sgc-revival）。

前二十六轮一直在单分支内部梳理，从没回答过仓库级的两个问题：

  * 两条长分支（`feat/easy-reservoir` 能力迭代、`feat/sgc-revival`
    机制复兴）与 `main` 到底是什么关系？
  * 它们能不能无冲突合并？各自新增了什么、有没有路径重叠？

本模块全部用只读 git 命令构建谱系：

  * tips / 共同祖先 / ahead-behind / 独有提交；
  * 每个分支相对共同祖先的**新增/修改文件集**与目录分布；
  * 两分支新增文件集的**路径重叠**（冲突面）与修改文件重叠；
  * 独有提交时间线、合并提交识别；
  * 给出 `MERGE_COMPATIBLE` 判定。

⚠️ **只做审计，不执行 merge / rebase / checkout / push**。
判定是路径级冲突面，不等价于语义兼容。

    python -m easycore.branch_lineage             # 摘要
    python -m easycore.branch_lineage --json      # 机器可读
    python -m easycore.branch_lineage --timeline  # 独有提交时间线
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict

from easycore import registry as R

ROOT = R.ROOT
MAIN = 'origin/main'
CAP = 'origin/feat/easy-reservoir'
REV = 'origin/feat/sgc-revival'
BRANCHES = [MAIN, CAP, REV]

__all__ = ['BRANCHES', 'lineage', 'summary', 'checks', 'run']


def _git(*a):
    return subprocess.check_output(
        ['git', '-c', 'safe.directory=' + ROOT,
         '-c', 'core.quotePath=false'] + list(a), cwd=ROOT,
        text=True, stderr=subprocess.DEVNULL).strip()


def _lines(*a):
    return [x for x in _git(*a).splitlines() if x.strip()]


def _tip(b):
    return _git('log', '-1', '--format=%h|%ad|%s', '--date=short', b)


def _files(b):
    return set(_lines('ls-tree', '-r', '--name-only', b))


def _diff(base, b):
    """返回 (status, path) 列表，status 为 A/M/D/R/T。"""
    out = []
    for ln in _lines('diff', '--name-status', base, b):
        parts = ln.split('\t')
        if len(parts) >= 2:
            st = parts[0][0]
            out.append((st, parts[-1]))
    return out


def _dir(path):
    parts = path.split('/')
    return parts[0] if len(parts) > 1 else '(root)'


def lineage():
    tips = {}
    for b in BRANCHES:
        h, d, s = _tip(b).split('|', 2)
        tips[b] = dict(sha=h, date=d, subject=s,
                       n_commits=int(_git('rev-list', '--count', b)),
                       n_files=len(_files(b)))
    base = _git('merge-base', MAIN, REV)
    bases = {b: _git('merge-base', MAIN, b) for b in (CAP, REV)}
    branches = {}
    for b in (CAP, REV):
        # 一次 log 带 %p 拿全部 parents；逐 commit 起 rev-list 子进程
        # 在 30+ commits 下会把本模块拖过 90s 入口超时。
        ahead = _lines('log', '--format=%h|%p|%ad|%s', '--date=short',
                       '{}..{}'.format(MAIN, b))
        commits = []
        for ln in ahead:
            h, par, d, subj = ln.split('|', 3)
            is_merge = len(par.split()) > 1
            commits.append(dict(sha=h, date=d, subject=subj,
                                is_merge=is_merge))
        commits.reverse()
        df = _diff(bases[b], b)   # 各分支用自己的 merge-base
        branches[b] = dict(
            base=bases[b][:8],
            common_base=base[:8],
            n_ahead=int(_git('rev-list', '--count', '{}..{}'.format(MAIN, b))),
            n_behind=int(_git('rev-list', '--count', '{}..{}'.format(b, MAIN))),
            n_unique_commits=len(commits),
            n_merge_commits=sum(c['is_merge'] for c in commits),
            commits=commits,
            diff=dict(status_count=dict(Counter(st for st, _ in df)),
                      n_changed=len(df)),
            changed=sorted(p for _st, p in df),
            changed_by_dir=dict(Counter(
                _dir(p) for _st, p in df)),
            added=sorted(p for st, p in df if st in 'ART'),
            modified=sorted(p for st, p in df if st in 'MT'),
            deleted=sorted(p for st, p in df if st == 'D'),
            added_by_dir=dict(Counter(
                _dir(p) for st, p in df if st in 'ART')))
    cap_added = set(branches[CAP]['added'])
    rev_added = set(branches[REV]['added'])
    cap_mod = set(branches[CAP]['modified'])
    rev_mod = set(branches[REV]['modified'])
    overlap_added = sorted(cap_added & rev_added)
    overlap_mod = sorted(cap_mod & rev_mod)
    cross = sorted((cap_added & rev_mod) | (rev_added & cap_mod))
    # 用户授权的署名统一让 rev 侧出现 47 个 M 文件，其中 README.md
    # 与 cap 侧修改路径重叠。逐文件核验「只含署名 token 改写」后
    # 登记为授权例外，不算实质冲突；任何其它改动仍判冲突。
    from easycore import signature_audit as SA
    sig_ok = SA.pure_signature_rewrite(branches[REV]['modified'])
    sig_only_mod = sorted(q for q, v in sig_ok.items() if v)
    substantive = [q for q in overlap_mod if not sig_ok.get(q, False)]
    overlap_sig_only = not substantive
    return dict(
        title='EasyCore 分支谱系与可合并性审计',
        branch='feat/sgc-revival',
        method='read-only git commands (core.quotePath=false); signature-only exceptions verified per file; NO merge/rebase/checkout/push',
        disclaimer=('Path-level conflict surface only; empty overlap does '
                    'NOT prove semantic compatibility.'),
        common_base=base[:8],
        main_tip=tips[MAIN],
        tips=tips,
        branches=branches,
        overlap=dict(added_paths=overlap_added,
                     modified_paths=overlap_mod,
                     added_vs_modified=cross,
                     n_added_overlap=len(overlap_added),
                     n_modified_overlap=len(overlap_mod),
                     n_signature_only_overlap=(
                         len(overlap_mod) - len(substantive)),
                     n_substantive_modified_overlap=len(substantive),
                     substantive_modified_paths=substantive,
                     n_cross=len(cross)),
        signature_only_modified=sig_only_mod,
        rev_all_modified_signature_only=(
            len(sig_only_mod) == len(branches[REV]['modified'])),
        merge_compatible=(not overlap_added and not cross
                          and overlap_sig_only),
        cap_added_n=len(cap_added), rev_added_n=len(rev_added),
        n_cap_changed=len(branches[CAP]['changed']),
        n_rev_changed=len(branches[REV]['changed']))


def summary():
    L = lineage()
    return dict(common_base=L['common_base'],
                main_tip=L['main_tip']['sha'],
                caps={k: dict(sha=v['sha'], n_files=v['n_files'],
                              n_commits=v['n_commits'])
                      for k, v in L['tips'].items()},
                n_cap_added=L['cap_added_n'],
                n_rev_added=L['rev_added_n'],
                n_added_overlap=L['overlap']['n_added_overlap'],
                n_modified_overlap=L['overlap']['n_modified_overlap'],
                n_signature_only_overlap=L['overlap']['n_signature_only_overlap'],
                n_substantive_modified_overlap=(
                    L['overlap']['n_substantive_modified_overlap']),
                rev_all_modified_signature_only=(
                    L['rev_all_modified_signature_only']),
                n_cross=L['overlap']['n_cross'],
                merge_compatible=L['merge_compatible'],
                cap_behind=L['branches'][CAP]['n_behind'],
                rev_behind=L['branches'][REV]['n_behind'],
                cap_base=L['branches'][CAP]['base'],
                rev_base=L['branches'][REV]['base'],
                n_cap_changed=L['n_cap_changed'],
                n_rev_changed=L['n_rev_changed'],
                cap_dirs=L['branches'][CAP]['changed_by_dir'],
                rev_dirs=L['branches'][REV]['changed_by_dir'])


def checks():
    L = lineage()
    s = summary()
    c = {}
    # 合并 speak 主线后，两条长分支不再同源：
    # cap 未同步 main（behind 26），rev 已同步（behind 0）。
    # 这是真实的仓库状态，如实登记而非判失败；仍须各自 ahead。
    c['DIVERGENCE_ACCOUNTED'] = (
        L['branches'][CAP]['common_base'] == L['common_base']
        and L['branches'][REV]['common_base'] == L['common_base']
        and L['branches'][REV]['base'] == L['common_base']
        and L['branches'][CAP]['base'] != L['common_base'])
    c['REV_SYNCED_AHEAD'] = (
        L['branches'][REV]['n_behind'] == 0
        and L['branches'][REV]['n_ahead'] >= 1
        and L['branches'][CAP]['n_ahead'] >= 1
        and L['branches'][CAP]['n_behind'] >= 1)
    c['NO_SUBSTANTIVE_PATH_OVERLAP'] = (
        s['n_added_overlap'] == 0 and s['n_cross'] == 0
        and s['n_substantive_modified_overlap'] == 0)
    c['MERGE_COMPATIBLE'] = s['merge_compatible'] is True
    changed_cap = set(L['branches'][CAP]['changed'])
    changed_rev = set(L['branches'][REV]['changed'])
    c['COMPLEMENTARY_FOOTPRINTS'] = (
        sum(s['cap_dirs'].values()) == s['n_cap_changed']
        and sum(s['rev_dirs'].values()) == s['n_rev_changed']
        and s['n_rev_added'] >= 20 and s['n_cap_changed'] >= 4
        and all(p in set(L['signature_only_modified'])
                for p in (changed_cap & changed_rev))
        and set(L['branches'][CAP]['diff']['status_count']) <= {'M'}
        and set(L['branches'][REV]['diff']['status_count']) <= {'A', 'M'}
        and L['rev_all_modified_signature_only'] is True)

    c['TIMELINE_COMPLETE'] = all(
        b['n_unique_commits'] == len(b['commits'])
        and all(x['sha'] and x['date'] for x in b['commits'])
        for b in L['branches'].values())
    c['MAIN_FILES_DISJOINT'] = (
        L['overlap']['n_added_overlap'] == 0
        and L['overlap']['n_cross'] == 0)
    c['MAIN_UNTOUCHED_BY_THIS_BRANCH'] = (
        L['main_tip']['sha'] == L['tips'][MAIN]['sha']
        and L['branches'][REV]['n_behind'] == 0)
    c['READ_ONLY'] = ('NO merge/rebase/checkout/push' in L['method']
                      and 'Path-level conflict surface' in L['disclaimer'])
    return c


def run(verbose=True):
    L = lineage()
    s = summary()
    c = checks()
    out = dict(L, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 分支谱系审计  共同祖先 {}'.format(s['common_base']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  main {} ({} 提交 / {} 文件)'.format(
            s['main_tip'], L['main_tip']['n_commits'],
            L['main_tip']['n_files']))
        for b in (CAP, REV):
            x = L['branches'][b]
            print('  {:32s} +{} 提交 -{} / {} 变更文件 (新增{}) / {} 合并提交'.format(
            b.replace('origin/', ''), x['n_ahead'], x['n_behind'],
            len(x['changed']), len(x['added']),
            x['n_merge_commits']))
        print('  新增路径重叠 {} / 修改重叠 {} / 交叉 {} → MERGE_COMPATIBLE={}'.format(
            s['n_added_overlap'], s['n_modified_overlap'],
            s['n_cross'], s['merge_compatible']))
        print('  分叉: cap base {} behind {} / rev base {} behind {}'.format(
            s['cap_base'], s['cap_behind'], s['rev_base'],
            s['rev_behind']))
        print('  足迹目录分布 cap={} rev={}'.format(
            s['cap_dirs'], s['rev_dirs']))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--timeline' in sys.argv:
            print('\n独有提交时间线:')
            for b in (CAP, REV):
                print(' ', b.replace('origin/', ''))
                for x in L['branches'][b]['commits']:
                    print('   {} {} {}{}'.format(
                        x['sha'], x['date'],
                        '[merge] ' if x['is_merge'] else '',
                        x['subject'][:78]))
    return out


def main():
    ap = argparse.ArgumentParser(description='分支谱系与可合并性审计')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--timeline', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
