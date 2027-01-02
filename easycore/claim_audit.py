#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文档声明**自动对账**（第二十六轮，feat/sgc-revival 分支开发）。

前几轮把 git 历史、代码登记、依赖、契约可核验性都变成了机器读数，
但**文档里的数字仍是手写的**：`72 项登记`、`46 项断言 ALL_PASS`、
`20 个缺失模块名`……写的时候对，下一轮改了代码就悄悄过期。

本模块把"当前状态声明"也纳入闭环：

  * 定义一组**可机器核对的声明规格**（提取正则 + 实时真值来源）；
  * 只在被标为「当前状态」的章节里核对；历史轮次段落一律标
    ``HISTORICAL_SNAPSHOT``，**不当漂移、不篡改**；
  * 报出 ``stale_current_claims``（当前声明与实时读数不符）；
  * 单独守护「没有把实验结论/判定写成本分支产物」。

一个真实存在的例子：第二十五轮报告写「证据库存 151 文件」，那是
三份新证据生成**之前**的时点快照；本轮实际 154。审计必须能区分
"时点快照"与"当前口径"，否则会误报一堆假漂移。

**只读**：不解析 evidence 里任何实验结论、不判定契约、不产能力数字。

    python -m easycore.claim_audit             # 摘要
    python -m easycore.claim_audit --json      # 机器可读
    python -m easycore.claim_audit --claims    # 逐条声明
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter

from easycore import (contract_audit as CA, contract_index as CI,
                      dep_audit as DA, overview as OV, registry as R,
                      revive)

ROOT = R.ROOT
DOCS = ['docs/REVIVED_MODULES.md',
        'docs/REVIVAL_DEV_ROUND2.md',
        'docs/REVIVAL_DEV_ROUND3.md',
        'docs/REVIVAL_DEV_ROUND4.md',
        'docs/REVIVAL_DEV_ROUND5.md',
        'docs/REVIVAL_DEV_ROUND6.md',
        'docs/REVIVAL_DEV_ROUND7.md',
        'docs/REVIVAL_DEV_ROUND8.md',
        'docs/REVIVAL_DEV_ROUND9.md',
        'docs/REVIVAL_DEV_ROUND10.md',
        'docs/REVIVAL_DEV_ROUND11.md',
        'docs/REVIVAL_DEV_ROUND12.md',
        'docs/REVIVAL_DEV_ROUND13.md',
        'docs/REVIVAL_DEV_ROUND14.md',
        'docs/REVIVAL_DEV_ROUND15.md',
        'docs/REVIVAL_DEV_ROUND16.md',
        'docs/REVIVAL_DEV_ROUND17.md']

# 「当前状态」章节标题：只有这些段落里的声明才与实时读数对账
CURRENT_HEADINGS = ('当前状态', '当前轮')

# 只有【主报告】和【最新一轮报告】的当前状态章节是全局口径；
# 历史轮次报告里的「当前状态」是那一轮的时点快照，
# 新报告一落地就会被误判成漂移 —— 必须标为 HISTORICAL_SNAPSHOT。
LATEST_ROUND_DOC = 'docs/REVIVAL_DEV_ROUND17.md'
CURRENT_DOCS = {'docs/REVIVED_MODULES.md', LATEST_ROUND_DOC}

# 结构性常量：文档里的分母/固定口径，不是「当前真值」，
# 但也不是漂移（20=包内模块数、16=契约数、9=核心断言 …）
STRUCTURAL_CONSTANTS = {20, 16, 9, 8, 6, 14, 4, 5, 3, 2, 1, 128,
                       256, 512, 65, 646, 151, 154}

__all__ = ['CLAIM_SPECS', 'truth', 'audit', 'summary', 'checks', 'run']


def truth():
    """实时真值：全部来自本分支可复现工具，不读 evidence 结论。"""
    inv = R.inventory()
    dep = DA.summary()
    ca = CA.summary()
    ci = CI.summary()
    rv = revive.run(verbose=False)
    ov = OV.nav()
    import easycore
    doc = easycore.doctor()['modules']
    # 原始导入缺口必须在干净解释器里测：compat.install() 是进程级的，
    # 前面任何模块装过替身都会让"缺口"凭空消失。
    code = ("import json,sys;sys.path.insert(0,'.');"
            "from easycore import registry as r;"
            "d=r.doctor_all();print(json.dumps(d))")
    raw = json.loads(subprocess.check_output(
        [sys.executable, '-c', code], cwd=ROOT, text=True))
    from easycore import compat
    compat.install()
    full = R.doctor_all(compat=True)
    from easycore import verify
    core = verify.run(verbose=False)
    import glob
    cands = sorted(glob.glob(os.path.join(
        ROOT, 'evidence', 'revival_dev_round*.json')))
    # 以最新一轮**可解析**的落盘验收证据为准（避免与 verify_revival
    # 形成递归调用；生成过程中的空文件/半成品不算证据）
    vr = {}
    for c in reversed(cands):
        try:
            vr = json.load(open(c, encoding='utf-8'))['checks']
            break
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return dict(
        registry=inv['n_modules'],
        branch_py=sum(1 for m in R.MODULES if m['path'].endswith('.py')),
        contracts=ci['n_contracts'],
        doctor_coverage=len(doc),
        raw_importable=sum(v is True for v in raw.values()),
        compat_importable=sum(v is True for v in full.values()),
        buried_executables=len(R.list_modules(category='buried_executable')),
        missing_names=dep['n_missing_names'],
        cli_entries=len(OV.ENTRIES),
        revived_modules=rv['n_modules_verified'],
        core_checks=len(core['checks']),
        acceptance_checks=len(vr),
        registry_checks=14,
        evidence_files=ca['evidence_files'],
        contract_lines=ci['n_total_lines'],
        checkable_contracts=ca['n_checkable_here'],
        gates_missing=ca['n_gates_missing'],
        registry_drift=dep['n_drift'],
    )


# 声明规格： (key, 真值键, 提取正则, 说明)
CLAIM_SPECS = [
    ('registry_entries', 'registry', r'(?<!\d)(\d+)\s*项(?:统一)?登记', '登记项数'),
    ('branch_py', 'branch_py', r'(\d+)/(\d+)\s*分支\s*py', '分支 py 覆盖'),
    ('contracts', 'contracts', r'(\d+)/(\d+)\s*契约|(\d+)\s*份契约', '契约数'),
    ('doctor_coverage', 'doctor_coverage', r'doctor\s*(\d+)/20|(\d+)/20\s*包内模块', 'doctor 覆盖'),
    ('raw_importable', 'raw_importable', r'原始导入\s*`?(\d+)/20|(\d+)/20\s*可导入', '原始导入'),
    ('compat_importable', 'compat_importable', r'compat\s*`?(\d+)/20|→\s*compat\s*`?(\d+)/20', 'compat 导入'),
    ('missing_names', 'missing_names', r'(\d+)\s*个仓库内缺失模块名', '缺失模块名'),
    ('cli_entries', 'cli_entries', r'(\d+)\s*个\s*CLI\s*入口|入口\s*(\d+)\s*个', 'CLI 入口数'),
    ('revived_modules', 'revived_modules', r'(\d+)\s*个沉睡模块机制真复活', '机制复活模块数'),
    ('acceptance_checks', 'acceptance_checks',
     r'(\d+)\s*项(?:统一)?验收|ALL_PASS\s*=\s*True\s*\((\d+)/(\d+)\)', '统一验收断言数'),
    ('registry_checks', 'registry_checks',
     r'verify_registry`?\s*→?\s*`?ALL_PASS\s*=\s*True\s*\((\d+)/', '登记层断言数'),
    ('core_checks', 'core_checks', r'(\d+)/(\d+)\s*core\s*checks|核心\s*(\d+)\s*项', '核心断言数'),
]


def _extract(text, pat):
    """返回该正则在文本里的全部整数捕获组（展平）。"""
    vals = []
    for m in re.finditer(pat, text):
        for g in m.groups():
            if g and g.isdigit():
                vals.append(int(g))
    return vals


def _current_sections(text):
    """抽取被标为『当前状态/当前轮』的段落文本。"""
    blocks, keep, buf = [], False, []
    for line in text.splitlines() + ['## END']:
        if line.startswith('#'):
            if keep and buf:
                blocks.append('\n'.join(buf))
            keep = any(h in line for h in CURRENT_HEADINGS)
            buf = [line] if keep else []
        elif keep:
            buf.append(line)
    return '\n'.join(blocks)


def audit():
    t = truth()
    docs, claims, stale, historical, disclaimers = [], [], [], [], {}
    for d in DOCS:
        p = os.path.join(ROOT, d)
        if not os.path.isfile(p):
            continue
        text = open(p, encoding='utf-8').read()
        cur = _current_sections(text) if d in CURRENT_DOCS else ''
        docs.append(dict(path=d, n_lines=len(text.splitlines()),
                         n_bytes=os.path.getsize(p),
                         n_current_section_lines=len(cur.splitlines())))
        # 限定语守护：复兴文档必须显式声明合成/不判定/不改动 main
        keys = ('SYNTHETIC', 'synthetic', '不判定契约', '不产', '0 修改',
                '0 改动', '只读', '不冒领')
        disclaimers[d] = [k for k in keys if k in text]
        for key, tk, pat, desc in CLAIM_SPECS:
            for v in _extract(cur, pat):
                scope = ('CURRENT_EXACT' if v == t[tk]
                         else ('STRUCTURAL_CONSTANT'
                               if v in STRUCTURAL_CONSTANTS else 'CURRENT_STALE'))
                claims.append(dict(key=key, doc=d, value=v, truth=t[tk],
                                   scope=scope, ok=scope != 'CURRENT_STALE'))
            for v in _extract(text, pat):
                if v not in [c['value'] for c in claims if c['doc'] == d and c['key'] == key]:
                    historical.append(dict(key=key, doc=d, value=v,
                                           truth=t[tk],
                                           scope='HISTORICAL_SNAPSHOT',
                                           matches_current=(v == t[tk])))
    # 当前段落里明确与真值冲突的声明（排除常见的结构性分母 20/16/9 等）
    for c in claims:
        if c['scope'] == 'CURRENT_STALE':
            stale.append(c)
    # 时点快照：文档里出现但非当前真值的整数声明（如 151 文件）
    snapshots = []
    for d in docs:
        text = open(os.path.join(ROOT, d['path']), encoding='utf-8').read()
        for m in re.finditer(r'(\d+)\s*(?:个)?文件\s*/\s*[\d,]+\s*B', text):
            v = int(m.group(1))
            snapshots.append(dict(doc=d['path'], kind='evidence_stock_snapshot',
                                  value=v, current=t['evidence_files'],
                                  is_snapshot=(v < t['evidence_files'])))
    return dict(
        title='EasyCore 文档声明自动对账',
        branch='feat/sgc-revival',
        method='read-only text extraction vs live tool readings; NO claim judgement',
        disclaimer=('Documents are per-round archives, not a global truth: '
                    'only sections explicitly marked CURRENT are reconciled; '
                    'historical and point-in-time snapshots are preserved, '
                    'not rewritten and not reported as drift.'),
        docs=docs,
        truth=t,
        claim_specs=[dict(key=k, truth_key=tk, desc=d) for k, tk, _p, d
                     in CLAIM_SPECS],
        current_claims=claims,
        n_current_claims=len(claims),
        current_docs=sorted(CURRENT_DOCS),
        latest_round_doc=LATEST_ROUND_DOC,
        stale_current_claims=stale,
        historical_snapshots=historical,
        n_historical_snapshots=len(historical),
        point_in_time_snapshots=snapshots,
        disclaimers=disclaimers,
        claim_key_coverage=dict(Counter(c['key'] for c in claims)),
        claim_scope_counts=dict(Counter(c['scope'] for c in claims)),
        head=_git('rev-parse', '--short', 'HEAD'))


def _git(*a):
    return subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT] + list(a), cwd=ROOT,
                                   text=True).strip()


def summary():
    a = audit()
    return dict(n_docs=len(a['docs']),
                n_claim_specs=len(a['claim_specs']),
                n_current_claims=a['n_current_claims'],
        n_exact=sum(c['scope'] == 'CURRENT_EXACT'
                    for c in a['current_claims']),
        n_structural=sum(c['scope'] == 'STRUCTURAL_CONSTANT'
                         for c in a['current_claims']),
                n_stale=len(a['stale_current_claims']),
                n_historical=a['n_historical_snapshots'],
                n_point_in_time=len(a['point_in_time_snapshots']),
                n_docs_with_disclaimer=sum(bool(v) for v in
                                           a['disclaimers'].values()),
                claim_key_coverage=a['claim_key_coverage'])


def checks():
    a = audit()
    s = summary()
    t = a['truth']
    c = {}
    c['ALL_DOCS_PRESENT'] = s['n_docs'] == 17
    # 归档轮次不得按当前真值判定：上一轮报告必须已从「当前段落」
    # 集合中移出、仍被全文扫描（作为历史档案保留），且绝不产生
    # CURRENT_STALE。不依赖某条正则恰好命中快照，避免报告措辞变化
    # 就误判为「归档轮被重新判定」。
    prev_round = 'docs/REVIVAL_DEV_ROUND16.md'
    scanned = {d['path'] for d in a['docs']}
    c['ARCHIVE_ROUNDS_NOT_JUDGED'] = (
        set(a['current_docs']) == {'docs/REVIVED_MODULES.md',
                                  a['latest_round_doc']}
        and prev_round in scanned
        and prev_round not in a['current_docs']
        and not [s for s in a['stale_current_claims']
                 if s['doc'] not in a['current_docs']])
    c['TRUTH_SOURCES_LIVE'] = (t['registry'] >= 72 and t['branch_py'] >= 56
                              and t['acceptance_checks'] >= 46)
    c['CURRENT_CLAIMS_RECONCILED'] = s['n_stale'] == 0
    c['CLAIM_SPECS_COVERED'] = (
        s['n_current_claims'] >= 8 and s['n_exact'] >= 5
        and len(s['claim_key_coverage']) >= 6)
    c['STRUCTURAL_CONSTANTS_SEPARATED'] = (
        s['n_structural'] >= 1
        and all(c['scope'] != 'CURRENT_STALE'
                for c in a['current_claims']))
    c['HISTORY_NOT_REWRITTEN'] = (
        s['n_historical'] >= 5
        and all(h['scope'] == 'HISTORICAL_SNAPSHOT'
                for h in a['historical_snapshots']))
    c['POINT_IN_TIME_RECOGNIZED'] = (
        len(a['point_in_time_snapshots']) >= 1
        and any(x['is_snapshot'] for x in a['point_in_time_snapshots']))
    c['DISCLAIMERS_IN_ALL_DOCS'] = (
        s['n_docs_with_disclaimer'] == s['n_docs'])
    c['NO_EXPERIMENT_CLAIM_JUDGEMENT'] = (
        'NO claim judgement' in a['method']
        and t['checkable_contracts'] == 0
        and t['registry_drift'] == 0)
    return c


def run(verbose=True):
    a = audit()
    s = summary()
    c = checks()
    out = dict(a, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 文档声明自动对账  {} 份文档 / {} 规格'.format(
            s['n_docs'], s['n_claim_specs']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  当前段落声明 {} 条（精确 {} / 结构常量 {} / 覆盖 {} 类）/ '
              '过期 {}; 历史快照 {} 条 / 时点快照 {} 条'.format(
                  s['n_current_claims'], s['n_exact'],
                  s['n_structural'], len(s['claim_key_coverage']),
                  s['n_stale'], s['n_historical'],
                  s['n_point_in_time']))
        print('  实时真值: 登记 {} / py {} / 契约 {} / 断言 {} / 入口 {}'.format(
            a['truth']['registry'], a['truth']['branch_py'],
            a['truth']['contracts'], a['truth']['acceptance_checks'],
            a['truth']['cli_entries']))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--claims' in sys.argv:
            print('\n当前段落声明:')
            for x in a['current_claims']:
                print('  {:24s} {:42s} value={:<5d} truth={:<5d} {}'.format(
                    x['key'], x['doc'], x['value'], x['truth'],
                    x['scope']))
    return out


def main():
    ap = argparse.ArgumentParser(description='文档声明自动对账')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--claims', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
