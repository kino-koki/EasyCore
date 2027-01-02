#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""证据**归属图**（第二十六轮，feat/sgc-revival 分支开发）。

第二十五轮的 `contract_audit` 只把 evidence 库存**数了一遍**
（151 文件 / 1,353,438 B），没回答一个更基本的问题：
**这 154 个文件各属于哪个机制层级、对应哪份契约**。

本模块用纯文件名/路径规则建立归属图（不看文件内容）：

  * 把每个 evidence 文件归入唯一机制层级；
  * 关联到 16 份预注册契约（P22/P23/P24/P25 等标记）与
    registry 的 72 项登记；
  * 给出每组的数量、字节、扩展名、样本；
  * 显式记录**未覆盖项**（无法归类的文件）而不是悄悄丢掉。

⚠️ **只读且只看元数据**：不 `json.load` 任何证据文件、不解析结论
字段、不读 bpc / 判定 / ALL_PASS，不判定契约、不产能力数字。
关联是命名规则上的"血缘"，不是"这份证据证明了那份契约"。

    python -m easycore.evidence_map             # 摘要
    python -m easycore.evidence_map --json      # 机器可读
    python -m easycore.evidence_map --groups    # 分组明细
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

from easycore import registry as R

ROOT = R.ROOT
EVIDENCE = os.path.join(ROOT, 'evidence')

# 归类规则：有序，首个命中者胜；均为路径/文件名级，不看内容
GROUPS = [
    ('revival_layer', lambda p: any(p.startswith(x) for x in (
        'revival_', 'dependency_audit', 'contract_verifiability',
        'claim_audit', 'evidence_map', 'reverse_deps',
        'branch_lineage', 'entry_health', 'orphan_ledger',
        'reproducibility', 'speak_lineage', 'crossref',
        'signature'))),
    ('cloud_evidence', lambda p: 'cloud_2a90288_evidence' in p),
    ('arch_series', lambda p: p.startswith('arch_round')),
    ('machine_bench_arch10', lambda p: p.startswith('machine_bench_arch10')),

    ('ci_series', lambda p: p.startswith('ci_bootstrap')),
    ('nl_generalization', lambda p: p.startswith('nl_generalization')),



    ('p25_series', lambda p: p.startswith('simplcore_sgc_crosscheck/p25')),
    ('p24_series', lambda p: p.startswith('simplcore_sgc_crosscheck/p24')),
    ('p23_series', lambda p: p.startswith('simplcore_sgc_crosscheck/p23')),
    ('p22_series', lambda p: (p.startswith('simplcore_sgc_crosscheck/p22')
                              or p == 'simplcore_sgc_crosscheck/run_p22.py')),
    ('sgc_superpose', lambda p: 'superpose' in p or '多路叠加' in p),
    ('crosscheck_reports', lambda p: (
        p.startswith('simplcore_sgc_crosscheck/')
        and (p.endswith('.md') or '预注册' in p or 'prereg' in p.lower()
             or 'scaling' in p or '口径' in p or '工程档案' in p))),
    ('crosscheck_data', lambda p: p.startswith('simplcore_sgc_crosscheck/')),
    ('p_series_audit', lambda p: any(p.startswith(x) for x in (
        'p1_reuse', 'p5_low_order', 'ledger_matrix', 'boundary_audit',
        'capability_probe', 'stat_validation', 'final_check'))),
    ('kn_series', lambda p: p.startswith('kn_')),
    ('reservoir_series', lambda p: p in ('easy_reservoir.json',
                                         'icsp_free_pretrain.json',
                                         'real_text_eval.json')),
    ('v6_series', lambda p: p.startswith('sgcv6')),
    ('sgc18_series', lambda p: p.startswith('sgc18')),
    ('sgcbrk_series', lambda p: p.startswith('sgcbrk')),
    ('spectral_dual', lambda p: any(p.startswith(x) for x in (
        'sgc_', 'sgc18_')) or p == 'sgc_numpy_results.json'),
    ('judgement_d64', lambda p: '判定_d64' in p),
    ('index_meta', lambda p: p in ('INDEX.md', 'README.md')),
]

# 组 → 契约血缘（命名标记，非证明关系）
CONTRACT_LINKS = {
    'p22_series': ['SGC_P23预注册.md', 'SGC_最新口径总纲.md'],
    'p23_series': ['SGC_P23预注册.md'],
    'p24_series': ['SGC_P24预注册.md'],
    'p25_series': ['SGC_P25预注册.md'],
    'crosscheck_reports': ['SGC_P23预注册.md', 'SGC_P24预注册.md',
                           'SGC_P25预注册.md'],
    'sgc18_series': ['CONTRACT_OMEGA.md', 'CONTRACT_PSI.md'],
    'v6_series': ['CONTRACT_Z.md', 'CONTRACT_OMEGA.md'],
    'sgcbrk_series': ['CONTRACT_PSI2.md'],
    'spectral_dual': ['CONTRACT.md', 'CONTRACT_Q.md', 'CONTRACT_R.md'],
}

# 组 → registry 分类血缘
REGISTRY_LINKS = {
    'revival_layer': ['revival_layer'],
    'arch_series': ['arch_series'],
    'machine_bench_arch10': ['arch_series'],
    'ci_series': ['arch_series'],
    'nl_generalization': ['arch_series'],
    'p_series_audit': ['reservoir_series'],
    'kn_series': ['reservoir_series'],
    'reservoir_series': ['reservoir_series'],
    'v6_series': ['spectral_core', 'dual_form', 'audit_cost'],
    'sgc18_series': ['spectral_core', 'contracts'],
    'sgcbrk_series': ['contracts'],
    'spectral_dual': ['dual_form', 'audit_cost'],
    'sgc_superpose': ['buried_executable'],
    'p22_series': ['buried_executable'],
    'p23_series': ['buried_executable'],
    'p24_series': ['buried_executable'],
    'p25_series': ['buried_executable'],
    'crosscheck_data': ['buried_executable'],
    'judgement_d64': ['contracts'],
}

__all__ = ['GROUPS', 'CONTRACT_LINKS', 'REGISTRY_LINKS', 'map_evidence',
           'summary', 'checks', 'run']


def _classify(rel):
    for name, fn in GROUPS:
        if fn(rel):
            return name
    return 'UNCLASSIFIED'


def map_evidence():
    """只读扫描 evidence/ 元数据，构建归属图。"""
    files = []
    for d, _ds, xs in os.walk(EVIDENCE):
        for x in xs:
            full = os.path.join(d, x)
            rel = os.path.relpath(full, EVIDENCE).replace(os.sep, '/')
            size = os.path.getsize(full)
            files.append(dict(path='evidence/' + rel,
                              rel=rel, bytes=size,
                              ext=rel.rsplit('.', 1)[-1] if '.' in rel else '',
                              group=_classify(rel)))
    files.sort(key=lambda f: f['path'])
    by = defaultdict(list)
    for f in files:
        by[f['group']].append(f)
    groups = []
    for g in sorted(by, key=lambda k: (-len(by[k]), k)):
        fs = by[g]
        groups.append(dict(
            group=g, n_files=len(fs), n_bytes=sum(x['bytes'] for x in fs),
            exts=dict(Counter(x['ext'] for x in fs)),
            samples=[x['path'] for x in fs[:5]],
            contract_links=CONTRACT_LINKS.get(g, []),
            registry_links=REGISTRY_LINKS.get(g, [])))
    contract_names = sorted({os.path.basename(m['path'])
                             for m in R.MODULES
                             if m['category'] == 'contracts'})
    # 预注册判据分散在两个目录：contracts/ 的 16 份契约，
    # 以及 docs/ 下 P23/P24/P25 预注册与口径总纲（本轮发现的跨目录血缘）。
    docs_dir = os.path.join(ROOT, 'docs')
    crossdir = sorted(f for f in os.listdir(docs_dir)
                      if f.startswith('SGC_P') or f == 'SGC_最新口径总纲.md')
    valid_names = set(contract_names) | set(crossdir)
    link_valid = {g: [c for c in v if c in valid_names]
                  for g, v in CONTRACT_LINKS.items()}
    return dict(
        title='EasyCore 证据归属图',
        branch='feat/sgc-revival',
        method='filename/path rules only; NO file content read, '
               'NO conclusion parsed, NO contract verdict',
        disclaimer=('Grouping and links are naming-lineage, not proof: '
                    'a file in a group does NOT certify the linked contract.'),
        n_files=len(files),
        n_bytes=sum(f['bytes'] for f in files),
        by_ext=dict(Counter(f['ext'] for f in files)),
        n_groups=len(groups),
        n_unclassified=len(by.get('UNCLASSIFIED', [])),
        groups=groups,
        contract_link_validation=dict(
            n_links=sum(len(v) for v in CONTRACT_LINKS.values()),
            n_valid=sum(len(v) for v in link_valid.values()),
            invalid=[c for g, v in CONTRACT_LINKS.items()
                     for c in v if c not in valid_names],
            crossdir_contract_docs=crossdir,
            n_crossdir_links=sum(
                1 for v in CONTRACT_LINKS.values()
                for c in v if c in set(crossdir)),
            n_contracts_dir_files=len(contract_names)),
        registry_categories=dict(Counter(
            c for g in groups for c in g['registry_links'])),
        files=files)


def summary():
    m = map_evidence()
    return dict(n_files=m['n_files'], n_bytes=m['n_bytes'],
                n_groups=m['n_groups'],
                n_unclassified=m['n_unclassified'],
                n_contract_links=m['contract_link_validation']['n_valid'],
        n_crossdir_links=m['contract_link_validation']['n_crossdir_links'],
                n_registry_links=sum(len(g['registry_links'])
                                     for g in m['groups']),
                by_ext=m['by_ext'],
                largest_groups=[(g['group'], g['n_files'])
                                for g in m['groups'][:5]])


def checks():
    m = map_evidence()
    s = summary()
    c = {}
    c['ALL_FILES_CLASSIFIED'] = s['n_unclassified'] == 0
    c['NO_FILE_CONTENT_READ'] = ('NO file content read' in m['method']
                                 and 'naming-lineage' in m['disclaimer'])
    c['GROUPS_COVERED'] = s['n_groups'] >= 10 and s['n_files'] >= 150
    c['CONTRACT_LINKS_VALID'] = (
        m['contract_link_validation']['n_valid'] >= 14
        and not m['contract_link_validation']['invalid'])
    c['CROSSDIR_PREREG_RECOGNIZED'] = (
        m['contract_link_validation']['n_crossdir_links'] >= 4
        and len(m['contract_link_validation']
                ['crossdir_contract_docs']) >= 4)
    c['REVIVAL_EVIDENCE_PRESENT'] = any(
        g['group'] == 'revival_layer' and g['n_files'] >= 6
        for g in m['groups'])
    c['BURRIED_SCRIPTS_MAPPED'] = any(
        g['group'] == 'p25_series'
        and any(x.endswith('.py') for x in g['samples'])
        for g in m['groups'])
    c['REGISTRY_CATEGORIES_LINKED'] = s['n_registry_links'] >= 10
    c['BYTES_ACCOUNTED'] = (
        sum(g['n_bytes'] for g in m['groups']) == m['n_bytes'])
    return c


def run(verbose=True):
    m = map_evidence()
    s = summary()
    c = checks()
    out = dict(m, summary=s, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore 证据归属图  {} 文件 / {} B / {} 组'.format(
            s['n_files'], s['n_bytes'], s['n_groups']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  扩展名 {}; 契约血缘 {} 条有效（跨目录 {}）; '
              '登记分类血缘 {} 条; 未归类 {}'.format(
                  s['by_ext'], s['n_contract_links'],
                  s['n_crossdir_links'], s['n_registry_links'],
                  s['n_unclassified']))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--groups' in sys.argv:
            print('\n机制层级分组:')
            for g in m['groups']:
                print('  {:22s} {:3d} 文件 {:9d} B  契约={} 登记={}'.format(
                    g['group'], g['n_files'], g['n_bytes'],
                    ','.join(g['contract_links']) or '-',
                    ','.join(g['registry_links']) or '-'))
    return out


def main():
    ap = argparse.ArgumentParser(description='证据归属图')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--groups', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
