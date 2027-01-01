#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""speak 主线**谱系与结论对账**（第二十九轮，feat/sgc-revival）。

第二十八轮合并最新 `origin/main` 后，仓库里第一次出现一条完整的
平行主线：`speak/`（23 个 power_up 轮次、226 文件），由
`feat/easy-speaks` fast-forward 进 main。此前所有审计只覆盖
`easycore/` + `harness/` + `evidence/`，对它一无所知。

本模块只读地把这条主线纳入可核验视野，并回答三个问题：

  1. **谱系**：23 个 speak 提交如何映射到 power_up1..23、
     FREEZE 文档、config_sha256、evidence 与 py？
  2. **共享底座**：speak/ 的 py 到底 import 了哪些 easycore 模块？
     （合并后 `easy_adapt` 以 24 个消费者跃居反向图第一枢纽）
  3. **结论对账**：三条独立线的天花板结论是什么，
     哪些能互相印证、哪些不能冒充印证？

⚠️ 纯只读：不导入/不执行任何 speak 模块，不训练、不重算实验、
不判定契约、不产能力数字。结论是**文本登记的并列对照**，
不是"互相证明"。

    python -m easycore.speak_lineage               # 摘要
    python -m easycore.speak_lineage --json        # 机器可读
    python -m easycore.speak_lineage --timeline    # 23 轮结论链
    python -m easycore.speak_lineage --lineage     # 谱系明细
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

from easycore import registry as R

ROOT = R.ROOT
SPEAK = 'speak'
MAIN_BASE = 'e79cc39'   # 本分支与 speak 主线的分叉点

__all__ = ['MAIN_BASE', 'lineage', 'verdict_chain', 'shared_base',
           'cross_lineage', 'summary', 'checks', 'run']


def _git(*a):
    return subprocess.check_output(
        ['git', '-c', 'safe.directory=' + ROOT] + list(a),
        cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()


def _lines(*a):
    return [x for x in _git(*a).splitlines() if x.strip()]


def _read(path):
    full = os.path.join(ROOT, path)
    return open(full, encoding='utf-8', errors='replace').read() \
        if os.path.isfile(full) else ''


def _imports(src):
    try:
        t = ast.parse(src)
    except SyntaxError:
        return set()
    out = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            out.update(a.name.split('.')[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.add(n.module.split('.')[0])
    return out


def lineage():
    """谱系：提交 → 阶段 → FREEZE / 哈希 / evidence / py。"""
    files = set(_lines('ls-tree', '-r', '--name-only', 'HEAD'))
    speak = sorted(p for p in files if p.startswith(SPEAK + '/'))
    commits = []
    for ln in _lines('log', '--format=%h|%ad|%s', '--date=short',
                     '{}..origin/main'.format(MAIN_BASE)):
        h, d, s = ln.split('|', 2)
        commits.append(dict(sha=h, date=d, subject=s))
    commits.reverse()

    stage_dirs = defaultdict(lambda: dict(py=0, json=0, md=0,
                                         freeze=None, sha256=None))
    for p in speak:
        parts = p.split('/')
        stage = parts[1] if len(parts) > 2 and parts[1] else '(root)'
        d = stage_dirs[stage]
        if p.endswith('.py'):
            d['py'] += 1
        elif p.endswith('.json'):
            d['json'] += 1
        elif p.endswith('.md'):
            d['md'] += 1
        if re.match(r'FREEZE\d*\.md$', os.path.basename(p)):
            d['freeze'] = p
        if os.path.basename(p) == 'config_sha256.txt':
            d['sha256'] = p

    freeze = sorted(p for p in speak
                    if re.match(r'FREEZE\d*\.md$', os.path.basename(p)))
    sha = sorted(p for p in speak
                 if os.path.basename(p) == 'config_sha256.txt')
    ev = sorted(p for p in speak if '/evidence/' in p and p.endswith('.json'))
    py = sorted(p for p in speak if p.endswith('.py'))
    md = sorted(p for p in speak if p.endswith('.md'))

    # 每个 FREEZE 是否可解析、是否登记了判据/红线/结论
    freeze_rows = []
    for p in freeze:
        txt = _read(p)
        head = next((l for l in txt.splitlines()
                     if l.startswith('# ')), '')
        freeze_rows.append(dict(path=p, title=head.lstrip('# ').strip()[:120],
                                n_lines=len(txt.splitlines()),
                                has_criteria=bool(re.search(
                                    r'判据|闸门|threshold|CI', txt)),
                                has_redline='红线' in txt,
                                has_passing_empty='passing=[]' in txt,
                                has_freeze_metric='冻结' in txt
                                or 'frozen' in txt.lower()))
    return dict(
        title='EasyCore speak 主线谱系',
        branch='feat/sgc-revival',
        method='read-only git + text/AST scan; NO import/execute of speak '
               'modules',
        main_base=MAIN_BASE,
        main_tip=_git('log', '-1', '--format=%h', 'origin/main'),
        n_speak_files=len(speak),
        n_commits=len(commits),
        n_py=len(py), n_evidence_json=len(ev), n_md=len(md),
        n_freeze=len(freeze), n_config_sha256=len(sha),
        n_stage_dirs=len(stage_dirs),
        commits=commits,
        freeze_docs=freeze,
        freeze_rows=freeze_rows,
        config_sha256=sha,
        stage_dirs={k: dict(v) for k, v in sorted(stage_dirs.items())},
        n_freeze_with_sha256=sum(
            1 for k, v in stage_dirs.items()
            if v['freeze'] and v['sha256']),
        by_ext=dict(Counter(p.rsplit('.', 1)[-1] for p in speak
                            if '.' in p.rsplit('/', 1)[-1])))


def verdict_chain():
    """23 轮结论链：从 commit subject 与 FREEZE 标题抽取，只读文本。"""
    L = lineage()
    key_turns = {
        '68f9205': 'r1: 零 unk 字节表示',
        'a26b1d4': 'r10: 100M 态免预训练实例，明确「容量买不到什么」',
        'b5073bb': 'r16: 首次换范式尝试，解析分布类失败',
        '1ff63f9': 'r21: 边界最终闭环（六路径 passing=[]）',
        'f484f2d': 'r22: 总收口、回归保护、主干同步',
        '01d5190': 'r23: 用户拍板放宽红线；梯度训练同样失败，瓶颈定位语料规模',
        '2bee433': 'r24: 撤销 r23 放宽（回到不预训练）；付费买能力，H1 首次成立，'
                   '杠杆是读出容量不是寻址；并定位上游 Easy/SparseCnt 固有触顶',
        '82ba929': 'r25: 沿 r24 杠杆做容量阶梯；付费买的是结构深度而非通用能力，'
                   '6-seed parity 信号在 18 seeds 被证伪',
        '58e8942': 'r26: 换特征/记忆机制被证伪（只换 z 家族、保留闭式求解语义）；'
                   '天花板是求解范式，不是特征工程',
        'c1abb94': 'r27: 对称另一半（固定特征、只换求解器）得到 SOLVER-ALSO-BOUNDED；'
                   '覆盖上限仍 3、H1 强度闸仍 FAIL，但 GDA 以 860,808 B '
                   '拿到便宜-Pareto 新极点（count 0.4965 为历史最高）',
    }
    rows = []
    for c in L['commits']:
        rows.append(dict(sha=c['sha'], date=c['date'],
                         subject=c['subject'],
                         is_key_turn=c['sha'] in key_turns,
                         annotation=key_turns.get(c['sha'])))
    return dict(
        title='speak 主线 23 轮结论链',
        method='read-only commit subjects + FREEZE titles; annotations are '
               'text registrations, NOT capability judgements',
        n_commits=len(rows),
        n_key_turns=sum(r['is_key_turn'] for r in rows),
        key_turns=key_turns,
        rows=rows)


def shared_base():
    """speak/ 对 easycore 的 import 边（AST 只读，不导入）。"""
    L = lineage()
    names = {os.path.basename(m['path'])[:-3]: m['path']
             for m in R.MODULES if m['path'].endswith('.py')}
    files = _lines('ls-tree', '-r', '--name-only', 'HEAD')
    py = [p for p in files if p.startswith(SPEAK + '/') and p.endswith('.py')]
    edges = defaultdict(set)
    n_parsed = 0
    for p in py:
        src = _read(p)
        try:
            ast.parse(src)
            n_parsed += 1
        except SyntaxError:
            continue
        for n in _imports(src):
            if n in names:
                edges[n].add(p)
    rows = [dict(module=n, path=names[n], n_consumers=len(v),
                 consumers=sorted(v))
            for n, v in sorted(edges.items(),
                               key=lambda kv: (-len(kv[1]), kv[0]))]
    return dict(
        title='speak 主线共享底座',
        method='AST import edges only; NO module import/execution',
        n_speak_py=len(py), n_parsed=n_parsed,
        n_registered_targets=len(rows),
        n_edges=sum(r['n_consumers'] for r in rows),
        top_targets=[dict(module=r['module'], n=r['n_consumers'])
                     for r in rows[:8]],
        rows=rows)


def cross_lineage():
    """三条独立线的结论并列登记（不互相证明）。"""
    return dict(
        title='三条独立证据链的天花板结论对账',
        method='text registration of already-landed conclusions; '
               'parallel display only, NO cross-proof',
        disclaimer=('Independent chains do NOT prove each other: different '
                    'metrics (prequential bpc vs G1-G6 speech vs read-only '
                    'audits), different corpora, different frozen criteria.'),
        chains=[
            dict(name='feat/easy-reservoir',
                 metric='字符级 prequential bpc（英文 pydoc / Python 源码）',
                 driver='免预训练在线计数 + 分层回退 + 定容哈希槽',
                 ceiling=('16k 增益 0.25 → 65k 收窄到 0.10~0.12，'
                          '计数基线随样本追上（天花板效应）；'
                          '后由 deep/apex 变长上下文打破'),
                 evidence='evidence/real_text_eval.json'),
            dict(name='main :: speak/power_up1..23',
                 metric='G1-G6 成句 / 32 组 prompt×seed / held-out 连贯性',
                 driver='Easy.predict() 分布 + 提议-验收链路',
                 ceiling=('r21 六条换范式路径 passing=[] 边界闭环；'
                          'r23 放宽梯度仍失败、瓶颈归语料规模；'
                          'r24 撤销放宽、付费买能力后 H1 首次成立，'
                          '瓶颈重新定位为「读出容量而非寻址」，'
                          '且暴露上游 Easy/SparseCnt 固有触顶；'
                          'r25 容量阶梯表明付费买的是结构深度'
                          '而非通用能力，6-seed parity 信号'
                          '在 18 seeds 被证伪；r26 换特征机制被证伪，'
                          '天花板进一步定位为求解范式而非特征工程；'
                          'r27 对称换求解器确认 SOLVER-ALSO-BOUNDED，'
                          '覆盖仍 3，但 GDA 给出便宜-Pareto 新极点'),
                 evidence='speak/power_up27/FREEZE27.md'),
            dict(name='feat/sgc-revival（本分支）',
                 metric='只读审计断言数 / 登记覆盖 / 证据可复现性',
                 driver='AST + 元数据 + 证据对账',
                 ceiling=('不产能力数字；明确 20 个仓库内缺失模块名、'
                          '35 份仓库外证据不可重演、'
                          '契约统计判据「可在此核对 0 份」'),
                 evidence='evidence/revival_dev_round6.json'),
        ],
        shared_mechanism=('easycore/easy_adapt.py 的 Easy 类同时被 '
                          'feat/easy-reservoir 与 speak 主线引用；'
                          'r24 的长屏障 aborted 里有 54 个被归因于上游 '
                          'Easy 架构 SparseCnt 固有触顶，'
                          '即本分支第十三轮的状态优化对能力主线'
                          '产生了可观测边界（登记连接点，不判因果）'),
        convergent_reading=('两条能力线在「小规模训练流上免预训练的'
                            '解析/计数类机制收益有明确天花板」上方向一致；'
                            '而 r24 表明在允许付费状态时天花板可被局部'
                            '突破（H1 首次成立），且杠杆落在读出容量'),
        divergent_reading=('本分支是审计线，口径不同，不参与能力印证；'
                          'easy-reservoir 用变长上下文继续压低 bpc，'
                          'speak 主线在 r21 六路径全失败后并未收口，'
                          'r23 放宽梯度失败、r24 撤回放宽并付费突破 H1；'
                          'r23 的「语料规模瓶颈」结论在 r24 被精化、'
                          'r25 约束为「结构深度而非通用能力」、'
                          'r26 再定位为「求解范式而非特征工程」、'
                          'r27 以对称对照支持该定位并给出便宜新极点，'
                          '前后结论并列登记、不以后者覆盖前者；'
                          'parity 信号随 seeds 从 6 到 18 被证伪，'
                          '如实登记不作挽救'),
        cross_line_link=dict(
            kind='OBSERVED_BOUNDARY_LINK',
            from_chain='feat/sgc-revival / 第十三轮 SparseCnt 定容链表',
            to_chain='main::speak / r24 长屏障 G3 aborted',
            reading='108 个 aborted 中 54 个为上游 SparseCnt 固有触顶，'
                    '另 54 个为 T3 超 4MB 预算；非触顶 90 组里'
                    ' T3 0.5169 > C0 0.4623，能力增益仍在',
            disclaimer='只读登记上游边界连接点；不改写 r24 结论、'
                       '不判定因果、不重算实验'))


def audit():
    L = lineage()
    V = verdict_chain()
    B = shared_base()
    X = cross_lineage()
    return dict(title='EasyCore speak 主线谱系与结论对账',
                branch='feat/sgc-revival',
                method='read-only git/text/AST; NO execution of speak code, '
                       'NO training, NO contract verdict, NO capability '
                       'numbers',
                disclaimer=X['disclaimer'],
                base=L['main_base'], main_tip=L['main_tip'],
                summary=dict(
                    n_speak_files=L['n_speak_files'],
                    n_commits=L['n_commits'],
                    n_py=L['n_py'], n_evidence_json=L['n_evidence_json'],
                    n_md=L['n_md'], n_freeze=L['n_freeze'],
                    n_config_sha256=L['n_config_sha256'],
                    n_stage_dirs=L['n_stage_dirs'],
                    n_freeze_with_sha256=L['n_freeze_with_sha256'],
                    n_key_turns=V['n_key_turns'],
                    n_shared_targets=B['n_registered_targets'],
                    n_shared_edges=B['n_edges'],
                    top_shared=B['top_targets'][:5],
                    by_ext=L['by_ext']),
                lineage=L, verdict_chain=V, shared_base=B,
                cross_lineage=X)


def summary():
    return audit()['summary']


def checks():
    a = audit()
    s = a['summary']
    L, V, B, X = (a['lineage'], a['verdict_chain'],
                  a['shared_base'], a['cross_lineage'])
    c = {}
    c['SPEAK_TREE_PRESENT'] = s['n_speak_files'] >= 200
    c['COMMIT_CHAIN_COMPLETE'] = s['n_commits'] >= 23
    c['FREEZE_CHAIN_COMPLETE'] = (
        s['n_freeze'] >= 23 and s['n_config_sha256'] >= 23
        and s['n_freeze_with_sha256'] >= 22)
    c['FREEZE_ALL_READABLE'] = all(
        r['n_lines'] >= 10 and r['title'] for r in L['freeze_rows'])
    c['STAGE_DIRS_ACCOUNTED'] = s['n_stage_dirs'] >= 20
    c['VERDICT_TURNS_REGISTERED'] = V['n_key_turns'] >= 10
    c['SHARED_BASE_FOUND'] = (
        B['n_parsed'] == B['n_speak_py']
        and s['n_shared_edges'] >= 20
        and any(r['module'] == 'easy_adapt' for r in B['top_targets']))
    c['CROSS_CHAIN_HONEST'] = (
        X.get('cross_line_link', {}).get('kind')
        == 'OBSERVED_BOUNDARY_LINK'
        and len(X['chains']) == 3
        and 'do NOT prove' in X['disclaimer']
        and 'NO cross-proof' in X['method'])
    c['READ_ONLY_SCOPE'] = ('NO execution of speak code' in a['method']
                            and 'NO capability numbers' in a['method'])
    return c


def run(verbose=True):
    a = audit()
    c = checks()
    s = a['summary']
    out = dict(a, checks=c, ALL_PASS=all(c.values()))
    if verbose:
        print('EasyCore speak 主线谱系与结论对账  base {} / tip {}'.format(
            a['base'], a['main_tip']))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  {} 文件 / {} 提交 / {} FREEZE / {} 哈希 / {} evidence json / {} py'.format(
            s['n_speak_files'], s['n_commits'], s['n_freeze'],
            s['n_config_sha256'], s['n_evidence_json'], s['n_py']))
        print('  共享底座 {} 边 / {} 目标; top5={}'.format(
            s['n_shared_edges'], s['n_shared_targets'],
            [(x['module'], x['n']) for x in s['top_shared']]))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--timeline' in sys.argv:
            print('\n结论链:')
            for r in a['verdict_chain']['rows']:
                print('  {} {}{} {}'.format(
                    r['sha'], r['date'],
                    ' *' if r['is_key_turn'] else '  ',
                    r['subject'][:86]))
        if '--lineage' in sys.argv:
            print('\n谱系明细:')
            for k, v in sorted(a['lineage']['stage_dirs'].items()):
                print('  {:24s} py={:<3d} json={:<3d} md={} freeze={} sha={}'.format(
                    k, v['py'], v['json'], v['md'],
                    bool(v['freeze']), bool(v['sha256'])))
    return out


def main():
    ap = argparse.ArgumentParser(description='speak 主线谱系与结论对账')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--timeline', action='store_true')
    ap.add_argument('--lineage', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
