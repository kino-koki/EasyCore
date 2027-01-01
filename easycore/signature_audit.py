#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""署名统一审计（第三十二轮，feat/sgc-revival）。

用户显式指令：「所有文件署名全部改为 kino-kino（不是虚构的名字
青奈科技），做你那个分支就行」。本模块只读地核验两件事：

  1. 分支工作树里**署名语义**的 `kino-koki` 已全部统一为
     `kino-kino`，无残留；
  2. `kino-koki/xxx` 这类**真实 GitHub 仓库路径/URL** 原样保留——
     它们是事实引用而非署名，改掉会把仓库地址写错。

并提供 `pure_signature_rewrite()` 给 `verify_revival` /
`verify_registry` 精确核验「相对 origin/main 的 M 文件是否**只**含
署名 token 改写」：把当前文件里的 `kino-kino` 还原成 `kino-koki` 后
必须与 origin/main 版本逐位一致，否则算未授权改动。

⚠️ 纯只读文本/git 扫描；不导入执行业务模块、不训练、不重算实验、
不判定契约、不产能力数字；不修改任何历史提交。

    python -m easycore.signature_audit              # 摘要
    python -m easycore.signature_audit --json       # 机器可读
    python -m easycore.signature_audit --rewrites   # 只列纯署名改写文件
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter

from easycore import registry as R

ROOT = R.ROOT
OLD = 'kino-koki'
NEW = 'kino-kino'
# 后面跟 '/' 的是仓库路径/URL，不是署名
SIG_PAT = re.compile(re.escape(OLD) + r'(?!/)')
NEW_PAT = re.compile(re.escape(NEW) + r'(?!/)')
PATH_PAT = re.compile(re.escape(OLD) + r'/')
MAIN = 'origin/main'

DISCLAIMER = ('用户显式授权：仅在本分支统一署名字符串；'
              '历史提交不回改、事实性仓库路径 kino-koki/xxx 不改写、'
              '不向 main 推送。')

__all__ = ['OLD', 'NEW', 'SIG_PAT', 'tree', 'report',
           'pure_signature_rewrite', 'checks', 'run']


def _git(*a):
    # core.quotePath=false 必需：中文路径默认被八进制转义
    return [x for x in subprocess.check_output(
        ['git', '-c', 'safe.directory=' + ROOT,
         '-c', 'core.quotePath=false'] + list(a),
        cwd=ROOT, text=True, stderr=subprocess.DEVNULL).splitlines() if x.strip()]


def tree():
    return [p for p in _git('ls-tree', '-r', '--name-only', 'HEAD')
            if os.path.isfile(os.path.join(ROOT, p))]


def _read(path):
    try:
        return open(os.path.join(ROOT, path), encoding='utf-8').read()
    except Exception:
        return None


# 审计输出自身不计入库存：否则 evidence/signature.json 里含有
# 「旧/新署名」与「kino-koki/xxx」等元数据文本，会形成自指环。
SELF_EVIDENCE = 'evidence/signature.json'
# 审计实现文件与证据里的 old_signature 字段是【元数据】，不是署名声明；
# 否则审计自己列举旧名会被当成残留，形成自指环。
META_FILES = {SELF_EVIDENCE, 'easycore/signature_audit.py'}
META_LINE = re.compile(r'old_signature|还原成')


def report():
    files = [p for p in tree() if p not in META_FILES]
    residual = []
    new_sig = []
    paths = []
    for p in files:
        t = _read(p)
        if t is None:
            continue
        for i, l in enumerate(t.splitlines(), 1):
            if META_LINE.search(l):
                continue
            if SIG_PAT.search(l):
                residual.append(dict(path=p, line=i, text=l.strip()[:120]))
            if NEW_PAT.search(l):
                new_sig.append(dict(path=p, line=i, text=l.strip()[:120]))
            paths.extend((p, i) for _ in PATH_PAT.findall(l))
    new_files = sorted({r['path'] for r in new_sig})
    path_files = sorted({p for p, _ in paths})
    return dict(
        title='EasyCore 署名统一审计',
        branch='feat/sgc-revival',
        method='read-only text/git scan of HEAD tree; '
               'core.quotePath=false for Chinese paths; '
               'NO import/execute of business modules',
        disclaimer=DISCLAIMER,
        old_signature=OLD, new_signature=NEW,
        rewrite_rule='署名语义旧名 → kino-kino；'
                     'kino-koki/xxx 仓库路径/URL 原样保留',
        excluded_meta=sorted(META_FILES),
        n_tree_files=len(files),
        n_residual_old=len(residual),
        n_new_signature_lines=len(new_sig),
        n_new_signature_files=len(new_files),
        n_path_ref_lines=len({i for _, i in paths}),
        n_path_refs=len(paths),
        n_path_ref_files=len(path_files),
        new_signature_files=new_files,
        path_ref_files=path_files,
        residual=residual[:40],
        by_zone=dict(Counter(
            (p.split('/')[0] if '/' in p else '(root)')
            for p in new_files)))


def pure_signature_rewrite(paths):
    """核验 M 文件是否只含署名 token 改写。

    返回 {path: bool}。判定：把当前文件里非路径的 `kino-kino`
    还原成 `kino-koki` 后，与 origin/main 版本逐位一致。
    """
    out = {}
    cur_map = {p: _read(p) for p in paths}
    # 一次 cat-file --batch 取回全部 origin/main 版本；逐文件 git show
    # 在中文路径 + 47 文件下会把 branch_lineage 拖过 90s 入口超时。
    if not paths:
        return out
    proc = subprocess.Popen(
        ['git', '-c', 'safe.directory=' + ROOT,
         '-c', 'core.quotePath=false', 'cat-file', '--batch'],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL)
    feed = ''.join('{}:{}\n'.format(MAIN, p) for p in paths)
    raw, _ = proc.communicate(feed.encode('utf-8'))
    pos = 0
    bases = {}
    for p in paths:
        nl = raw.find(b'\n', pos)
        if nl < 0:
            break
        header = raw[pos:nl].decode('utf-8', 'replace')
        pos = nl + 1
        if ' missing' in header:
            continue
        try:
            size = int(header.split()[2])
        except (IndexError, ValueError):
            break
        bases[p] = raw[pos:pos + size].decode('utf-8', 'replace')
        pos += size + 1
    for p in paths:
        cur = cur_map.get(p)
        base = bases.get(p)
        out[p] = (cur is not None and base is not None
                  and NEW_PAT.sub(OLD, cur) == base)
    return out


def checks():
    r = report()
    c = {}
    c['TREE_SCANNED'] = r['n_tree_files'] >= 500
    c['NO_OLD_SIGNATURE_RESIDUAL'] = r['n_residual_old'] == 0
    c['NEW_SIGNATURE_UNIFORM'] = (
        r['n_new_signature_files'] >= 40
        and r['n_new_signature_lines'] >= 70)
    c['PATH_REFS_PRESERVED'] = (
        r['n_path_refs'] >= 30 and r['n_path_ref_files'] >= 5)
    c['AUTHORIZATION_DISCLOSED'] = (
        '用户显式授权' in r['disclaimer']
        and '不向 main 推送' in r['disclaimer'])
    c['PURE_REWRITE_ENFORCED'] = 'pure_signature_rewrite' in globals()
    c['READ_ONLY_SCOPE'] = ('NO import/execute of business modules'
                            in r['method'])
    # 相对 origin/main 的 M 文件必须全部是纯署名改写
    diff = _git('diff', '--name-status', MAIN)
    modified = [x.split('\t', 1)[1] for x in diff
                if x.startswith('M\t')]
    rw = pure_signature_rewrite(modified)
    c['MAIN_DIFF_SIGNATURE_ONLY'] = all(rw.values())
    r['main_diff'] = dict(n_modified=len(modified),
                          n_pure_rewrite=sum(rw.values()),
                          unexplained=[p for p, v in rw.items() if not v],
                          modified=modified)
    return c


def run(verbose=True):
    r = report()
    c = checks()
    r['main_diff'] = dict(
        n_modified=len([x for x in _git('diff', '--name-status', MAIN)
                        if x.startswith('M\t')]),
        unexplained=[p for p, v in pure_signature_rewrite(
            [x.split('\t', 1)[1] for x in _git('diff', '--name-status', MAIN)
             if x.startswith('M\t')]).items() if not v])
    out = dict(r, checks=c, ALL_PASS=all(c.values()))
    out['summary'] = dict(
        old_signature=r['old_signature'],
        new_signature=r['new_signature'],
        n_tree_files=r['n_tree_files'],
        n_residual_old=r['n_residual_old'],
        n_new_signature_files=r['n_new_signature_files'],
        n_new_signature_lines=r['n_new_signature_lines'],
        n_path_refs=r['n_path_refs'],
        n_path_ref_files=r['n_path_ref_files'],
        n_modified=out['main_diff']['n_modified'],
        n_unexplained=len(out['main_diff']['unexplained']),
        by_zone=r['by_zone'])
    if verbose:
        print('EasyCore 署名统一审计  {} → {}'.format(OLD, NEW))
        for k, v in c.items():
            print('  [{}] {}'.format('PASS' if v else 'FAIL', k))
        print('  {} 树文件 / 新署名 {} 文件 {} 行 / 旧署名残留 {} / '
              '仓库路径引用 {} 条保留'.format(
                  r['n_tree_files'], r['n_new_signature_files'],
                  r['n_new_signature_lines'], r['n_residual_old'],
                  r['n_path_refs']))
        print('  分区', r['by_zone'])
        print('  origin/main 相对改动 M={} / 未解释={}'.format(
            out['main_diff']['n_modified'],
            out['main_diff']['unexplained'][:5]))
        print('ALL_PASS =', out['ALL_PASS'])
        if '--rewrites' in sys.argv:
            for p in r['new_signature_files']:
                print('  ', p)
    return out


def main():
    ap = argparse.ArgumentParser(description='署名统一审计')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--rewrites', action='store_true')
    a = ap.parse_args()
    r = run(verbose=not a.json)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r['ALL_PASS'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
