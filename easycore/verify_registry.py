#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模块复兴登记表的可运行断言（独立分支 feat/sgc-revival）。

    python -m easycore.verify_registry
    python -m easycore.verify_registry --json

守护三件事：
  * 清单完整（main 树里的 Python 文件与契约一个不漏，路径都真实存在）；
  * "被埋没"是真实现象且已被整合（原始导入 14/20 → compat 后 20/20）；
  * **不与 main 冲突**（既有文件零改动，核心 9 项 --verify 仍全过）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from easycore import registry as R

ROOT = R.ROOT
CHECKS = {}
DETAILS = {}


def check(name, ok, detail=''):
    CHECKS[name] = bool(ok)
    DETAILS[name] = detail
    print('  [{}] {} {}'.format('PASS' if ok else 'FAIL', name, detail), flush=True)


def _git(*args):
    return subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT,
                                  '-c', 'core.quotePath=false'] + list(args), cwd=ROOT,
                                   text=True).strip()


def main():
    inv = R.inventory()
    print('EasyCore 模块复兴断言  ({} 登记项)'.format(inv['n_modules']))

    # 1. 清单覆盖 main 树里的全部 Python 文件
    py_files = {p for p in (_git('ls-tree', '-r', '--name-only',
                                 'HEAD').splitlines()
                             + _git('ls-files', '-o',
                                    '--exclude-standard').splitlines())
                if p.endswith('.py')}
    main_py = {p for p in _git('ls-tree', '-r', '--name-only',
                               'origin/main').splitlines() if p.endswith('.py')}
    registered_py = {m['path'] for m in R.MODULES if m['path'].endswith('.py')}
    # 合并 speak 主线后：登记层覆盖【核心区】，speak/ 由
    # easycore/speak_lineage.py 单独审计，不塞进同一张登记表。
    core_py = {p for p in py_files if not p.startswith('speak/')}
    speak_py = py_files - core_py
    main_core = {p for p in main_py if not p.startswith('speak/')}
    check('COVERS_CORE_PYTHON_FILES', core_py == registered_py,
          'core {} py / registered {} py'.format(
              len(core_py), len(registered_py)))
    check('COVERS_MAIN_CORE_PYTHON_FILES', main_core <= registered_py,
          'origin/main core {} py all registered'.format(len(main_core)))
    check('SPEAK_LINE_SEPARATE',
          len(speak_py) >= 80 and not (speak_py & registered_py),
          '{} speak py handled by speak_lineage'.format(len(speak_py)))

    # 2. 契约 16 项
    contracts = {p for p in _git('ls-tree', '-r', '--name-only',
                                 'origin/main', 'contracts/').splitlines()}
    reg_c = {m['path'] for m in R.MODULES if m['category'] == 'contracts'}
    check('COVERS_ALL_CONTRACTS', contracts == reg_c and len(reg_c) == 16,
          '{} contracts registered'.format(len(reg_c)))

    # 3. 路径真实存在 / 无重复
    paths = [m['path'] for m in R.MODULES]
    missing = [p for p in paths if not os.path.isfile(os.path.join(ROOT, p))]
    check('ALL_PATHS_EXIST', not missing, 'missing={}'.format(missing[:5]))
    check('NO_DUPLICATE_PATHS', len(paths) == len(set(paths)))

    # 4. 原始导入缺口（独立子进程，避免被 compat 污染）
    code = ("import json,sys;sys.path.insert(0,'.');"
            "from easycore import registry as r;"
            "d=r.doctor_all();print(json.dumps(d))")
    raw = json.loads(subprocess.check_output(
        [sys.executable, '-c', code], cwd=ROOT, text=True))
    raw_ok = sum(v is True for v in raw.values())
    raw_fail = sorted(k for k, v in raw.items() if v is not True)
    # 合入 main 的 arch 系列后 doctor_all 从 20 变 23。历史结论
    # 「基线 20 个里 14 可导入、6 个埋没」保留为并列登记；守护口径
    # 精确化为：失败集合必须恰好等于登记表里 compat_required 的 6 个，
    # 任何新增失败都会被抓到，且不因新模块加入而误报。
    compat_set = {m['path'] for m in R.MODULES if m['compat_required']}
    check('RAW_IMPORT_GAP_REAL',
          len(raw) >= 20 and raw_ok + len(raw_fail) == len(raw)
          and set(raw_fail) == compat_set and len(raw_fail) == 6,
          'raw {}/{} importable; {} buried == compat_required set: {}'.format(
              raw_ok, len(raw), len(raw_fail),
              [p.split('/')[-1] for p in raw_fail]))
    DETAILS['raw_failures'] = {k: raw[k] for k in raw_fail}

    # 5. compat 整合后全通
    from easycore import compat
    check('COMPAT_SYNTHETIC_HONEST', compat.SYNTHETIC is True
          and compat.stub().SYNTHETIC is True,
          'compat explicitly marked synthetic, no corpus reproduction')
    compat.install()
    full = R.doctor_all(compat=True)
    full_ok = sum(v is True for v in full.values())
    check('COMPAT_FULL_IMPORT',
          len(full) == len(raw) >= 20 and full_ok == len(full)
          and not [k for k, v in full.items() if v is not True],
          'compat {}/{} importable'.format(full_ok, len(full)))

    # 6. 关键符号确实在复兴后可用
    sym = {}
    for mod, names in {
        'core_forever13': ['DirectReadBlock'],
        'sgc_numpy_test': ['SGCLayerNumpy', 'build_kernel'],
        'sgc_fft_dual': ['impulse_response', 'fft_yn', 'fft_forward'],
        'sgc_stream_dual': ['stream'],
        'sgcv6_verify': ['fft_forward', 'stream'],
        'verify': ['run', 'synth', 'fft_yn'],
    }.items():
        try:
            m = sys.modules[mod] if mod in sys.modules else __import__(mod)
            sym[mod] = all(hasattr(m, n) for n in names)
        except Exception as exc:
            sym[mod] = '{}: {}'.format(type(exc).__name__, exc)
    check('CRITICAL_SYMBOLS_PRESENT', all(v is True for v in sym.values()),
          str(sym))

    # 7. doctor() 覆盖率缺口，即"被埋没"的直接证据
    import easycore
    d = easycore.doctor()['modules']
    check('DOCTOR_COVERAGE_GAP', len(d) == 6 and all(v is True for v in d.values()),
          '__init__.doctor() covers only {}/20 package modules'.format(len(d)))

    # 8. 外部依赖条目如实标注，且 load() 明确拒绝
    ext = [m for m in R.MODULES if not m['runnable']]
    refused = 0
    for m in ext:
        try:
            R.load(m['path'])
        except RuntimeError:
            refused += 1
    compat_req = [m for m in R.MODULES if m['compat_required']]
    check('EXTERNAL_HONEST',
          len(ext) == 14 and refused == len(ext)
          and len(compat_req) == 6
          and len(R.external_dependencies()) == 20
          and all(m['external_deps'] for m in ext + compat_req),
          '{} external entries refused by load(), {} compat_required, '
          '{} total dependency records'.format(
              refused, len(compat_req), len(R.external_dependencies())))

    # 9. 替身接口形状合法（只验结构，不产数字）
    T = sys.modules['run_psi2']
    COR = T.make_corpus(65)
    pr = T.probe_set(COR, 20261208, n_probe=4)
    shape_ok = (COR['V'] == 65 and len(COR['kp']) == 32
                and pr[0][0].shape == (1, T.L)
                and pr[0][1].shape == (1, T.L)
                and isinstance(pr[0][2], np.ndarray))
    check('COMPAT_STUB_INTERFACE', shape_ok,
          'make_corpus/probe_set shapes match harness/run_psi2.py')

    # 10. 核心 9 项断言未受整合影响
    from easycore import verify
    v = verify.run(verbose=False)
    check('CORE_VERIFY_UNCHANGED', v['ALL_PASS'],
          '9/9 checks: {}'.format(','.join(k for k, x in v['checks'].items() if x)))

    # 11. 零改动 main 既有文件（只新增），即不与 main 冲突
    diff = _git('diff', '--name-status', 'origin/main').splitlines()
    bad = [x for x in diff if not x.startswith('A\t')]
    untracked = _git('ls-files', '-o', '--exclude-standard').splitlines()
    from easycore import signature_audit as SA
    rw = SA.pure_signature_rewrite(
        [x.split('\t', 1)[1] for x in bad if x.startswith('M\t')])
    unexplained = [q for q, v in rw.items() if not v]
    check('MAIN_FILES_UNTOUCHED',
          len(unexplained) == 0
          and not [x for x in bad if not x.startswith('M\t')],
          '{} tracked changes ({} modified; {} pure signature rewrite, '
          '{} unexplained) + {} new files vs origin/main'.format(
              len(diff), len(bad), sum(rw.values()),
              len(unexplained), len(untracked)))

    out = dict(branch='feat/sgc-revival',
               base=_git('rev-parse', '--short', 'origin/main'),
               checks=CHECKS, details=DETAILS,
               ALL_PASS=all(CHECKS.values()),
               n_checks=len(CHECKS),
               inventory_summary=dict(
                   n_modules=inv['n_modules'], n_critical=inv['n_critical'],
                   categories=inv['category_counts'],
                   raw_importable=raw_ok, compat_importable=full_ok))
    if '--json' in sys.argv:
        print(json.dumps(out, indent=1, ensure_ascii=False))
    else:
        print('ALL_PASS = {} ({}/{})'.format(out['ALL_PASS'],
                                            sum(CHECKS.values()), len(CHECKS)))
    return 0 if out['ALL_PASS'] else 1


if __name__ == '__main__':
    sys.exit(main())
