#!/usr/bin/env python3
"""构建 EasyCore 仓库骨架：复制会话成果 + 品牌命名改造。

规则：
  - 自研产物里的自称（SimplCore*/simplcore*）全部改为 EasyCore*/easycore*
  - 对第三方来源的指称（kino-koki/SimplCore、原 README 引文）保留原名，
    以保证引用不失真；在 README 中明确标注来源。
  - 硬编码的 /data/workspace 绝对路径改为相对/可移植形式。
"""
import os, shutil, re, glob

# 仅作命名改造规则存档：依赖会话工作区 /data/workspace 中的原始文件。
# 在 clone 环境中不要直接运行；本仓库已完成改造。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = '/data/workspace'
for d in ['easycore', 'harness', 'docs', 'evidence', 'contracts']:
    os.makedirs(os.path.join(ROOT, d), exist_ok=True)

CORE = ['core_forever7.py', 'core_forever12.py', 'core_forever13.py',
        'core_sgc_lm.py', 'core_sgc_lm2.py', 'core_sgc_lm3.py',
        'core_sgc_lm6.py', 'core_sgc_lm7.py', 'core_sgc_lm8.py',
        'sgc_numpy_test.py', 'sgc_fft_dual.py', 'sgc_stream_dual.py',
        'sgc_real_cost.py', 'sgc_property_audit.py',
        'sgcv6_verify.py', 'sgcv6_property_audit.py', 'sgcv6_real_cost.py']
HARNESS = ['run_psi2.py', 'run_sgc_neg.py', 'judge_cheap.py',
           'sgcv6_final_judge.py', 'analyze_sgc18.py']
DOCS = ['SGC再完善_18seeds全补齐.md', 'SGC使其便宜_静态权重也压到attention之下.md',
        'SGC实际便宜与全特性核验报告.md', 'SGC全口径突破_18seeds报告.md',
        'SGC突破_字典设计与负结果链报告.md', 'SGC路径达成成果报告.md',
        'SGC本体复刻实测报告.md']
EV = ['sgcv6_18seeds终判.json', 'sgcv6_特性核验.json', 'sgcv6_验伪与便宜性.json',
      'sgcv6_real_cost.json', 'sgc_FFT双形式等价.json', 'sgc_实际便宜总账.json',
      'sgc_特性核验.json', 'sgc_real_cost.json', 'sgc_real_cost_nc.json',
      'sgc18_84判定.json', 'sgc18_校正.json', 'sgc18_流式对偶.json',
      'sgc18_便宜性总账.json', 'sgc_84判定.json', 'sgc_流式对偶.json',
      'sgc_多重比较校正.json', 'sgc_实质轴判定.json', 'sgcbrk_84判定.json',
      'sgcbrk_多重比较校正.json', 'sgcv6six/判定_d64.json', 'sgc_numpy_results.json']

# 引用来源保护：这些片段保持原名
PROTECT = [
    'kino-koki/SimplCore',
    'kino-koki/EasyCore',
    'README 原文：「SGC 是 SimplCore 内部的一个 mixer 模块',
    '（simplcore/core/arch/sgc.py），不是架构的名字',
    '不是跑 `simplcore/core/arch/sgc.py`',
    'README 主推的 `simplcore/core/arch/sgc.py`',
    'main, simplcore/core/arch/sgc.py + docs/SGC_CORE.md',
]
TOK = '\x00PROTECT{}\x00'


def rebrand(s, is_doc=False):
    saves = []
    for i, p in enumerate(PROTECT):
        if p in s:
            s = s.replace(p, TOK.format(i))
            saves.append((i, p))
    s = s.replace('SimplCore', 'EasyCore').replace('simplcore', 'easycore')
    for i, p in saves:
        s = s.replace(TOK.format(i), p)
    # 可移植路径
    s = s.replace("'/data/workspace/src/EasyCore-main'", "os.path.join(os.path.dirname(__file__), '..')")
    s = s.replace("'/data/workspace/src/SimplCore-main'", "os.path.join(os.path.dirname(__file__), '..')")
    s = s.replace("sys.path.insert(0, '/data/workspace')",
                  "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))")
    s = s.replace("'/data/workspace/", "'./")
    s = s.replace('"/data/workspace/', '"./')
    return s


def put(src, dstdir, name=None, text=True):
    nm = name or os.path.basename(src)
    dst = os.path.join(ROOT, dstdir, nm)
    if text:
        s = open(os.path.join(SRC, src) if not os.path.isabs(src) else src, encoding='utf-8').read()
        open(dst, 'w', encoding='utf-8').write(rebrand(s, is_doc=(dstdir in ('docs', 'evidence', 'contracts'))))
    else:
        shutil.copyfile(os.path.join(SRC, src), dst)
    return nm


n = 0
for f in CORE:
    put(f, 'easycore'); n += 1
for f in HARNESS:
    put(f, 'harness'); n += 1
for f in DOCS:
    put(f, 'docs'); n += 1
for f in EV:
    put(f, 'evidence', name=os.path.basename(f), text=False); n += 1
for f in sorted(glob.glob(SRC + '/CONTRACT*.md')):
    put(f, 'contracts'); n += 1
print('copied', n)

# 自查：仓库内不应再出现旧品牌（除受保护的来源引用）
bad = []
for root, dirs, fs in os.walk(ROOT):
    for f in fs:
        p = os.path.join(root, f)
        if f.endswith(('.py', '.md', '.toml', '.txt')):
            s = open(p, encoding='utf-8').read()
            for ln in s.splitlines():
                if ('SimplCore' in ln or 'simplcore' in ln) and not any(q in ln for q in PROTECT):
                    bad.append((os.path.relpath(p, ROOT), ln.strip()[:120]))
print('unprotected old-name lines:', len(bad))
for b in bad[:20]: print('  ', b)
