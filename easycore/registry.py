#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EasyCore 模块复兴登记表（第二十三轮，独立分支 feat/sgc-revival）。

背景
----
main 的 16 个提交、195 个文件里，绝大多数成果在首个提交 d5479e0
一次性落盘，之后 15 个提交几乎全是 docs/evidence 追加。结果是：

  * ``easycore/`` 下 20 个模块只有 6 个被 ``__init__.doctor()`` 探到；
  * FFT/IIR 双形式、流式对偶、选择性寻址直达读出、50M 叠加原型等
    **架构核心实现** 没有任何统一入口或导航；
  * 4 个真正跑过 50M 端到端训练的可执行脚本被埋在 ``evidence/``
    子目录里，且依赖仓库外的会话工作区，clone 后既找不到也跑不了；
  * 16 个预注册契约是判定口径的法定来源，README 基本不引用。

本模块把这些文件按"机制层级"重新登记为**唯一可查询的清单**，提供
分类、描述、懒加载与全量诊断；不改动、不重实现任何既有模块，
不谎称外部依赖脚本可运行。

用法::

    python -m easycore.registry                 # 打印分类清单
    python -m easycore.registry --doctor        # 逐模块导入诊断
    python -m easycore.registry --json          # 机器可读清单
    python -m easycore.verify_registry          # 可运行断言
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

__all__ = ['MODULES', 'CATEGORIES', 'categories', 'list_modules',
           'describe', 'load', 'doctor_all', 'external_dependencies',
           'inventory']

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CATEGORIES = {
    'spectral_core': '谱主干历代实现（阻尼振荡基 / LTI 递推 / 参数化块）',
    'dual_form': 'FFT 训练形式与 O(1) 流式 IIR 对偶（架构最核心机制）',
    'selective_addressing': '定容表 Z(J,H) 选择性寻址与直达 logits 通路',
    'audit_cost': '性质审计、静态权重与常驻状态便宜性账本',
    'verify_entry': '自包含验证入口与包元数据',
    'build_tool': '仓库骨架与品牌改造规则存档',
    'contracts': '历轮实验前预注册的判定契约（口径法定来源）',
    'harness': '会话内判定/校正/终判复现脚本（依赖外部数据底座）',
    'buried_executable': '埋在 evidence/ 下的真实 50M 训练与叠加实现',
    'reservoir_series': '最新 main 合入的免预训练 Easy 系列实现与验证入口',
    'revival_layer': '本复兴分支新增的登记/兼容/审计层（不改动任何既有文件）',
}


def _m(path, cat, importance, symbols=(), deps=(), runnable=True,
       note='', compat_required=False, import_error='',
       call_deps=(), scope='core'):
    return dict(path=path, category=cat, importance=importance,
                symbols=list(symbols), external_deps=list(deps),
                runnable=bool(runnable), note=note,
                compat_required=bool(compat_required),
                import_error=import_error,
                call_deps=list(call_deps), scope=scope)


# ---------------------------------------------------------------------------
# 登记项：路径相对仓库根；runnable 指"在 clone 环境可直接导入/运行"。
# ---------------------------------------------------------------------------
MODULES = [
    # === 谱主干历代实现 =====================================================
    _m('easycore/sgc_numpy_test.py', 'spectral_core', 'critical',
       ['SGCLayerNumpy', 'init_grid', 'psi_matrix', 'build_kernel',
        'fft_causal_conv'],
       note='阻尼振荡基字典与谱核构造的唯一完整实现；verify.py 的字典满秩/因果断言依赖它。'),
    _m('easycore/core_sgc_lm.py', 'spectral_core', 'critical',
       ['SGCLMBlock', 'init_grid', 'psi_constants', 'init_params', 'proj'],
       note='SGC LM 初代参数化块；__init__.doctor() 已覆盖。'),
    _m('easycore/core_sgc_lm2.py', 'spectral_core', 'high',
       ['SGCLMBlock', 'init_params'], note='第二代谱块；doctor() 已覆盖。'),
    _m('easycore/core_sgc_lm3.py', 'spectral_core', 'critical',
       ['SGCLMBlock', 'init_params'],
       note='FFT 双形式等价与流式对偶脚本所 import 的 S3 主干，doctor() 未覆盖。'),
    _m('easycore/core_sgc_lm6.py', 'spectral_core', 'critical',
       ['SGCLMBlock', 'init_params'],
       note='verify.py 的 S6 主干：9 项断言、gradcheck、FFT/流式对偶全部基于它。'),
    _m('easycore/core_sgc_lm7.py', 'spectral_core', 'high',
       ['SGCLMBlock', 'init_params', 'proj', 'gradfix'],
       note='谱块演进后期形态，doctor() 未覆盖。'),
    _m('easycore/core_sgc_lm8.py', 'spectral_core', 'high',
       ['SGCLMBlock', 'init_params', 'proj', 'gradfix'],
       note='谱块最新演进版（49 行最小形态），doctor() 未覆盖。'),
    _m('easycore/core_forever7.py', 'spectral_core', 'high',
       ['SplitWriteBlock', 'init_params'],
       note='选择性分槽写入初代，含完整反向算子。'),
    _m('easycore/core_forever12.py', 'spectral_core', 'critical',
       ['SplitWriteBlock'],
       note='词表版 fc8_l05 主干；core_forever13 与 sgc_stream_dual 的基类。'),
    _m('easycore/core_forever13.py', 'selective_addressing', 'critical',
       ['DirectReadBlock'], note=(
           '**最被埋没的核心之一**：零额外参数/状态的「门控直达 logits」检索通路，'
           'logits = HF@O + dbeta·u_t·(orr_t@E[:,:8]^T)，复用输出码本前 8 行，'
           '解决 V 变大时正确 value 被 V 个 logits 稀释（EM 0.9062→0.2031）。'
           'doctor() 未覆盖，README 未提。')),
    # === FFT / 流式双形式 ===================================================
    _m('easycore/sgc_fft_dual.py', 'dual_form', 'critical',
       ['impulse_response', 'fft_yn', 'fft_forward', 'run'],
       note='FFT 训练形式 O(L log L) 与 IIR 递推等价性的独立实测，产出 sgc_FFT双形式等价.json。', compat_required=True, import_error="ModuleNotFoundError: No module named 'run_psi2'", deps=['run_psi2 (session data harness)']),
    _m('easycore/sgc_stream_dual.py', 'dual_form', 'critical',
       ['stream', 'run'],
       note='**架构最核心机制之一**：O(1) 常驻状态真流式递推，含 Z 定容表按上一步地址'
            '硬覆盖；产出 sgc_流式对偶.json。doctor() 未覆盖。', compat_required=True, import_error="NameError: name 'os' is not defined", deps=['run_psi2 (session data harness)', 'missing import os']),
    _m('easycore/sgcv6_verify.py', 'dual_form', 'high',
       ['fft_forward', 'stream', 'main'],
       note='v6 谱块的 FFT / 流式对偶独立复核入口。', compat_required=True, import_error="ModuleNotFoundError: No module named 'run_psi2'", deps=['run_psi2 (session data harness)', 'sgc_fft_dual']),
    # === 审计与账本 ========================================================
    _m('easycore/sgc_property_audit.py', 'audit_cost', 'high', ['check', 'run'],
       note='SGC 特性核验（因果、LTI、字典、纯度等）。', compat_required=True, import_error="ModuleNotFoundError: No module named 'run_psi2'", deps=['run_psi2 (session data harness)', 'sgc_fft_dual', 'sgc_stream_dual']),
    _m('easycore/sgcv6_property_audit.py', 'audit_cost', 'high', ['check', 'main'],
       note='v6 谱块特性核验。', compat_required=True, import_error="ModuleNotFoundError: No module named 'run_psi2'", deps=['run_psi2 (session data harness)', 'sgcv6_verify']),
    _m('easycore/sgc_real_cost.py', 'audit_cost', 'high',
       ['baseline_kb', 'make', 'main'],
       call_deps=['run_psi2 (lazy)', 'live_test (lazy)',
                  'sgc_fft_dual (lazy)', 'sgc_stream_dual (lazy)'],
       note='静态权重与常驻状态真实字节账本；顶层可导入，但 make() '
            '内部惰性 import 会话底座，调用需外部依赖（第二十五轮 AST 审计发现）。'),
    _m('easycore/sgcv6_real_cost.py', 'audit_cost', 'high', ['make', 'main'],
       call_deps=['run_psi2 (lazy)', 'live_test (lazy)',
                  'sgcv6_verify (lazy)'],
       note='v6 谱块真实成本账本；调用期依赖会话底座。', compat_required=True, import_error="NameError: name 'os' is not defined", deps=['run_psi2 (session data harness)', 'missing import os']),
    # === 自包含入口 ========================================================
    _m('easycore/verify.py', 'verify_entry', 'critical',
       ['synth', 'impulse', 'fft_yn', 'fft_forward', 'stream', 'run'],
       note='9 项自包含断言（iir_identity / dictionary_full_rank / causal / '
            'gradcheck / fft_dual_1e4 / fft_dual_4e5 / stream_dual / '
            'cheaper_static / state_constant），唯一承诺 clone 即跑的入口。'),
    _m('easycore/__init__.py', 'verify_entry', 'high', ['doctor'],
       note='包元数据与 doctor()；只探 6 个模块，是"被埋没"的直接证据。'),
    _m('easycore/__main__.py', 'verify_entry', 'high', ['main'],
       note='--version / --doctor / --verify CLI。'),
    _m('tools/build_easycore.py', 'build_tool', 'high', ['rebrand'],
       note='仓库骨架与品牌改造规则存档；明确声明"clone 环境不要直接运行"，'
            '依赖会话工作区 /data/workspace 的原始文件。'),
    # === 契约 ==============================================================
    *[_m('contracts/' + n, 'contracts', 'critical', runnable=True,
         note='历轮实验前预注册的判定契约，口径的法定来源；'
              'README 与 docs/INDEX 基本不引用。')
      for n in ('INDEX.md', 'CONTRACT.md', 'CONTRACT_OMEGA.md',
                'CONTRACT_PSI.md', 'CONTRACT_PSI2.md', 'CONTRACT_PSI3.md',
                'CONTRACT_Q.md', 'CONTRACT_R.md', 'CONTRACT_S.md',
                'CONTRACT_T.md', 'CONTRACT_U.md', 'CONTRACT_V.md',
                'CONTRACT_W.md', 'CONTRACT_X.md', 'CONTRACT_Y.md',
                'CONTRACT_Z.md')],
    # === 会话内 harness ====================================================
    _m('harness/run_psi2.py', 'harness', 'high', ['main'],
       deps=['live_test.py', 'src/ 语料', '历轮 JSON'],
       runnable=False, note='真扩词表统一 harness（build / probe / metrics / 训练）。'),
    _m('harness/run_sgc_neg.py', 'harness', 'high', (),
       deps=['原始会话数据底座'], runnable=False,
       note='3072 样本泄漏负控。'),
    _m('harness/judge_cheap.py', 'harness', 'critical', (),
       deps=['历轮 JSON 判定文件'], runnable=False,
       note='参数化 72 实质轴判定 + Holm/Bonferroni 校正。'),
    _m('harness/sgcv6_final_judge.py', 'harness', 'critical', (),
       deps=['历轮 JSON 判定文件'], runnable=False,
       note='18 seeds 84 配对终判 + 安慰剂检验。'),
    _m('harness/analyze_sgc18.py', 'harness', 'high', (),
       deps=['历轮 JSON 判定文件'], runnable=False,
       note='18 seeds 判定数据组装。'),
    # === 埋在 evidence/ 下的真实训练实现 ====================================
    _m('evidence/simplcore_sgc_crosscheck/sgc_superpose.py',
       'buried_executable', 'critical', ['SuperposedSGC'],
       deps=['/data/workspace/cpu50m', '/data/workspace/lm_lab',
             'simplcore50m', 'sgc30m', 'easy_borrow', 'train80'],
       runnable=False, note=(
           '**最被埋没的核心**：P21 三路叠加原型（谱主干 SGC50M + J=64 定容表 '
           'sidecar + 0 参数/0 状态闭式触发门），logits = lg_A + gate⊙direct_B，'
           '严格 LTI、无 Q/K/V、无 (L,L) 分数矩阵；藏在 evidence/ 目录，'
           '依赖四个仓库外模块。')),
    _m('evidence/simplcore_sgc_crosscheck/p22_official_50m.py',
       'buried_executable', 'critical', ['make', 'train'],
       deps=['/data/workspace/cpu50m', 'simplcore50m', 'sgc30m',
             'sgc_superpose', 'train80'],
       runnable=False, note='P22 正式 50M 端到端训练（三臂 × 3 seeds，G1–G6 预注册判据）。'),
    _m('evidence/simplcore_sgc_crosscheck/p23_official.py',
       'buried_executable', 'high', ['make', 'train'],
       deps=['/data/workspace/cpu50m', 'sgc_superpose', 'p22_official_50m'],
       runnable=False, note='P23 定义内 kwarg 选型 + 独立 seeds 确认。'),
    _m('evidence/simplcore_sgc_crosscheck/p24_official.py',
       'buried_executable', 'critical', ['main'],
       deps=['/data/workspace/cpu50m', 'p23_official', 'p22_official_50m',
             'train80'],
       runnable=False, note='P24 补统计强度：独立 seeds 7/8/9，6-seed 配对主判定；'
            '与 P23 逐位同配置、不加机制。'),
    _m('evidence/simplcore_sgc_crosscheck/p25_official.py',
       'buried_executable', 'critical', ['main'],
       deps=['/data/workspace/cpu50m', 'p23_official', 'p24_official',
             'p22_official_50m'],
       runnable=False, note='P25-A4：50M 正式档补到 12-seed（10/11/12）配对判定。'),
    _m('evidence/simplcore_sgc_crosscheck/p25_placebo.py',
       'buried_executable', 'high', ['main'],
       deps=['/data/workspace/native_final', '/data/workspace/lm_lab',
             'placebo_lab', 'lm_lab'],
       runnable=False, note='P25-A3：真安慰剂臂（主臂换 TF/rope），6-seed 配对 + Holm。'),
    _m('evidence/simplcore_sgc_crosscheck/p25_cheap_guards.py',
       'buried_executable', 'critical', ['main'],
       deps=['/data/workspace/cpu50m', 'simplcore50m', 'sgc30m',
             'sgc_superpose', 'p23_official'],
       runnable=False, note='P25-A5：把"主干本身便宜仍是开放工程项"做成 50M 正式档'
            '真跑守护（零训练成本，前向/状态/内存）。'),
    _m('evidence/simplcore_sgc_crosscheck/p25_backend_evidence.py',
       'buried_executable', 'critical', ['main'],
       deps=['/data/workspace/simplcore_cloud_latest',
             '/data/workspace/cpu50m', 'gcc', 'ctypes', 'backend_contract.py',
             'sc_ref_backend.c', 'validate_backend.py'],
       runnable=False, note='P25-A1/A2：16-op 契约与 csrc fp32 CPU 参考后端真跑证据'
            '（gcc 真编译 + ctypes 数值冒烟 + V1/V2/V3/V8 读数），'
            '把 README 的 NOT_VERIFIED 项变成真读数；A6 装 torch 失败亦如实登记。'),
    # === 最新 main（e79cc39）合入的 EASY 系列；与本轮复兴互不覆盖 ===
    _m('easycore/easy_adapt.py', 'reservoir_series', 'critical', ['Easy'],
       scope='extended', note='免预训练 Easy 架构主体（22 轮能力迭代的成果）；'
            '由 main 的 P0–P5 系列合入，非本轮复兴对象。'),
    _m('easycore/icsp_free.py', 'reservoir_series', 'high', (),
       scope='extended', note='冻结谱 mixer 上的零训练模式（feat/icsp-free-pretrain）。'),
    _m('easycore/verify_easy.py', 'reservoir_series', 'high', (),
       scope='extended', note='Easy 系列断言入口（--verify-easy）。'),
    _m('easycore/verify_icsp.py', 'reservoir_series', 'high', (),
       scope='extended', note='ICSP 零训练模式断言入口（--verify-icsp）。'),
    _m('easycore/verify_cap.py', 'reservoir_series', 'high', (),
       scope='extended', note='攻坚系列守护入口（--verify-cap）。'),
    _m('harness/real_text_eval.py', 'reservoir_series', 'critical', (),
       scope='extended', note='真实文本 prequential 评测与可复现扫描 harness。'),
    _m('harness/stat_validation.py', 'reservoir_series', 'high', (),
       scope='extended', note='18-seed TOST/Holm 统计验证。'),
    _m('harness/capability_probe.py', 'reservoir_series', 'high', (),
       scope='extended', note='P2 结构能力探针（含泄漏审计）。'),
    _m('harness/boundary_audit.py', 'reservoir_series', 'high', (),
       scope='extended', note='P3 V<=256 生产边界审计。'),
    _m('harness/ledger_matrix.py', 'reservoir_series', 'high', (),
       scope='extended', note='P4 参数化账本矩阵。'),
    _m('harness/final_check.py', 'reservoir_series', 'high', (),
       scope='extended', note='P5 全入口一次性总检查。'),
    # === 本分支新增的复兴层自身（便于清单自洽） ===
    _m('easycore/registry.py', 'revival_layer', 'critical',
       ['MODULES', 'categories', 'list_modules', 'describe', 'load',
        'doctor_all', 'external_dependencies', 'inventory'],
       scope='extended', note='本轮统一登记表。'),
    _m('easycore/compat.py', 'revival_layer', 'critical',
       ['install', 'stub', 'SYNTHETIC'],
       scope='extended', note='可移植兼容层（合成替身，非实验复现）。'),
    _m('easycore/verify_registry.py', 'revival_layer', 'critical', (),
       scope='extended', note='复兴登记 13 项断言入口。'),
    _m('easycore/revive.py', 'revival_layer', 'critical',
       ['run', 'SYNTHETIC', 'DISCLAIMER'],
       scope='extended', note='第二十四轮：被埋没机制真复活验证。用合成替身真跑 '
            'O(1) 流式对偶 / FFT-IIR 双形式 / v6 复核 / 直达 logits 通路 / '
            '字典构造，8 项断言；显式 SYNTHETIC，不产实验数字。'),
    _m('easycore/contract_index.py', 'revival_layer', 'critical',
       ['index', 'find', 'by_axis', 'summary', 'parse_contract'],
       scope='extended', note='第二十四轮：16 份预注册契约的结构化判定口径索引，'
            '补齐 README/docs 导航零引用；只读解析，不判定、不重算实验。'),
    _m('easycore/dep_audit.py', 'revival_layer', 'critical',
       ['audit_file', 'audit', 'summary', 'checks', 'missing_modules'],
       scope='extended', note='第二十五轮：登记依赖 AST 自动审计，区分顶层/惰性 '
            'import、绝对路径注入与登记漂移，解释 9 个脚本为何不可跑。'),
    _m('easycore/contract_audit.py', 'revival_layer', 'critical',
       ['audit', 'summary', 'checks'],
       scope='extended', note='第二十五轮：契约可核验性地图，把判据分为结构型/'
            '统计型/统一口径型，明确统计判据 NOT_VERIFIABLE_HERE；'
            '只读，不判定契约。'),
    # main 并行推进的 arch1..5(easy) 架构线合入后新增的核心模块
    # （第三十三轮登记；不改动其实现，仅纳入统一登记表）
    _m('easycore/prequential.py', 'arch_series', 'core',
       ['Prequential', 'run', 'state'],
       note='arch2(easy): 让 1B-token prequential adaptation 在 CPU 上'
            '可运行；流式预quential 适配入口。'),
    _m('easycore/regret.py', 'arch_series', 'core',
       ['RegretLedger', 'bound', 'verify'],
       note='arch5(easy): 用纯账本量给出可逐步重算的遗憾界 '
            'L_mix <= min_k L_k + log K + 2B，7 条可运行断言。'),
    _m('easycore/shards.py', 'arch_series', 'core',
       ['shard', 'merge', 'verify'],
       note='arch4(easy): 1e9 规模 18 流分片（14 核约 0.4 天）；'
            'slot-conditional AA 复用死状态。'),
    _m('harness/arch_round10.py', 'arch_series', 'high', ['run'],
       note='arch10(easy): 能力边界收口，18-seed 正式长适配判据；'
            '零架构改动，第四次更正长适配增益衰减到噪声，'
            '并给异构体裁边界结论；产出 evidence/arch_round10.json '
            '与 machine_bench_arch10.json。'),
    _m('harness/arch_round9.py', 'arch_series', 'high', ['run'],
       note='arch9(easy): 自然语言能力复查 + 等长多域探针；零架构改动，'
            '把 arch8 组合配置放回原 18-seed 泛化判据复测，'
            '产出 evidence/arch_round9.json 与 nl_generalization_combo.json。'),
    _m('harness/arch_round8.py', 'arch_series', 'high', ['run'],
       note='arch8(easy): 修正跨域抗专化（4/4 held-out）；用既有 opt-in '
            '解析组件 kn_backoff 等消解计数污染，不改模型主体；'
            '产出 evidence/arch_round8.json。'),
    _m('harness/nl_generalization.py', 'arch_series', 'high',
       ['run', 'generate', 'curve'],
       note='experiment(easy): 18-seed 预注册跨语料 prequential 迁移实验，'
            '区分「学会部分自然语言」与 verbatim 记忆；'
            '产出 evidence/nl_generalization.json，约 8 分钟、'
            '不在只读自检里执行。'),
    _m('harness/machine_bench.py', 'arch_series', 'high',
       ['calibrate', 'run_1e9', 'main'],
       note='arch6(easy): 实机基准，把 1e9-token 的 0.4~4 天外推区间'
            '收成真值；产出 evidence/machine_bench.json 与 run1e9.json，'
            '属目标机器侧运行、仓库外归档。'),
    _m('harness/arch_probe.py', 'arch_series', 'high', ['probe', 'run'],
       note='arch1(easy): 词表与定容槽解耦的架构探针。'),
    _m('harness/arch_round2.py', 'arch_series', 'high', ['run'],
       note='arch2(easy): 1B-token prequential adaptation 的 CPU 可运行化证据。'),
    _m('harness/arch_round3.py', 'arch_series', 'high', ['run'],
       note='arch3(easy): 预算化寻址把长流平台期后推。'),
    _m('harness/arch_round4.py', 'arch_series', 'high', ['run'],
       note='arch4(easy): slot-conditional AA 复用死状态、1e9 分片 14 核。'),
    _m('harness/arch_round5.py', 'arch_series', 'high', ['run'],
       note='arch5(easy): 验证收口，遗憾界 logK+2B 等 7 条可运行断言。'),
    _m('easycore/revive_edge_audit.py', 'revival_layer', 'critical',
       ['run', '_declared', '_imported', '_runtime', '_edges'],
       scope='extended', note='第三十七轮：真复活声明可核验性对账。'
            'AST 抽 revive.py 的 modules_verified 声明与真实 import，'
            '干净子进程真跑 + reverse_deps 重算惰性代码边，'
            '四者按「声明⊆import、import=真实边」精确对账，'
            '杜绝手写白名单膨胀；只读，不产能力数字。'),
    _m('easycore/signature_audit.py', 'revival_layer', 'critical',
       ['report', 'pure_signature_rewrite', 'checks'],
       scope='extended', note='第三十二轮：用户显式授权的署名统一'
            '（旧署名 → kino-kino）只读核验；精确判定相对 '
            'origin/main 的 M 文件是否只含署名 token 改写，'
            '事实性 kino-koki/xxx 仓库路径原样保留。'),
    _m('easycore/crossref.py', 'revival_layer', 'critical',
       ['graph', 'summary', 'checks'],
       scope='extended', note='第三十一轮：124 份 md 的 370 条路径引用图，'
            '双口径解析（仓库根/文档相对）+ 真悬空登记 + 文本边与代码边并列；'
            '修了 core.quotePath 导致中文报告隐身的 bug。'),
    _m('easycore/speak_lineage.py', 'revival_layer', 'critical',
       ['lineage', 'verdict_chain', 'shared_base', 'cross_lineage', 'checks'],
       scope='extended', note='第二十九轮：speak 主线（origin/main 合入的 '
            'power_up1..23）谱系、23 轮结论链与跨主线结论对账；只读 '
            'git/文本/AST，不执行任何 speak 代码。'),
    _m('easycore/reproduce.py', 'revival_layer', 'critical',
       ['GENERATION_CONTRACTS', 'plan', 'replay', 'audit', 'checks'],
       scope='extended', note='第二十八轮：证据可复现性契约与冷启动重演，'
            '区分可重生成/归档/仓库外三类证据，只读重演并结构化比对。'),
    _m('easycore/orphan_ledger.py', 'revival_layer', 'critical',
       ['EXPLANATIONS', 'ledger', 'summary', 'checks'],
       scope='extended', note='第二十八轮：孤儿模块分类账本，给无 import '
            '消费者者一个可核验理由，NEEDS_REVIEW 如实保留不洗白。'),
    _m('easycore/reverse_deps.py', 'revival_layer', 'critical',
       ['graph', 'summary', 'checks'],
       scope='extended', note='第二十七轮：登记模块反向引用图（谁用了复活机制），'
            'AST import 边 + 只读 git cat-file 批量跨分支核对；发现能力主线直接复用。'),
    _m('easycore/branch_lineage.py', 'revival_layer', 'critical',
       ['lineage', 'summary', 'checks'],
       scope='extended', note='第二十七轮：分支谱系与可合并性审计，'
            '只读 git；证明两分支足迹互补（能力支纯修改 / 复兴支纯新增）、'
            '路径重叠 0。'),
    _m('easycore/entry_health.py', 'revival_layer', 'critical',
       ['probe', 'summary', 'checks'],
       scope='extended', note='第二十七轮：CLI 入口健康度实测，隔离子进程逐条'
            '执行全部导航入口，把「存在」升级成「能跑」；自身排除避免递归。'),
    _m('easycore/claim_audit.py', 'revival_layer', 'critical',
       ['CLAIM_SPECS', 'truth', 'audit', 'summary', 'checks'],
       scope='extended', note='第二十六轮：文档声明自动对账，只核对「当前状态」'
            '章节，历史轮次与时点快照不改写；区精确声明/结构常量/漂移。'),
    _m('easycore/evidence_map.py', 'revival_layer', 'critical',
       ['GROUPS', 'map_evidence', 'summary', 'checks'],
       scope='extended', note='第二十六轮：154 个 evidence 文件的机制层级归属图，'
            '只读文件名/路径，不解析结论；发现预注册判据跨 contracts/ 与 docs/。'),
    _m('easycore/overview.py', 'revival_layer', 'critical',
       ['ENTRIES', 'nav', 'checks'],
       scope='extended', note='第二十五轮：仓库统一导航卡，汇总登记/埋没信号/'
            '两份审计/机制复活/18 个 CLI 入口。'),
    _m('easycore/verify_revival.py', 'revival_layer', 'critical', (),
       scope='extended', note='第二十四轮：分支开发统一验收入口（机制复活 + '
            '契约索引 + 登记层 + main 零改动 + 核心 9 项）。'),
    _m('harness/revive_audit.py', 'revival_layer', 'high', (),
       scope='extended', note='main git 历史审计 + 证据生成。'),
    _m('evidence/simplcore_sgc_crosscheck/run_p22.py',
       'buried_executable', 'high', ['run', 'main'],
       deps=['/data/workspace/cpu50m', 'p22_official_50m'],
       runnable=False, note='P22 全自动串行调度（4.4GB 下避免双 50M 进程 OOM）。'),
]

BY_PATH = {m['path']: m for m in MODULES}


def categories():
    """返回 {分类: 条目数}。"""
    out = {}
    for m in MODULES:
        out[m['category']] = out.get(m['category'], 0) + 1
    return out


def list_modules(category=None, importance=None, runnable=None):
    """按条件筛选登记项，返回 path 列表。"""
    return [m['path'] for m in MODULES
            if (category is None or m['category'] == category)
            and (importance is None or m['importance'] == importance)
            and (runnable is None or m['runnable'] == runnable)]


def describe(path):
    """返回单条登记的副本；未登记抛 KeyError。"""
    return dict(BY_PATH[path])


def load(path):
    """懒加载包内 Python 模块；外部依赖脚本显式拒绝，不制造可跑假象。"""
    m = BY_PATH[path]
    if not m['runnable']:
        raise RuntimeError('external-dependency module, not runnable in clone: '
                           + path + ' (deps: ' + ', '.join(m['external_deps']) + ')')
    if not path.startswith('easycore/') or not path.endswith('.py'):
        raise ValueError('not an importable package module: ' + path)
    if m['compat_required']:
        from easycore import compat as _c
        _c.install()
    name = path[len('easycore/'):-3]
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module(name)


def doctor_all(compat=False):
    """逐个导入全部包内模块，返回 {路径: True 或 异常描述}。

    compat=True 时先安装 easycore.compat 合成替身，仅用于验证模块
    结构可加载，不代表复现原始实验（见 compat 模块文档）。
    """
    if compat:
        from easycore import compat as _c
        _c.install()
    out = {}
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    for m in MODULES:
        if not (m['runnable'] and m['scope'] == 'core'
                and m['path'].startswith('easycore/')
                and m['path'].endswith('.py')):
            continue
        try:
            importlib.import_module(m['path'][len('easycore/'):-3])
            out[m['path']] = True
        except Exception as exc:
            out[m['path']] = '{}: {}'.format(type(exc).__name__, str(exc)[:140])
    return out


def external_dependencies():
    """返回 {路径: 外部依赖列表}，只含 runnable=False 的条目。"""
    return {m['path']: m['external_deps'] for m in MODULES
            if (not m['runnable'] or m['compat_required'])
            and m['external_deps']}


def inventory():
    """机器可读完整清单。"""
    return dict(branch='feat/sgc-revival',
                base='origin/main @ 9bbd002',
                categories=CATEGORIES,
                category_counts=categories(),
                n_modules=len(MODULES),
                n_critical=sum(m['importance'] == 'critical' for m in MODULES),
                n_runnable=sum(bool(m['runnable']) for m in MODULES),
                n_compat_required=sum(m['compat_required'] for m in MODULES),
                modules=MODULES,
                external_dependencies=external_dependencies())


def main():
    ap = argparse.ArgumentParser(description='EasyCore 模块复兴登记表')
    ap.add_argument('--doctor', action='store_true', help='逐模块导入诊断')
    ap.add_argument('--json', action='store_true', help='输出机器可读清单')
    a = ap.parse_args()
    if a.json:
        print(json.dumps(inventory(), indent=1, ensure_ascii=False))
        return 0
    print('EasyCore 模块复兴登记表  {} 项 / {} critical / {} runnable'.format(
        len(MODULES), inventory()['n_critical'], inventory()['n_runnable']))
    for cat, desc in CATEGORIES.items():
        items = list_modules(category=cat)
        if not items:
            continue
        print('\n[{}] {}  ({})'.format(cat, desc, len(items)))
        for p in items:
            m = BY_PATH[p]
            flag = 'CRIT' if m['importance'] == 'critical' else '    '
            ext = '  EXT' if not m['runnable'] else ''
            print('  {} {} {}{}'.format(flag, p, m['symbols'][:3], ext))
    if a.doctor:
        d = doctor_all()
        bad = {k: v for k, v in d.items() if v is not True}
        print('\nDOCTOR_ALL  {}/{} OK'.format(len(d) - len(bad), len(d)))
        for k, v in bad.items():
            print('  FAIL', k, v)
        return 0 if not bad else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
