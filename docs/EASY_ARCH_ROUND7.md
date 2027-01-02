# 架构第七轮：CI 首次红灯的根因，与语料可移植性

> 定位：CI 修复轮，**零架构改动、零新能力声明**。
> 复现：`EASYCORE_FORCE_STDLIB_CORPUS=1 python -m easycore --verify-easy --json`；
> 证据：`evidence/ci_bootstrap.json`；回归 `--verify-easy` 38/38。
> **结果：CI 三层全绿** —— 最终验证 run `53150191010`
> （`workflow_dispatch`, `45b8c52`）`completed success`，
> `fast` / `full` / `evidence` 三 job 全过，`evidence` **12/12 步**。
> 五次 run 的完整链（红 → 绿 → 暴露第三层 → 修复 → 全绿）登记在
> `evidence/ci_bootstrap.json`。

第六轮推送后 GitHub Actions 首次运行 `EasyCore CI`（run 53140459501）
**红灯**：`fast` job 在第 9 步 `verify-boundary` 失败，`full` / `evidence`
被 skip。本地同一命令是绿的 —— 于是这轮专门查「本地绿、CI 红」。

## 一、根因：harness 依赖会话沙盒的系统绝对路径

`harness/real_text_eval.py` 把语料写死成：

```
PYDOC      = /usr/lib/python3.10/pydoc_data/topics.py
CODE_FILES = /usr/lib/python3.10/... , /usr/lib/python3/dist-packages/...
```

这是原会话沙盒的「数据底座」绝对路径（README 早就注明 `harness/`
依赖外部数据底座、clone 环境无需运行）。GitHub 托管 runner 上无这些文件，
`corpus('english_prose')` 直接 `FileNotFoundError` →
`boundary_audit.load_and_latency` 抛错 → `--verify-boundary` exit 1。
并且 `--verify-easy` / `--verify-cap` / `--real-eval` 都 import 了同一个
`corpus()`，若只修 boundary 也躲不过 `full` job。

## 二、第一次尝试（失败，如实登记）

先做了「仓库内回退」：缺系统路径时读 `README.md` / `easycore/*.py`。
`--verify-boundary` 和轻量 `--real-eval` 确实绿了，但强制回退实测：

| 命令 | 仓库内回退 |
|---|---|
| `--verify-easy --json` | **ALL_PASS=False**（299 s） |
| `--verify-cap --json` | **ALL_PASS=False**（556 s） |

原因：这两个判定的增益阈值（≥0.05 bit 等）是在 pydoc 英文说明文语料上
预注册的，换成技术 Markdown 后语料统计变了，判据不成立。
**结论：不能随便换语料**，回退必须保持「同类系统真实文本」。

## 三、最终修复：三级解析，优先同类 stdlib 文本

`harness/real_text_eval.py` 的 `corpus()` 改为：

- **L1** 原绝对路径（本地正式 evidence 口径，**逐位不变**）
- **L2** 活跃解释器 `sysconfig` / `numpy.__file__` 解析出的**同类系统真实文本**：
  `pydoc_data/topics.py`、`_pydecimal.py`、`argparse.py`、
  `numpy/ma/core.py`、`email/_header_value_parser.py`。无硬编码版本号，
  不复制语料、不联网
- **L3** 仓库内 `README.md` / `easycore/*.py`，仅前两级都缺时兜底

`CORPUS_SOURCE` 显式登记命中来源，`real_text_eval.run()` 把它写进 JSON 输出，
CI `fast` job 也新增一步打印来源 —— 避免回退读数被误当正式 evidence。
`EASYCORE_FORCE_STDLIB_CORPUS=1` / `EASYCORE_FORCE_REPO_CORPUS=1`
可本地强制复现各级。

**本地强制 L2 回退实测（模拟 CI 环境）**

| 命令 | 结果 |
|---|---|
| `--verify-boundary` | PASS，4/4 活跃不变量 |
| `--verify-easy --json` | **ALL_PASS=True**（249 s） |
| `--verify-cap --json` | **ALL_PASS=True**（335 s） |
| `--real-eval` / full 档 | 见 `evidence/ci_bootstrap.json` |

即 CI 上的 stdlib 同类文本足以复现全部判定口径，且**本地 L1 正式
evidence 未被改动**。

## 四、顺带修的 CI 分层问题

- `--json` 在 `real_text_eval.run` 里是 **full 档开关**（不只输出格式），
  本地实测 >12 分钟；已从 `full` job 挪到周度/手动的 `evidence` job，
  `full` job 只跑轻量档（约 21 s）。
- `verify-cap`（312 s）、`verify-stat`（155 s）不进 `fast`。
- `evidence` job 超时由 45 → **90 分钟**（含 full 档扫描 + 4 个 quick harness
  自检），超时只影响周度自检，不阻断 PR。

## 五、再往下摸一层：手动跑 `evidence` job

前三次 run 里 `evidence`（周度/手动）一直被 skip，等于第三层从没验证过。
用 `workflow_dispatch` 手动触发 run `53147493397` 后：

- `fast` success、`full` success
- `real-eval --json` **full 档扫描 success**（本地 >19 分钟没跑完，runner 上过了，
  90 分钟超时足够）、`verify-stat` success
- **`arch2 quick` 失败**，后续 4 个 harness 自检被 skip

根因同类但不相同：`harness/arch_round2.py` 的 `resume_equiv()` 把临时
checkpoint 硬编码为 `/data/workspace/_r2_resume.npz`，
`arch_round4.py` 的 `state_and_resume()` 同样用
`/data/workspace/_r4_resume_*.npz`。CI runner 无该目录 → `np.save` 失败。
已改为 `tempfile.mkstemp()` + `try/finally` 清理，全仓清查后
`harness/` 与 `easycore/` 再无 `/data/workspace` 硬编码（仅注释提及）。

本地强制 L2 回退串跑整套 evidence 命令：
`arch2/3/4/5 quick` 与 `machine_bench --calibrate` **5/5 exit=0**。
注意 quick 档会临时改写 `evidence/arch_roundN.json`，
这些改动**不提交**，正式 18-seed evidence 保持原样（CI 里也只上传 artifact）。

**二次 dispatch 验证**（run `53150191010`, `45b8c52`）：
`completed success`，`fast` / `full` / `evidence` 三 job 全过，
`evidence` 12/12 步 —— full 档 `real-eval --json`、`verify-stat`、
`arch2~5 quick`、`machine_bench --calibrate`、artifact 上传全部绿灯。
至此 CI 三层不再有"从未运行过"的分支。

## 六、边界

- **零架构改动**：`easycore/easy_adapt.py` 未改；本地 L1 口径
  `--verify-easy` **38/38**；27 轮 speak、arch1~6 结论不推翻。
- L2 是与原语料同类的 Python 文档/源码文本，但**版本内容不完全相同**；
  CI 判定用于守护不变量，不产出新的正式 evidence 数字。
- L3（README 回退）已实测会让 `verify-easy` / `verify-cap` 判据失效，
  因此只作「能跑起来」的最后兜底，**不宣称判定等价**。
- 1e9 真值仍需实机 `harness/machine_bench.py`；本轮不提供任何实机数字。
- V=256 字节级、状态 4.14 MB，**不是 1B 参数模型**；全程无梯度、
  无优化器、无离线预训练；无任何规模质量或 SOTA 声明。
