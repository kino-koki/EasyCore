# 第二十四轮：分支上的后续开发 —— 让被埋没的机制真正复活

> 分支 `feat/sgc-revival`，基线 `origin/main @ e79cc39`。
> 承接 `REVIVED_MODULES.md` 的历史翻查与整合；**本轮仍不修改、删除或
> 重命名 main 的任何既有文件**，只新增文件。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、上一轮留下的两个缺口

第二十三轮把"被埋没"量化并做成了清单：`__init__.doctor()` 只覆盖
`6/20`、clone 环境只有 `14/20` 可导入、9 个 50M 脚本藏在 `evidence/`、
16 个预注册契约在 README + docs/INDEX 中引用数为 **0**。

但整合停在"登记 + 可导入"：

1. 那 **6 个 `compat_required` 模块从未被真正运行过**。它们自
   `d5479e0` 落盘起就因缺会话数据底座沉睡，连两处漏 `import os` 的 bug
   都没人发现。compat 层只证明"能加载"，没证明"机制还成立"。
2. 契约仍是 16 份散落的 markdown，没有可查询的判定口径入口。

本轮就补这两件事。

## 二、机制真复活（`easycore/revive.py`）

显式安装 compat 合成替身，**真调用**沉睡模块的机制函数，做 8 项数值断言：

| 断言 | 实测 |
|---|---|
| `stream_dual_bitexact` | L=128/256/512，流式递推 vs 整段 forward `logitsΔ ≤ 1.28e-15`、`ZΔ ≤ 3.33e-16` |
| `stream_state_constant` | 三档 L 状态恒 **6529 B**（O(1)，与 L 无关） |
| `fft_dual_1e4` | 4 组（2 L × fp64/fp32）最差 `6.56e-07`，过 1e-4 |
| `fft_yn_vs_iir` | `impulse_response + fft_yn` vs 二阶 IIR 递推 `3.21e-13` |
| `v6_dual_bitexact` | `sgcv6_verify` 的 FFT/流式复核，两者 `< 1e-10` |
| `direct_read_zero_extra` | `DirectReadBlock.extra_params = 0`、状态 `4096 B`、`direct` 通路存在且有限 |
| `dictionary_constructible` | `SGCLayerNumpy` 的 `psi_matrix (16,64)` rank `13`、`step` 可跑、`state_bytes` 正常 |
| `audit_modules_live` | `sgc_property_audit.check` / `sgcv6_real_cost.make` / `sgcv6_property_audit` 可调用 |

**8 个模块复活、8 项断言全过、耗时 0.17 s**。数字虽小，含义很明确：
这些不是死代码，O(1) 流式对偶、FFT/IIR 双形式、直达 logits 通路在
合成口径下仍逐位成立；缺的从来不是实现，是入口和导航。

⚠️ **口径红线**（写进 `DISCLAIMER`，并由 `REVIVE_SYNTHETIC_HONEST` 断言守护）：
替身语料来自 `numpy.default_rng`，与 Tiny Shakespeare / bigram 真词表无关。
本轮读数**只证明机制恒等式与结构属性**，不是实验复现、不是能力数字、
不用于判定契约的赢/平/输、不宣称任何 bpc 或规模化质量。
9 个 50M 脚本与 5 个会话 harness 依旧如实登记为 `runnable=False`，
`load()` 明确抛错列出依赖，不伪造可跑假象。

## 三、契约判定口径索引（`easycore/contract_index.py`）

只读解析 `contracts/*.md`，把 16 份契约变成可查询的结构化索引：
标题、轮次、日期、**判据关键词**、**判定轴**、显式条目标签
（`P1..` / `Ω1,Ω2` / `G1..` / `A.` `B.`）、结论标记。

```bash
python -m easycore.contract_index              # 摘要 + 清单
python -m easycore.contract_index --find CI95  # 关键词检索
python -m easycore.contract_index --axis bpc   # 判定轴检索
python -m easycore.contract_index --json       # 机器可读
```

实测：`16 份 / 646 行 / 37972 B`；`gradcheck` 出现在 14 份、
`CI95` 4 份、`bootstrap` 3 份、负控 2 份；
`find("bootstrap")` 命中 3 份、`by_axis("bpc")` 命中 15 份。
这样"什么算达成"的法定来源不再只能靠翻目录找。

## 四、统一验收（`easycore/verify_revival.py`）

一次验完三件事，**18 项断言 `ALL_PASS = True`**：

- 机制复活的 8 项展开 + 合成口径诚实标注 + 8 模块覆盖；
- 契约索引完整 / 判据覆盖 / 可查询；
- 登记层未退化（**53 py + 16 契约 = 69 项**、compat `20/20`）、
  `origin/main` 既有文件 **0 修改/删除**、核心 9 项 `--verify` 仍全过。

```bash
python -m easycore.verify_revival
python -m easycore.verify_revival --json   # -> evidence/revival_dev_round2.json
```

## 五、本轮新增文件（全部为新增，零改动既有文件）

| 文件 | 作用 |
|---|---|
| `easycore/revive.py` | 机制真复活验证（SYNTHETIC，8 断言） |
| `easycore/contract_index.py` | 16 份契约的判定口径索引 |
| `easycore/verify_revival.py` | 18 项统一验收入口 |
| `docs/REVIVAL_DEV_ROUND2.md` | 本报告 |
| `evidence/revival_dev_round2.json` | 机器可读读数（显式 `synthetic: true`） |

同步更新（本分支自己新增的文件）：`easycore/registry.py`（69 项登记）、
`easycore/verify_registry.py`（14 项断言，覆盖检查包含未跟踪新文件）、
`harness/revive_audit.py`（53 py 口径）、`docs/REVIVED_MODULES.md`。

## 六、边界

与 `feat/easy-reservoir` 的 22 轮能力迭代互不覆盖；本轮不产出新能力
数字、不动任何核心实现、不跑 50M 训练、不判定契约结论，也不向
`main` 推送。后续开发继续在 `feat/sgc-revival` 上进行。
