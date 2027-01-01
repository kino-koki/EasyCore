# 架构第六轮：把守护接进 CI，并把实机基准交到你手上

> 定位：工程收口轮，**零架构改动、零新能力声明**。
> 复现：`python -m easycore --verify-regret`、`harness/machine_bench.py`；
> CI：`.github/workflows/ci.yml`；回归 `--verify-easy` 38/38。

第五轮之后剩下的不是架构问题，是两件工程事：
`(a)` 你给的带 `workflow` scope 的 token 一直没用上；
`(b)` 「1e9 到底几天」在沙盒里只能给 0.4~4 天的区间，真值必须实机跑。

## 一、CI：五轮的全部守护变成每次 push 的红灯

新增 `.github/workflows/ci.yml`，三层：

| job | 触发 | 内容 | 沙盒实测耗时 |
|---|---|---|---|
| `fast` | 每次 push / PR | doctor、verify(9)、verify-icsp(10)、verify-cap、verify-regret(7 条断言)、verify-boundary、verify-matrix、verify-stat、verify-probe | 秒级 |
| `full` | 同上，needs fast | verify-easy **38/38** + real-eval，结果上传 artifact | verify-easy 约 233 s |
| `evidence` | 手动 / 每周一 | arch2~5 `--quick` 格式自检 + machine_bench 校准脚本可运行 | 分钟级 |

要点：
- 只 `pip install "numpy>=1.24"`，**不下载语料、不下载权重、不用 GPU**，
  与 README 的「只依赖 NumPy」红线一致。
- `OPENBLAS_NUM_THREADS=1`：每个 job 单流，避免 BLAS 线程争抢内存带宽。
- `--verify-regret --steps 2500` 把第五轮那 7 条断言（含望远镜恒等式、
  Lipschitz、B=0 的全局档取等）纳入常规守护；以后谁改坏聚合账本会直接红。
- `evidence` job 的 quick 档只验脚本可运行/格式/逐位等价，
  **正式判定仍用 18 seeds 本地或实机跑**；quick 会临时改写
  `evidence/*.json`，CI 不提交，仅上传 artifact，不改仓库。

`workflow` scope 的意义就在这里：推送含 `.github/workflows/*.yml` 的提交
不再被 `refusing to allow a Personal Access Token to create or update
workflow` 拒绝。

### 接 CI 当场暴露的一个过时守护

第一次本地模拟 CI 命令，`--verify-boundary` 直接 **exit=1**：

```
AssertionError: boundary audit checks failed
checks: V257_FAIL_LOUD=False, 其余 4 项 True
```

根因不是回归，是**守护口径没跟上架构**：arch1 把列宽改成随 `|V|`
解析自适应（uint8/16/32）后，V=257 本就不再 `fail-loud` 而是被正确支持；
CLI 里那条 `assert all(x['fail_loud'] ...)` 从 arch1 起就与实现矛盾，
因为此前没人把这条入口接进自动化，一直没暴露。

已修：新判据要求三档 V>256 均正常构造且非零状态、
`V257_FAIL_LOUD is False` 显式登记，并保留
`SATURATION_SEMANTICS_IDENTIFIED / SENTINEL_NEVER_COLLIDES /
STATE_LEDGER_CONSISTENT / NO_SILENT_OVERFLOW` 四项活跃不变量与
uint16 饱和仍登记为 SILENT。属 CLI 守护口径修正，不改模型。

### 按实测耗时分层

| 入口 | 沙盒实测 | 归属 |
|---|---|---|
| doctor / verify / icsp / regret / boundary / matrix / probe | 0.5~3 s | `fast` |
| verify-easy | 233 s | `full` |
| verify-cap | 312 s | `full` |
| real-eval（不带 --json） | 21 s | `full` |
| real-eval **--json**（full 档扫描） | > 12 min | `evidence`（周度/手动） |
| verify-stat (quick) | 155 s | `evidence`（手动/周度） |

第二个坑：`--json` 不只是输出格式开关 —— `real_text_eval.run` 里
`full = ('--full' in sys.argv or '--json' in sys.argv or ...)`，
所以带上它会切进**昂贵扫描档**，本地实测 >12 分钟仍未结束，
比轻量档慢一个数量级。已把 full 档挪到周度/手动 job 并设
`timeout-minutes: 90`（见 `docs/EASY_ARCH_ROUND7.md`），`full` job 只跑轻量档。

所以每次 push 的 `full` 约 10 分钟，`fast` 秒级，慢统计与 full 扫描
自检不拖 PR。

## 二、实机基准：`harness/machine_bench.py`

沙盒是 EPYC 9754 上 3 个逻辑核配额，与 E5-2690 v4 的 14 物理核不可类比，
**再怎么在沙盒里外推都收不成真值**。所以把基准写成你在实机上跑的脚本：

```bash
# 1) 缩放校准（几分钟）：workers 阶梯实测曲线
OPENBLAS_NUM_THREADS=1 python harness/machine_bench.py --calibrate \
  --workers 1,2,4,8,14 --cal-tokens 3000 \
  --out evidence/machine_bench.json

# 2) 真跑 1e9（18 流 × 55,555,556 步，可断点续）
OPENBLAS_NUM_THREADS=1 numactl --cpunodebind=0 --membind=0 \
  python harness/machine_bench.py --run-1e9 \
    --workers 14 --window 1000000 \
    --out evidence/run1e9.json --out-dir shards/ --resume
```

`--calibrate` 固定用第四轮推荐档（`budget256 / gate_mode=slot / deep=on`），
逐 workers 量聚合吞吐、每核吞吐、speedup、bpc，并给三个数：

- `days_1e9_at_measured_peak` —— **用实测峰值吞吐算的快答案**（这是要收的那个真值）
- `days_1e9_ideal_linear_14c` —— 第四轮那个理想线性上界（对照用，≈0.4 天）
- `days_1e9_fitted_14c` —— 拟合斜率外推（对照用，第五轮 ≈4 天那类）

`--run-1e9` 直接把 18 片落 `shards/shard_XX.npz`，`--resume` 逐片续；
输出 `days`、`bpc_mean ± bpc_std`、CI95、均匀基线、状态字节数与机器信息。
加 `--input corpus.txt` 可给独立语料；不给就是循环 README
（**会抬高 verbatim 记忆读数，脚本在输出里明确标注**）。

沙盒冒烟（2 workers、1000 步/片）：聚合 2090.4 → 2458.5 tok/s、
每核 2090 → 1229、bpc 两档逐位一致 5.5368，脚本可运行、JSON 可序列化。
这只是**脚本自检**，不是实机结论。

## 三、六轮总账

| 轮 | 动作 | 关键读数 | 状态 |
|---|---|---|---|
| arch1 | 词表与定容槽解耦 | V=4096: 641 MB → 4.28 MB | opt-in |
| arch2 | 长流触顶衰减 + checkpoint/resume | 1e9 工程可跑；hash64 平台 3.29~3.40 | 0.49 MB |
| arch3 | budget 地址 + 双杠杆负结果 | 长流末窗 2.4338；闸门=专家相对质量 | 2.57 MB |
| arch4 | slot 条件聚合（启用死状态） | 长流末窗 **1.8330**；18 流分片 | 4.14 MB |
| arch5 | 验证收口、更正两处 | 跨文档迁移 −0.38~−0.54 bit；遗憾界 `logK+2B` 平凡 | 不变 |
| **arch6** | **CI + 实机基准** | 守护自动化；真值交给实机 | 不变 |

## 四、边界

- **零架构改动**：`easycore/easy_adapt.py` 未改；P0 默认档 bpc/state 逐位等价，
  `--verify-easy` **38/38**；27 轮 speak、arch1~5 全部结论不推翻。
- CI 的 `full` job 在 GitHub 托管 runner 上跑，性能与实机无关，
  **只是判定口径守护**，不产生任何性能数字。
- `evidence` job 的 quick 档是 3 seeds，**不作能力判据**（p25 教训）。
- 1e9 真值、14 核实测曲线、独立语料判定**均需你在 2690v4 上执行**；
  本轮不提供任何实机数字，不把沙盒外推包装成实测。
- V=256 字节级、状态 4.14 MB，**不是 1B 参数模型**；全程无梯度、
  无优化器、无离线预训练；无任何规模质量或 SOTA 声明。
