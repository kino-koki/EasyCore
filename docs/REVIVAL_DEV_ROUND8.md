# 第三十轮：r24 转折纳入对账，登记跨主线的真实边界连接点

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND7.md](REVIVAL_DEV_ROUND7.md)。
> 本轮仍**不修改、删除或重命名 main 的任何既有文件**，只新增/更新
> 本分支自己新增的文件；向 `origin/main` 的推送始终为零。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、main 又推进了一轮，且推翻了上一轮的瓶颈结论

同步 `origin/main`：`b6f03de → 2bee433c`（`power24(speak)`），
零冲突合并进本分支。

`FREEZE24.md` 的关键内容：

- 用户指令「**不预训练、便宜、能力强，是不是白得不重要**」→
  **撤销 r23 的「放宽红线做真训练」**，恢复无梯度 / 无 checkpoint /
  无离线训练 / 无外部语料；允许**付费**（新增状态与墙钟）。
- 花 **1,148,000 B** 买到 3 个 shielded 结构能力，
  **`H1`（bracket 与 copy_last 同时成立）首次成立**。
- 真正的杠杆是**读出容量，不是可寻址性**：T3（A1 精确可寻址缓冲 +
  在线混合门）与纯 B1 读出在 7/8 任务上读数逐位相同，
  门自动学到 `mix_g≈0.0044`（几乎不信 A1）。
- 冻结判据机械输出仍是 `NO-BREAKTHROUGH`，唯一未过的 G3 长屏障闸：
  108 个 aborted 中 **54 个是上游 `Easy` 架构 `SparseCnt` 固有触顶**，
  另 54 个是 T3 超预算；非触顶 90 组里 T3 `0.5169 > C0 0.4623`，
  bracket `+0.1286` / count `+0.1713` 增益仍在。

这直接改写了第二十九轮 `cross_lineage` 里「r23 瓶颈定位语料规模 →
speak 主线收口」的表述，必须更新而不是让旧结论继续挂在那里。

## 二、结论链与对账的更新（不覆盖历史）

`easycore/speak_lineage.py`：

- `verdict_chain` 增加第 7 个关键转折 `2bee433`，
  标注「撤销 r23 放宽、付费买能力、H1 首次成立、杠杆为读出容量」；
  `VERDICT_TURNS_REGISTERED` 从 ≥5 提到 ≥7。
- `cross_lineage` 的 speak 链 ceiling 改为**并列登记** r21 / r23 / r24
  三段结论，evidence 指向 `FREEZE24.md`；
  `convergent_reading` 补上「允许付费状态时天花板可被局部突破」；
  `divergent_reading` 明写 **r24 精化了 r23 的语料规模瓶颈结论，
  以后者并列登记、不覆盖前者**。
- 新增 `cross_line_link`：
  `OBSERVED_BOUNDARY_LINK`，从「本分支第十三轮 `SparseCnt` 定容链表」
  到「r24 长屏障 G3 aborted」，附 54/54/90 三组读数与
  「只读登记连接点、不改写 r24 结论、不判定因果、不重算实验」声明；
  `CROSS_CHAIN_HONEST` 增加该字段校验。

⚠️ 这是**已落盘结论的并列登记**，不是本分支去证明能力突破，
也不是把 r24 的失败归因于我们的实现。

## 三、谱系实测（合并 r24 后）

| 项 | 值 |
|---|---:|
| `speak/` 文件 | **236** |
| 分叉后提交 | **27** |
| FREEZE / 配置哈希 | **24 / 25** |
| evidence json / py | 93 / 91 |
| 共享底座 import 边 | **26**（全指向 `easy_adapt`） |
| 关键转折 | 7 |

91 个 speak py 全部可解析；`reverse_deps` 第一枢纽仍是
`easy_adapt`（24 消费者）。

## 四、验收与口径

统一验收 **140 项断言 ALL_PASS**（经证据对账纳入更新后的
`speak_lineage.json`），12 套自检全过，登记层 **80 项（64 py + 16 契约）**、
35 个 CLI 入口、可复现契约 17 个（12 可重生成 / 5 归档 / 35 仓库外）。

`origin/main` 既有文件 **0 修改/删除**，两分支 `MERGE_COMPATIBLE=True`、
路径重叠 0。核心 9 项 `--verify` 未动。

口径红线不变：只读文本/AST/元数据审计 + 只读自检，
不执行任何 speak 模块、不训练、不重算实验、不判定契约、不产能力数字。

## 五、本轮新增/更新文件

新增：`docs/REVIVAL_DEV_ROUND8.md`。

更新（均为本分支自己新增的文件）：`easycore/speak_lineage.py`、
`easycore/claim_audit.py`（最新轮文档）、`docs/REVIVED_MODULES.md`
及若干重生成证据。

与 `feat/easy-reservoir` 互不覆盖；本轮不向 `main` 推送。
