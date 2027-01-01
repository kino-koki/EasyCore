# 第二十九轮：合并平行主线，把 speak/ 纳入可核验视野

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND6.md](REVIVAL_DEV_ROUND6.md)。
> 本轮仍**不修改、删除或重命名 main 的任何既有文件**，只新增/更新
> 本分支自己新增的文件；向 `origin/main` 的推送始终为零。
> 全部读数可由 `python -m easycore.verify_revival` 复现。

---

## 一、先解决上一轮遗留的同步问题

第二十八轮末发现远端 main 被并行推进，但本地 `git fetch` 持续报
`cannot pread pack file: Input/output error`。本轮定位为**沙盒对
`.git/objects/pack/` 下新建 pack 的读取限制**：已有 12-28 的旧 pack 能读，
`fetch-pack` 写出的 `tmp_pack_*` 无法 `pread`。

修法不是删数据，而是改同步方式：
`git -c fetch.unpackLimit=1000000 -c transfer.unpackLimit=1000000 fetch`
强制解包成 **loose objects**，绕开 pack 写入。同步成功。

```
origin/main: e79cc39 → 01d5190   (+25 提交 / +251 文件)
```

`git merge origin/main --no-edit` **零冲突**（`cad1dc2`）：
main 的 251 个变更全在 `speak/` 下（另 `README.md` 修改），
与本分支 38 个新增文件**路径重叠 0**。合并后仓库 524 文件 / 88 提交。

## 二、merge 之后浮现的真问题

合并立刻让三项旧断言露出真实变化，都没有靠放宽判据糊过去：

| 现象 | 原因 | 处理 |
|---|---|---|
| `REGISTRY_COVERS_BRANCH` 失败 | 152 py / 63 登记 | 口径改为**核心区** 63 py = 63 登记；`speak/` 89 py 由新模块单独审计 |
| `reverse_deps` 枢纽变化 | `easy_adapt` 跃至 **24 消费者** | 视为跨主线血缘证据，登记而非修正 |
| `branch_lineage` 两项失败 | 远端分支 tip 尚未含合并 | 推送合并后恢复 |

`revive_audit` 同步拆成 `registry_covers_core_python` 与
`speak_line_separate` 两条，各 64 / 89 py。

## 三、`easycore/speak_lineage.py`：谱系、血缘、结论对账

`origin/main` 上其实是一整条完成的平行主线：
`feat/easy-speaks` 的 **power_up1..23** 经 `final22` fast-forward 进 main。
此前所有审计只覆盖 `easycore/ + harness/ + evidence/`，对它一无所知。

### 谱系（只读 git + 文本/AST，不执行任何 speak 代码）

| 项 | 实测 |
|---|---:|
| `speak/` 文件 | **227** |
| 分叉后提交 | **26** |
| `FREEZE*.md` / `config_sha256.txt` | **23 / 24** |
| evidence json / py / md | 88 / 89 / 25 |
| 阶段目录 | 27 |
| FREEZE 与配置哈希成对 | 23 |

26 个提交里 23 个是 power_up 轮次，另有 `feat(speak)` 首句与
`evidence(disruptive)` 两份起点证据。每份 FREEZE 都可解析、有标题与判据段。

### 共享底座：这条主线不是外来的

AST 扫 89 个 speak py（89/89 可解析），import 边落到一个登记目标：
**`easycore/easy_adapt.py` 的 `Easy` 类，26 条边**。
合并后 `reverse_deps` 的第一枢纽从 `core_forever12`(10) 变成
`easy_adapt`(24)，正是这条血缘的独立印证。

也就是说：`feat/easy-reservoir`（能力迭代）、`main::speak`
（说出第一句话）、本分支（机制复兴）**共享同一个免预训练底座**。

### 23 轮结论链的关键转折

- `68f9205` r1 零 unk 字节表示，冻结指标 +72.4%
- `a26b1d4` r10 ~100M 态免预训练实例，明确「容量买不到什么」
- `b5073bb` r16 首次换范式尝试，解析分布类失败
- `1ff63f9` r21 **边界最终闭环**，六条路径 `passing=[]`
- `f484f2d` r22 总收口、回归保护、主干同步
- `01d5190` r23 用户拍板**放宽红线做真训练**，梯度训练同样失败，
  瓶颈定位到语料规模（同一份 40000 token 训练流）

## 四、三条独立证据链的对账（不互相证明）

| 链 | 尺子 | 天花板结论 |
|---|---|---|
| `feat/easy-reservoir` | 字符级 prequential bpc | 16k 增益 0.25 → 65k 收窄到 0.10~0.12，计数基线追上；后由 deep/apex 变长上下文打破 |
| `main::speak` | G1–G6 成句 / 32 组 / held-out 连贯 | r21 六路径 `passing=[]`；r23 放宽梯度仍失败，瓶颈定位语料规模 |
| `feat/sgc-revival` | 只读审计断言 / 覆盖 / 可复现性 | 不产能力数字；20 个缺失模块名、35 份仓库外证据、契约「可在此核对 0 份」 |

**方向一致处**：两条能力线都在「同一份小规模训练流上，免预训练的
解析/计数类机制收益有明确天花板」上收敛，一条指出计数基线追上，
一条指出语料规模瓶颈。
**明确不一致/不可比处**：尺子不同、语料不同、冻结判据不同；
本分支是审计线不参与能力印证；`easy-reservoir` 后续仍用变长上下文压低
bpc，而 speak 主线在换范式全失败后收口。

⚠️ 这是**已落盘结论的并列登记**，不是交叉证明。三条链的 disclaimer
明写 `Independent chains do NOT prove each other`。

## 五、验收与口径

`verify_revival` 采用证据对账纳入 `speak_lineage.json`，
新增 `SPEAK_TREE_SEPARATE`、`SPEAK_LINEAGE_SUBSTANCE`；
登记层 **80 项（64 py + 16 契约）**、导航 **35 个入口**、
可复现契约 **17 个（12 可重生成 / 5 归档 / 35 仓库外）**、12 步拓扑；
冷启动重演 **12 步 / 5 MATCH / 3 库存敏感 / 2 重型跳过 / 2 副作用 / 0 STALE / 0 失败**。

`origin/main` 既有文件 **0 修改/删除**，两分支 `MERGE_COMPATIBLE=True`、
路径重叠 0。核心 9 项 `--verify` 未动。

口径红线不变：只读文本/AST/元数据审计 + 只读自检，
不训练、不重算实验、不判定契约、不产能力数字。

## 六、当前状态

合并后仓库 **524 文件 / 88 提交**；`speak/` 227 文件 / 26 提交 /
23 FREEZE / 24 配置哈希 / 88 evidence json / 89 py；
共享底座 26 条 import 边全指向 `easy_adapt`；
核心区登记 64 py + 16 契约 = **80 项**、35 个 CLI 入口、
统一验收 `ALL_PASS = True`（140 项断言）。

## 七、本轮新增/更新文件

新增：`easycore/speak_lineage.py`、`docs/REVIVAL_DEV_ROUND7.md`、
`evidence/speak_lineage.json`、`evidence/revival_dev_round7.json`。

更新（均为本分支自己新增的文件）：`easycore/registry.py`（80 项）、
`easycore/verify_revival.py`、`easycore/overview.py`（35 入口）、
`easycore/reproduce.py`、`easycore/entry_health.py`、
`easycore/claim_audit.py`、`easycore/evidence_map.py`、
`harness/revive_audit.py`、`docs/REVIVED_MODULES.md` 及若干重生成证据。

与 `feat/easy-reservoir` 互不覆盖；本轮不向 `main` 推送。
