# 第三十二轮：按用户指令统一全分支署名

> 分支 `feat/sgc-revival`，承接 [REVIVAL_DEV_ROUND9.md](REVIVAL_DEV_ROUND9.md)。
> 本轮是用户显式授权的**唯一一次内容改写**：不向 `main` 推送、
> 不回改任何历史提交、不虚构任何名字。

---

## 一、指令与执行口径

用户：「所有文件署名全部改为 `kino-kino`（不是虚构的名字青奈科技），
做你那个分支就行」，并允许「先做好你现在做的，改署名等一会也行」。

于是先把第三十一轮收尾（全量证据收敛、`0912861` 推送）做完，
再执行署名统一。执行的精确口径：

| 项 | 处理 |
|---|---|
| 署名语义的旧名 | 全部改为 `kino-kino` |
| `kino-koki/xxx` 仓库路径 / URL | **原样保留**（真实 GitHub 地址，不是署名） |
| 历史提交 | 不回改 |
| `main` 远端 | 不推送 |
| 虚构名字「青奈科技」 | 全树检索为 0，从未出现，无需清理 |

全树扫描结果是 **45 个文件 / 79 行 / 79 处署名 token** 被统一；
改完残留 **0**；`kino-koki/` 事实性路径引用 **32 条**完好保留。
分区：`speak` 40、`(root)` 2（README、LICENSE）、`evidence` 2、`docs` 1。

## 二、可核验守护：`easycore/signature_audit.py`

不是替换完就算，新增只读审计模块：

- `NO_OLD_SIGNATURE_RESIDUAL`：全树无署名语义的旧名残留；
- `NEW_SIGNATURE_UNIFORM`：新署名覆盖 ≥40 文件 / ≥70 行；
- `PATH_REFS_PRESERVED`：事实性仓库路径引用 ≥30 条、≥5 文件；
- **`MAIN_DIFF_SIGNATURE_ONLY`**：相对 `origin/main` 的每个 `M` 文件，
  把新署名还原成旧署名后必须与 origin/main 版本**逐位一致**，
  任何实质改动都会判未授权 → 实测 `M=45 / 未解释=0`；
- `AUTHORIZATION_DISCLOSED` / `READ_ONLY_SCOPE` 守口径。

`core.quotePath=false` 在这一层同样必需：中文报告路径默认被
八进制转义，会让 `git diff --name-status` 的中文文件全部核对失败
（这正是 `verify_registry` 首次跑出 23 个「未解释」的原因，已修）。

审计输出 `evidence/signature.json` **自身不计入库存**，避免自指环。

## 三、原有零改动断言如何调整

此前各轮都以「`origin/main` 既有文件 0 修改/删除」为零冲突红线。
本轮用户显式授权了署名统一，于是把该断言**精确化而非放宽**：

`verify_revival` / `verify_registry` 的 `MAIN_FILES_UNTOUCHED`
现在要求：相对 `origin/main` 的改动里，除新增文件外，
每个 `M` 文件都必须是**纯署名 token 改写**（逐位还原一致），
且不存在删除/其它类型改动。`verify_revival` 另加
`SIGNATURE_UNIFIED_SUBSTANCE` 经证据对账核验署名审计读数。

也就是说：45 个 `M` 文件是**登记在案的授权例外**，
不是被忽略的差异。

## 四、验收与口径

统一验收经证据对账纳入 `signature.json`；登记层
**82 项（66 py + 16 契约）**、导航 **40 个入口**、
可复现契约新增 `signature.json`（列为库存敏感白名单）。

核心 9 项 `--verify` 未动；13 套自检全过；
`origin/main` 既有文件**仅**发生已核验的纯署名改写、0 删除；
两分支 `MERGE_COMPATIBLE=True`、路径重叠 0。

⚠️ 纯只读文本/git 审计 + 字符串改写，不训练、不重算实验、
不判定契约、不产能力数字。

## 五、本轮新增/更新文件

新增：`easycore/signature_audit.py`、`docs/REVIVAL_DEV_ROUND10.md`、
`evidence/signature.json`。

署名统一改写：45 个既有文件（仅署名 token）。

联动更新（均为本分支自有文件）：`easycore/registry.py`（82 项）、
`easycore/verify_revival.py`、`easycore/verify_registry.py`、
`easycore/overview.py`（40 入口）、`easycore/reproduce.py`、
`easycore/entry_health.py`、`easycore/claim_audit.py`、
`easycore/evidence_map.py`、`harness/revive_audit.py`、
`docs/REVIVED_MODULES.md` 及若干重生成证据。

本轮不向 `main` 推送。
