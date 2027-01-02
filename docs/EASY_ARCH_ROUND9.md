# 架构第九轮：arch8 修复后的自然语言能力复核，与「语料多样性」上限探测

> 定位：**能力侧收口轮**，零架构改动、零新机制。
> 复现：`python harness/nl_generalization.py --combo`、
> `python harness/arch_round9.py`；证据
> `evidence/nl_generalization_combo.json` / `evidence/arch_round9.json`。
> 回归 `--verify-easy` 38/38；术语仍是 **预序适配（PA）**。

## 一、先把 arch8 的修复放回原始判据里复核

arch8 用 2000 步评估段确认了 4/4 泛化，但用户最初的问题是
「**不是过拟合那样背下来，要会较多的**」。所以本轮先用
`nl_generalization.py --combo` 把 arch8 推荐档放回**完全同口径**
的 18-seed 全套判据（L_EVAL=4000、同一批语料、同一相位、三臂、
配对 bootstrap CI + Holm），逐项与 baseline evidence 对照。

### 1. 泛化：3/4 → 4/4，且增益显著放大

| `warm − cold` (bit) | baseline | **combo** | 变化 |
|---|---|---|---|
| GPL-3 | −0.1496 | **−0.2341** | −0.0845 |
| Apache-2.0 | −0.1533 | **−0.2690** | −0.1157 |
| GFDL-1.3 | −0.1719 | **−0.2648** | −0.0929 |
| debian copyright | **+0.0396**（显著受害） | **−0.1224** | −0.1620 |

`held_out_4of4_gain = True`（上一轮 False），4/4 CI 全负 + Holm 全过。
平均绝对增益从 0.158 提到 **0.223**（+41%），最差的 debian 从受害翻正。

### 2. 仍然不是「背下来」：三条证据全部更强

| 判据 | baseline | **combo** |
|---|---|---|
| STRUCTURE（realA vs shufA）4/4 | −1.29~−1.45 | −1.29~−1.44，4/4 Holm 全过 |
| shufA 比 cold 更差 | +1.22~+1.33 | +1.12~+1.17 |
| near_dup 记忆上限 | −1.4725 | **−1.4996**（几乎不变） |
| **held-out-position gain**（8-gram 不在 A 的位置，覆盖 81~89%） | +0.107 / +0.106 / +0.129 / **−0.116** | **+0.196 / +0.229 / +0.226 / +0.060** |

最关键是最后一行：**连 A 里根本没出现过的上下文，四个 B 全部转正**，
且幅度约翻倍。记忆上限几乎没动（−1.4725 → −1.4996），说明提升几乎
全部落在可迁移结构上，不是"记更多"。这与 arch8 的 KN 回退机制
（把低阶分布让给接续计数）完全吻合。

### 3. 公平基线与准确率

combo 的 warm 在三个真 held-out 上 **2.857~2.985 bpc**，对照最优平滑
trigram 在线计数基线 3.600~3.726，好 **0.64~0.74 bit**（baseline 档是
0.57~0.70）；warm top-1 准确率 0.487~0.521，与 baseline 基本持平。

### 4. 一个必须说的限定：自由生成观感没有变好

600 字节按 `predict` 分布采样（3 seeds）：

| | baseline | **combo** |
|---|---|---|
| 常见英文词命中 | 14~22 | 14~22 |
| 与 A 的最长公共子串 | 11~12 B | 12 B |
| 可打印比例 | 0.980~0.998 | **0.952~0.978** |

样本仍是 `and error` / `attribute of` / `the bound` 这类局部合理片段
夹乱码，整句不成话；可打印比例还略降，非 ASCII 字节变多。机制上说得通：
`share=0.1` 给均匀专家留了兜底份额（README 登记过它在同分布短流上
造成 0.03+ bit 退化），生成分布被摊薄。**结论：数值泛化变好了，
但"会较多的"在生成观感上没有兑现** —— 不包装成语言建模能力。

## 二、最后一个自由度：等长多领域适配（`arch_round9.py`）

前两轮证明堆 token 会专化、KN 回退能修好污染。剩下没试的是
**同样多的 token，换成多个领域的文本会不会让结构更通用**。

严格控制：适配总长 `L_ADAPT` 固定（quick 4000 / 正式 12000），
评估 B 与 seed/phase 完全不变，**只改适配语料构成**：

- `single` = A（pydoc 3.10 英文说明文）
- `mixed` = A + 3 个与所有 B 8-gram 重叠极低的独立真实文本，等长 1/4 拼接
- `foreign` = 只用那 3 个独立文本，完全不含 A

新增文本来自本地系统文档（Debian 机器可读版权清单 / manpages 版权 /
WebKit 版权），逐一做 8-gram 重叠审计并登记；两档模型配置
（baseline 与 combo）交叉，18 seeds，配对 CI + Holm。

### 结果：明确负结果，**语料多样化反而更差**

18-seed 正式判定（`evidence/arch_round9.json` 的 `confirm` 段）：

| 适配语料 | baseline 平均 Δ (4 B) | combo 平均 Δ (4 B) | 4/4 增益 |
|---|---|---|---|
| **single** | −0.150 / −0.153 / −0.172 / +0.040 | **−0.234 / −0.269 / −0.265 / −0.122** | **仅 combo×single = True** |
| mixed | +0.013 / −0.004 / −0.021 / +0.024 | −0.073 / −0.151 / −0.103 / −0.096 | 全 False |
| foreign | +0.331 / +0.276 / +0.298 / +0.286 | +0.237 / +0.142 / +0.206 / +0.145 | 全 False |

配对差 `mixed − single`（负 = mixed 更好）**8 组里 0 组变好**，
其中 6 组 CI 全正 + Holm 显著**变差**（+0.118~+0.163 bit，combo 档
同量级）；`foreign − single` 8/8 全部显著变差（+0.247~+0.481 bit）。
`mixed_better_than_single_4of4 = False`、`mixed_beats_single_any = 0`。

**自由生成对照最直观**（combo 档，600 字节 × 3 seeds）：

| | 常见英文词命中 | 与 A 的 LCS | 样本特征 |
|---|---|---|---|
| single | 14~22 | 12 B | 技术英文片段夹乱码 |
| **mixed** | **2~5** | 7~12 B | `boost/asio/include/`、`Source/WebKit`、`man3/xdrmem` 路径列表 |

适配语料换成版权清单后，生成直接被带成文件路径列表，
自然语言词几乎消失 —— 不是"学得更广"，是**学偏了**。

### 机制解释与结论

等长控制下把 3/4 的步数分给别的领域，等于同时做两件坏事：
削减了 A 的结构样本，又让新领域文本去占据/污染低阶回退分布
（正是 arch8 更正后的污染机制）。KN 回退 + 折扣能**缓解污染**
（combo×mixed 比 baseline×mixed 好得多），但**补不回被稀释的 A 结构**
（combo×mixed 仍显著差于 combo×single）。

**所以「会较多的」这条路上，最后一个自由度也试完了**：
堆 token 会专化（上一轮）、换多样语料会更差（本轮）、
KN 组合能修好负迁移但不能突破增益量级。剩下能加大能力的方式
只剩改状态/特征机制本身——那已经不是"迭代调参"而是换架构，
超出当前 PA 机制层的范围。这个结论如实登记，不包装成进展。

## 三、工程：CI 自检扩到三个新 harness

`evidence` job 新增 `arch8 quick` / `arch9 quick` /
`nl_generalization --combo quick` 三步。延续 arch7 的教训：
这些 harness 的正式语料是系统绝对路径，runner 上没有，
所以用 `EASYCORE_FORCE_REPO_CORPUS=1` 切到仓库内回退语料，
并新增 `--selftest` 把输出**隔离到 `/tmp`**，避免 quick 档覆盖
正式 `evidence/*.json`。自检只验脚本可运行，不产出正式判据。

**已实机验证**：`workflow_dispatch` run `53250115928`（`697f6b4`）
`completed success`，`fast` / `full` / `evidence` 三 job 全绿，
`evidence` **15/15 步**（含新增的 arch8 / arch9 /
nl_generalization 三个回退语料自检）。

如实登记：本地开发时先用 `EASYCORE_FORCE_REPO_CORPUS=1` 跑了一次
`nl_generalization.py --combo --quick`，没有 `--selftest`，
**覆盖掉了刚跑完的 18-seed 正式 combo evidence**。发现后终止自检、
加上输出隔离，并**完整重跑 18-seed 正式判定 + 生成**恢复，
报告里引用的 `evidence/nl_generalization_combo.json` 是重跑后的
正式档。与 arch7 的方法纪律一致：口径事故要登记，不能悄悄抹平。

## 四、边界

- 零架构改动；P0 默认档逐位等价、`--verify-easy` 38/38；
  arch1~8 与 27 轮 speak 结论不推翻。
- 仍是 PA：无梯度、无优化器、无离线预训练、`trainable_params=0`；
  V=256 字节级、状态 4.14 MB，**不是 1B 参数模型**。
- 语料全是本地正式英文技术文档 / 许可证 / 版权清单，
  不外推到口语、中文、跨语言；不宣称语义理解、语言建模能力或 SOTA。
- `cold` 臂也在 B 上在线适配，Δ 是「A 带来的额外迁移结构」。
- CI 回退语料的自检数字与正式 evidence 不可比，已在输出里登记来源。
