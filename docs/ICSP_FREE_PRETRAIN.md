# EasyCore 免预训练模式（ICSP-FREE）：融合说明与实测

> 2026-12-27，纯 NumPy / 无 torch / 无 GPU，零训练、零 checkpoint。
> 判定数据：`evidence/icsp_free_pretrain.json`；复现：`python -m easycore --verify-icsp`。

## 一、这次融合做了什么

把「无需预训练即可工作」落在 **EasyCore 自身已有的三件原生东西**上，不改架构、
不新增 mixer 名、不改任何既有模块的缺省行为：

| 免预训练栈的支柱 | EasyCore 自身的对应物 | 融合方式 |
|---|---|---|
| 冻结谱态（阻尼振荡基 IIR） | `core_sgc_lm6` 的 `init_grid` / `psi_constants` / `coef`、`verify.stream` 同式递推 | 权重由架构内确定性 PRNG 展开后**冻结**，种子固定为架构常数 ⇒ 每任务预付 0 bit |
| 上下文内哈希绑定（key→value 定容表） | EasyCore 自研的**选择性寻址器 `Z(J,H)`**（`core_sgc_lm3._addr` 定容表 + 严格因果单地址写入/读出） | 直接复用：它本来就是做精确引用的 O(1) 状态旁路，与免预训练栈的定容表同构 |

**机制边界（如实登记，避免过度宣称）**：EasyCore 的 `Z(J,H)` 是简化定容表旁路，
`_addr` 在 keysep 关闭时把 token id 直接截断到 J 个槽，无 LSH 位码、无逐槽校验门、
无高频碰撞槽选择性淘汰、无 pole bank。它不是上游 `sgc_h_long` 五项机制的
完整版，本模式**不继承**那套云端实证结论（648/648 窗赢、X-mqar EM 等），
只主张下面自己的 10 条断言。
| 冻结词表零参数解码 `√D·(F/‖F‖)@Eᵀ` | `core_sgc_lm.init_params` 的 `E`，`proj` 的 `O=Eᵀ` | 把闭式 ridge 读出头换成 `Eᵀ`，尺度由维度解析推出，不是拟合超参 |

外加第六/八/九轮验证过的**解析互补门**：`logits = c·spec + prior`，
`c = α(1−α)`，`α = 1−exp(−KL(p‖U))`、`KL = logV − H(p)`，
prior 为 Jeffreys 0.5 平滑的对数因果计数。逐位置因果、无标签、零参数、
不用验证集选阈值；`c` 单峰且上界严格 1/4（`KL=ln2` 取到），两端自动退火。

新增文件全部是**增量**：`easycore/icsp_free.py`、`easycore/verify_icsp.py`、
`easycore/__main__.py` 只加 `--verify-icsp` 分支、`evidence/icsp_free_pretrain.json`、
本文档。既有的 9 项 `--verify` 断言、`--doctor` 输出、README 既有段落、
`evidence/` 既有判定与账本**逐字不改**（`--verify` 复跑仍 `ALL_PASS = True`）。

## 二、10 条可运行断言（合成 token 流，零训练）

| 断言 | 读数 |
|---|---|
| `dual` 流式 ↔ 整窗矩阵对偶 | max\|F\|=4.44e−16, max\|logits\|=8.88e−16 |
| `state_constant` 状态与 L、\|V\| 无关 | 13,312 B（L=64..1024、V=65/96） |
| `gate_identity` α + e^{−KL} ≡ 1 | max_err = 0.00e+00 |
| `gate_bound` c 单峰且上界 1/4 | max=0.249988 at KL=0.700（ln2=0.693） |
| `zero_param` 可训练参数 0、确定性展开 | frozen=12,000, trainable=0, deterministic=True |
| `purity` 禁用算子 AST 静态扫描 | hits=[] |
| `causal` 严格因果 | prefix_max_diff=0.00e+00 |
| `in_context_gain` 结构化 bigram 语料优于均匀基线 | bpc=[5.7468, 5.6862, 5.7947] vs 6.0224；gain=[0.2755, 0.3361, 0.2277] |
| `prompt_icl` in-context 示例注入带来增益 | 0-shot 5.8771 → with-prompt 5.6688（权重不变） |
| `length_extrap` 长窗统计累积 | 分窗 [5.8696, 5.8846, 5.6688]，状态仍 13,312 B |

`ALL_PASS = True (10/10)`。

## 三、负结果（如实登记，不删不藏）

随机语料 `random_corpus_bpc=6.1821` vs 均匀基线 `6.0224`：**无上下文统计时退化到低于均匀基线**。这与前序结论一致——能力来自上下文自带统计与架构确定性先验，不是无中生有；逐项擦除信息源后回到 chance，与 No-Free-Lunch / Landauer 口径相符。

本轮**没有**做的：端到端梯度真训对照、跨语料复现、TOST 统计等价检验、18-seed 全轴判定、规模化训练。这些都在别的会话口径里，不搬进本仓库冒充已完成。

## 四、口径红线（与 README「实验阶段定位」一致）

- 本模式是 **toy 机制层对照**，不是可用模型、不是 SOTA 声明；
- 零梯度、零权重优化、零下游拟合、零上游训练、不加载 checkpoint；
- 无 Q/K/V 三投影、无 softmax 成对打分矩阵、无跨槽归一化权重、无 RoPE / 位置表、无随 L 增长的 KV cache；
- 常驻状态与 L、|V| 无关；整窗矩阵形式 ↔ 逐步流式递推是同一算子；
- 不宣称 1B+ 规模训练、真实 BPE 32k+ 词表、多层堆叠、GPU 吞吐/显存/FLOPs；
- 不宣称超过官方 Mamba / Transformer；README「建议还是去用 Mamba」不变；
- 与 README §「全轴判定（18 seeds，84 配对）」是**两台各自成立**的口径，不互相冲抵、不挑一张报。

## 五、快速使用

```bash
python -m easycore --verify          # 既有 9 项，不受影响
python -m easycore --verify-icsp     # 新增 10 项 + 负结果登记
python -m easycore --verify-icsp --json   # 纯 JSON，无 PASS 行
python -c "import sys; sys.path.insert(0,'easycore'); import icsp_free as I; \
           print(I.diagnostics())"   # 诊断包
```

**CI（随交付包单独提供，未随本提交入库）**：`verify.yml` 在 push / PR /
手动触发时于 Python 3.11 与 3.12 上 `pip install -e .` 后自动跑 `--doctor`、
既有 `--verify`、`--verify-icsp`，并程序化核对新增模式 JSON 的 `ALL_PASS`。
只依赖 NumPy 与包内模块，不需 torch / GPU / 仓库外语料或历史判定文件。
本次推送凭据缺 `workflow` scope，GitHub 拒绝任何含 `.github/workflows/` 路径的
ref 更新，故该 workflow **不在本提交内**，待换发具备该权限的凭据后单独补推。
既有 `--verify-json` 分支是仓库既有功能（其 JSON 序列化行为本融合**不改、不修**）；
新增模式提供 `--verify-icsp --json` 输出纯 JSON 供程序化核对。

## 六、机制来源引用

机制描述的来源标注**不在此重复**：完整引用块、历史许可标签说明与
「原 README 引文、源仓库类名与源仓库文件路径中的原名保留不改」的规则，
一律见仓库根目录 README 的「引用与许可」节与 `tools/build_easycore.py`
的 `PROTECT` 列表；本文件不新引入任何未受保护的源品牌路径。

本融合模块自身品牌、包名、模块注释自称、类名、文档标题一律为
EasyCore / easycore；与 README §「实验阶段定位」「全轴判定（18 seeds，
84 配对）」两套口径各自成立，不互相冲抵、不挑一张报。
