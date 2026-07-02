# OneSavie Bastet 本地工程上下文（给新会话 / Agent 用）

> 把本文件整份贴进新对话，即可恢复仓库结构、脚本分工、提交策略与安全约定。

---

## 1. 赛题与数据

- **目标**：对 **test 集 53 个仓库**（Solidity 为主）产出 **漏洞式提交 CSV**，与 **train.csv** 的标注风格对齐。
- **提交格式**：与 `submission_example.csv` 一致，列固定为  
  `Property, repo_path, severity, tag, subtag, description`  
  - `Property`：1…N 连续整数。  
  - `severity`：竞赛侧为 **High / Medium**（脚本里会统一）。  
  - `tag` / `subtag`：需与 **官方标签体系**一致（人读摘要见 `docs/BASTET_TAG_TAXONOMY.md`，机器可读见 `bastet_official_tag_subtags.json`）；训练集中可出现逗号多标签（如 `DoS, Input Validation`）。
- **常用行数**：总表 **400 行**。其中一部分可以是 **`empty` 占位行**（`repo_path=empty` 等），用于 **压低过量预测惩罚**（见下）。

### 目录与路径（相对 `onesavie-bastet/`）

| 用途 | 路径 |
|------|------|
| 训练标注 | `train.csv` |
| 测试仓库列表 | `test.csv`（仅 `repo_path`） |
| 测试源码根目录 | `data/test/test/<repo_path>/` |
| 训练源码根目录 | `data/train/train/<repo_path>/` |
| 示例提交 | `submission_example.csv` |
| 官方 Tag→Subtag（JSON） | `bastet_official_tag_subtags.json` |
| 官方体系说明（摘要） | `docs/BASTET_TAG_TAXONOMY.md` |
| 生成/维护 JSON 的脚本 | `_gen_official_taxonomy_json.py`（赛方表格更新后可改内嵌字典再运行） |

---

## 2. 评分逻辑（赛方说明摘要；**实现以官方评测为准**）

### 2.1 按仓库匹配

- 对每个 `repo_path`，将**该仓的预测 finding** 与该仓 **ground-truth（G）** 做匹配。
- **算法**：**贪心一对一**：每条预测最多匹配一条真值，每条真值最多匹配一条预测；在仓内**最大化总对齐分之和**（按下面 PairScore 累加）。
- **最终总分**：所有仓库、所有**成功匹配对**的 PairScore **求和**。若全局无任何匹配，总分为 **0.0**。

### 2.2 单对分数 PairScore

对一对（真值 \(G\)，预测 \(P\)）：

\[
\text{PairScore}(G, P) = \text{TagScore} + \text{SubtagScore} + \text{SeverityScore} + \text{DescriptionScore} - \text{Penalty}
\]

其中 **Penalty 为过量惩罚**（见 2.4），在构建矩阵时先处理。

### 2.3 Tag / Subtag / Severity 字段分（集合标签）

这三个字段按**标签集合**比较（例如逗号分隔的多标签会拆成集合）。

对某一字段：

\[
\text{FieldScore} = \max\left(0,\ \frac{TP - 0.5 \cdot FP}{N}\right)
\]

- **TP**：预测标签中**命中**真值该字段集合的个数。  
- **FP**：预测标签中**不在**真值该字段集合内的个数。  
- **N**：真值该字段集合中的标签个数。  
- **边界**：若真值该字段**为空**，该字段分视为 **0**。

**含义**：多报「多出来的标签」会按 **0.5 系数**拉低该字段分；**宁缺毋滥**通常优于乱贴标签。

### 2.4 DescriptionScore（语义相似度）

- **模型**：`bge-large-en-v1.5` 句向量。  
- **度量**：预测 `description` 与真值 `description` 的 **余弦相似度**（向量已归一化语境下即点积）。  
- **阈值**：相似度 **≤ 0.7** 时，**DescriptionScore = 0**；**> 0.7** 时，DescriptionScore 取该余弦值（赛方说明中的分段定义）。

### 2.5 过量惩罚（Over-reporting Penalty）

- **公式**：\(\text{Penalty} = \max(0,\ \#\text{Predictions} - \#\text{GroundTruth})\)，其中计数为**该仓库内**预测条数与真值条数（赛方定义下的「条」）。  
- **作用方式**：在贪心匹配开始前，将该 Penalty 从**该仓**的**配对分数矩阵的每一个格子**上**减去**（即每条预测与每个真值组成的 PairScore 都先统一扣这一数值）。  
- **推论**：多报不仅增加 FP 风险，还会**普遍拉低**所有潜在匹配对的分数；**spam 多条低质量预测**往往整体吃亏。

### 2.6 贪心匹配过程（仓内）

1. 计算所有 \((P_i, G_j)\) 的 PairScore（已扣 Penalty）。  
2. 反复选取当前**未匹配**对中 **PairScore 最高**的一对，锁定匹配。  
3. 将该 \(P_i\) 与 \(G_j\) 从池中移除，重复直至无法再配。  
4. 仅**被匹配上的对**的 PairScore 计入总分。

**推论**：**少数高质量、高相似、标签准**的匹配，优于大量勉强及格的对子。

### 2.7 提交与评测约束（赛方说明）

- **去重**：提交中**重复行**会在计分前剔除。  
- **范围**：真值中**不存在**的 `repo_path` 上的预测**不计分**（忽略）。  
- **必填列**：提交须包含 **`repo_path`** 列。  
- **条数**：每个仓库的真值漏洞**条数不固定**。

### 2.8 对写 submission / 跑脚本的启示

- **控量**：用 **`empty` 行**或压低非空 finding 数，减轻 **Penalty** 与 FP 对 Tag/Subtag/Severity 的拖累（是否计入 `#Predictions` 以官方实现为准，本地策略按经验保守处理）。  
- **标签**：尽量**少而准**；多 tag / 多 subtag 只有在真有依据时才值得，否则 **0.5·FP** 会伤分。  
- **描述**：写与 train 风格接近、**信息密度高**的英文技术句，便于跨过 **0.7** 相似度门槛并获得描述分。  
- **贪心**：优先保证「能配上真值」的**强匹配**，而不是铺很多弱匹配。

---

## 3. Baseline 脚本一览

均在 `onesavie-bastet/` 下，用 Python 3 运行；工作目录建议为该目录。

| 脚本 | 作用 |
|------|------|
| `build_baseline.py` | 早期简单 baseline。 |
| `build_baseline_v2.py` | v2 启发式（行数可能 >400，历史版本）。 |
| `build_baseline_v3.py` | **控量**：默认约 **300 非空 + empty 至 400**；关键词 + 训练集 pattern bank。 |
| `build_baseline_v4.py` | **对齐 Trail of Bits skill 思路**：入口面估计、`detect_signals`、每仓 cap、`target_non_empty` 默认 **220** + empty；可 `run_baseline_v4(...)` 被其他模块复用。 |
| `build_baseline_cursor.py` | 对 **全部 53 个 test repo** 跑与 v4 同源逻辑，输出如 `submission_baseline_cursor.csv`。 |
| `build_baseline_poe.py` | **Poe（OpenAI 兼容 API）+ 规则 + 训练校准 + few-shot + 相似仓提示**；默认 **保守模式**（v4 预算 + fp-check 提示 + `fp_gate` + empty 补 400）。 |
| `build_baseline_poe_v1.py` | **Poe v1**：在上一行基础上对齐 **train/example + 官方 `bastet_official_tag_subtags.json` 词表**、**v4 pattern_bank**、**按相似仓选 few-shot**、**增强指纹**、**规则校准分级**、**优先读重要 .sol**、默认 **单主 tag**；`--taxonomy-json` 可换官方映射文件；`--aggressive-fill` 时默认 **empty** 补缺口。 |
| `build_baseline_poe_v2.py` | **Poe v2（融合 v3 + Kaggle 高分流水线）**：在 v1 上增加 **更高预算默认值**、**median 单仓 cap**、**aux 文本扫描（.md/.txt/.json）**、**alloc boost**、**pattern_bank train 描述 overlay**，默认输出 `submission_poe_v2.csv`。 |
| `llm_audit_optional.py` | 单仓、`OPENAI_API_KEY` + 任意 OpenAI 兼容 `base_url` 的 **chat completions** JSON，不接 Poe。 |
| `gen_audit_handoff.py` | 单仓打包 Markdown，给 **Cursor 里人工 / Agent 审阅**（不接 API）。 |

---

## 4. Poe 流水线（`build_baseline_poe.py` / `build_baseline_poe_v1.py` / `build_baseline_poe_v2.py`）

### 依赖

```bash
pip install openai pandas
```

（需与 `client.responses.create` 兼容的 OpenAI Python SDK 版本。）

### 环境变量（勿写入仓库）

- `POE_API_KEY`：以 `sk-poe-` 开头。  
- `POE_BOT`：可选，默认如 `claude-opus-4.6`。

### 4.1 `build_baseline_poe.py`（原版）

#### 默认行为 vs Kaggle 旧版

- **Kaggle 旧流水线**：倾向 **400 行全是 finding**，并用相似度/模板 **硬凑** 行数。  
- **当前本地默认**：  
  - 使用 **`build_baseline_v4` 的 `allocate_per_repo`**（入口面 + 信号 + `target_non_empty` + `per_repo_cap`）。  
  - **相似仓 / 模板不写入 CSV**（仅 prompt 提示）。  
  - **fp-check 风格 prompt** + 默认 **`fp_gate`**（描述须锚定本仓标识符或 tag 与代码关键词）。  
  - 总行数 **400**，多出来的用 **`empty` 行**。  
- **`--aggressive-fill`**：恢复接近旧版「凑满 400 条 finding + 相似/模板补齐」的策略，仅建议做 **A/B 对比**。

#### 常用命令

```bash
cd onesavie-bastet

# 保守（默认 target_non_empty=220，per_repo_cap=5）
python build_baseline_poe.py -o submission_poe.csv

# 更接近 v3 非空量级（注意 per_repo_cap×53 可能顶满上限）
python build_baseline_poe.py --target-non-empty 300 --per-repo-cap 6 -o submission_poe_t300.csv

# 不调 Poe（无 key 或调试规则）：自动 dry-run
python build_baseline_poe.py --dry-run -o submission_rules_only.csv

# 旧式满 400 finding
python build_baseline_poe.py --aggressive-fill -o submission_poe_full.csv

# 关闭 LLM 输出锚点过滤（不推荐）
python build_baseline_poe.py --no-fp-gate -o submission_nogate.csv
```

### 4.2 `build_baseline_poe_v1.py`（训练 + 官方 taxonomy 对齐）

- **词表**：`train.csv` +（可选）`submission_example.csv` + **`bastet_official_tag_subtags.json`**（`bastet_taxonomy.py` 加载）合并；**tag 规范化**优先官方拼写（如 `Logic error`、`Flashloan`、`call / delegatecall`）；**subtag** 在 train 未命中时到「当前 tag 的官方 related subtags」及全局 official subtag 池做模糊匹配。手工别名见脚本内 `MANUAL_TAG_ALIASES`。默认 **单一主 tag**（`--allow-multi-tag` 才允许多 tag）。  
- **Prompt**：`build_tag_reference_v1` 注入 **OFFICIAL TAXONOMY** 块（每 tag 的 related subtags，过长则截断提示）。  
- **Pattern bank**：`build_baseline_v4.build_pattern_bank` + `pick_patterns_for_repo` 写入 prompt；`--pattern-bank-freq-min` 默认 **3**。  
- **Few-shot**：优先来自与当前 test 仓 **最相似的 train 仓**；相似度低于内部阈值的不进入 hint。  
- **指纹**：关键词计数 + 信号维度；**`--strict-fp-gate`** 时要求描述含合约/函数名或 FILE stem（否则仍可按原版允许 tag-关键词放行）。  
- **规则校准**：`Reentrancy` / `Access Control` 始终保留；其余默认精度阈值 **0.10**（`--calib-precision`）。  
- **读码**：按路径与局部信号对 `.sol` **排序后再截断**到 `MAX_CODE_LEN`。  
- **aggressive**：默认 **`empty` 补满缺口**；`--no-pad-aggressive-empty` 则回退到与原版类似的模板 / `pad_to_target` 行为。

#### 常用命令

```bash
cd onesavie-bastet

python build_baseline_poe_v1.py -o submission_poe_v1.csv
python build_baseline_poe_v1.py --dry-run -o submission_poe_v1_dry.csv
python build_baseline_poe_v1.py --strict-fp-gate -o submission_poe_v1_strict.csv
python build_baseline_poe_v1.py --allow-multi-tag --aggressive-fill --no-pad-aggressive-empty

# 使用自定义官方映射 JSON（文件不存在则回退加载默认路径）
python build_baseline_poe_v1.py --taxonomy-json ./my_taxonomy.json -o submission_poe_v1.csv
```

CLI 细节以 `build_baseline_poe_v1.py` 内 `argparse` 与文件头 docstring 为准。

### 4.3 `build_baseline_poe_v2.py`（融合 v3 + Kaggle 高分思路）

> 结论：**是的，v2 已把 v3 的覆盖/控量倾向与你给的 Kaggle 高分流水线关键策略融合进去。**

- **预算默认更激进**：`target_non_empty=320`、`per_repo_cap=8`（可改）。  
- **单仓上限更稳**：按 train 统计得到 `median(findings/repo)+2`，并封顶 12，用于抑制单仓过量。  
- **覆盖增强**：v4 分配后默认 `boost_alloc`，在不突破 `per_repo_cap` 前提下把总预算推近目标。  
- **信号增强**：默认把 `.sol` 以外的 `.md/.txt/.json` 片段并入 repo blob（`--no-aux-scan` 可关），贴近 v3 `scan_repo_text` 风格。  
- **描述对齐 bge**：可用同仓 signal 对应的 train pattern 描述覆盖 LLM 过短描述（`--train-desc-overlay short|all|none`）。默认 `short`。  
- **保留 v1 安全闸门**：官方 taxonomy、单主 tag 默认、fp_gate / strict_fp_gate、去重、400 行约束、aggressive 下 empty 补缺口。

#### 常用命令

```bash
cd onesavie-bastet

# v2 默认（推荐起点）
python build_baseline_poe_v2.py -o submission_poe_v2.csv

# 仅规则/流程联调
python build_baseline_poe_v2.py --dry-run -o submission_poe_v2_dry.csv

# 更贴 train 描述（可能更“像”训练语料）
python build_baseline_poe_v2.py --train-desc-overlay all -o submission_poe_v2_alloverlay.csv

# 保守对照：关闭 v2 额外加成
python build_baseline_poe_v2.py --no-aux-scan --no-boost-alloc --train-desc-overlay none -o submission_poe_v2_conservative.csv
```

CLI 细节以 `build_baseline_poe_v2.py` 内 `argparse` 与文件头 docstring 为准。

### 与 v4 的关系（两版 Poe 共用）

- 通过 `import build_baseline_v4 as v4_skill`（原版 Poe）或直接 `import build_baseline_v4`（v1）使用 **`iter_sol_files`、`count_state_changing_entry_points`、`repo_lowercase_blob`、`detect_signals`、`allocate_per_repo`**。  
- 若 import 失败，原版 Poe 会退化为 **均分预算** 的简化分配（仍受 `per_repo_cap` 限制）。

---

## 5. Trail of Bits Skills

- **Vendor 克隆路径**：`onesavie-bastet/vendor/trailofbits-skills`（上游：<https://github.com/trailofbits/skills>）。  
- **Cursor 规则（子目录工作区）**：`onesavie-bastet/.cursor/rules/bastet-trailofbits-skills.mdc`  
  - 要求审计 / 写 submission 时阅读：`entry-point-analyzer`、`audit-context-building`、`variant-analysis`、`fp-check` 等 SKILL。  
- **v4 / Poe / Poe v1 中的体现**：入口面计数、信号→变体、少报、**fp-check 式** prompt 与 **`fp_gate`**（v1 可选 **`strict-fp-gate`**）。

---

## 6. 安全与密钥

- **永远不要把 `POE_API_KEY`、OpenAI key 写进代码、笔记本或 Git。**  
- 曾在对话中暴露过的 key 应视为 **已泄露**，在 Poe 控制台 **轮换**。  
- Cursor / CI 的沙箱环境 **可能没有** 用户的 `POE_API_KEY`，此时 `build_baseline_poe.py` / `build_baseline_poe_v1.py` 会 **自动走 dry-run**。

---

## 7. 已生成的提交文件示例（文件名可能随你本地运行变化）

- `submission_baseline_v3.csv`、`submission_baseline_v4.csv`  
- `submission_baseline_cursor.csv`  
- `submission_poe.csv`、`submission_poe_t300.csv`、`submission_poe_conservative_test.csv`、`submission_poe_v1.csv` 等  

**提交前**：确认 **400 行**、列名与示例一致、`empty` 行格式与 v3/v4 一致（若使用 empty 策略）。

---

## 8. 推荐工作流（简）

1. **无 API**：`build_baseline_v4.py` 或 `build_baseline_poe.py` / `build_baseline_poe_v1.py` 加 `--dry-run` 出底稿。  
2. **有 Poe**：设好环境变量后优先跑 **`build_baseline_poe_v2.py`**；需要保守对照时再跑 `build_baseline_poe.py`，或用 `build_baseline_poe_v1.py` 做 taxonomy 对齐基线。  
3. **精修**：用 `gen_audit_handoff.py` 或 Cursor + ToB skills 对 **高价值行** 做 fp-check，再改 CSV。  
4. **对比实验**：再考虑 `--aggressive-fill` 或调高 `target-non-empty` 观察 leaderboard（注意过量惩罚）；v1 下 aggressive 默认 **empty** 补行，与原版行为不同，对比时注意参数。

---

## 9. 仓库根路径说明

- 若 Cursor **工作区根**是 `web3-track`，子文件夹为 `onesavie-bastet`，则终端请先 **`cd onesavie-bastet`** 再运行上述脚本。  
- 本文件路径：`onesavie-bastet/BASTET_CONTEXT.md`。

---

*文档随当前仓库状态整理；若你改了默认 CLI 参数，以 `build_baseline_poe.py` / `build_baseline_poe_v1.py` / `build_baseline_poe_v2.py` 内 `argparse` 与文件头 docstring 为准。*
