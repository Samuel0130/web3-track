# Bastet / OneSavie 官方 Tag & Subtag 体系（人读摘要）

> 赛方完整图文定义（含每条 Description、Knowledge 链接）以官方文档为准。本仓库提供**机器可读**子集用于对齐提交与 Poe v1。

## 机器可读数据（脚本使用）

| 文件 | 用途 |
|------|------|
| `bastet_official_tag_subtags.json` | 每个 **Tag**（根因类）→ 官方列出的 **Related subtag** 列表（JSON：`{"DoS": ["Out of Gas", ...], ...}`） |
| `bastet_taxonomy.py` | `load_official_taxonomy()`、`merge_official_into_vocab()`、`fuzzy_pick_subtag()` |
| `_gen_official_taxonomy_json.py` | 从内置 Python 字典**重新生成**上述 JSON（赛方表格更新后可改此脚本再运行） |

`build_baseline_poe_v1.py` 默认加载 `bastet_official_tag_subtags.json`，与 `train.csv` 词表**合并**后写入 prompt，并在 `subtag` 解析时优先在「当前 tag 的官方 related subtags」中做模糊匹配。

## Tag 一览（Title）

与 JSON 中键名一致（拼写需与提交一致，例如 **`Logic error`**、**`Flashloan`**、**`Upgradeable`**）：

DAO, DoS, Flashloan, Oracle, Logic error, Reentrancy, Access Control, Liquidation, Slippage, ERC4626, Input Validation, Bad Randomness, Chainlink, Arithmetic, Re-org Attack, Pause, Accounting Error, MEV, Upgradeable, ERC20, call / delegatecall, Uniswap, Cross-Chain, ERC777, Governance, ERC1155, ERC721, Gnosis safe, Opensea, EIP712, Bridge, Zksync, Replay Attack, Solmate, Compound, Solidity Version, EIP4494, TWAP.

## Subtag 定义（详细说明）

赛方为每个 **Subtag Title** 提供了英文 **Description**（例如 `Invalid Validation`、`State Update Inconsistency`、`Violating CEI / Missing nonReentrant` 等）。因篇幅较长，**不在此重复全文**；需要人工核对语义时请查阅赛方原始文档，或根据 `train.csv` 中同类 `(tag, subtag)` 的 `description` 例句对齐。

## 与评分的关系

- Tag / Subtag 在评测中多按**标签集合**计分；**多报无关 subtag** 会引入 FP（见 `BASTET_CONTEXT.md` 评分节）。
- 优先使用 **官方 Related subtag** + **train 中出现过的复合 subtag 字符串**，有利于 TagScore / SubtagScore 与描述语义一致。
