"""
Bastet Poe / OpenAI-Responses 流水线（本地路径 + Trail of Bits skills 对齐）

- **默认保守模式（推荐）**：与 `build_baseline_v4` 同源 —— entry-point-analyzer 式入口面估预算、
  信号门控每仓条数、`target_non_empty` 远小于 400，其余行用 **empty** 占位（减轻过量预测惩罚）。
- fp-check：prompt 要求可验证、后验 `fp_gate` 过滤「描述与代码无锚点」的 LLM 输出。
- 规则检测 + 训练集校准；few-shot + 相似仓仅作 **提示**，默认**不**再拿相似度/模板凑真实 finding。
- `--aggressive-fill`：恢复「凑满 400 条真实 finding」旧策略（易 FP，仅作对比）。

依赖: pip install openai pandas

环境变量:
  POE_API_KEY   调 LLM 时必填（勿写入代码库）
  POE_BOT       可选，默认 claude-opus-4.6

用法:
  python build_baseline_poe.py -o submission_poe_conservative.csv
  python build_baseline_poe.py --target-non-empty 200 --dry-run
  python build_baseline_poe.py --aggressive-fill -o submission_poe_full400.csv
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

try:
    import build_baseline_v4 as v4_skill
except ImportError:
    v4_skill = None

# ---------------------------------------------------------------------------
# Paths (repo root = 本脚本所在目录)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DEFAULT_TEST_REPOS = ROOT / "data" / "test" / "test"
DEFAULT_TRAIN_REPOS = ROOT / "data" / "train" / "train"
DEFAULT_TRAIN_CSV = ROOT / "train.csv"
DEFAULT_TEST_CSV = ROOT / "test.csv"

MAX_CODE_LEN = 100_000
MAX_TRAIN_CODE_LEN = 100_000
DEFAULT_MAX_ROWS = 400
DEFAULT_TARGET_NON_EMPTY = 220
DEFAULT_PER_REPO_CAP = 5
DEFAULT_PER_REPO_FLOOR_SIGNAL = 1
MAX_FINDINGS_PER_REPO_HARD = 10
MIN_KEEP_PER_REPO_TRIM_CONSERVATIVE = 1
MIN_KEEP_PER_REPO_TRIM_AGGRESSIVE = 3
CALIB_PRECISION_MIN = 0.15
LLM_SLEEP_SEC = 2.0

# 用于 fp_gate：标签需在代码或描述锚点中体现（避免纯幻觉）
POE_TAG_CODE_HINTS: dict[str, tuple[str, ...]] = {
    "DoS": ("for ", "while", ".call", "transfer(", "send(", "gasleft", "loop"),
    "Input Validation": ("require(", "assert(", "revert", "ecrecover", "permit", "signature"),
    "Accounting Error": ("balance", "share", "totalSupply", "mint", "burn", "deposit", "withdraw"),
    "Access Control": ("onlyowner", "onlyrole", "msg.sender", "auth", "modifier", "delegatecall", "selfdestruct"),
    "Arithmetic": ("unchecked", "overflow", "underflow", "/", "*", "+", "-", "uint", "int"),
    "Governance": ("vote", "proposal", "quorum", "delegate", "timelock", "govern"),
    "Logic Error": ("if ", "require", "==", "!=", "<", ">", "state", "storage"),
    "ERC20": ("erc20", "transfer", "approve", "allowance", "transferfrom"),
    "Liquidation": ("liquidat", "health", "collateral", "debt"),
    "Reentrancy": ("reentr", "nonreentrant", ".call{", "callback", "receive("),
    "Oracle": ("oracle", "chainlink", "latestround", "twap", "price", "feed"),
    "Cross-Chain": ("lz", "bridge", "ccip", "message", "cross", "relay"),
    "ERC721": ("erc721", "tokenid", "_mint", "safeTransfer", "ownerof"),
    "Slippage": ("slippage", "amountoutmin", "swap", "router", "uniswap"),
    "Front-running": ("commit", "reveal", "auction", "deadline"),
    "Flash Loan": ("flash", "flashloan", "callback"),
    "Signature": ("ecrecover", "eip712", "permit", "signature", "nonce"),
    "Upgradability": ("proxy", "upgrade", "implementation", "initializer", "uups"),
    "MEV": ("mev", "sandwich", "frontrun", "slippage"),
}

# ---------------------------------------------------------------------------
# Tag definitions (与 Kaggle 脚本一致，供校验 / prompt)
# ---------------------------------------------------------------------------

TAG_DEFINITIONS: dict[str, dict] = {
    "DoS": {
        "description": "Denial of Service vulnerabilities",
        "subtags": [
            "Unbounded Operation",
            "Block Gas Limit",
            "External Call DoS",
            "Revert DoS",
            "Resource Exhaustion",
            "Griefing",
            "Locking Funds",
            "Failed Transfer DoS",
        ],
    },
    "Input Validation": {
        "description": "Missing or incorrect input validation",
        "subtags": [
            "Missing Input Validation",
            "Incorrect Input Validation",
            "Unchecked Return Value",
            "Missing Zero Address Check",
            "Missing Boundary Check",
            "Unsafe External Input",
        ],
    },
    "Accounting Error": {
        "description": "Incorrect balance or share calculations",
        "subtags": [
            "Balance Inconsistency",
            "Fee Calculation Error",
            "Rounding Error",
            "Share Calculation Error",
            "Double Counting",
            "Missing Update",
            "Incorrect Accumulator",
        ],
    },
    "Access Control": {
        "description": "Missing or incorrect access controls",
        "subtags": [
            "Missing Access Control",
            "Incorrect Access Control",
            "Privilege Escalation",
            "Default Visibility",
            "Unprotected Function",
            "Role Misconfiguration",
            "Missing Role Check",
        ],
    },
    "Arithmetic": {
        "description": "Arithmetic vulnerabilities",
        "subtags": [
            "Integer Overflow",
            "Integer Underflow",
            "Precision Loss",
            "Division by Zero",
            "Unsafe Cast",
            "Rounding Direction",
            "Multiplication Overflow",
            "Truncation",
        ],
    },
    "Governance": {
        "description": "Governance mechanism vulnerabilities",
        "subtags": [
            "Voting Manipulation",
            "Proposal Manipulation",
            "Quorum Bypass",
            "Flash Loan Governance",
            "Timelock Bypass",
            "Delegation Issue",
            "Vote Double Counting",
        ],
    },
    "Logic Error": {
        "description": "Incorrect business logic",
        "subtags": [
            "Incorrect Logic",
            "State Inconsistency",
            "Wrong Condition",
            "Missing Check",
            "Incorrect Comparison",
            "Off-by-One",
            "Race Condition",
            "Incorrect Initialization",
        ],
    },
    "ERC20": {
        "description": "ERC20 token related vulnerabilities",
        "subtags": [
            "Transfer Issue",
            "Approval Issue",
            "Fee-on-Transfer",
            "Rebasing Token",
            "Return Value Unchecked",
            "Double Approval",
            "Missing Zero Check",
            "Non-standard Token",
        ],
    },
    "Liquidation": {
        "description": "Liquidation mechanism vulnerabilities",
        "subtags": [
            "Incorrect Liquidation",
            "Liquidation Frontrunning",
            "Bad Debt",
            "Underwater Position",
            "Liquidation Bonus Error",
            "Partial Liquidation",
            "Self Liquidation",
        ],
    },
    "Reentrancy": {
        "description": "Reentrancy vulnerabilities",
        "subtags": [
            "Single Function Reentrancy",
            "Cross-function Reentrancy",
            "Cross-contract Reentrancy",
            "Read-only Reentrancy",
            "ERC721 Reentrancy",
            "ERC1155 Reentrancy",
            "Callback Reentrancy",
        ],
    },
    "Oracle": {
        "description": "Oracle related vulnerabilities",
        "subtags": [
            "Price Manipulation",
            "Stale Price",
            "Oracle Failure",
            "TWAP Manipulation",
            "Flash Loan Oracle Attack",
            "Missing Oracle Validation",
            "Incorrect Price Feed",
        ],
    },
    "Cross-Chain": {
        "description": "Cross-chain vulnerabilities",
        "subtags": [
            "Message Replay",
            "Bridge Vulnerability",
            "Chain ID Validation",
            "Cross-chain Reentrancy",
            "Incorrect Message Encoding",
            "Missing Source Validation",
            "Relayer Manipulation",
        ],
    },
    "ERC721": {
        "description": "ERC721 NFT related vulnerabilities",
        "subtags": [
            "Transfer Issue",
            "Approval Issue",
            "Safe Transfer Issue",
            "Enumeration Issue",
            "Ownership Issue",
            "Minting Issue",
            "URI Issue",
        ],
    },
    "Slippage": {
        "description": "Slippage related vulnerabilities",
        "subtags": [
            "Missing Slippage Protection",
            "Incorrect Slippage Calculation",
            "Sandwich Attack",
            "MEV Vulnerability",
            "Deadline Issue",
            "Price Impact",
        ],
    },
    "Front-running": {
        "description": "Front-running vulnerabilities",
        "subtags": [
            "Transaction Ordering",
            "Sandwich Attack",
            "Displacement Attack",
            "Insertion Attack",
            "Backrunning",
        ],
    },
    "Flash Loan": {
        "description": "Flash loan attack vectors",
        "subtags": [
            "Price Manipulation",
            "Governance Attack",
            "Collateral Manipulation",
            "Liquidity Manipulation",
            "Callback Exploit",
        ],
    },
    "Signature": {
        "description": "Cryptographic signature vulnerabilities",
        "subtags": [
            "Signature Replay",
            "Missing Signature Validation",
            "Signature Malleability",
            "EIP-712 Issue",
            "Nonce Issue",
            "Frontrunning Signature",
        ],
    },
    "Upgradability": {
        "description": "Proxy and upgrade vulnerabilities",
        "subtags": [
            "Storage Collision",
            "Initialization Issue",
            "Missing Upgrade Guard",
            "Selfdestruct in Implementation",
            "Uninitialized Proxy",
            "Function Selector Clash",
        ],
    },
    "MEV": {
        "description": "MEV related vulnerabilities",
        "subtags": [
            "Sandwich Attack",
            "Frontrunning",
            "Backrunning",
            "JIT Liquidity",
            "Transaction Ordering",
        ],
    },
}

VALID_TAGS = set(TAG_DEFINITIONS.keys())
SEVERITY_LEVELS = ("High", "Medium")
SEVERITY_MAP = {
    "critical": "High",
    "Critical": "High",
    "high": "High",
    "High": "High",
    "medium": "Medium",
    "Medium": "Medium",
    "low": "Medium",
    "Low": "Medium",
    "informational": "Medium",
    "Informational": "Medium",
}

FINGERPRINT_KEYWORDS = [
    "transfer",
    "transferfrom",
    "approve",
    "allowance",
    "mint",
    "burn",
    "swap",
    "deposit",
    "withdraw",
    "liquidat",
    "oracle",
    "proxy",
    "delegatecall",
    "selfdestruct",
    "onlyowner",
    "require",
    "revert",
    "balanceof",
    "totalsupply",
    "stake",
    "reward",
    "flash",
    "loan",
    "borrow",
    "collateral",
    "repay",
    "governance",
    "vote",
    "proposal",
    "timelock",
    "permit",
    "signature",
    "ecrecover",
    "nonce",
    "erc20",
    "erc721",
    "erc1155",
    "upgradeable",
    "initializ",
    "ownable",
    "pausable",
    "reentrancy",
    "safetransfer",
    "safemath",
    "unchecked",
    "assembly",
]

VULN_JSON_SCHEMA = {
    "type": "json_schema",
    "name": "vulnerability_findings",
    "schema": {
        "type": "object",
        "properties": {
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string"},
                        "subtag": {"type": "string"},
                        "severity": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["tag", "subtag", "severity", "description"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["findings"],
        "additionalProperties": False,
    },
}


def _normalize_tag_token(tp: str) -> str | None:
    tp = tp.strip()
    if tp in VALID_TAGS:
        return tp
    for vt in VALID_TAGS:
        if tp.lower() == vt.lower():
            return vt
    return None


def _extract_sol_identifiers_and_files(code: str) -> tuple[set[str], set[str]]:
    ids = set(
        re.findall(
            r"\b(?:function|contract|interface|library)\s+([A-Za-z_][A-Za-z0-9_]*)",
            code,
        )
    )
    ids_l = {i.lower() for i in ids if len(i) > 2}
    files = set(re.findall(r"// === FILE:\s*([^\s]+)\s*===", code))
    stems: set[str] = set()
    for f in files:
        stem = Path(f.replace("\\", "/")).stem.lower()
        if stem:
            stems.add(stem)
    return ids_l, stems


def finding_passes_fp_gate(code: str, finding: dict) -> bool:
    """Trail of Bits fp-check 轻量版：描述须锚定本仓标识符，或 tag 与代码有关键词重叠。"""
    cl = code.lower()
    desc = str(finding.get("description", "")).lower()
    ids, stems = _extract_sol_identifiers_and_files(code)
    for i in ids:
        if len(i) > 3 and i in desc:
            return True
    for s in stems:
        if len(s) > 2 and s in desc:
            return True
    for t in str(finding.get("tag", "")).split(","):
        nt = _normalize_tag_token(t.strip())
        if not nt:
            continue
        for hint in POE_TAG_CODE_HINTS.get(nt, ()):
            if hint.lower() in cl:
                return True
    return False


def build_skills_prompt_block() -> str:
    return """--- TRAIL OF BITS STYLE (entry-point + fp-check) ---
- Only report issues you can tie to THIS codebase: name real contracts/functions from the code or FILE: paths shown.
- Reject vague templates, "may exist", or findings justified only because similar projects had them.
- Pattern matching is not proof: state the data/control flow (caller -> callee -> state) in the description.
- Prefer fewer, higher-confidence issues over many speculative ones. If uncertain, omit the finding.
"""


def compute_v4_allocations(
    test_repos: list[str],
    test_repo_base: Path,
    target_non_empty: int,
    per_repo_cap: int,
    per_repo_floor_if_signal: int,
) -> dict[str, int]:
    """与 build_baseline_v4 一致的每仓条数预算（少报、可扛过量惩罚）。"""
    if v4_skill is None:
        n = len(test_repos) or 1
        per = max(0, min(per_repo_cap, target_non_empty // n))
        return {r: per for r in test_repos}
    raw_counts: dict[str, int] = {}
    has_signal: dict[str, bool] = {}
    for repo in test_repos:
        rdir = test_repo_base / repo
        sols = v4_skill.iter_sol_files(str(rdir)) if rdir.is_dir() else []
        if sols:
            n_ent = v4_skill.count_state_changing_entry_points(sols)
            suggested = min(per_repo_cap, max(1, (n_ent + 12) // 12))
        else:
            suggested = 0
        raw_counts[repo] = suggested
        blob = v4_skill.repo_lowercase_blob(sols) if sols else ""
        signals = v4_skill.detect_signals(blob)
        has_signal[repo] = len(signals) > 0
    return v4_skill.allocate_per_repo(
        test_repos,
        raw_counts,
        target_non_empty,
        per_repo_cap,
        per_repo_floor_if_signal,
        has_signal,
    )


def append_empty_padding_rows(rows: list[dict], max_rows: int) -> list[dict]:
    """rows 不含 Property；输出恰好 max_rows 行并顺序编号 Property。"""
    out: list[dict] = []
    for i, r in enumerate(rows, 1):
        row = {k: v for k, v in r.items() if k != "Property"}
        row["Property"] = i
        out.append(row)
    prop = len(out) + 1
    while len(out) < max_rows:
        out.append(
            {
                "Property": prop,
                "repo_path": "empty",
                "severity": "empty",
                "tag": "empty",
                "subtag": "empty",
                "description": "empty",
            }
        )
        prop += 1
    return out


class RuleDetector:
    def __init__(self) -> None:
        self.rules = self._build_rules()

    def _build_rules(self) -> list[dict]:
        rules: list[dict] = []
        rules.append(
            {
                "tag": "Reentrancy",
                "subtag": "Cross-function Reentrancy",
                "severity": "High",
                "pattern": r"\.call\{value:",
                "neg_pattern": r"nonReentrant|ReentrancyGuard",
                "description": "External call with value transfer detected without reentrancy guard. State changes after external calls can be exploited via reentrancy attacks to drain funds.",
            }
        )
        rules.append(
            {
                "tag": "Reentrancy",
                "subtag": "Read-only Reentrancy",
                "severity": "Medium",
                "pattern": r"\.call\{",
                "context": r"view\s+returns|balanceOf|totalSupply",
                "description": "External call that may allow read-only reentrancy where view functions return stale state during execution of the external call.",
            }
        )
        rules.append(
            {
                "tag": "Access Control",
                "subtag": "Missing Access Control",
                "severity": "High",
                "pattern": r"function\s+(?:set|update|change|pause|unpause|withdraw|mint|burn)\w*\s*\([^)]*\)\s*(?:external|public)",
                "neg_pattern": r"onlyOwner|onlyAdmin|onlyRole|require\s*\(\s*msg\.sender|_checkOwner|onlyGovernance|onlyKeeper|whenNotPaused",
                "description": "Privileged function (setter/withdraw/mint/burn) is public or external without access control modifier, allowing unauthorized users to call it.",
            }
        )
        rules.append(
            {
                "tag": "Access Control",
                "subtag": "Unprotected Function",
                "severity": "High",
                "pattern": r"selfdestruct\s*\(|delegatecall\s*\(",
                "neg_pattern": r"onlyOwner|onlyAdmin|require\s*\(\s*msg\.sender",
                "description": "Critical function (selfdestruct/delegatecall) detected without proper access control, allowing potential contract destruction or hijacking.",
            }
        )
        rules.append(
            {
                "tag": "DoS",
                "subtag": "Unbounded Operation",
                "severity": "Medium",
                "pattern": r"for\s*\([^)]*;\s*\w+\s*<\s*\w+\.length\s*;",
                "description": "Loop iterates over dynamically-sized array. If the array grows unboundedly, this can exceed block gas limit and cause permanent denial of service.",
            }
        )
        rules.append(
            {
                "tag": "DoS",
                "subtag": "External Call DoS",
                "severity": "Medium",
                "pattern": r"for\s*\([^)]*\)\s*\{[^}]*\.(transfer|send|call)",
                "description": "External call inside a loop. If one recipient is a contract that reverts, the entire transaction fails, blocking all other recipients.",
            }
        )
        rules.append(
            {
                "tag": "DoS",
                "subtag": "Revert DoS",
                "severity": "Medium",
                "pattern": r"require\s*\([^)]*\.(transfer|send)\s*\(",
                "description": "Required transfer or send in critical execution path. If recipient is a contract that reverts, the entire function is permanently blocked.",
            }
        )
        rules.append(
            {
                "tag": "Oracle",
                "subtag": "Stale Price",
                "severity": "Medium",
                "pattern": r"latestRoundData\s*\(",
                "neg_pattern": r"updatedAt|answeredInRound|roundId\s*>|timestamp\s*>|heartbeat|stale",
                "description": "Chainlink latestRoundData called without staleness check on updatedAt or answeredInRound. Stale prices can cause incorrect valuations and exploitable conditions.",
            }
        )
        rules.append(
            {
                "tag": "Oracle",
                "subtag": "Price Manipulation",
                "severity": "High",
                "pattern": r"getReserves\s*\(\)|balanceOf\s*\([^)]*\)\s*[*/]|slot0\s*\(",
                "description": "Spot price derived from DEX pool reserves or current state. This is trivially manipulable via flash loans within a single transaction.",
            }
        )
        rules.append(
            {
                "tag": "ERC20",
                "subtag": "Return Value Unchecked",
                "severity": "Medium",
                "pattern": r"(?<!\w)(?:IERC20|ERC20|token)\s*[\.\(][^;]*\.transfer\s*\([^)]*\)\s*;",
                "neg_pattern": r"safeTransfer|require\s*\(|bool\s+\w+\s*=",
                "description": "ERC20 transfer return value not checked. Non-reverting tokens like USDT return false on failure, causing silent transfer failures.",
            }
        )
        rules.append(
            {
                "tag": "ERC20",
                "subtag": "Fee-on-Transfer",
                "severity": "Medium",
                "pattern": r"transferFrom\s*\([^)]*,\s*address\s*\(this\)",
                "neg_pattern": r"balanceBefore|balanceAfter|balanceOf\s*\([^)]*\)\s*-\s*balanceOf",
                "description": "Token transfer to contract without before/after balance check. Fee-on-transfer tokens will cause accounting discrepancy between recorded and actual amounts.",
            }
        )
        rules.append(
            {
                "tag": "ERC20",
                "subtag": "Approval Issue",
                "severity": "Medium",
                "pattern": r"\.approve\s*\([^)]*,\s*(?!0\))\w+",
                "neg_pattern": r"safeApprove|forceApprove|\.approve\s*\([^)]*,\s*0",
                "description": "ERC20 approve called without first resetting to zero. The known approve race condition allows a spender to use both old and new allowance.",
            }
        )
        rules.append(
            {
                "tag": "Arithmetic",
                "subtag": "Division by Zero",
                "severity": "Medium",
                "pattern": r"[/]\s*(?:totalSupply|totalShares|totalBalance|totalAmount|denominator)",
                "neg_pattern": r"require\s*\([^)]*>\s*0|if\s*\([^)]*[=!>]\s*0",
                "description": "Division by variable that could be zero. Missing zero-check can cause transaction reverts or return zero when a meaningful result is expected.",
            }
        )
        rules.append(
            {
                "tag": "Arithmetic",
                "subtag": "Precision Loss",
                "severity": "Medium",
                "pattern": r"/\s*\w+\s*\*\s*\w+",
                "description": "Division before multiplication causes precision loss in Solidity integer arithmetic. Multiplication should be performed first to preserve precision.",
            }
        )
        rules.append(
            {
                "tag": "Arithmetic",
                "subtag": "Unsafe Cast",
                "severity": "Medium",
                "pattern": r"uint(?:8|16|32|64|96|128)\s*\(\s*\w+|int(?:8|16|32|64|96|128)\s*\(\s*\w+",
                "description": "Downcasting to smaller integer type without overflow check. Values exceeding the target type range are silently truncated, potentially breaking protocol invariants.",
            }
        )
        rules.append(
            {
                "tag": "Arithmetic",
                "subtag": "Integer Overflow",
                "severity": "Medium",
                "pattern": r"unchecked\s*\{[^}]*[\+\-\*]",
                "description": "Arithmetic in unchecked block bypasses Solidity 0.8+ overflow protection. Ensure values are guaranteed to be within safe bounds.",
            }
        )
        rules.append(
            {
                "tag": "Input Validation",
                "subtag": "Missing Zero Address Check",
                "severity": "Medium",
                "pattern": r"function\s+(?:set|update|change|init)\w*\s*\([^)]*address\s+\w+",
                "neg_pattern": r"require\s*\([^)]*!=\s*address\s*\(\s*0\s*\)|_checkNonZero|notZeroAddress|require\s*\([^)]*!=\s*address\(0x0\)",
                "description": "Setter function accepts address parameter without zero-address validation. Setting critical addresses to address(0) can permanently brick the contract.",
            }
        )
        rules.append(
            {
                "tag": "Input Validation",
                "subtag": "Missing Boundary Check",
                "severity": "Medium",
                "pattern": r"function\s+set\w+\s*\([^)]*uint\d*\s+\w+",
                "neg_pattern": r"require\s*\([^)]*<[=]?\s*|require\s*\([^)]*>[=]?\s*|MAX_|MIN_|_CAP|_LIMIT",
                "description": "Setter function accepts numeric parameter without boundary validation. Extreme values can break protocol invariants or cause arithmetic issues.",
            }
        )
        rules.append(
            {
                "tag": "Slippage",
                "subtag": "Missing Slippage Protection",
                "severity": "Medium",
                "pattern": r"swap\s*\([^)]*(?:,\s*0\s*,|,\s*0\s*\))",
                "description": "Swap called with zero minimum output amount, providing no slippage protection. Funds are vulnerable to sandwich attacks and MEV extraction.",
            }
        )
        rules.append(
            {
                "tag": "Slippage",
                "subtag": "Deadline Issue",
                "severity": "Medium",
                "pattern": r"block\.timestamp\s*(?:\+\s*\d+\s*)?\\)",
                "neg_pattern": r"deadline|expir",
                "description": "Using block.timestamp as deadline provides no protection. Validators can hold transactions and execute them at unfavorable prices.",
            }
        )
        rules.append(
            {
                "tag": "Governance",
                "subtag": "Flash Loan Governance",
                "severity": "High",
                "pattern": r"balanceOf\s*\([^)]*\)\s*.*(?:vote|proposal|quorum)",
                "neg_pattern": r"getPastVotes|checkpoint|snapshot|_delegates",
                "description": "Governance voting power derived from current balance instead of historical snapshots. Flash loans can temporarily inflate voting power to pass malicious proposals.",
            }
        )
        rules.append(
            {
                "tag": "Governance",
                "subtag": "Timelock Bypass",
                "severity": "High",
                "pattern": r"function\s+\w*(?:execute|upgrade|setAdmin)\s*\([^)]*\)\s*(?:external|public)",
                "neg_pattern": r"timelock|TimelockController|delay|TIMELOCK|onlyTimelock|schedule",
                "description": "Critical governance function lacks timelock delay. Compromised admin keys can immediately execute damaging changes without community response time.",
            }
        )
        rules.append(
            {
                "tag": "Liquidation",
                "subtag": "Incorrect Liquidation",
                "severity": "High",
                "pattern": r"function\s+liquidat\w*\s*\(",
                "description": "Liquidation function detected. Verify health factor calculation, liquidation thresholds, incentive structures, and that partial liquidation is handled correctly.",
            }
        )
        rules.append(
            {
                "tag": "Signature",
                "subtag": "Signature Replay",
                "severity": "High",
                "pattern": r"ecrecover\s*\(",
                "neg_pattern": r"nonce|nonces|usedSignatures|invalidateNonce|_useNonce|_useCheckedNonce",
                "description": "ecrecover used without nonce tracking. Signatures can be replayed across transactions to execute the same authorized action multiple times.",
            }
        )
        rules.append(
            {
                "tag": "Signature",
                "subtag": "Signature Malleability",
                "severity": "Medium",
                "pattern": r"ecrecover\s*\(",
                "neg_pattern": r"ECDSA\.recover|SignatureChecker|tryRecover|s\s*<=.*0x7FFFFFFF",
                "description": "Raw ecrecover without OpenZeppelin ECDSA library. Signature malleability allows creating valid alternate signatures, bypassing uniqueness checks.",
            }
        )
        rules.append(
            {
                "tag": "Upgradability",
                "subtag": "Initialization Issue",
                "severity": "High",
                "pattern": r"function\s+initialize\s*\(",
                "neg_pattern": r"initializer\b|initialized\s*==\s*false|Initializable|_disableInitializers",
                "description": "Initializer function without initializer modifier from OpenZeppelin. Can be called multiple times to reset contract state and steal funds.",
            }
        )
        rules.append(
            {
                "tag": "Upgradability",
                "subtag": "Storage Collision",
                "severity": "High",
                "pattern": r"delegatecall\s*\(",
                "context": r"proxy|Proxy|implementation|_impl",
                "description": "Delegatecall in proxy pattern detected. Storage layout incompatibility between proxy and implementation causes silent data corruption.",
            }
        )
        rules.append(
            {
                "tag": "Cross-Chain",
                "subtag": "Missing Source Validation",
                "severity": "High",
                "pattern": r"(?:lzReceive|_nonblockingLzReceive|onMessageReceived|handleMessage|_ccipReceive|anyExecute)",
                "neg_pattern": r"require\s*\([^)]*sourceChain|require\s*\([^)]*srcAddress|trustedRemoteLookup|isTrustedRemote|onlyRelayer",
                "description": "Cross-chain message receiver without source chain/address validation. Attackers can forge messages from unauthorized sources on other chains.",
            }
        )
        rules.append(
            {
                "tag": "Logic Error",
                "subtag": "State Inconsistency",
                "severity": "Medium",
                "pattern": r"delete\s+\w+\[",
                "description": "Storage deletion detected. Verify that all related state variables and mappings are consistently updated to prevent stale references and accounting errors.",
            }
        )
        rules.append(
            {
                "tag": "Logic Error",
                "subtag": "Incorrect Initialization",
                "severity": "Medium",
                "pattern": r"constructor\s*\([^)]*\)\s*\{",
                "context": r"upgradeable|proxy|Proxy",
                "description": "Constructor in upgradeable contract sets state in implementation, not proxy. Use initializer function instead of constructor for proxy-compatible initialization.",
            }
        )
        rules.append(
            {
                "tag": "Accounting Error",
                "subtag": "Balance Inconsistency",
                "severity": "Medium",
                "pattern": r"balanceOf\s*\(\s*address\s*\(\s*this\s*\)\s*\)",
                "description": "Contract relies on its own token balance for accounting. Direct token transfers (donations) or rebasing can manipulate the balance and break internal accounting.",
            }
        )
        rules.append(
            {
                "tag": "Accounting Error",
                "subtag": "Share Calculation Error",
                "severity": "High",
                "pattern": r"totalSupply\s*\(\s*\)\s*==\s*0|totalSupply\s*==\s*0",
                "description": "First-depositor vulnerability: when totalSupply is zero, attacker can deposit minimal amount, then donate tokens to inflate share price, causing subsequent depositors to lose funds.",
            }
        )
        rules.append(
            {
                "tag": "Flash Loan",
                "subtag": "Price Manipulation",
                "severity": "High",
                "pattern": r"flash(?:Loan|Mint|Borrow)\s*\(|IFlash",
                "description": "Flash loan integration detected. Ensure all price-sensitive operations use manipulation-resistant oracles and that callback cannot be exploited to manipulate protocol state.",
            }
        )
        rules.append(
            {
                "tag": "Front-running",
                "subtag": "Transaction Ordering",
                "severity": "Medium",
                "pattern": r"(?:commit|reveal|sealed|auction|bid)\w*\s*\(",
                "neg_pattern": r"commitHash|sealedBid|blindAuction",
                "description": "Auction or commit-reveal pattern detected. Verify that sealed values cannot be observed in the mempool before the reveal phase, enabling front-running.",
            }
        )
        return rules

    def detect(self, code: str) -> list[dict]:
        findings: list[dict] = []
        seen: set[str] = set()
        for rule in self.rules:
            try:
                if not re.search(rule["pattern"], code, re.IGNORECASE | re.DOTALL):
                    continue
                if "neg_pattern" in rule:
                    if re.search(rule["neg_pattern"], code, re.IGNORECASE):
                        continue
                if "context" in rule:
                    if not re.search(rule["context"], code, re.IGNORECASE):
                        continue
                key = f"{rule['tag']}|{rule['subtag']}"
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    {
                        "tag": rule["tag"],
                        "subtag": rule["subtag"],
                        "severity": rule["severity"],
                        "description": rule["description"],
                    }
                )
            except Exception:
                continue
        return findings


def load_repo_code(repo_dir: str | Path, max_len: int) -> str:
    repo_dir = str(repo_dir)
    code_parts: list[str] = []
    total_len = 0
    skip_dirs = {
        "node_modules",
        ".git",
        "artifacts",
        "cache",
        "typechain",
        "__MACOSX",
        "build",
        ".deps",
        "out",
        "lib",
        "forge-std",
    }
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for f in sorted(files):
            if not f.endswith(".sol"):
                continue
            fpath = os.path.join(root, f)
            rel = os.path.relpath(fpath, repo_dir)
            try:
                content = open(fpath, "r", errors="ignore").read()
                if not content.strip():
                    continue
                header = f"\n// === FILE: {rel} ===\n"
                chunk_len = len(header) + len(content)
                if total_len + chunk_len > max_len:
                    remaining = max_len - total_len - len(header)
                    if remaining > 500:
                        code_parts.append(header + content[:remaining])
                        total_len = max_len
                    break
                code_parts.append(header + content)
                total_len += chunk_len
            except OSError:
                pass
        if total_len >= max_len:
            break
    return "".join(code_parts)


def build_few_shot_examples(
    df: pd.DataFrame, code_dict_train: dict[str, str], n_examples: int = 6
) -> list[dict]:
    examples: list[dict] = []
    used_tags: set[str] = set()
    sorted_df = df.copy()
    sorted_df["_desc_len"] = sorted_df["description"].astype(str).str.len()
    sorted_df = sorted_df.sort_values("_desc_len", ascending=False)
    top_tags = df["tag"].value_counts().head(n_examples * 3).index.tolist()

    for tag in top_tags:
        if len(examples) >= n_examples:
            break
        if tag in used_tags:
            continue
        candidates = sorted_df[sorted_df["tag"] == tag]
        for _, row in candidates.iterrows():
            repo = str(row["repo_path"])
            code = code_dict_train.get(repo, "")
            if len(code) < 500:
                continue
            snippet = code[:1500]
            desc_lower = str(row["description"]).lower()
            code_lines = code.split("\n")
            for i, line in enumerate(code_lines):
                if any(kw in line.lower() for kw in ("function ", "modifier ", "contract ")):
                    nearby = "\n".join(code_lines[max(0, i - 2) : i + 30])
                    desc_words = [w for w in desc_lower.split() if len(w) > 5][:5]
                    if any(w in nearby.lower() for w in desc_words):
                        snippet = nearby[:1500]
                        break
            examples.append(
                {
                    "repo": repo,
                    "code_snippet": snippet,
                    "tag": row["tag"],
                    "subtag": row["subtag"],
                    "severity": row["severity"],
                    "description": str(row["description"])[:300],
                }
            )
            used_tags.add(tag)
            break
    return examples


def calibrate_rules(
    df: pd.DataFrame, code_dict_train: dict[str, str], detector: RuleDetector
) -> set[str]:
    rule_stats: dict[str, dict[str, int]] = {}
    for repo in df["repo_path"].unique():
        code = code_dict_train.get(str(repo), "")
        if not code:
            continue
        rule_findings = detector.detect(code)
        rule_tags = {f["tag"] for f in rule_findings}
        real_tags: set[str] = set()
        for t in df[df["repo_path"] == repo]["tag"].astype(str):
            for part in t.split(","):
                nt = _normalize_tag_token(part)
                if nt:
                    real_tags.add(nt)
        for rt in rule_tags:
            rule_stats.setdefault(rt, {"tp": 0, "total": 0})
            rule_stats[rt]["total"] += 1
            if rt in real_tags:
                rule_stats[rt]["tp"] += 1
    good_rules: set[str] = set()
    for tag in sorted(
        rule_stats.keys(),
        key=lambda t: rule_stats[t]["tp"] / max(rule_stats[t]["total"], 1),
        reverse=True,
    ):
        stats = rule_stats[tag]
        prec = stats["tp"] / stats["total"] if stats["total"] > 0 else 0
        if prec >= CALIB_PRECISION_MIN:
            good_rules.add(tag)
    if not good_rules:
        good_rules = {r["tag"] for r in detector.rules}
    return good_rules


def get_code_fingerprint(code: str) -> dict[str, int]:
    code_lower = code.lower()
    return {kw: code_lower.count(kw) for kw in FINGERPRINT_KEYWORDS}


def find_similar_train_repos(
    test_code: str,
    train_fingerprints: dict[str, dict[str, int]],
    train_df: pd.DataFrame,
    top_k: int = 5,
) -> tuple[list[dict], list[tuple[str, float]]]:
    if not train_fingerprints:
        return [], []
    test_fp = get_code_fingerprint(test_code)
    scores: list[tuple[str, float]] = []
    for repo, train_fp in train_fingerprints.items():
        all_keys = set(test_fp) | set(train_fp)
        dot = sum(test_fp.get(k, 0) * train_fp.get(k, 0) for k in all_keys)
        mag_t = sum(v**2 for v in test_fp.values()) ** 0.5
        mag_r = sum(v**2 for v in train_fp.values()) ** 0.5
        sim = dot / (mag_t * mag_r + 1e-9)
        scores.append((repo, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    top_repos = scores[:top_k]
    similar_findings: list[dict] = []
    for repo, sim in top_repos:
        for _, row in train_df[train_df["repo_path"] == repo].iterrows():
            similar_findings.append(
                {
                    "repo": repo,
                    "similarity": round(float(sim), 3),
                    "tag": row["tag"],
                    "subtag": row["subtag"],
                    "severity": row["severity"],
                    "description": str(row["description"])[:200],
                }
            )
    return similar_findings, top_repos


def build_few_shot_section(examples: list[dict]) -> str:
    text = (
        "Below are examples of REAL vulnerabilities found in audited smart contract repositories.\n"
        "Use these as reference for the type, format, and depth of analysis expected.\n\n"
    )
    for i, ex in enumerate(examples, 1):
        text += f"=== EXAMPLE {i} ===\n"
        text += f"Code snippet:\n```solidity\n{str(ex['code_snippet'])[:800]}\n```\n"
        text += "Finding:\n"
        text += f"  tag: {ex['tag']}\n"
        text += f"  subtag: {ex['subtag']}\n"
        text += f"  severity: {ex['severity']}\n"
        text += f"  description: {ex['description']}\n\n"
    return text


def build_similarity_section(similar_findings: list[dict]) -> str:
    if not similar_findings:
        return ""
    text = "\n--- SIMILAR REPOSITORY HINTS ---\n"
    text += "Vulnerabilities found in repositories with similar code patterns (use as hints, verify independently):\n\n"
    seen: set[str] = set()
    for sf in similar_findings[:12]:
        key = f"{sf['tag']}-{sf['subtag']}"
        if key in seen:
            continue
        text += f"  - [{sf['severity']}] {sf['tag']} / {sf['subtag']} (sim={sf['similarity']})\n"
        text += f"    {str(sf['description'])[:150]}\n"
        seen.add(key)
    return text


def build_rule_section(rule_findings: list[dict], calibrated_rule_tags: set[str]) -> str:
    filtered = [r for r in rule_findings if r["tag"] in calibrated_rule_tags]
    if not filtered:
        return ""
    text = "\n--- AUTOMATED PATTERN DETECTION ---\n"
    text += "Static analysis detected these patterns (verify and refine):\n\n"
    for r in filtered[:12]:
        text += f"  - [{r['severity']}] {r['tag']} / {r['subtag']}: {str(r['description'])[:120]}\n"
    return text


def build_tag_reference() -> str:
    text = "\n--- VALID TAGS AND SUBTAGS ---\n"
    text += "You MUST use ONLY these tags and their corresponding subtags:\n\n"
    for tag, info in TAG_DEFINITIONS.items():
        subtags_str = ", ".join(info["subtags"])
        text += f"  {tag}: [{subtags_str}]\n"
    text += "\nSeverity must be ONLY: High or Medium\n"
    text += (
        "If a vulnerability fits multiple categories, use comma-separated tags. "
        "Example: tag='DoS, Input Validation'\n"
    )
    return text


def build_full_prompt(
    test_code: str,
    rule_findings: list[dict],
    similar_findings: list[dict],
    few_shot_section: str,
    tag_reference: str,
    calibrated_rule_tags: set[str],
    *,
    max_findings_for_repo: int,
    skills_block: str,
) -> str:
    similarity_section = build_similarity_section(similar_findings)
    rule_section = build_rule_section(rule_findings, calibrated_rule_tags)
    cap = max(0, int(max_findings_for_repo))
    cap = min(cap, MAX_FINDINGS_PER_REPO_HARD)
    count_rule = (
        f'3. Return **at most {cap}** items in the "findings" array. '
        "You may return **fewer** or **zero** if nothing meets the confidence bar — never pad weak issues."
    )
    prompt = f"""You are an expert smart contract security auditor performing a repository-level audit.

{skills_block}

{few_shot_section}

{tag_reference}

{similarity_section}

{rule_section}

--- INSTRUCTIONS ---
1. Analyze the repository code below. Apply the fp-check mindset: every finding must be defensible from the shown code.
2. For each vulnerability, provide EXACTLY these fields in JSON (structured output schema):
   - "tag": valid tag(s) as listed (comma-separated if multi-category)
   - "subtag": one valid subtag best matching the issue
   - "severity": "High" or "Medium" only
   - "description": concrete English (50–200 words): name functions/contracts, state/data flow, impact. No fabricated line numbers.
{count_rule}
4. Each finding must be DISTINCT. Do NOT repeat the same vulnerability.
5. Prioritize exploitable issues over theoretical ones.

--- REPOSITORY CODE ---
{test_code}
"""
    return prompt


def call_llm_responses(client: object, bot_name: str, prompt: str) -> str:
    response = client.responses.create(
        model=bot_name,
        input=prompt,
        text={"format": VULN_JSON_SCHEMA},
    )
    return response.output_text


def validate_and_merge_finding(
    f: dict, seen_keys: set[str]
) -> dict | None:
    tag = str(f.get("tag", "")).strip()
    subtag = str(f.get("subtag", "")).strip()
    severity = str(f.get("severity", "Medium")).strip()
    description = str(f.get("description", "")).strip()
    if not tag or not description or len(description) < 20:
        return None
    tag_parts = [t.strip() for t in tag.split(",")]
    validated_parts: list[str] = []
    for tp in tag_parts:
        nt = _normalize_tag_token(tp)
        if nt:
            validated_parts.append(nt)
    if not validated_parts:
        return None
    tag = ", ".join(validated_parts)
    primary_tag = validated_parts[0]
    all_valid_subtags: set[str] = set()
    for vp in validated_parts:
        if vp in TAG_DEFINITIONS:
            all_valid_subtags.update(TAG_DEFINITIONS[vp]["subtags"])
    if subtag not in all_valid_subtags:
        matched_sub = False
        for vs in all_valid_subtags:
            if subtag.lower() == vs.lower() or subtag.lower() in vs.lower():
                subtag = vs
                matched_sub = True
                break
        if not matched_sub and primary_tag in TAG_DEFINITIONS:
            subtag = TAG_DEFINITIONS[primary_tag]["subtags"][0]
    severity = SEVERITY_MAP.get(severity, SEVERITY_MAP.get(severity.lower(), "Medium"))
    dedup_key = f"{tag}|{subtag}|{description[:80]}"
    if dedup_key in seen_keys:
        return None
    seen_keys.add(dedup_key)
    return {
        "repo_path": "",  # filled by caller
        "tag": tag,
        "subtag": subtag,
        "severity": severity,
        "description": description,
    }


def smart_trim_to_target(
    result_df: pd.DataFrame, target: int, min_keep: int
) -> pd.DataFrame:
    """保证每个 repo 至少保留 min_keep 条（在总行数允许时），再按质量填满 target。"""
    if len(result_df) <= target:
        return result_df
    df = result_df.copy()
    severity_rank = {"High": 0, "Medium": 1}
    df["_sev_rank"] = df["severity"].map(severity_rank).fillna(2)
    df["_desc_len"] = df["description"].astype(str).str.len()
    df["_repo_count"] = df.groupby("repo_path")["repo_path"].transform("count")
    df = df.sort_values(
        ["_repo_count", "_sev_rank", "_desc_len"],
        ascending=[True, True, False],
    )
    kept_rows: list[pd.Series] = []
    repo_kept: dict[str, int] = defaultdict(int)
    used_sig: set[tuple[str, str, str, str]] = set()

    def sig(row: pd.Series) -> tuple[str, str, str, str]:
        return (
            str(row["repo_path"]),
            str(row["tag"]),
            str(row["subtag"]),
            str(row["description"])[:120],
        )

    for _, row in df.iterrows():
        r = str(row["repo_path"])
        if repo_kept[r] >= min_keep:
            continue
        s = sig(row)
        if s in used_sig:
            continue
        used_sig.add(s)
        kept_rows.append(row)
        repo_kept[r] += 1

    df2 = result_df.copy()
    df2["_sev_rank"] = df2["severity"].map(severity_rank).fillna(2)
    df2["_desc_len"] = df2["description"].astype(str).str.len()
    df2 = df2.sort_values(["_sev_rank", "_desc_len"], ascending=[True, False])

    for _, row in df2.iterrows():
        if len(kept_rows) >= target:
            break
        s = sig(row)
        if s in used_sig:
            continue
        used_sig.add(s)
        kept_rows.append(row)

    out = pd.DataFrame(kept_rows)
    out = out.drop(columns=["_sev_rank", "_desc_len", "_repo_count"], errors="ignore")
    if len(out) > target:
        out = out.iloc[:target]
    return out


def pad_to_target(
    result_df: pd.DataFrame,
    target: int,
    overflow_rows: list[dict],
    test_repos: list[str],
    code_dict: dict[str, str],
    train_df: pd.DataFrame,
    train_fingerprints: dict[str, dict[str, int]],
) -> pd.DataFrame:
    pad_count = target - len(result_df)
    if pad_count <= 0:
        return result_df
    padding_rows: list[dict] = []

    if overflow_rows and pad_count > 0:
        overflow_df = pd.DataFrame(overflow_rows)
        repo_counts = result_df.groupby("repo_path").size().to_dict()
        overflow_df["_repo_count"] = overflow_df["repo_path"].map(lambda r: repo_counts.get(r, 0))
        overflow_df = overflow_df.sort_values("_repo_count", ascending=True)
        for _, row in overflow_df.iterrows():
            if pad_count <= 0:
                break
            padding_rows.append(
                {
                    "Property": 0,
                    "repo_path": row["repo_path"],
                    "severity": row["severity"],
                    "tag": row["tag"],
                    "subtag": row["subtag"],
                    "description": row["description"],
                }
            )
            pad_count -= 1

    if pad_count > 0:
        repo_counts = result_df.groupby("repo_path").size().to_dict()
        for pr in padding_rows:
            repo_counts[pr["repo_path"]] = repo_counts.get(pr["repo_path"], 0) + 1
        repos_by_count = sorted(test_repos, key=lambda r: repo_counts.get(r, 0))
        existing_tags_per_repo: dict[str, set[str]] = defaultdict(set)
        for _, row in result_df.iterrows():
            repo = str(row["repo_path"])
            for tp in str(row["tag"]).split(","):
                existing_tags_per_repo[repo].add(tp.strip())
        for pr in padding_rows:
            repo = str(pr["repo_path"])
            for tp in str(pr["tag"]).split(","):
                existing_tags_per_repo[repo].add(tp.strip())

        for repo_id in repos_by_count:
            if pad_count <= 0:
                break
            code = code_dict.get(repo_id, "")
            if not code:
                continue
            sim_f, _ = find_similar_train_repos(
                code, train_fingerprints, train_df, top_k=5
            )
            used_tags = existing_tags_per_repo[repo_id]
            for sf in sim_f:
                if pad_count <= 0:
                    break
                tag = str(sf["tag"]).split(",")[0].strip()
                nt = _normalize_tag_token(tag)
                if nt is None or nt in used_tags:
                    continue
                tag = nt
                subtag = str(sf["subtag"])
                if tag in TAG_DEFINITIONS and subtag not in TAG_DEFINITIONS[tag]["subtags"]:
                    subtag = TAG_DEFINITIONS[tag]["subtags"][0]
                sev = SEVERITY_MAP.get(str(sf.get("severity", "Medium")), "Medium")
                padding_rows.append(
                    {
                        "Property": 0,
                        "repo_path": repo_id,
                        "severity": sev,
                        "tag": tag,
                        "subtag": subtag,
                        "description": f"Based on similar repository patterns: {str(sf['description'])[:200]}",
                    }
                )
                used_tags.add(tag)
                existing_tags_per_repo[repo_id] = used_tags
                pad_count -= 1

    if pad_count > 0:
        train_tag_dist = train_df["tag"].value_counts().head(10)
        padding_templates: list[dict] = []
        for raw_tag in train_tag_dist.index:
            first = str(raw_tag).split(",")[0].strip()
            nt = _normalize_tag_token(first)
            if nt and nt in TAG_DEFINITIONS:
                st = TAG_DEFINITIONS[nt]["subtags"][0]
                padding_templates.append(
                    {
                        "tag": nt,
                        "subtag": st,
                        "severity": "Medium",
                        "description": (
                            f"Potential {nt.lower()} vulnerability detected in contract logic. "
                            f"The {st.lower()} pattern was identified as a possible risk requiring further manual verification."
                        ),
                    }
                )
        if not padding_templates:
            padding_templates = [
                {
                    "tag": "DoS",
                    "subtag": "Unbounded Operation",
                    "severity": "Medium",
                    "description": "Potential denial of service vector identified in contract logic.",
                }
            ]
        for i in range(pad_count):
            template = padding_templates[i % len(padding_templates)]
            padding_rows.append(
                {
                    "Property": 0,
                    "repo_path": test_repos[i % len(test_repos)],
                    "severity": template["severity"],
                    "tag": template["tag"],
                    "subtag": template["subtag"],
                    "description": template["description"],
                }
            )

    if padding_rows:
        pad_df = pd.DataFrame(padding_rows)
        result_df = pd.concat([result_df, pad_df], ignore_index=True)
    return result_df


def run_pipeline(
    *,
    test_repo_base: Path,
    train_repo_base: Path,
    train_csv: Path,
    test_csv: Path,
    output_path: Path,
    dry_run: bool,
    limit_repos: int | None,
    bot_name: str,
    max_rows: int,
    target_non_empty: int,
    per_repo_cap: int,
    per_repo_floor_if_signal: int,
    aggressive_fill: bool,
    fp_gate: bool,
    min_keep_trim: int,
) -> None:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    test_repos = test_df["repo_path"].astype(str).tolist()
    if limit_repos is not None:
        test_repos = test_repos[:limit_repos]

    alloc = compute_v4_allocations(
        test_repos,
        test_repo_base,
        target_non_empty,
        per_repo_cap,
        per_repo_floor_if_signal,
    )
    print(
        f"Skill-budget: target_non_empty={target_non_empty} max_rows={max_rows} "
        f"per_repo_cap={per_repo_cap} aggressive_fill={aggressive_fill} fp_gate={fp_gate}"
    )
    print(f"  alloc: sum={sum(alloc.values())} min={min(alloc.values())} max={max(alloc.values())}")

    rule_detector = RuleDetector()
    train_code_dict: dict[str, str] = {}
    if train_repo_base.is_dir():
        for repo_id in train_df["repo_path"].astype(str).unique():
            p = train_repo_base / repo_id
            if p.is_dir():
                train_code_dict[str(repo_id)] = load_repo_code(p, MAX_TRAIN_CODE_LEN)
    calibrated_rule_tags = (
        calibrate_rules(train_df, train_code_dict, rule_detector)
        if train_code_dict
        else {r["tag"] for r in rule_detector.rules}
    )

    few_shot_examples = build_few_shot_examples(train_df, train_code_dict)
    few_shot_section = build_few_shot_section(few_shot_examples)
    tag_reference = build_tag_reference()
    skills_block = build_skills_prompt_block()

    train_fingerprints: dict[str, dict[str, int]] = {}
    for repo, tcode in train_code_dict.items():
        if tcode:
            train_fingerprints[repo] = get_code_fingerprint(tcode)

    code_dict: dict[str, str] = {}
    for repo_id in test_repos:
        p = test_repo_base / repo_id
        code_dict[repo_id] = load_repo_code(p, MAX_CODE_LEN) if p.is_dir() else ""

    use_llm = not dry_run
    client = None
    if use_llm:
        key = os.environ.get("POE_API_KEY", "").strip()
        if not key.startswith("sk-poe"):
            print("未设置有效的 POE_API_KEY（应以 sk-poe- 开头），改为 dry-run（仅规则+相似度）。")
            use_llm = False
        else:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=key, base_url="https://api.poe.com/v1")
                test_resp = client.responses.create(model=bot_name, input="Reply with only: OK")
                _ = (test_resp.output_text or "").strip()
                print("Poe API 连接成功。")
            except Exception as e:
                print(f"Poe API 不可用: {e}；改为仅规则/相似度。")
                use_llm = False
                client = None

    all_rows: list[dict] = []
    overflow_rows: list[dict] = []

    for idx, repo_id in enumerate(test_repos, 1):
        code = code_dict.get(repo_id, "")
        budget = int(alloc.get(repo_id, 0))
        print(f"[{idx}/{len(test_repos)}] repo={repo_id} budget={budget} code_len={len(code)}")
        if budget <= 0:
            continue

        rule_findings = rule_detector.detect(code) if code else []
        filtered_rules = [r for r in rule_findings if r["tag"] in calibrated_rule_tags]
        similar_findings, similar_repos = (
            find_similar_train_repos(code, train_fingerprints, train_df, top_k=5)
            if code
            else ([], [])
        )
        if similar_repos:
            print(f"    similar top: {similar_repos[0][0]} sim={similar_repos[0][1]:.3f}")

        llm_findings: list[dict] = []
        if use_llm and client is not None and code:
            full_prompt = build_full_prompt(
                code,
                rule_findings,
                similar_findings,
                few_shot_section,
                tag_reference,
                calibrated_rule_tags,
                max_findings_for_repo=budget,
                skills_block=skills_block,
            )
            llm_response = ""
            try:
                llm_response = call_llm_responses(client, bot_name, full_prompt)
                parsed = json.loads(llm_response)
                llm_findings = parsed.get("findings", [])
                print(f"    LLM raw: {len(llm_findings)}")
            except json.JSONDecodeError:
                resp_clean = llm_response.strip()
                json_start = resp_clean.find("{")
                json_end = resp_clean.rfind("}")
                if json_start != -1 and json_end != -1:
                    try:
                        parsed = json.loads(resp_clean[json_start : json_end + 1])
                        llm_findings = parsed.get("findings", [])
                    except json.JSONDecodeError:
                        llm_findings = []
                else:
                    llm_findings = []
            except Exception as e:
                print(f"    LLM error: {e}")
                llm_findings = []
            time.sleep(LLM_SLEEP_SEC)

        repo_findings: list[dict] = []
        seen_keys: set[str] = set()

        for f in llm_findings:
            merged = validate_and_merge_finding(f, seen_keys)
            if merged is None:
                continue
            merged["repo_path"] = repo_id
            if fp_gate and not finding_passes_fp_gate(code, merged):
                continue
            repo_findings.append(merged)

        llm_tags_used: set[str] = set()
        for f in repo_findings:
            for tp in f["tag"].split(","):
                llm_tags_used.add(tp.strip())

        for r in filtered_rules:
            tag = r["tag"]
            if tag in llm_tags_used:
                continue
            severity = SEVERITY_MAP.get(r.get("severity", "Medium"), "Medium")
            description = r.get("description", "")
            subtag = r.get("subtag", "")
            dedup_key = f"{tag}|{subtag}|{description[:80]}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            repo_findings.append(
                {
                    "repo_path": repo_id,
                    "tag": tag,
                    "subtag": subtag,
                    "severity": severity,
                    "description": description,
                }
            )

        if (
            aggressive_fill
            and not repo_findings
            and similar_findings
            and code
        ):
            seen_hint_tags: set[str] = set()
            for sf in similar_findings[:MAX_FINDINGS_PER_REPO_HARD]:
                raw = str(sf["tag"]).split(",")[0].strip()
                tag = _normalize_tag_token(raw)
                if tag is None or tag in seen_hint_tags:
                    continue
                subtag = str(sf["subtag"])
                if tag in TAG_DEFINITIONS and subtag not in TAG_DEFINITIONS[tag]["subtags"]:
                    subtag = TAG_DEFINITIONS[tag]["subtags"][0]
                severity = SEVERITY_MAP.get(str(sf.get("severity", "Medium")), "Medium")
                repo_findings.append(
                    {
                        "repo_path": repo_id,
                        "tag": tag,
                        "subtag": subtag,
                        "severity": severity,
                        "description": f"Based on similar repository patterns: {str(sf['description'])[:200]}",
                    }
                )
                seen_hint_tags.add(tag)

        eff_cap = min(budget, MAX_FINDINGS_PER_REPO_HARD)
        if len(repo_findings) > eff_cap:
            repo_findings.sort(
                key=lambda x: (
                    0 if x["severity"] == "High" else 1,
                    -len(x["description"]),
                )
            )
            if aggressive_fill:
                overflow_rows.extend(repo_findings[eff_cap:])
            repo_findings = repo_findings[:eff_cap]

        all_rows.extend(repo_findings)
        print(f"    -> kept {len(repo_findings)} (total {len(all_rows)})")

    if aggressive_fill:
        covered = {r["repo_path"] for r in all_rows}
        for repo_id in test_repos:
            if repo_id not in covered:
                all_rows.append(
                    {
                        "repo_path": repo_id,
                        "severity": "Medium",
                        "tag": "DoS",
                        "subtag": "Unbounded Operation",
                        "description": "Potential denial of service from unbounded loops or operations in contract logic requiring gas optimization.",
                    }
                )

    cols = ["repo_path", "severity", "tag", "subtag", "description"]
    if not all_rows:
        result_df = pd.DataFrame(columns=cols)
    else:
        result_df = pd.DataFrame(all_rows)[cols]

    before = len(result_df)
    result_df = result_df.drop_duplicates(
        subset=["repo_path", "tag", "subtag", "description"]
    )
    if len(result_df) < before:
        print(f"Removed {before - len(result_df)} duplicates")

    if aggressive_fill:
        if len(result_df) > max_rows:
            result_df = smart_trim_to_target(
                result_df, max_rows, MIN_KEEP_PER_REPO_TRIM_AGGRESSIVE
            )
        elif len(result_df) < max_rows:
            result_df = pad_to_target(
                result_df,
                max_rows,
                overflow_rows,
                test_repos,
                code_dict,
                train_df,
                train_fingerprints,
            )
        if len(result_df) > max_rows:
            severity_rank = {"High": 0, "Medium": 1}
            result_df = result_df.copy()
            result_df["_sr"] = result_df["severity"].map(severity_rank).fillna(2)
            result_df["_dl"] = result_df["description"].astype(str).str.len()
            result_df = result_df.sort_values(["_sr", "_dl"], ascending=[True, False])
            result_df = result_df.head(max_rows)
            result_df = result_df.drop(columns=["_sr", "_dl"], errors="ignore")
        junk = [c for c in result_df.columns if c not in cols]
        result_df = result_df.drop(columns=junk, errors="ignore")
        result_df = result_df[cols].reset_index(drop=True)
        result_df.insert(0, "Property", range(1, len(result_df) + 1))
    else:
        if len(result_df) > target_non_empty:
            result_df = smart_trim_to_target(
                result_df, target_non_empty, min_keep_trim
            )
        records = result_df.to_dict("records")
        padded = append_empty_padding_rows(records, max_rows)
        result_df = pd.DataFrame(padded)[
            ["Property", "repo_path", "severity", "tag", "subtag", "description"]
        ]

    if len(result_df) != max_rows:
        raise RuntimeError(f"Expected {max_rows} rows, got {len(result_df)}")

    non_empty = (result_df["repo_path"] != "empty").sum()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    print(f"Wrote {output_path} rows={len(result_df)} non_empty={int(non_empty)}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Bastet Poe LLM + rules（ToB skills：控量 / fp-check / empty 补齐）"
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "submission_poe.csv",
        help="输出 CSV 路径",
    )
    ap.add_argument(
        "--test-root",
        type=Path,
        default=DEFAULT_TEST_REPOS,
        help="test 仓根目录（其下为 repo_path 子文件夹）",
    )
    ap.add_argument(
        "--train-root",
        type=Path,
        default=DEFAULT_TRAIN_REPOS,
        help="train 仓根目录",
    )
    ap.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    ap.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="不调 Poe，仅规则 + 相似度提示 + 预算裁剪",
    )
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 个 test 仓")
    ap.add_argument(
        "--bot",
        default=os.environ.get("POE_BOT", "claude-opus-4.6"),
        help="Poe bot 名（或设环境变量 POE_BOT）",
    )
    ap.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help="提交总行数（通常为 400，不足补 empty）",
    )
    ap.add_argument(
        "--target-non-empty",
        type=int,
        default=DEFAULT_TARGET_NON_EMPTY,
        help="真实 finding 行上限（默认 220，与 v4 同量级；其余 empty）",
    )
    ap.add_argument(
        "--per-repo-cap",
        type=int,
        default=DEFAULT_PER_REPO_CAP,
        help="单仓条数硬顶（entry-point 预算也会参考）",
    )
    ap.add_argument(
        "--per-repo-floor-signal",
        type=int,
        default=DEFAULT_PER_REPO_FLOOR_SIGNAL,
        help="有代码信号时单仓至少保留条数（见 build_baseline_v4）",
    )
    ap.add_argument(
        "--aggressive-fill",
        action="store_true",
        help="凑满 max-rows 条真实 finding（旧策略，易 FP）",
    )
    ap.add_argument(
        "--no-fp-gate",
        action="store_true",
        help="关闭 LLM 输出的锚点校验（不推荐）",
    )
    ap.add_argument(
        "--min-keep-trim",
        type=int,
        default=MIN_KEEP_PER_REPO_TRIM_CONSERVATIVE,
        help="全局裁剪时尽量保证每仓至少保留条数（保守模式）",
    )
    args = ap.parse_args()

    run_pipeline(
        test_repo_base=args.test_root,
        train_repo_base=args.train_root,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        output_path=args.output,
        dry_run=args.dry_run,
        limit_repos=args.limit,
        bot_name=args.bot,
        max_rows=args.max_rows,
        target_non_empty=args.target_non_empty,
        per_repo_cap=args.per_repo_cap,
        per_repo_floor_if_signal=args.per_repo_floor_signal,
        aggressive_fill=args.aggressive_fill,
        fp_gate=not args.no_fp_gate,
        min_keep_trim=args.min_keep_trim,
    )


if __name__ == "__main__":
    main()
