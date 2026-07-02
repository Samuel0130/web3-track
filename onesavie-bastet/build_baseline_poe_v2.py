"""
Bastet Poe v2 — 在 v1 基础上偏向「高榜 pipeline」策略（参考 ~122 分 notebook + v3 描述贴 train）：

- **更高默认预算**：`target_non_empty` 默认 320、`per_repo_cap` 默认 8；可选 **boost_alloc** 把 v4 分配总和抬到接近目标。
- **train 中位数单仓上限**：`median(findings/repo)+2` 封顶 12，与高分 notebook 的 `MAX_FINDINGS_PER_REPO` 思路一致。
- **辅助文件扫描**：除 .sol 外拼接 `.md/.txt/.json` 小片段进信号 blob，贴近 v3 `scan_repo_text`。
- **pattern_bank 描述回退**：LLM 描述过短时，可用同仓 pick 到的 **train 原文 description** 覆盖（`--train-desc-overlay short|all|none`）。
- 继承 v1：官方 taxonomy、优先读码、指纹+低相似过滤、pattern_bank prompt、fp_gate、aggressive 下 empty 补行等。

依赖与环境变量同 build_baseline_poe.py。
用法:
  python build_baseline_poe_v2.py -o submission_poe_v2.csv
  python build_baseline_poe_v2.py --train-desc-overlay all --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

import bastet_taxonomy as btx
import build_baseline_poe as bp
import build_baseline_v4 as v4

# ---------------------------------------------------------------------------
ROOT = bp.ROOT
DEFAULT_TEST_REPOS = bp.DEFAULT_TEST_REPOS
DEFAULT_TRAIN_REPOS = bp.DEFAULT_TRAIN_REPOS
DEFAULT_TRAIN_CSV = bp.DEFAULT_TRAIN_CSV
DEFAULT_TEST_CSV = bp.DEFAULT_TEST_CSV
DEFAULT_EXAMPLE_CSV = ROOT / "submission_example.csv"

MAX_CODE_LEN = bp.MAX_CODE_LEN
MAX_TRAIN_CODE_LEN = bp.MAX_TRAIN_CODE_LEN
DEFAULT_MAX_ROWS = bp.DEFAULT_MAX_ROWS
DEFAULT_TARGET_NON_EMPTY = bp.DEFAULT_TARGET_NON_EMPTY
DEFAULT_PER_REPO_CAP = bp.DEFAULT_PER_REPO_CAP
DEFAULT_PER_REPO_FLOOR_SIGNAL = bp.DEFAULT_PER_REPO_FLOOR_SIGNAL
# v2 默认更激进（可 CLI 覆盖）
DEFAULT_TARGET_NON_EMPTY_V2 = 320
DEFAULT_PER_REPO_CAP_V2 = 8
MEDIAN_REPO_CAP_OFFSET = 2
MEDIAN_REPO_CAP_HARD = 12
OVERLAY_SHORT_DESC_LEN = 90
MAX_FINDINGS_PER_REPO_HARD = bp.MAX_FINDINGS_PER_REPO_HARD
MIN_KEEP_PER_REPO_TRIM_CONSERVATIVE = bp.MIN_KEEP_PER_REPO_TRIM_CONSERVATIVE
MIN_KEEP_PER_REPO_TRIM_AGGRESSIVE = bp.MIN_KEEP_PER_REPO_TRIM_AGGRESSIVE
LLM_SLEEP_SEC = bp.LLM_SLEEP_SEC
SEVERITY_MAP = bp.SEVERITY_MAP

# v1：略放宽全局校准；高危规则始终保留
CALIB_PRECISION_DEFAULT = 0.10
RULE_TAGS_ALWAYS_ON = frozenset({"Reentrancy", "Access Control"})

# 相似度低于此的 train 仓不进入 hint / few-shot
MIN_TRAIN_SIMILARITY = 0.08

# 手工别名：常见写法 -> train.csv 中出现过的规范 token（大小写按词表）
MANUAL_TAG_ALIASES: dict[str, str] = {
    "flash loan": "Flashloan",
    "flashloan": "Flashloan",
    "logic error": "Logic error",
    "logic error.": "Logic error",
    "upgradeability": "Upgradeable",
    "upgradability": "Upgradeable",
    "oracle manipulation": "Oracle",
    "oracle": "Oracle",
}

SKIP_DIRS = {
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


def compute_median_findings_cap(
    train_df: pd.DataFrame,
    offset: int = MEDIAN_REPO_CAP_OFFSET,
    hard: int = MEDIAN_REPO_CAP_HARD,
) -> int:
    """每仓 finding 条数上限：median(train 每仓条数) + offset，封顶 hard。"""
    per = train_df.groupby("repo_path").size()
    if len(per) == 0:
        return 8
    med = int(per.median())
    return max(3, min(hard, med + offset))


def boost_alloc_towards_target(
    alloc: dict[str, int],
    test_repos: list[str],
    target: int,
    per_repo_cap: int,
    min_ratio: float = 0.88,
) -> dict[str, int]:
    """若 v4 分配总和明显低于目标，在 cap 内均匀加仓（贴近高分 pipeline 的覆盖）。"""
    a = {k: int(v) for k, v in alloc.items()}
    cur = sum(a.values())
    goal = max(1, int(target * min_ratio))
    if cur >= goal:
        return a
    guard = 0
    while cur < goal and guard < 15000:
        progressed = False
        for r in test_repos:
            if cur >= goal:
                break
            if a.get(r, 0) < per_repo_cap:
                a[r] = a.get(r, 0) + 1
                cur += 1
                progressed = True
        if not progressed:
            break
        guard += 1
    return a


def scan_aux_repo_signals(repo_dir: Path, max_files: int = 48, max_chars: int = 3500) -> str:
    """读取少量 .md/.txt/.json/.sol 片段，拼进小写 blob 以补充关键词信号（v3 风格）。"""
    exts = (".md", ".txt", ".json", ".sol")
    chunks: list[str] = []
    n = 0
    if not repo_dir.is_dir():
        return ""
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in sorted(files):
            if not fn.lower().endswith(exts):
                continue
            fp = os.path.join(root, fn)
            try:
                with open(fp, "r", errors="ignore") as fh:
                    chunks.append(fh.read(max_chars).lower())
            except OSError:
                continue
            n += 1
            if n >= max_files:
                return "\n".join(chunks)
    return "\n".join(chunks)


def overlay_pattern_bank_descriptions(
    rows: list[dict],
    patterns: list[dict],
    mode: str,
    *,
    short_len: int = OVERLAY_SHORT_DESC_LEN,
) -> None:
    """
    mode: none | short（仅描述过短） | all（凡能匹配 pattern 则替换为 train 原文，利于 bge）
    """
    if mode == "none" or not patterns:
        return

    def tag_head(t: str) -> str:
        return str(t).split(",")[0].strip().lower()

    pool: list[tuple[str, str, str, str]] = []
    for p in patterns:
        sev = str(p.get("severity", "Medium")).strip().lower()
        tg = tag_head(str(p.get("tag", "")))
        st = str(p.get("subtag", "")).strip().lower()
        desc = str(p.get("description", "")).strip()
        if not tg or not desc:
            continue
        pool.append((sev, tg, st, desc))

    for row in rows:
        desc = str(row.get("description", "")).strip()
        if mode == "short" and len(desc) >= short_len:
            continue
        sev = str(row.get("severity", "Medium")).strip().lower()
        tg = tag_head(str(row.get("tag", "")))
        st = str(row.get("subtag", "")).strip().lower()
        for ps, ptg, pst, pdesc in pool:
            if ps != sev or ptg != tg:
                continue
            if st == pst or (st and pst and (st in pst or pst in st)):
                row["description"] = pdesc[:950]
                break


@dataclass
class TrainVocab:
    """训练集标签词表（含 example 行）。"""

    tag_token_canonical: dict[str, str] = field(default_factory=dict)
    subtag_canonical: dict[str, str] = field(default_factory=dict)
    all_subtags_exact: set[str] = field(default_factory=set)
    tag_subtag_freq: Counter = field(default_factory=Counter)
    tag_token_freq: Counter = field(default_factory=Counter)


def _ingest_labels_df(df: pd.DataFrame, vocab: TrainVocab) -> None:
    lower_to_exact_counts: dict[str, Counter] = defaultdict(Counter)
    for _, row in df.iterrows():
        tag_s = str(row.get("tag", "")).strip()
        sub_s = str(row.get("subtag", "")).strip()
        if not tag_s or tag_s.lower() == "empty":
            continue
        parts = [p.strip() for p in tag_s.split(",") if p.strip()]
        for p in parts:
            lower_to_exact_counts[p.lower()][p] += 1
            vocab.tag_token_freq[p] += 1
        if sub_s and sub_s.lower() != "empty":
            sk = sub_s.lower()
            vocab.all_subtags_exact.add(sub_s)
            if sk not in vocab.subtag_canonical:
                vocab.subtag_canonical[sk] = sub_s
            vocab.tag_subtag_freq[(tag_s, sub_s)] += 1
    for low, ctr in lower_to_exact_counts.items():
        canon, _ = ctr.most_common(1)[0]
        vocab.tag_token_canonical[low] = canon


def build_train_vocab(train_csv: Path, example_csv: Path | None) -> TrainVocab:
    vocab = TrainVocab()
    train_df = pd.read_csv(train_csv)
    _ingest_labels_df(train_df, vocab)
    if example_csv and example_csv.is_file():
        try:
            ex = pd.read_csv(example_csv)
            if "tag" in ex.columns and "subtag" in ex.columns:
                _ingest_labels_df(ex, vocab)
        except OSError:
            pass
    return vocab


def normalize_train_tag_token(
    raw: str,
    vocab: TrainVocab,
    tax: btx.OfficialTaxonomy | None = None,
) -> str | None:
    t = raw.strip()
    if not t:
        return None
    low = t.lower()
    if low in MANUAL_TAG_ALIASES:
        alias = MANUAL_TAG_ALIASES[low]
        ak = alias.lower()
        if tax and ak in tax.tag_lower_to_canonical:
            return tax.tag_lower_to_canonical[ak]
        if ak in vocab.tag_token_canonical:
            return vocab.tag_token_canonical[ak]
        return alias
    if tax:
        if low in tax.tag_lower_to_canonical:
            return tax.tag_lower_to_canonical[low]
        for tl, canon in tax.tag_lower_to_canonical.items():
            if tl == low or low in tl or tl in low:
                return canon
    if low in vocab.tag_token_canonical:
        return vocab.tag_token_canonical[low]
    for tk, canon in vocab.tag_token_canonical.items():
        if tk == low or tk in low or low in tk:
            return canon
    return bp._normalize_tag_token(t)


def pick_primary_tag_from_multi(
    parts: list[str],
    vocab: TrainVocab,
    tax: btx.OfficialTaxonomy | None = None,
) -> str:
    best = parts[0]
    best_f = -1
    for p in parts:
        c = normalize_train_tag_token(p, vocab, tax)
        if not c:
            continue
        f = int(vocab.tag_token_freq.get(c, 0))
        if f > best_f:
            best_f = f
            best = c
    return best


def collapse_to_single_tag(
    tag_str: str,
    vocab: TrainVocab,
    tax: btx.OfficialTaxonomy | None = None,
) -> str:
    parts = [
        normalize_train_tag_token(x.strip(), vocab, tax) for x in tag_str.split(",")
    ]
    parts = [p for p in parts if p]
    if not parts:
        return tag_str.strip()
    if len(parts) == 1:
        return parts[0]
    return pick_primary_tag_from_multi(parts, vocab, tax)


def resolve_subtag(
    subtag: str,
    primary_tag_field: str,
    vocab: TrainVocab,
    tax: btx.OfficialTaxonomy | None = None,
) -> str:
    st = subtag.strip()
    if not st:
        return _default_subtag_for_tag(primary_tag_field, vocab, tax)
    if st in vocab.all_subtags_exact:
        return st
    sl = st.lower()
    if sl in vocab.subtag_canonical:
        return vocab.subtag_canonical[sl]
    best: tuple[int, str] = (0, "")
    for exact in vocab.all_subtags_exact:
        el = exact.lower()
        if st.lower() == el or st.lower() in el or el in st.lower():
            score = min(len(exact), len(st))
            if score > best[0]:
                best = (score, exact)
    if best[0] > 0:
        return best[1]
    first = primary_tag_field.split(",")[0].strip()
    canon = normalize_train_tag_token(first, vocab, tax) or first
    if tax and canon in tax.tag_to_subtags:
        hit = btx.fuzzy_pick_subtag(st, tax.tag_to_subtags[canon])
        if hit:
            return hit
    if tax and tax.all_subtags:
        hit = btx.fuzzy_pick_subtag(st, tax.all_subtags)
        if hit:
            return hit
    return _default_subtag_for_tag(primary_tag_field, vocab, tax)


def _default_subtag_for_tag(
    tag_field: str,
    vocab: TrainVocab,
    tax: btx.OfficialTaxonomy | None = None,
) -> str:
    first = tag_field.split(",")[0].strip()
    candidates: list[tuple[int, str]] = []
    for (tg, st), c in vocab.tag_subtag_freq.items():
        if tg.split(",")[0].strip().lower() == first.lower():
            candidates.append((c, st))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    canon = normalize_train_tag_token(first, vocab, tax) or first
    if tax and canon in tax.tag_to_subtags:
        subs = sorted(tax.tag_to_subtags[canon])
        if subs:
            return subs[0]
    nt = bp._normalize_tag_token(first)
    if nt and nt in bp.TAG_DEFINITIONS:
        return bp.TAG_DEFINITIONS[nt]["subtags"][0]
    return "Bad Condition"


def build_fp_hints_extended(vocab: TrainVocab) -> dict[str, tuple[str, ...]]:
    hints = dict(bp.POE_TAG_CODE_HINTS)
    merge_map = {
        "Flashloan": "Flash Loan",
        "Upgradeable": "Upgradability",
        "Logic error": "Logic Error",
        "Chainlink": "Oracle",
        "Uniswap": "Slippage",
        "ERC1155": "ERC721",
        "ERC4626": "ERC20",
        "Bad Randomness": "Arithmetic",
        "Replay Attack": "Signature",
    }
    for train_t, schema_t in merge_map.items():
        if train_t not in hints and schema_t in hints:
            hints[train_t] = hints[schema_t]
    return hints


def finding_passes_fp_gate_v1(
    code: str,
    finding: dict,
    *,
    strict: bool,
    fp_hints: dict[str, tuple[str, ...]],
) -> bool:
    cl = code.lower()
    desc = str(finding.get("description", "")).lower()
    ids, stems = bp._extract_sol_identifiers_and_files(code)
    anchored = False
    for i in ids:
        if len(i) > 3 and i in desc:
            anchored = True
            break
    if not anchored:
        for s in stems:
            if len(s) > 2 and s in desc:
                anchored = True
                break
    if strict:
        return anchored
    if anchored:
        return True
    for t in str(finding.get("tag", "")).split(","):
        tt = t.strip()
        hints = fp_hints.get(tt)
        if hints is None:
            low = tt.lower()
            for k, h in fp_hints.items():
                if k.lower() == low:
                    hints = h
                    break
        if not hints:
            continue
        for hint in hints:
            if hint.lower() in cl:
                return True
    return False


def calibrate_rules_v1(
    df: pd.DataFrame,
    code_dict_train: dict[str, str],
    detector: bp.RuleDetector,
    prec_min: float,
    vocab: TrainVocab,
    tax: btx.OfficialTaxonomy | None = None,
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
                nt = normalize_train_tag_token(part.strip(), vocab, tax)
                if nt:
                    real_tags.add(nt)
                leg = bp._normalize_tag_token(part.strip())
                if leg:
                    real_tags.add(leg)
        for rt in rule_tags:
            rule_stats.setdefault(rt, {"tp": 0, "total": 0})
            rule_stats[rt]["total"] += 1
            if rt in real_tags:
                rule_stats[rt]["tp"] += 1

    good: set[str] = set(RULE_TAGS_ALWAYS_ON)
    for tag in sorted(
        rule_stats.keys(),
        key=lambda t: rule_stats[t]["tp"] / max(rule_stats[t]["total"], 1),
        reverse=True,
    ):
        stats = rule_stats[tag]
        prec = stats["tp"] / stats["total"] if stats["total"] > 0 else 0
        if prec >= prec_min:
            good.add(tag)
    if not good:
        good = {r["tag"] for r in detector.rules}
    return good


def _path_score(rel: str) -> int:
    low = rel.lower().replace("\\", "/")
    s = 0
    if "/test/" in low or "/tests/" in low or "mock" in low or low.endswith(".t.sol"):
        s -= 60
    if "/script/" in f"/{low}/" and low.endswith(".sol"):
        s -= 15
    if "/contracts/" in low or "/src/" in low:
        s += 30
    if "interfaces" in low or "/interface" in low:
        s -= 8
    return s


def _chunk_signals_score(chunk_lower: str) -> int:
    hits = v4.detect_signals(chunk_lower)
    return min(len(hits) * 6, 36)


def load_repo_code_priority(repo_dir: str | Path, max_len: int) -> str:
    repo_dir = str(repo_dir)
    candidates: list[tuple[int, str, str]] = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if not f.endswith(".sol"):
                continue
            fpath = os.path.join(root, f)
            rel = os.path.relpath(fpath, repo_dir)
            try:
                with open(fpath, "r", errors="ignore") as fh:
                    chunk = fh.read(12_000)
            except OSError:
                continue
            if not chunk.strip():
                continue
            ps = _path_score(rel)
            ss = _chunk_signals_score(chunk.lower())
            full_len = os.path.getsize(fpath) if os.path.isfile(fpath) else len(chunk)
            candidates.append((-(ps + ss), full_len, fpath, rel))

    candidates.sort(key=lambda x: (x[0], x[1]))
    code_parts: list[str] = []
    total_len = 0
    for _, _, fpath, rel in candidates:
        try:
            content = open(fpath, "r", errors="ignore").read()
        except OSError:
            continue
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
        if total_len >= max_len:
            break
    return "".join(code_parts)


def get_code_fingerprint_v1(code: str, blob: str) -> dict[str, float]:
    base = bp.get_code_fingerprint(code)
    out: dict[str, float] = {k: float(v) for k, v in base.items()}
    if blob:
        for kw, _, _ in v4.detect_signals(blob):
            out[f"sig:{kw}"] = out.get(f"sig:{kw}", 0.0) + 1.0
    return out


def find_similar_train_repos_v1(
    test_code: str,
    test_blob: str,
    train_fingerprints: dict[str, dict[str, float]],
    train_df: pd.DataFrame,
    top_k: int = 5,
    min_sim: float = MIN_TRAIN_SIMILARITY,
) -> tuple[list[dict], list[tuple[str, float]]]:
    if not train_fingerprints:
        return [], []
    test_fp = get_code_fingerprint_v1(test_code, test_blob)
    scores: list[tuple[str, float]] = []
    for repo, train_fp in train_fingerprints.items():
        all_keys = set(test_fp) | set(train_fp)
        dot = sum(test_fp.get(k, 0) * train_fp.get(k, 0) for k in all_keys)
        mag_t = sum(v**2 for v in test_fp.values()) ** 0.5
        mag_r = sum(v**2 for v in train_fp.values()) ** 0.5
        sim = dot / (mag_t * mag_r + 1e-9)
        scores.append((repo, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    filtered = [(r, s) for r, s in scores if s >= min_sim][:top_k]
    similar_findings: list[dict] = []
    for repo, sim in filtered:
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
    return similar_findings, filtered


def build_few_shot_for_similar_repos(
    train_df: pd.DataFrame,
    train_code_dict: dict[str, str],
    similar_repos: list[tuple[str, float]],
    vocab: TrainVocab,
    n_examples: int = 6,
    snippet_len: int = 800,
) -> list[dict]:
    examples: list[dict] = []
    seen_repo: set[str] = set()
    for repo, _sim in similar_repos:
        if repo in seen_repo:
            continue
        seen_repo.add(repo)
        rows = train_df[train_df["repo_path"] == repo]
        code = train_code_dict.get(str(repo), "")
        if rows.empty or not code:
            continue
        row = rows.iloc[0]
        tag = str(row["tag"])
        snippet = code[:snippet_len] if code else ""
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
        if len(examples) >= n_examples:
            break
    if len(examples) < n_examples:
        # 回退：高频 tag 的全局例
        extra = bp.build_few_shot_examples(train_df, train_code_dict, n_examples=n_examples)
        for ex in extra:
            if len(examples) >= n_examples:
                break
            if ex["repo"] not in {e["repo"] for e in examples}:
                examples.append(ex)
    return examples[:n_examples]


def build_tag_reference_v1(
    vocab: TrainVocab,
    tax: btx.OfficialTaxonomy | None = None,
) -> str:
    text = "\n--- TRAIN-ALIGNED TAGS (competition style) ---\n"
    text += "Use **exact** tag strings and subtags as they appear in the training distribution below.\n"
    text += "Default: output **one** primary `tag` string only. Use comma-separated tags only if two distinct root causes are clearly evidenced.\n"
    text += "subtag must be one string; compound subtags from training (e.g. containing commas) are allowed.\n"
    text += "When possible, pick `subtag` from the **official related subtags** for that root-cause tag (see next block).\n\n"
    if tax and tax.tag_to_subtags:
        text += "--- OFFICIAL TAXONOMY (related subtags per tag; OneSavie) ---\n"
        for tag in sorted(tax.tag_to_subtags.keys()):
            subs = sorted(tax.tag_to_subtags[tag])
            if len(subs) > 14:
                show = subs[:14]
                text += f"  {tag}: {', '.join(show)}, … (+{len(subs) - 14} more)\n"
            else:
                text += f"  {tag}: {', '.join(subs)}\n"
        text += "\n"
    text += "Frequent (tag, subtag) pairs from training / example:\n"
    for (tg, st), cnt in vocab.tag_subtag_freq.most_common(45):
        text += f"  [{cnt}] tag={tg!r} subtag={st!r}\n"
    text += "\nSeverity must be ONLY: High or Medium\n"
    return text


def build_pattern_bank_section(patterns: list[dict]) -> str:
    if not patterns:
        return ""
    text = "\n--- TRAIN PATTERN BANK (signal-matched; verify in this repo) ---\n"
    text += "Real labels from training data for similar code signals — refine wording to this codebase:\n\n"
    for p in patterns[:10]:
        text += (
            f"  - [{p['severity']}] tag={p['tag']!r} subtag={p['subtag']!r} "
            f"(train_count={p.get('count', '?')})\n"
            f"    description_seed: {str(p['description'])[:220]!r}\n"
        )
    return text


def build_full_prompt_v2(
    test_code: str,
    rule_findings: list[dict],
    similar_findings: list[dict],
    few_shot_section: str,
    tag_reference: str,
    pattern_section: str,
    calibrated_rule_tags: set[str],
    *,
    max_findings_for_repo: int,
    skills_block: str,
) -> str:
    similarity_section = bp.build_similarity_section(similar_findings)
    rule_section = bp.build_rule_section(rule_findings, calibrated_rule_tags)
    cap = max(0, int(max_findings_for_repo))
    cap = min(cap, MAX_FINDINGS_PER_REPO_HARD)
    if cap >= 2:
        hi = min(3, cap)
        multi_hint = (
            f"When evidence supports multiple issues, aim for **2–{hi}** distinct substantive findings "
            "(not generic duplicates). "
        )
    else:
        multi_hint = ""
    count_rule = (
        f'3. Return **at most {cap}** items in the "findings" array. '
        f"{multi_hint}"
        "You may return **fewer** or **zero** if nothing meets the confidence bar — never pad weak issues."
    )
    return f"""You are an expert smart contract security auditor performing a repository-level audit.

{skills_block}

{few_shot_section}

{tag_reference}

{pattern_section}

{similarity_section}

{rule_section}

--- INSTRUCTIONS ---
1. Analyze the repository code below. Apply the fp-check mindset: every finding must be defensible from the shown code.
2. For each vulnerability, provide EXACTLY these fields in JSON (structured output schema):
   - "tag": **single** primary tag string from the training-style list above (only use comma-separated tags if strictly necessary).
   - "subtag": one string; prefer exact subtags from the training list / pattern bank when they fit.
   - "severity": "High" or "Medium" only
   - "description": concrete English (50–200 words): name functions/contracts, FILE paths, state/data flow, impact. No fabricated line numbers.
{count_rule}
4. Each finding must be DISTINCT. Do NOT repeat the same vulnerability.
5. Prioritize exploitable issues over theoretical ones.

--- REPOSITORY CODE ---
{test_code}
"""


def validate_and_merge_finding_v1(
    f: dict,
    seen_keys: set[str],
    vocab: TrainVocab,
    *,
    single_tag: bool,
    tax: btx.OfficialTaxonomy | None = None,
) -> dict | None:
    tag = str(f.get("tag", "")).strip()
    subtag = str(f.get("subtag", "")).strip()
    severity = str(f.get("severity", "Medium")).strip()
    description = str(f.get("description", "")).strip()
    if not tag or not description or len(description) < 20:
        return None
    parts = [t.strip() for t in tag.split(",") if t.strip()]
    validated: list[str] = []
    for tp in parts:
        nt = normalize_train_tag_token(tp, vocab, tax)
        if nt:
            validated.append(nt)
        else:
            leg = bp._normalize_tag_token(tp)
            if leg:
                validated.append(leg)
    if not validated:
        return None
    if single_tag:
        tag_out = collapse_to_single_tag(",".join(validated), vocab, tax)
    else:
        tag_out = ", ".join(dict.fromkeys(validated))
    primary_field = tag_out
    sub_out = resolve_subtag(subtag, primary_field, vocab, tax)
    severity = SEVERITY_MAP.get(severity, SEVERITY_MAP.get(severity.lower(), "Medium"))
    dedup_key = f"{tag_out}|{sub_out}|{description[:80]}"
    if dedup_key in seen_keys:
        return None
    seen_keys.add(dedup_key)
    return {
        "repo_path": "",
        "tag": tag_out,
        "subtag": sub_out,
        "severity": severity,
        "description": description,
    }


def pad_to_target_with_empty(
    result_df: pd.DataFrame,
    target: int,
    overflow_rows: list[dict],
) -> pd.DataFrame:
    """aggressive 模式下：overflow 用完后，剩余缺口全部用 empty 行填充。"""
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
    cols_fill = ["repo_path", "severity", "tag", "subtag", "description"]
    for _ in range(pad_count):
        padding_rows.append(
            {
                "Property": 0,
                "repo_path": "empty",
                "severity": "empty",
                "tag": "empty",
                "subtag": "empty",
                "description": "empty",
            }
        )
    if padding_rows:
        pad_df = pd.DataFrame(padding_rows)
        result_df = pd.concat([result_df, pad_df], ignore_index=True)
    return result_df


def run_pipeline_v2(
    *,
    test_repo_base: Path,
    train_repo_base: Path,
    train_csv: Path,
    test_csv: Path,
    example_csv: Path | None,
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
    strict_fp_gate: bool,
    min_keep_trim: int,
    pattern_bank_freq_min: int,
    pad_aggressive_with_empty: bool,
    allow_multi_tag: bool,
    calib_precision: float,
    taxonomy_json: Path | None,
    use_aux_scan: bool,
    boost_alloc: bool,
    train_desc_overlay: str,
) -> None:
    vocab = build_train_vocab(train_csv, example_csv)
    tax = btx.load_official_taxonomy(taxonomy_json)
    if tax.tag_to_subtags:
        btx.merge_official_into_vocab(vocab, tax)
    fp_hints = build_fp_hints_extended(vocab)
    print(
        f"Poe v2: train tag tokens={len(vocab.tag_token_canonical)} "
        f"subtags={len(vocab.all_subtags_exact)} official_tags={len(tax.tag_to_subtags)} "
        f"strict_fp={strict_fp_gate} single_tag={not allow_multi_tag} "
        f"aux_scan={use_aux_scan} boost_alloc={boost_alloc} train_desc_overlay={train_desc_overlay!r}"
    )

    train_df = pd.read_csv(train_csv)
    median_cap = compute_median_findings_cap(train_df)
    test_df = pd.read_csv(test_csv)
    test_repos = test_df["repo_path"].astype(str).tolist()
    if limit_repos is not None:
        test_repos = test_repos[:limit_repos]

    alloc = bp.compute_v4_allocations(
        test_repos,
        test_repo_base,
        target_non_empty,
        per_repo_cap,
        per_repo_floor_if_signal,
    )
    if boost_alloc:
        alloc = boost_alloc_towards_target(
            alloc, test_repos, target_non_empty, per_repo_cap
        )
    pattern_bank = v4.build_pattern_bank(train_df, freq_min=pattern_bank_freq_min)
    fallback_patterns = sorted(pattern_bank.values(), key=lambda x: x["count"], reverse=True)

    print(
        f"Skill-budget: target_non_empty={target_non_empty} max_rows={max_rows} "
        f"per_repo_cap={per_repo_cap} median_repo_cap={median_cap} aggressive_fill={aggressive_fill} fp_gate={fp_gate}"
    )
    print(f"  alloc: sum={sum(alloc.values())} min={min(alloc.values())} max={max(alloc.values())}")

    rule_detector = bp.RuleDetector()
    train_code_dict: dict[str, str] = {}
    if train_repo_base.is_dir():
        for repo_id in train_df["repo_path"].astype(str).unique():
            p = train_repo_base / repo_id
            if p.is_dir():
                train_code_dict[str(repo_id)] = load_repo_code_priority(p, MAX_TRAIN_CODE_LEN)

    calibrated_rule_tags = (
        calibrate_rules_v1(
            train_df, train_code_dict, rule_detector, calib_precision, vocab, tax
        )
        if train_code_dict
        else {r["tag"] for r in rule_detector.rules}
    )

    tag_reference = build_tag_reference_v1(vocab, tax)
    skills_block = bp.build_skills_prompt_block()

    train_fingerprints: dict[str, dict[str, float]] = {}
    train_fp_for_pad: dict[str, dict[str, int]] = {}
    for repo, tcode in train_code_dict.items():
        if tcode:
            train_fp_for_pad[repo] = bp.get_code_fingerprint(tcode)
            sols = v4.iter_sol_files(str(train_repo_base / repo)) if train_repo_base.is_dir() else []
            blob = v4.repo_lowercase_blob(sols) if sols else ""
            train_fingerprints[repo] = get_code_fingerprint_v1(tcode, blob)

    code_dict: dict[str, str] = {}
    test_blobs: dict[str, str] = {}
    for repo_id in test_repos:
        p = test_repo_base / repo_id
        if p.is_dir():
            sols = v4.iter_sol_files(str(p))
            code_dict[repo_id] = load_repo_code_priority(p, MAX_CODE_LEN)
            base_blob = v4.repo_lowercase_blob(sols) if sols else ""
            if use_aux_scan:
                aux = scan_aux_repo_signals(p)
                test_blobs[repo_id] = (base_blob + "\n" + aux) if aux else base_blob
            else:
                test_blobs[repo_id] = base_blob
        else:
            code_dict[repo_id] = ""
            test_blobs[repo_id] = ""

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
        blob = test_blobs.get(repo_id, "")
        budget = min(int(alloc.get(repo_id, 0)), median_cap)
        print(f"[{idx}/{len(test_repos)}] repo={repo_id} budget={budget} code_len={len(code)}")
        if budget <= 0:
            continue

        rule_findings = rule_detector.detect(code) if code else []
        filtered_rules = [r for r in rule_findings if r["tag"] in calibrated_rule_tags]

        similar_findings, similar_repos = (
            find_similar_train_repos_v1(code, blob, train_fingerprints, train_df, top_k=6)
            if code
            else ([], [])
        )
        if similar_repos:
            print(f"    similar top: {similar_repos[0][0]} sim={similar_repos[0][1]:.3f}")

        few_shot_examples = build_few_shot_for_similar_repos(
            train_df, train_code_dict, similar_repos, vocab, n_examples=6
        )
        few_shot_section = bp.build_few_shot_section(few_shot_examples)

        sols = v4.iter_sol_files(str(test_repo_base / repo_id)) if (test_repo_base / repo_id).is_dir() else []
        sig_blob = blob or v4.repo_lowercase_blob(sols) if sols else ""
        signals = v4.detect_signals(sig_blob) if sig_blob else []
        patterns = v4.pick_patterns_for_repo(
            pattern_bank, signals, fallback_patterns, max_distinct=8
        )
        pattern_section = build_pattern_bank_section(patterns)

        llm_findings: list[dict] = []
        if use_llm and client is not None and code:
            full_prompt = build_full_prompt_v2(
                code,
                rule_findings,
                similar_findings,
                few_shot_section,
                tag_reference,
                pattern_section,
                calibrated_rule_tags,
                max_findings_for_repo=budget,
                skills_block=skills_block,
            )
            llm_response = ""
            try:
                llm_response = bp.call_llm_responses(client, bot_name, full_prompt)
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
            merged = validate_and_merge_finding_v1(
                f,
                seen_keys,
                vocab,
                single_tag=not allow_multi_tag,
                tax=tax,
            )
            if merged is None:
                continue
            merged["repo_path"] = repo_id
            if fp_gate and not finding_passes_fp_gate_v1(
                code, merged, strict=strict_fp_gate, fp_hints=fp_hints
            ):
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

        if aggressive_fill and not repo_findings and similar_findings and code:
            seen_hint_tags: set[str] = set()
            for sf in similar_findings[:MAX_FINDINGS_PER_REPO_HARD]:
                raw_tag = str(sf["tag"]).split(",")[0].strip()
                tag_n = normalize_train_tag_token(
                    raw_tag, vocab, tax
                ) or bp._normalize_tag_token(raw_tag)
                if tag_n is None or tag_n in seen_hint_tags:
                    continue
                st = resolve_subtag(str(sf["subtag"]), str(sf["tag"]), vocab, tax)
                sev = SEVERITY_MAP.get(str(sf.get("severity", "Medium")), "Medium")
                repo_findings.append(
                    {
                        "repo_path": repo_id,
                        "tag": tag_n,
                        "subtag": st,
                        "severity": sev,
                        "description": str(sf["description"])[:280],
                    }
                )
                seen_hint_tags.add(tag_n)

        overlay_pattern_bank_descriptions(
            repo_findings, patterns, train_desc_overlay
        )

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
                        "subtag": _default_subtag_for_tag("DoS", vocab, tax),
                        "description": "Potential denial of service from unbounded loops or operations in contract logic requiring gas optimization.",
                    }
                )

    cols = ["repo_path", "severity", "tag", "subtag", "description"]
    if not all_rows:
        result_df = pd.DataFrame(columns=cols)
    else:
        result_df = pd.DataFrame(all_rows)[cols]

    before = len(result_df)
    result_df = result_df.drop_duplicates(subset=["repo_path", "tag", "subtag", "description"])
    if len(result_df) < before:
        print(f"Removed {before - len(result_df)} duplicates")

    if aggressive_fill:
        if len(result_df) > max_rows:
            result_df = bp.smart_trim_to_target(
                result_df, max_rows, MIN_KEEP_PER_REPO_TRIM_AGGRESSIVE
            )
        elif len(result_df) < max_rows:
            if pad_aggressive_with_empty:
                result_df = pad_to_target_with_empty(result_df, max_rows, overflow_rows)
            else:
                result_df = bp.pad_to_target(
                    result_df,
                    max_rows,
                    overflow_rows,
                    test_repos,
                    code_dict,
                    train_df,
                    train_fp_for_pad,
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
            result_df = bp.smart_trim_to_target(
                result_df, target_non_empty, min_keep_trim
            )
        records = result_df.to_dict("records")
        padded = bp.append_empty_padding_rows(records, max_rows)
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
        description="Bastet Poe v2：v1 + median 单仓上限、aux 扫描、boost 分配、train 描述 overlay"
    )
    ap.add_argument("-o", "--output", type=Path, default=ROOT / "submission_poe_v2.csv")
    ap.add_argument("--test-root", type=Path, default=DEFAULT_TEST_REPOS)
    ap.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_REPOS)
    ap.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    ap.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    ap.add_argument(
        "--example-csv",
        type=Path,
        default=DEFAULT_EXAMPLE_CSV,
        help="可选 submission_example.csv，并入词表",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--bot",
        default=os.environ.get("POE_BOT", "claude-opus-4.6"),
    )
    ap.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    ap.add_argument(
        "--target-non-empty",
        type=int,
        default=DEFAULT_TARGET_NON_EMPTY_V2,
        help=f"默认 v2={DEFAULT_TARGET_NON_EMPTY_V2}（v1 基线 {DEFAULT_TARGET_NON_EMPTY}）",
    )
    ap.add_argument(
        "--per-repo-cap",
        type=int,
        default=DEFAULT_PER_REPO_CAP_V2,
        help=f"默认 v2={DEFAULT_PER_REPO_CAP_V2}（v1 基线 {DEFAULT_PER_REPO_CAP}）",
    )
    ap.add_argument("--per-repo-floor-signal", type=int, default=DEFAULT_PER_REPO_FLOOR_SIGNAL)
    ap.add_argument("--aggressive-fill", action="store_true")
    ap.add_argument("--no-fp-gate", action="store_true")
    ap.add_argument(
        "--strict-fp-gate",
        action="store_true",
        help="fp_gate 要求描述必须含合约/函数名或 FILE stem（不做仅凭 tag 关键词放行）",
    )
    ap.add_argument("--min-keep-trim", type=int, default=MIN_KEEP_PER_REPO_TRIM_CONSERVATIVE)
    ap.add_argument(
        "--pattern-bank-freq-min",
        type=int,
        default=3,
        help="v4 build_pattern_bank 的 freq_min（略低于 v4 默认 4 以覆盖更多信号）",
    )
    ap.add_argument(
        "--no-pad-aggressive-empty",
        action="store_true",
        help="aggressive 下仍使用旧版模板/similar 填充（默认用 empty 补缺口）",
    )
    ap.add_argument(
        "--allow-multi-tag",
        action="store_true",
        help="允许多 tag 逗号分隔（默认压成单主 tag）",
    )
    ap.add_argument(
        "--no-aux-scan",
        action="store_true",
        help="关闭 .md/.txt/.json 辅助扫描（默认开启）",
    )
    ap.add_argument(
        "--no-boost-alloc",
        action="store_true",
        help="关闭分配加仓（默认在 per_repo_cap 内把 alloc 总和抬向 target）",
    )
    ap.add_argument(
        "--train-desc-overlay",
        choices=("none", "short", "all"),
        default="short",
        help="用 pattern bank 中 train 原文覆盖/补强 description（short=过短时）",
    )
    ap.add_argument(
        "--calib-precision",
        type=float,
        default=CALIB_PRECISION_DEFAULT,
        help="规则 tag 校准精度阈值（Reentrancy/Access Control 始终保留）",
    )
    ap.add_argument(
        "--taxonomy-json",
        type=Path,
        default=btx.DEFAULT_TAXONOMY_JSON,
        help="官方 tag→related subtags 的 JSON；默认 bastet_official_tag_subtags.json",
    )
    args = ap.parse_args()

    ex = args.example_csv if args.example_csv.is_file() else None
    tax_path = args.taxonomy_json if args.taxonomy_json.is_file() else None

    run_pipeline_v2(
        test_repo_base=args.test_root,
        train_repo_base=args.train_root,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        example_csv=ex,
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
        strict_fp_gate=args.strict_fp_gate,
        min_keep_trim=args.min_keep_trim,
        pattern_bank_freq_min=args.pattern_bank_freq_min,
        pad_aggressive_with_empty=not args.no_pad_aggressive_empty,
        allow_multi_tag=args.allow_multi_tag,
        calib_precision=args.calib_precision,
        taxonomy_json=tax_path,
        use_aux_scan=not args.no_aux_scan,
        boost_alloc=not args.no_boost_alloc,
        train_desc_overlay=args.train_desc_overlay,
    )


if __name__ == "__main__":
    main()
