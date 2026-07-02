"""
Bastet baseline — 无 API，纯本地 KNN（余弦相似度）邻居迁移 train 标注。

思路：
1. 用固定词表对「仓内文本」做词频向量（与 v3 同源 scan + 扩展 Solidity 信号词），L2 归一化。
2. train 仓：优先读 data/train/train/<repo>；若无目录则用该仓在 train.csv 里的 tag/subtag/description 拼成伪文本。
3. 对每个 test 仓找 K 个最相似 train 仓，从 train.csv 抽取这些邻居仓的 finding（去重 tag+subtag），描述用训练集原文。
4. 每仓行数仍用 v3 的 estimate_repo_count + 缩放到 target_non_empty；不足时用 v3 的 build_repo_patterns + pattern bank 补齐。
5. 总行数 max_rows，其余 empty（与 v3 一致）。

赛方对 tag/subtag 按**逗号拆成标签集合**计分（见 `BASTET_CONTEXT.md` 2.3）：本脚本对 **KNN 池去重**用「集合键」合并仅顺序不同的同一 finding；**不**自动把单标签扩成多标签（多报会吃 FP）。`eval_lofo_greedy.py` 的字符串打分与官方集合分**不一致**，离线对比时注意。

依赖: pip install pandas numpy

用法:
  cd onesavie-bastet
  python build_baseline_knn.py -o submission_baseline_knn.csv
  python build_baseline_knn.py --k 8 --min-neighbor-sim 0.12 --target-non-empty-rows 220 -o submission_knn220.csv
  python build_baseline_knn.py --top-neighbor-only --min-neighbor-sim 0.08   # 只信最近邻，减混仓 FP
  # 规则 + KNN（与 Kaggle 规则-only 思路互补）：
  python build_baseline_knn.py --blend-rules --elevate-rule-desc -o submission_knn_rules.csv
  python build_baseline_knn.py --blend-rules --neighbor-filter-rules --min-neighbor-sim 0.1

去重后若行数 < max_rows，会自动补 empty 并重排 Property（避免不满 400 行）。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# 与 v3 一致
KEYWORD_HINTS: dict[str, tuple[str, str]] = {
    "reentr": ("High", "Reentrancy"),
    "delegatecall": ("High", "Access Control"),
    "ecrecover": ("High", "Input Validation"),
    "oracle": ("High", "Oracle"),
    "chainlink": ("Medium", "Chainlink, Oracle"),
    "uniswap": ("Medium", "Uniswap"),
    "liquidat": ("Medium", "Liquidation"),
    "flashloan": ("High", "Flashloan"),
    "permit": ("Medium", "Input Validation"),
    "transferfrom": ("Medium", "ERC20"),
    "safeapprove": ("Medium", "ERC20"),
    "upgrade": ("High", "Upgradeable"),
    "slippage": ("Medium", "Slippage"),
    "timelock": ("Medium", "Governance"),
}

# 扩展词维度（子串计数，与 v3 风格一致）
EXTRA_TERMS: tuple[str, ...] = (
    "governance",
    "proposal",
    "vote",
    "flash",
    "borrow",
    "collateral",
    "stake",
    "reward",
    "oracle",
    "twap",
    "chainlink",
    "uniswap",
    "curve",
    "aave",
    "compound",
    "proxy",
    "upgrade",
    "initializer",
    "delegatecall",
    "selfdestruct",
    "assembly",
    "unchecked",
    "onlyowner",
    "onlyrole",
    "pausable",
    "reentrancy",
    "nonreentrant",
    "safetransfer",
    "mint",
    "burn",
    "withdraw",
    "deposit",
    "liquidat",
    "auction",
    "signature",
    "ecrecover",
    "permit",
    "nonce",
)

FEATURE_TERMS: tuple[str, ...] = tuple(sorted(set(KEYWORD_HINTS.keys()) | set(EXTRA_TERMS)))


def comma_label_tokens(s: str) -> frozenset[str]:
    """与赛方集合计分一致：逗号拆 tag/subtag，去空白、小写。"""
    return frozenset(p.strip().lower() for p in str(s).split(",") if p.strip())


def pool_dedup_key(severity: str, tag: str, subtag: str) -> tuple[str, frozenset[str], frozenset[str]]:
    """同 severity 下，tag/subtag 集合相同则视为同一 finding（避免重复占预算）。"""
    return (str(severity), comma_label_tokens(tag), comma_label_tokens(subtag))


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"0x[a-f0-9]{20,}", "addr", s)
    s = re.sub(r"\d+", "n", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_pattern_bank(train_df: pd.DataFrame, freq_min: int) -> dict[tuple[str, str], dict]:
    grouped = (
        train_df.groupby(["severity", "tag", "subtag"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    bank: dict[tuple[str, str], dict] = {}
    for _, row in grouped.iterrows():
        if int(row["count"]) < freq_min:
            continue
        sev = str(row["severity"])
        tag = str(row["tag"])
        subtag = str(row["subtag"])
        key = (sev, tag)
        if key in bank:
            continue
        sub = train_df[
            (train_df["severity"].astype(str) == sev)
            & (train_df["tag"].astype(str) == tag)
            & (train_df["subtag"].astype(str) == subtag)
        ]
        descriptions = [
            normalize_text(x) for x in sub["description"].astype(str).tolist() if str(x).strip()
        ]
        if not descriptions:
            continue
        description = Counter(descriptions).most_common(1)[0][0]
        bank[key] = {
            "severity": sev,
            "tag": tag,
            "subtag": subtag,
            "description": description,
            "count": int(row["count"]),
        }
    return bank


def scan_repo_text(repo_dir: str, max_files: int = 120, max_chars: int = 6000) -> str:
    chunks: list[str] = []
    scanned = 0
    for root, _, files in os.walk(repo_dir):
        for fn in files:
            if fn.lower().endswith((".sol", ".md", ".txt", ".json")):
                fp = os.path.join(root, fn)
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        chunks.append(f.read(max_chars).lower())
                    scanned += 1
                    if scanned >= max_files:
                        return "\n".join(chunks)
                except OSError:
                    continue
    return "\n".join(chunks)


def scan_repo_sol_heavy(repo_dir: str, max_files: int = 200, max_chars_per_file: int = 8000) -> str:
    """KNN 用：多扫 .sol，略少扫其它。"""
    chunks: list[str] = []
    scanned = 0
    for root, _, files in os.walk(repo_dir):
        for fn in sorted(files):
            low = fn.lower()
            if not low.endswith(".sol") and not low.endswith((".md", ".txt")):
                continue
            fp = os.path.join(root, fn)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    chunks.append(f.read(max_chars_per_file).lower())
                scanned += 1
                if scanned >= max_files:
                    return "\n".join(chunks)
            except OSError:
                continue
    return "\n".join(chunks)


def train_repo_pseudo_text(train_df: pd.DataFrame, repo: str, max_chars: int = 50_000) -> str:
    """无源码目录时：用 train 行拼伪文本；多标签时把原子 tag/subtag 多写一遍，便于 KNN 向量吃到次要标签。"""
    sub = train_df[train_df["repo_path"].astype(str) == repo]
    parts = []
    for _, r in sub.iterrows():
        tag_s = str(r["tag"])
        sub_s = str(r["subtag"])
        desc = str(r["description"])[:400]
        tag_atoms = [p.strip() for p in tag_s.split(",") if p.strip()]
        sub_atoms = [p.strip() for p in sub_s.split(",") if p.strip()]
        extra = " ".join(tag_atoms + sub_atoms)
        parts.append(f"{tag_s} {sub_s} {extra} {desc}".lower())
    return " ".join(parts)[:max_chars]


def text_to_vector(text: str) -> np.ndarray:
    t = text.lower()
    counts = np.array([t.count(term) for term in FEATURE_TERMS], dtype=np.float64)
    n = np.linalg.norm(counts)
    if n < 1e-12:
        return counts
    return counts / n


def estimate_repo_count(repo: str, repo_text: str) -> int:
    hit_count = 0
    for kw in KEYWORD_HINTS:
        if kw in repo_text:
            hit_count += 1
    if hit_count >= 8:
        base = 8
    elif hit_count >= 5:
        base = 7
    elif hit_count >= 3:
        base = 6
    elif hit_count >= 1:
        base = 5
    else:
        base = 4
    digest = hashlib.md5(repo.encode("utf-8")).hexdigest()
    jitter = int(digest[:2], 16) % 2
    return max(3, min(9, base + jitter))


def build_repo_patterns(
    repo_text: str,
    bank: dict[tuple[str, str], dict],
    fallback: list[dict],
    max_patterns: int,
) -> list[dict]:
    picked: list[dict] = []
    used_tags: Counter[str] = Counter()
    used_subtags: Counter[str] = Counter()
    for kw, key in KEYWORD_HINTS.items():
        if kw in repo_text and key in bank:
            p = bank[key]
            if used_tags[p["tag"]] >= 2 or used_subtags[p["subtag"]] >= 1:
                continue
            picked.append(dict(p))
            used_tags[p["tag"]] += 1
            used_subtags[p["subtag"]] += 1
            if len(picked) >= max_patterns:
                return picked
    for p in fallback:
        if used_tags[p["tag"]] >= 2 or used_subtags[p["subtag"]] >= 1:
            continue
        picked.append(dict(p))
        used_tags[p["tag"]] += 1
        used_subtags[p["subtag"]] += 1
        if len(picked) >= max_patterns:
            break
    return picked[:max_patterns] if picked else [dict(x) for x in fallback[:max_patterns]]


def knn_train_neighbors(
    x_query: np.ndarray, x_train: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """x_* 行已 L2 归一；返回 (indices, similarities) 各长度 k。"""
    sims = x_train @ x_query
    k = min(k, len(sims))
    order = np.argsort(-sims)[:k]
    return order, sims[order]


def neighbor_findings_pool(
    train_df: pd.DataFrame,
    neighbor_repos: list[str],
    max_rows: int,
) -> list[dict]:
    """按邻居顺序收集 train 原文行；按 (severity, tag集合, subtag集合) 去重，保留先出现的 train 原文串。"""
    seen: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    out: list[dict] = []
    for nr in neighbor_repos:
        sub = train_df[train_df["repo_path"].astype(str) == nr]
        for _, row in sub.iterrows():
            sev = str(row["severity"])
            tag = str(row["tag"])
            subtag = str(row["subtag"])
            key = pool_dedup_key(sev, tag, subtag)
            if key in seen:
                continue
            seen.add(key)
            desc = str(row["description"]).strip()
            if not desc:
                continue
            out.append(
                {
                    "severity": sev,
                    "tag": tag,
                    "subtag": subtag,
                    "description": desc,
                }
            )
            if len(out) >= max_rows:
                return out
    return out


def merge_knn_and_keyword_patterns(
    knn_pool: list[dict],
    repo_text: str,
    bank: dict[tuple[str, str], dict],
    fallback: list[dict],
    max_patterns: int,
) -> list[dict]:
    """KNN 池在前，不足则用 v3 关键词 + bank 补齐。去重键与赛方标签集合语义一致。"""
    merged: list[dict] = []
    seen: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    for p in knn_pool:
        key = pool_dedup_key(str(p["severity"]), str(p["tag"]), str(p["subtag"]))
        if key in seen:
            continue
        seen.add(key)
        merged.append(dict(p))
        if len(merged) >= max_patterns:
            return merged
    extra = build_repo_patterns(repo_text, bank, fallback, max_patterns=max_patterns)
    for p in extra:
        key = pool_dedup_key(str(p["severity"]), str(p["tag"]), str(p["subtag"]))
        if key in seen:
            continue
        seen.add(key)
        merged.append(
            {
                "severity": p["severity"],
                "tag": p["tag"],
                "subtag": p["subtag"],
                "description": p["description"],
            }
        )
        if len(merged) >= max_patterns:
            break
    return merged if merged else [dict(x) for x in fallback[:max_patterns]]


def neighbor_primary_tags(train_df: pd.DataFrame, neighbor_repos: list[str]) -> set[str]:
    """邻居仓在 train 里出现过的 tag 片段（逗号拆开、小写）。"""
    s: set[str] = set()
    for nr in neighbor_repos:
        sub = train_df[train_df["repo_path"].astype(str) == nr]
        for _, row in sub.iterrows():
            for part in str(row["tag"]).split(","):
                t = part.strip().lower()
                if t:
                    s.add(t)
    return s


def rule_tag_supported_by_neighbors(rule_tag: str, neighbor_tags: set[str]) -> bool:
    for part in str(rule_tag).split(","):
        if part.strip().lower() in neighbor_tags:
            return True
    return False


def elevate_rule_descriptions(rules: list[dict], knn_pool: list[dict]) -> list[dict]:
    """
    用邻居 train 原文替换规则 description：
    - 先尝试 (tag集合, subtag集合) 与某条 KNN **完全一致**；
    - 否则若规则标签集合为某条 KNN 的**子集**，选「tag+subtag 原子数最少」的 KNN（尽量减小多报 FP）替换描述。
    """
    knn_entries: list[
        tuple[frozenset[str], frozenset[str], str, int]
    ] = []  # tag_t, sub_t, desc, tie_size
    for p in knn_pool:
        tt = comma_label_tokens(p["tag"])
        st = comma_label_tokens(p.get("subtag", ""))
        knn_entries.append((tt, st, str(p["description"]), len(tt) + len(st)))
    out: list[dict] = []
    for r in rules:
        rr = dict(r)
        rt = comma_label_tokens(r["tag"])
        st = comma_label_tokens(r.get("subtag", ""))
        best_desc: str | None = None
        best_tie: int | None = None
        # 1) 精确集合匹配
        for tt, su, desc, tie in knn_entries:
            if rt == tt and st == su:
                best_desc = desc
                best_tie = tie
                break
        # 2) 子集匹配：规则 ⊆ KNN，优先更「窄」的 KNN 行
        if best_desc is None:
            for tt, su, desc, tie in knn_entries:
                if tt and rt <= tt and st <= su:
                    if best_desc is None or tie < (best_tie or 999):
                        best_desc = desc
                        best_tie = tie
        if best_desc is not None:
            rr["description"] = best_desc
        out.append(rr)
    return out


def combine_rules_and_knn_pool(rule_dicts: list[dict], knn_pool: list[dict]) -> list[dict]:
    """规则在前；与 KNN 去重，键为 (severity, tag集合, subtag集合)。"""
    seen: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    combined: list[dict] = []
    for p in rule_dicts:
        k = pool_dedup_key(str(p["severity"]), str(p["tag"]), str(p["subtag"]))
        if k in seen:
            continue
        seen.add(k)
        combined.append(dict(p))
    for p in knn_pool:
        k = pool_dedup_key(str(p["severity"]), str(p["tag"]), str(p["subtag"]))
        if k in seen:
            continue
        seen.add(k)
        combined.append(dict(p))
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description="KNN baseline (no API), v3-style budget + empty padding.")
    ap.add_argument("--train_csv", default="train.csv")
    ap.add_argument("--test_csv", default="test.csv")
    ap.add_argument("--data_root", default="data/test/test", help="test 源码根目录")
    ap.add_argument("--train_data_root", default="data/train/train", help="train 源码根目录")
    ap.add_argument("--output_csv", "-o", default="submission_baseline_knn.csv")
    ap.add_argument("--max_rows", type=int, default=400)
    ap.add_argument("--target-non-empty-rows", type=int, default=300)
    ap.add_argument("--freq_min", type=int, default=5)
    ap.add_argument("--k", type=int, default=5, help="KNN 邻居数（train 仓）")
    ap.add_argument("--max-patterns", type=int, default=12, help="每仓候选 pattern 上限")
    ap.add_argument(
        "--min-neighbor-sim",
        type=float,
        default=0.0,
        help="余弦相似度阈值；低于此的邻居不参与 KNN 池（减混仓）。可试 0.08~0.2",
    )
    ap.add_argument(
        "--top-neighbor-only",
        action="store_true",
        help="仅用相似度最高的第一个合格邻居的 finding（最保守）",
    )
    ap.add_argument(
        "--blend-rules",
        action="store_true",
        help="合并 build_baseline_poe 中的 RuleDetector + train 上校准后的规则命中（无 API）",
    )
    ap.add_argument(
        "--neighbor-filter-rules",
        action="store_true",
        help="仅保留「主 tag 在 KNN 邻居 train 标签里出现过的」规则命中（减远仓 FP）",
    )
    ap.add_argument(
        "--elevate-rule-desc",
        action="store_true",
        help="规则 description 用邻居 train 替换：tag/subtag 集合精确一致，或规则集合为某条 KNN 的子集时取最窄 KNN 描述",
    )
    args = ap.parse_args()

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    repo_paths = test_df["repo_path"].astype(str).tolist()

    bank = build_pattern_bank(train_df, freq_min=args.freq_min)
    if not bank:
        raise SystemExit("Pattern bank empty; lower --freq_min")
    fallback = sorted(bank.values(), key=lambda x: x["count"], reverse=True)

    train_repos = train_df["repo_path"].astype(str).unique().tolist()
    train_texts: dict[str, str] = {}
    for tr in train_repos:
        tdir = os.path.join(args.train_data_root, tr)
        if os.path.isdir(tdir):
            train_texts[tr] = scan_repo_sol_heavy(tdir)
        else:
            train_texts[tr] = train_repo_pseudo_text(train_df, tr)

    x_train = np.stack([text_to_vector(train_texts[r]) for r in train_repos])

    rule_detector = None
    calibrated_rule_tags: set[str] | None = None
    if args.blend_rules:
        try:
            from build_baseline_poe import RuleDetector, calibrate_rules

            rule_detector = RuleDetector()
            train_for_cal = {str(r): train_texts[r] for r in train_repos}
            calibrated_rule_tags = calibrate_rules(train_df, train_for_cal, rule_detector)
            print(
                f"blend-rules: RuleDetector + {len(calibrated_rule_tags)} calibrated tags "
                f"(from build_baseline_poe)"
            )
        except ImportError as e:
            raise SystemExit(
                f"--blend-rules 需要同目录下的 build_baseline_poe.py: {e}"
            ) from e

    repo_texts: dict[str, str] = {}
    repo_counts: dict[str, int] = {}
    x_test_list: list[np.ndarray] = []
    for repo in repo_paths:
        rdir = os.path.join(args.data_root, repo)
        if os.path.isdir(rdir):
            text = scan_repo_sol_heavy(rdir)
        else:
            text = ""
        repo_texts[repo] = text
        repo_counts[repo] = estimate_repo_count(repo, text)
        x_test_list.append(text_to_vector(text))
    x_test = np.stack(x_test_list)

    raw_total = sum(repo_counts.values())
    scale = args.target_non_empty_rows / raw_total if raw_total > 0 else 1.0
    scaled = {r: max(2, int(round(repo_counts[r] * scale))) for r in repo_paths}
    repos_order = sorted(repo_paths, key=lambda r: scaled[r], reverse=True)
    current = sum(scaled.values())
    idx = 0
    while current > args.target_non_empty_rows and repos_order:
        r = repos_order[idx % len(repos_order)]
        if scaled[r] > 2:
            scaled[r] -= 1
            current -= 1
        idx += 1
        if idx > 5000:
            break
    idx = 0
    while current < args.target_non_empty_rows and repos_order:
        r = repos_order[idx % len(repos_order)]
        if scaled[r] < 12:
            scaled[r] += 1
            current += 1
        idx += 1
        if idx > 5000:
            break

    rows: list[dict] = []
    prop = 1
    local_idx: defaultdict[str, int] = defaultdict(int)

    for ti, repo in enumerate(repo_paths):
        q = x_test[ti]
        nn_idx, nn_sims = knn_train_neighbors(q, x_train, args.k)
        neighbor_repos: list[str] = []
        for j, s in zip(nn_idx, nn_sims):
            if float(s) < args.min_neighbor_sim:
                continue
            neighbor_repos.append(train_repos[int(j)])
        if args.top_neighbor_only and neighbor_repos:
            neighbor_repos = neighbor_repos[:1]
        knn_pool = neighbor_findings_pool(
            train_df, neighbor_repos, max_rows=args.max_patterns * 4
        )
        pool_for_merge: list[dict] = knn_pool
        if args.blend_rules and rule_detector is not None and calibrated_rule_tags is not None:
            raw_rf = rule_detector.detect(repo_texts[repo])
            filt_rf = [r for r in raw_rf if r["tag"] in calibrated_rule_tags]
            ntags = neighbor_primary_tags(train_df, neighbor_repos)
            if args.neighbor_filter_rules and neighbor_repos and ntags:
                filt_rf = [r for r in filt_rf if rule_tag_supported_by_neighbors(r["tag"], ntags)]
            if args.elevate_rule_desc and knn_pool:
                filt_rf = elevate_rule_descriptions(filt_rf, knn_pool)
            rule_as_rows = [
                {
                    "severity": str(r["severity"]),
                    "tag": str(r["tag"]),
                    "subtag": str(r["subtag"]),
                    "description": str(r["description"]),
                }
                for r in filt_rf
            ]
            pool_for_merge = combine_rules_and_knn_pool(rule_as_rows, knn_pool)

        patterns = merge_knn_and_keyword_patterns(
            pool_for_merge,
            repo_texts[repo],
            bank,
            fallback,
            max_patterns=args.max_patterns,
        )
        n = scaled[repo]
        for _ in range(n):
            p = patterns[local_idx[repo] % len(patterns)]
            local_idx[repo] += 1
            rows.append(
                {
                    "Property": prop,
                    "repo_path": repo,
                    "severity": p["severity"],
                    "tag": p["tag"],
                    "subtag": p["subtag"],
                    "description": p["description"],
                }
            )
            prop += 1

    while len(rows) < args.max_rows:
        rows.append(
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

    out_df = pd.DataFrame(
        rows[: args.max_rows],
        columns=["Property", "repo_path", "severity", "tag", "subtag", "description"],
    )
    out_df = out_df.drop_duplicates(
        subset=["repo_path", "severity", "tag", "subtag", "description"]
    )
    # 去重后仍保证恰好 max_rows 行 + Property 连续
    sub = out_df[out_df["repo_path"] != "empty"].copy()
    sub = sub.drop(columns=["Property"], errors="ignore")
    rebuilt: list[dict] = []
    for i, (_, row) in enumerate(sub.iterrows(), 1):
        rebuilt.append(
            {
                "Property": i,
                "repo_path": row["repo_path"],
                "severity": row["severity"],
                "tag": row["tag"],
                "subtag": row["subtag"],
                "description": row["description"],
            }
        )
    prop = len(rebuilt) + 1
    while len(rebuilt) < args.max_rows:
        rebuilt.append(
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
    out_df = pd.DataFrame(
        rebuilt,
        columns=["Property", "repo_path", "severity", "tag", "subtag", "description"],
    )
    out_df.to_csv(args.output_csv, index=False)
    nn = (out_df["repo_path"] != "empty").sum()
    print(
        f"Wrote {args.output_csv} rows={len(out_df)} non_empty={int(nn)} "
        f"k={args.k} min_sim={args.min_neighbor_sim} top1={args.top_neighbor_only} "
        f"blend_rules={args.blend_rules} neighbor_filter_rules={args.neighbor_filter_rules} "
        f"elevate_rule_desc={args.elevate_rule_desc}"
    )


if __name__ == "__main__":
    main()
