import argparse
import hashlib
import os
import re
from collections import Counter, defaultdict

import pandas as pd


KEYWORD_HINTS = {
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

    bank = {}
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
        descriptions = [normalize_text(x) for x in sub["description"].astype(str).tolist() if str(x).strip()]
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
    chunks = []
    scanned = 0
    for root, _, files in os.walk(repo_dir):
        for fn in files:
            if not fn.lower().endswith((".sol", ".md", ".txt", ".json")):
                continue
            fp = os.path.join(root, fn)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    chunks.append(f.read(max_chars).lower())
                scanned += 1
                if scanned >= max_files:
                    return "\n".join(chunks)
            except Exception:
                continue
    return "\n".join(chunks)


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

    # Stable hash jitter to avoid all repos having same count.
    digest = hashlib.md5(repo.encode("utf-8")).hexdigest()
    jitter = int(digest[:2], 16) % 2
    return max(3, min(9, base + jitter))


def build_repo_patterns(
    repo_text: str,
    bank: dict[tuple[str, str], dict],
    fallback: list[dict],
    max_patterns: int,
) -> list[dict]:
    picked = []
    used_tags = Counter()
    used_subtags = Counter()

    # 1) Keyword hints first.
    for kw, key in KEYWORD_HINTS.items():
        if kw in repo_text and key in bank:
            p = bank[key]
            if used_tags[p["tag"]] >= 2 or used_subtags[p["subtag"]] >= 1:
                continue
            picked.append(p)
            used_tags[p["tag"]] += 1
            used_subtags[p["subtag"]] += 1
            if len(picked) >= max_patterns:
                return picked

    # 2) Fill by high-frequency global patterns with diversity caps.
    for p in fallback:
        if used_tags[p["tag"]] >= 2 or used_subtags[p["subtag"]] >= 1:
            continue
        picked.append(p)
        used_tags[p["tag"]] += 1
        used_subtags[p["subtag"]] += 1
        if len(picked) >= max_patterns:
            break

    return picked[:max_patterns] if picked else fallback[:max_patterns]


def main(
    train_csv: str,
    test_csv: str,
    data_root: str,
    output_csv: str,
    max_rows: int,
    target_non_empty_rows: int,
    freq_min: int,
) -> None:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    repo_paths = test_df["repo_path"].astype(str).tolist()

    bank = build_pattern_bank(train_df, freq_min=freq_min)
    if not bank:
        raise ValueError("Pattern bank is empty. Lower --freq_min.")

    fallback = sorted(bank.values(), key=lambda x: x["count"], reverse=True)

    repo_texts = {}
    repo_counts = {}
    for repo in repo_paths:
        repo_dir = os.path.join(data_root, repo)
        text = scan_repo_text(repo_dir) if os.path.exists(repo_dir) else ""
        repo_texts[repo] = text
        repo_counts[repo] = estimate_repo_count(repo, text)

    # Scale counts to target non-empty row budget.
    raw_total = sum(repo_counts.values())
    scale = target_non_empty_rows / raw_total if raw_total > 0 else 1.0
    scaled = {r: max(2, int(round(c * scale))) for r, c in repo_counts.items()}

    # Small correction to hit target exactly.
    repos_order = sorted(repo_paths, key=lambda r: scaled[r], reverse=True)
    current = sum(scaled.values())
    idx = 0
    while current > target_non_empty_rows and repos_order:
        r = repos_order[idx % len(repos_order)]
        if scaled[r] > 2:
            scaled[r] -= 1
            current -= 1
        idx += 1
        if idx > 5000:
            break
    idx = 0
    while current < target_non_empty_rows and repos_order:
        r = repos_order[idx % len(repos_order)]
        if scaled[r] < 12:
            scaled[r] += 1
            current += 1
        idx += 1
        if idx > 5000:
            break

    rows = []
    prop = 1
    local_idx = defaultdict(int)

    for repo in repo_paths:
        patterns = build_repo_patterns(
            repo_text=repo_texts[repo],
            bank=bank,
            fallback=fallback,
            max_patterns=12,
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

    # Fill to fixed max_rows using explicit empty rows.
    while len(rows) < max_rows:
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
        rows[:max_rows],
        columns=["Property", "repo_path", "severity", "tag", "subtag", "description"],
    )
    out_df = out_df.drop_duplicates()
    out_df.to_csv(output_csv, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Penalty-aware baseline v3.")
    parser.add_argument("--train_csv", default="train.csv")
    parser.add_argument("--test_csv", default="test.csv")
    parser.add_argument("--data_root", default="data/test/test")
    parser.add_argument("--output_csv", default="submission_baseline_v3.csv")
    parser.add_argument("--max_rows", type=int, default=400)
    parser.add_argument("--target_non_empty_rows", type=int, default=300)
    parser.add_argument("--freq_min", type=int, default=5)
    args = parser.parse_args()
    main(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        data_root=args.data_root,
        output_csv=args.output_csv,
        max_rows=args.max_rows,
        target_non_empty_rows=args.target_non_empty_rows,
        freq_min=args.freq_min,
    )
