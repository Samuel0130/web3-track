import argparse
import os
from collections import defaultdict

import pandas as pd


KEYWORD_TO_PATTERN = {
    "reentrancy": ("High", "Reentrancy"),
    "delegatecall": ("High", "Access Control"),
    "ecrecover": ("High", "Input Validation"),
    "oracle": ("High", "Oracle"),
    "chainlink": ("Medium", "Chainlink, Oracle"),
    "uniswap": ("Medium", "Uniswap"),
    "liquidation": ("Medium", "Liquidation"),
    "flashloan": ("High", "Flashloan"),
    "permit": ("Medium", "Replay Attack"),
    "transferfrom": ("Medium", "ERC20"),
    "safeapprove": ("Medium", "ERC20"),
    "upgrade": ("High", "Upgradeable"),
}


def build_pattern_bank(train_df: pd.DataFrame) -> dict[tuple[str, str], dict]:
    bank = {}
    grouped = (
        train_df.groupby(["severity", "tag", "subtag"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    for _, row in grouped.iterrows():
        sev, tag, subtag = str(row["severity"]), str(row["tag"]), str(row["subtag"])
        key = (sev, tag)
        if key in bank:
            continue
        subset = train_df[
            (train_df["severity"].astype(str) == sev)
            & (train_df["tag"].astype(str) == tag)
            & (train_df["subtag"].astype(str) == subtag)
        ]
        desc = subset["description"].astype(str).mode().iloc[0]
        bank[key] = {"severity": sev, "tag": tag, "subtag": subtag, "description": desc}
    return bank


def scan_repo_text(repo_dir: str, max_files: int = 80) -> str:
    chunks = []
    scanned = 0
    for root, _, files in os.walk(repo_dir):
        for fn in files:
            if not fn.lower().endswith((".sol", ".md", ".txt", ".json")):
                continue
            fp = os.path.join(root, fn)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    chunks.append(f.read(4000).lower())
                scanned += 1
                if scanned >= max_files:
                    return "\n".join(chunks)
            except Exception:
                continue
    return "\n".join(chunks)


def select_patterns_for_repo(repo_text: str, bank: dict[tuple[str, str], dict], top_n: int = 8) -> list[dict]:
    picked = []
    for kw, (sev, tag) in KEYWORD_TO_PATTERN.items():
        if kw in repo_text and (sev, tag) in bank:
            picked.append(bank[(sev, tag)])
    if not picked:
        fallback_keys = list(bank.keys())[:top_n]
        return [bank[k] for k in fallback_keys]
    if len(picked) < top_n:
        for k in bank:
            if bank[k] not in picked:
                picked.append(bank[k])
            if len(picked) >= top_n:
                break
    return picked[:top_n]


def main(train_csv: str, test_csv: str, data_root: str, output_csv: str, max_rows: int) -> None:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    bank = build_pattern_bank(train_df)

    repo_paths = test_df["repo_path"].astype(str).tolist()
    per_repo = max_rows // len(repo_paths)
    rem = max_rows % len(repo_paths)

    rows = []
    prop = 1
    idx_tracker = defaultdict(int)

    for i, repo in enumerate(repo_paths):
        repo_dir = os.path.join(data_root, repo)
        repo_text = scan_repo_text(repo_dir) if os.path.exists(repo_dir) else ""
        patterns = select_patterns_for_repo(repo_text, bank, top_n=10)
        n = per_repo + (1 if i < rem else 0)
        for _ in range(n):
            p = patterns[idx_tracker[repo] % len(patterns)]
            idx_tracker[repo] += 1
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

    out_df = pd.DataFrame(rows, columns=["Property", "repo_path", "severity", "tag", "subtag", "description"])
    out_df.to_csv(output_csv, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default="train.csv")
    parser.add_argument("--test_csv", default="test.csv")
    parser.add_argument("--data_root", default="data/test/test")
    parser.add_argument("--output_csv", default="submission_baseline_v2.csv")
    parser.add_argument("--max_rows", type=int, default=400)
    args = parser.parse_args()
    main(args.train_csv, args.test_csv, args.data_root, args.output_csv, args.max_rows)
