import argparse
from collections import Counter, defaultdict

import pandas as pd


def build_patterns(train_df: pd.DataFrame, top_k: int) -> list[dict]:
    grouped = (
        train_df.groupby(["severity", "tag", "subtag"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    patterns = []
    for _, row in grouped.head(top_k).iterrows():
        sev, tag, subtag = row["severity"], row["tag"], row["subtag"]
        subset = train_df[
            (train_df["severity"] == sev)
            & (train_df["tag"] == tag)
            & (train_df["subtag"] == subtag)
        ]
        desc = subset["description"].astype(str).mode().iloc[0]
        patterns.append(
            {
                "severity": str(sev),
                "tag": str(tag),
                "subtag": str(subtag),
                "description": str(desc),
            }
        )
    return patterns


def allocate_rows(repo_paths: list[str], max_rows: int) -> dict[str, int]:
    base = max_rows // len(repo_paths)
    rem = max_rows % len(repo_paths)
    alloc = {}
    for idx, repo in enumerate(repo_paths):
        alloc[repo] = base + (1 if idx < rem else 0)
    return alloc


def make_submission(
    train_csv: str,
    test_csv: str,
    output_csv: str,
    max_rows: int,
    top_patterns: int,
) -> None:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    repo_paths = test_df["repo_path"].astype(str).tolist()
    patterns = build_patterns(train_df, top_patterns)
    alloc = allocate_rows(repo_paths, max_rows)

    rows = []
    prop = 1
    pattern_idx = defaultdict(int)

    for repo in repo_paths:
        n = alloc[repo]
        for _ in range(n):
            p = patterns[pattern_idx[repo] % len(patterns)]
            pattern_idx[repo] += 1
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

    sub_df = pd.DataFrame(
        rows,
        columns=["Property", "repo_path", "severity", "tag", "subtag", "description"],
    )
    sub_df.to_csv(output_csv, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a submission baseline.")
    parser.add_argument("--train_csv", default="train.csv")
    parser.add_argument("--test_csv", default="test.csv")
    parser.add_argument("--output_csv", default="submission_baseline.csv")
    parser.add_argument("--max_rows", type=int, default=400)
    parser.add_argument("--top_patterns", type=int, default=12)
    args = parser.parse_args()

    make_submission(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        output_csv=args.output_csv,
        max_rows=args.max_rows,
        top_patterns=args.top_patterns,
    )
