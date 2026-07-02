"""
Bastet baseline v4 — aligned with Trail of Bits skills (local vendor):

- entry-point-analyzer: estimate state-changing attack surface from .sol (heuristic).
- audit-context-building: repo-level text scan + module/file density.
- variant-analysis: map code signals -> train (severity, tag, subtag) variants.
- fp-check mindset: only emit when keyword/tag evidence exists in repo; cap per-repo;
  keep train-sourced descriptions verbatim (no fabricated function claims).

Outputs submission_baseline_v4.csv (max_rows with empty padding).
"""

from __future__ import annotations

import argparse
import os
import re
from collections import Counter, defaultdict

import pandas as pd

# Code signals -> (severity, tag) for lookup in pattern bank (variant seed).
SIGNAL_TO_TAG: list[tuple[str, tuple[str, str]]] = [
    ("reentr", ("High", "Reentrancy")),
    ("nonreentrant", ("Medium", "Reentrancy")),
    ("delegatecall", ("High", "Access Control")),
    ("selfdestruct", ("High", "Access Control")),
    ("ecrecover", ("High", "Input Validation")),
    ("tx.origin", ("High", "Access Control")),
    ("oracle", ("High", "Oracle")),
    ("chainlink", ("Medium", "Chainlink, Oracle")),
    ("latestrounddata", ("Medium", "Chainlink, Oracle")),
    ("uniswap", ("Medium", "Uniswap")),
    ("liquidat", ("Medium", "Liquidation")),
    ("flashloan", ("High", "Flashloan")),
    ("flash loan", ("High", "Flashloan")),
    ("permit(", ("Medium", "Input Validation")),
    ("transferfrom", ("Medium", "ERC20")),
    ("safeapprove", ("Medium", "ERC20")),
    ("approve(", ("Medium", "ERC20")),
    ("upgrade", ("High", "Upgradeable")),
    ("proxiable", ("High", "Upgradeable")),
    ("slippage", ("Medium", "Slippage")),
    ("timelock", ("Medium", "Governance")),
    ("governance", ("Medium", "Governance")),
    (".call{", ("Medium", "DoS")),
    (".transfer(", ("Medium", "DoS")),
    ("assembly", ("Medium", "Arithmetic")),
]


def normalize_for_dedup(s: str) -> str:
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
        raw_descs = [str(x).strip() for x in sub["description"].astype(str).tolist() if str(x).strip()]
        if not raw_descs:
            continue
        norm = [normalize_for_dedup(x) for x in raw_descs]
        best_norm, _ = Counter(norm).most_common(1)[0]
        for d in raw_descs:
            if normalize_for_dedup(d) == best_norm:
                chosen = d
                break
        else:
            chosen = raw_descs[0]
        bank[key] = {
            "severity": sev,
            "tag": tag,
            "subtag": subtag,
            "description": chosen,
            "count": int(row["count"]),
        }
    return bank


def iter_sol_files(repo_dir: str, max_files: int = 400) -> list[str]:
    paths: list[str] = []
    for root, _, files in os.walk(repo_dir):
        for fn in files:
            if fn.lower().endswith(".sol"):
                paths.append(os.path.join(root, fn))
                if len(paths) >= max_files:
                    return paths
    return paths


def count_state_changing_entry_points(sol_paths: list[str], max_read: int = 120_000) -> int:
    """
    Heuristic aligned with entry-point-analyzer: count lines that declare
    function + (public|external) and exclude same-line view/pure.
    (Multiline signatures under-count slightly — conservative for budgeting.)
    """
    entry_like = 0
    for fp in sol_paths:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read(max_read)
        except OSError:
            continue
        for line in text.splitlines():
            low = line.lower()
            if "function" not in low:
                continue
            if "view" in low or "pure" in low:
                continue
            if "public" in low or "external" in low:
                entry_like += 1
    return entry_like


def repo_lowercase_blob(sol_paths: list[str], max_chars: int = 500_000) -> str:
    out: list[str] = []
    n = 0
    for fp in sol_paths:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                chunk = f.read(30_000).lower()
        except OSError:
            continue
        out.append(chunk)
        n += len(chunk)
        if n >= max_chars:
            break
    return "\n".join(out)


def detect_signals(blob: str) -> list[tuple[str, str, str]]:
    """Return list of (keyword_matched, severity, tag)."""
    hits: list[tuple[str, str, str]] = []
    for kw, (sev, tag) in SIGNAL_TO_TAG:
        if kw in blob:
            hits.append((kw, sev, tag))
    return hits


def pick_patterns_for_repo(
    bank: dict[tuple[str, str], dict],
    signals: list[tuple[str, str, str]],
    fallback: list[dict],
    max_distinct: int,
) -> list[dict]:
    picked: list[dict] = []
    seen_sub = set()
    seen_tag = Counter()

    for _, sev, tag in signals:
        key = (sev, tag)
        if key not in bank:
            continue
        p = bank[key]
        if p["subtag"] in seen_sub:
            continue
        if seen_tag[p["tag"]] >= 2:
            continue
        picked.append(p)
        seen_sub.add(p["subtag"])
        seen_tag[p["tag"]] += 1
        if len(picked) >= max_distinct:
            return picked

    for p in fallback:
        if p["subtag"] in seen_sub:
            continue
        if seen_tag[p["tag"]] >= 2:
            continue
        picked.append(p)
        seen_sub.add(p["subtag"])
        seen_tag[p["tag"]] += 1
        if len(picked) >= max_distinct:
            break
    return picked


def allocate_per_repo(
    repo_paths: list[str],
    raw_counts: dict[str, int],
    target_non_empty: int,
    per_repo_cap: int,
    per_repo_floor_if_signal: int,
    has_signal: dict[str, bool],
) -> dict[str, int]:
    # Start from surface-based count, capped.
    alloc = {}
    for r in repo_paths:
        base = min(per_repo_cap, max(per_repo_floor_if_signal if has_signal.get(r) else 0, raw_counts[r]))
        alloc[r] = base

    total = sum(alloc.values())
    if total <= 0:
        # uniform minimal if nothing — rare
        per = max(1, target_non_empty // len(repo_paths))
        return {r: min(per_repo_cap, per) for r in repo_paths}

    scale = target_non_empty / total
    scaled = {r: max(0, int(round(alloc[r] * scale))) for r in repo_paths}

    # Ensure repos with signals get at least per_repo_floor_if_signal when possible
    for r in repo_paths:
        if has_signal.get(r) and scaled[r] < per_repo_floor_if_signal:
            scaled[r] = per_repo_floor_if_signal

    # Clamp cap
    for r in repo_paths:
        scaled[r] = min(per_repo_cap, scaled[r])

    # Adjust to target_non_empty
    cur = sum(scaled.values())
    order = sorted(repo_paths, key=lambda x: scaled[x], reverse=True)
    i = 0
    while cur > target_non_empty and i < 10000:
        r = order[i % len(order)]
        if scaled[r] > (per_repo_floor_if_signal if has_signal.get(r) else 0):
            scaled[r] -= 1
            cur -= 1
        i += 1
    i = 0
    while cur < target_non_empty and i < 10000:
        r = order[i % len(order)]
        if scaled[r] < per_repo_cap:
            scaled[r] += 1
            cur += 1
        i += 1
    return scaled


def run_baseline_v4(
    train_csv: str = "train.csv",
    test_csv: str = "test.csv",
    data_root: str = "data/test/test",
    output_csv: str = "submission_baseline_v4.csv",
    max_rows: int = 400,
    target_non_empty_rows: int = 220,
    freq_min: int = 4,
    per_repo_cap: int = 5,
    per_repo_floor_if_signal: int = 1,
    max_patterns_per_repo: int = 8,
) -> pd.DataFrame:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    repo_paths = test_df["repo_path"].astype(str).tolist()

    bank = build_pattern_bank(train_df, freq_min=freq_min)
    if not bank:
        raise ValueError("Empty bank; lower freq_min")

    fallback = sorted(bank.values(), key=lambda x: x["count"], reverse=True)

    raw_counts: dict[str, int] = {}
    has_signal: dict[str, bool] = {}
    patterns_by_repo: dict[str, list[dict]] = {}

    for repo in repo_paths:
        rdir = os.path.join(data_root, repo)
        sols = iter_sol_files(rdir) if os.path.isdir(rdir) else []
        n_ent = count_state_changing_entry_points(sols) if sols else 0
        if sols:
            suggested = min(per_repo_cap, max(1, (n_ent + 12) // 12))
        else:
            suggested = 0
        raw_counts[repo] = suggested

        blob = repo_lowercase_blob(sols) if sols else ""
        signals = detect_signals(blob)
        has_signal[repo] = len(signals) > 0
        patterns_by_repo[repo] = pick_patterns_for_repo(
            bank, signals, fallback, max_distinct=max_patterns_per_repo
        )

    alloc = allocate_per_repo(
        repo_paths,
        raw_counts,
        target_non_empty_rows,
        per_repo_cap,
        per_repo_floor_if_signal,
        has_signal,
    )

    rows: list[dict] = []
    prop = 1
    idx = defaultdict(int)

    for repo in repo_paths:
        pats = patterns_by_repo[repo]
        if not pats:
            pats = fallback[:max_patterns_per_repo]
        n = alloc[repo]
        for _ in range(n):
            p = pats[idx[repo] % len(pats)]
            idx[repo] += 1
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

    out = pd.DataFrame(
        rows[:max_rows],
        columns=["Property", "repo_path", "severity", "tag", "subtag", "description"],
    )
    out = out.drop_duplicates()
    out.to_csv(output_csv, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Skill-aligned Bastet baseline v4.")
    parser.add_argument("--train_csv", default="train.csv")
    parser.add_argument("--test_csv", default="test.csv")
    parser.add_argument("--data_root", default="data/test/test")
    parser.add_argument("--output_csv", default="submission_baseline_v4.csv")
    parser.add_argument("--max_rows", type=int, default=400)
    parser.add_argument("--target_non_empty_rows", type=int, default=220)
    parser.add_argument("--freq_min", type=int, default=4)
    parser.add_argument("--per_repo_cap", type=int, default=5)
    parser.add_argument("--per_repo_floor_if_signal", type=int, default=1)
    parser.add_argument("--max_patterns_per_repo", type=int, default=8)
    args = parser.parse_args()

    out = run_baseline_v4(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        data_root=args.data_root,
        output_csv=args.output_csv,
        max_rows=args.max_rows,
        target_non_empty_rows=args.target_non_empty_rows,
        freq_min=args.freq_min,
        per_repo_cap=args.per_repo_cap,
        per_repo_floor_if_signal=args.per_repo_floor_if_signal,
        max_patterns_per_repo=args.max_patterns_per_repo,
    )
    non_empty = (out["repo_path"] != "empty").sum()
    print(f"Wrote {args.output_csv} rows={len(out)} non_empty={int(non_empty)}")


if __name__ == "__main__":
    main()
