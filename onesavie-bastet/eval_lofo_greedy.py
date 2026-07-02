"""
留一法（LOFO）离线评估 + 可选：对任意 CSV 里「出现在 train 里的 repo」做贪心打分。

重要：
- **官方 test submission**（只有 test 的 repo_path）**没有** train 标签，本脚本 **无法** 对其算 LOFO。
- 若 CSV 里含有 **train.csv 里出现过的 repo_path**（例如在 train 上跑的伪提交、或只含 train 子集），
  可用 `--submission_csv` 把这些行与 `train.csv` 真值做贪心匹配，得到粗分（与 KNN 内置 LOFO 同一套 `pair_score`）。

依赖: pandas numpy

用法:
  python eval_lofo_greedy.py --limit-repos 15
  python eval_lofo_greedy.py --min-neighbor-sim 0.12 --k 6
  python eval_lofo_greedy.py --submission_csv my_train_preds.csv
"""

from __future__ import annotations

import argparse
import os
import re

import numpy as np
import pandas as pd

from build_baseline_knn import (
    build_pattern_bank,
    estimate_repo_count,
    merge_knn_and_keyword_patterns,
    neighbor_findings_pool,
    scan_repo_sol_heavy,
    text_to_vector,
    train_repo_pseudo_text,
    knn_train_neighbors,
)


def _word_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z]{3,}", str(a).lower()))
    tb = set(re.findall(r"[a-z]{3,}", str(b).lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _norm_tag(s: str) -> str:
    return " ".join(str(s).lower().split())


def pair_score(pred: dict, gold: dict) -> float:
    s = 0.0
    if str(pred["severity"]) == str(gold["severity"]):
        s += 0.6
    if _norm_tag(str(pred["tag"])) == _norm_tag(str(gold["tag"])):
        s += 1.2
    elif _norm_tag(str(pred["tag"])) in _norm_tag(str(gold["tag"])):
        s += 0.5
    if str(pred["subtag"]).strip().lower() == str(gold["subtag"]).strip().lower():
        s += 1.2
    s += 2.0 * _word_jaccard(str(pred["description"]), str(gold["description"]))
    return s


def greedy_match(preds: list[dict], golds: list[dict]) -> tuple[float, int]:
    """每条 gold 最多配一条 pred：反复取全局最高 pair，阈值以上才计分。"""
    if not golds:
        return 0.0, 0
    unused_g = set(range(len(golds)))
    unused_p = set(range(len(preds)))
    total = 0.0
    matched = 0
    while unused_g and unused_p:
        best_sc = -1.0
        best_i = best_j = None
        for i in unused_p:
            for j in unused_g:
                sc = pair_score(preds[i], golds[j])
                if sc > best_sc:
                    best_sc = sc
                    best_i, best_j = i, j
        if best_i is None or best_sc < 1.5:
            break
        total += best_sc
        matched += 1
        unused_p.remove(best_i)
        unused_g.remove(best_j)
    norm = max(len(golds), 1) * 4.0
    return total / norm, matched


def preds_from_submission_csv(
    path: str, train_repo_set: set[str]
) -> tuple[dict[str, list[dict]], int, int]:
    """
    从提交格式 CSV 读取预测；只保留 repo_path 在 train 集合中的非 empty 行。
    返回 (repo -> [pred dict], skipped_test_rows, skipped_empty_rows)
    """
    df = pd.read_csv(path)
    cols = ["repo_path", "severity", "tag", "subtag", "description"]
    for c in cols:
        if c not in df.columns:
            raise SystemExit(f"CSV 缺少列 {c}，需要提交格式: {cols}")
    n_empty = int((df["repo_path"].astype(str) == "empty").sum())
    df = df[df["repo_path"].astype(str) != "empty"].copy()
    n_before = len(df)
    df = df[df["repo_path"].astype(str).isin(train_repo_set)].copy()
    skipped_test = n_before - len(df)
    by_repo: dict[str, list[dict]] = {}
    for _, row in df.iterrows():
        r = str(row["repo_path"])
        by_repo.setdefault(r, []).append(
            {
                "severity": str(row["severity"]),
                "tag": str(row["tag"]),
                "subtag": str(row["subtag"]),
                "description": str(row["description"]),
            }
        )
    return by_repo, skipped_test, n_empty


def run_score_submission_csv(args: argparse.Namespace) -> None:
    train_df = pd.read_csv(args.train_csv)
    train_repo_set = set(train_df["repo_path"].astype(str).unique())
    by_repo, skipped_test, n_empty = preds_from_submission_csv(
        args.submission_csv, train_repo_set
    )
    if not by_repo:
        print(
            "没有可评分的行：该 CSV 的 repo_path 均不在 train.csv 中（例如纯 test 提交无法做 LOFO）。"
        )
        print(f"已跳过非 train 行数≈{skipped_test}，empty 行数={n_empty}")
        return

    scores: list[float] = []
    matched_ratios: list[float] = []
    for repo, preds in by_repo.items():
        gold_rows = train_df[train_df["repo_path"].astype(str) == repo]
        golds = gold_rows.to_dict("records")
        if not golds:
            continue
        sc, m = greedy_match(preds, golds)
        scores.append(sc)
        matched_ratios.append(m / max(len(golds), 1))

    print(f"Submission: {args.submission_csv}")
    print(f"Train repos scored: {len(scores)} (rows skipped: not-in-train≈{skipped_test}, empty={n_empty})")
    if not scores:
        print("No per-repo gold rows matched.")
        return
    print(f"Mean normalized greedy score: {float(np.mean(scores)):.4f} (std {float(np.std(scores)):.4f})")
    print(f"Mean match ratio: {float(np.mean(matched_ratios)):.4f}")


def run_lofo_knn(args: argparse.Namespace) -> None:
    train_df = pd.read_csv(args.train_csv)
    train_repos_all = train_df["repo_path"].astype(str).unique().tolist()
    if args.limit_repos and args.limit_repos > 0:
        train_repos_all = train_repos_all[: args.limit_repos]

    bank = build_pattern_bank(train_df, freq_min=args.freq_min)
    if not bank:
        raise SystemExit("Empty bank; lower --freq_min")
    fallback = sorted(bank.values(), key=lambda x: x["count"], reverse=True)

    train_texts: dict[str, str] = {}
    for tr in train_df["repo_path"].astype(str).unique():
        tdir = os.path.join(args.train_data_root, tr)
        if os.path.isdir(tdir):
            train_texts[tr] = scan_repo_sol_heavy(tdir)
        else:
            train_texts[tr] = train_repo_pseudo_text(train_df, tr)

    scores: list[float] = []
    matched_ratios: list[float] = []

    for held in train_repos_all:
        others = [r for r in train_df["repo_path"].astype(str).unique().tolist() if r != held]
        if len(others) < 2:
            continue
        x_train = np.stack([text_to_vector(train_texts[r]) for r in others])
        q = text_to_vector(train_texts[held])
        nn_idx, nn_sims = knn_train_neighbors(q, x_train, args.k)
        neighbor_repos: list[str] = []
        for j, s in zip(nn_idx, nn_sims):
            if float(s) < args.min_neighbor_sim:
                continue
            neighbor_repos.append(others[int(j)])
        if args.top_neighbor_only and neighbor_repos:
            neighbor_repos = neighbor_repos[:1]

        knn_pool = neighbor_findings_pool(
            train_df, neighbor_repos, max_rows=args.max_patterns * 6
        )
        text = train_texts[held]
        patterns = merge_knn_and_keyword_patterns(
            knn_pool, text, bank, fallback, max_patterns=args.max_patterns
        )
        n_pred = estimate_repo_count(held, text)
        n_pred = min(n_pred, len(patterns) * 3, 12)
        preds: list[dict] = []
        for i in range(n_pred):
            p = patterns[i % len(patterns)]
            preds.append(
                {
                    "severity": p["severity"],
                    "tag": p["tag"],
                    "subtag": p["subtag"],
                    "description": p["description"],
                }
            )

        gold_rows = train_df[train_df["repo_path"].astype(str) == held]
        golds = gold_rows.to_dict("records")
        sc, m = greedy_match(preds, golds)
        scores.append(sc)
        matched_ratios.append(m / max(len(golds), 1))

    if not scores:
        print("No scores computed.")
        return
    print(f"Repos evaluated: {len(scores)}")
    print(f"Mean normalized greedy score: {float(np.mean(scores)):.4f} (std {float(np.std(scores)):.4f})")
    print(f"Mean match ratio (pred->gold): {float(np.mean(matched_ratios)):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="LOFO (KNN built-in) or score any CSV against train labels for train repo_path rows."
    )
    ap.add_argument("--train_csv", default="train.csv")
    ap.add_argument("--train_data_root", default="data/train/train")
    ap.add_argument("--submission_csv", default="", help="若指定：对该 CSV 中 train 仓的行做贪心打分（非 test-only）")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--min-neighbor-sim", type=float, default=0.0)
    ap.add_argument("--top-neighbor-only", action="store_true")
    ap.add_argument("--freq_min", type=int, default=5)
    ap.add_argument("--max-patterns", type=int, default=12)
    ap.add_argument("--limit-repos", type=int, default=0, help="0=全部 train 仓，否则只评前 N 个（快）")
    args = ap.parse_args()

    if args.submission_csv and str(args.submission_csv).strip():
        run_score_submission_csv(args)
        return

    run_lofo_knn(args)


if __name__ == "__main__":
    main()
