"""
对 test.csv 中全部仓库（当前为 53 个）跑一遍与 v4 相同的 skill 对齐流水线，
输出固定文件名 submission_baseline_cursor.csv。

说明：这是可脚本化的「Cursor 工作流对齐」启发式批量结果；不是 53 次对话 LLM 手审。
若需真 LLM 逐仓，请用 gen_audit_handoff.py + 对话，或 llm_audit_optional.py（需 API）。
"""

from __future__ import annotations

import argparse

import pandas as pd

from build_baseline_v4 import run_baseline_v4


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", default="train.csv")
    p.add_argument("--test_csv", default="test.csv")
    p.add_argument("--data_root", default="data/test/test")
    p.add_argument("--output_csv", default="submission_baseline_cursor.csv")
    p.add_argument("--max_rows", type=int, default=400)
    p.add_argument("--target_non_empty_rows", type=int, default=220)
    p.add_argument("--freq_min", type=int, default=4)
    p.add_argument("--per_repo_cap", type=int, default=5)
    p.add_argument("--per_repo_floor_if_signal", type=int, default=1)
    p.add_argument("--max_patterns_per_repo", type=int, default=8)
    args = p.parse_args()

    n_test = len(pd.read_csv(args.test_csv))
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
    repos = (out["repo_path"] != "empty").sum()
    print(
        f"Wrote {args.output_csv} rows={len(out)} non_empty_rows={int(repos)} test_repos={n_test}"
    )


if __name__ == "__main__":
    main()
