"""
为单个 test repo 生成「交给 Cursor 里 Agent（对话 LLM）」的审计手牌。

你本人就是 LLM —— 在 Cursor 聊天里 @Agent、附上生成的 markdown 即可做 fp-check；
本脚本不会调用 API，只是把代码片段与检查清单打包好，避免上下文浪费在找文件上。

用法:
  python gen_audit_handoff.py 0315ba9d8121
  python gen_audit_handoff.py 0315ba9d8121 --max_chars 80000

输出:
  audit_handoff/<repo_path>.md
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def collect_sol(repo_dir: Path, max_chars: int) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    total = 0
    for p in sorted(repo_dir.rglob("*.sol")):
        if "__MACOSX" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = p.relative_to(repo_dir)
        take = text if total + len(text) <= max_chars else text[: max_chars - total]
        if take:
            chunks.append((str(rel).replace("\\", "/"), take))
            total += len(take)
        if total >= max_chars:
            break
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_path", help="test.csv 中的 repo id")
    ap.add_argument("--data_root", default="data/test/test", type=Path)
    ap.add_argument("--out_dir", default="audit_handoff", type=Path)
    ap.add_argument("--max_chars", type=int, default=60_000)
    args = ap.parse_args()

    repo = args.repo_path.strip()
    rdir = args.data_root / repo
    if not rdir.is_dir():
        raise SystemExit(f"找不到目录: {rdir}")

    parts = collect_sol(rdir, args.max_chars)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{repo}.md"

    lines = [
        f"# Bastet 单仓审计手牌: `{repo}`",
        "",
        "请在 Cursor 里用 Agent（对话 LLM）按 Trail of Bits `fp-check` 思路逐条验证；",
        "不要编造未读到的函数行为，描述用英文技术句，便于评测 embedding。",
        "",
        "## fp-check Step 0（先写清再读代码）",
        "",
        "- 声称的漏洞类型？",
        "- 根因与触发条件？",
        "- 数据流 source → sink？",
        "- 为何不是误报？",
        "",
        "## 源码包（节选）",
        "",
    ]
    for rel, content in parts:
        lines.append(f"### `{rel}`")
        lines.append("")
        lines.append("```solidity")
        lines.append(content)
        lines.append("```")
        lines.append("")

    lines += [
        "## 输出格式（供填入 submission CSV）",
        "",
        "对每条 **已验证** 的发现给出: severity, tag, subtag, description（英文）.",
        "与 Bastet 标签体系一致；不确定则不要写入提交。",
        "",
    ]

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out} ({len(parts)} files, ~{sum(len(c) for _, c in parts)} chars)")


if __name__ == "__main__":
    main()
