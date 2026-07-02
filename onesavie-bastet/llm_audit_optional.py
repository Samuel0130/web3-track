"""
可选：用 OpenAI 兼容 HTTP API 对单个 repo 做「结构化 finding」抽取（本机脚本侧 LLM）。

对话里的我是 LLM；此脚本用于你要 **批量、无人值守** 时在 Python 里再调一个模型。
需要: pip install openai
环境变量:
  OPENAI_API_KEY       必填
  OPENAI_BASE_URL      可选，默认 https://api.openai.com/v1
  OPENAI_MODEL         可选，默认 gpt-4o-mini

用法:
  python llm_audit_optional.py 0315ba9d8121
  python llm_audit_optional.py 0315ba9d8121 --max_findings 5
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

SYSTEM = """You are a smart contract security auditor. Output ONLY valid JSON array.
Each element: {"severity":"High"|"Medium","tag":"string","subtag":"string","description":"string"}
Rules:
- English descriptions only, concrete (function names, flows), no hallucinated line numbers.
- At most N findings; omit uncertain items; prefer precision over recall.
- Tags should match common DeFi audit classes (Access Control, Reentrancy, Oracle, ERC20, DoS, etc.).
"""


def load_repo_text(repo_dir: Path, max_chars: int) -> str:
    blobs: list[str] = []
    n = 0
    for p in sorted(repo_dir.rglob("*.sol")):
        if "__MACOSX" in p.parts:
            continue
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = p.relative_to(repo_dir)
        header = f"\n\n// ---- {rel.as_posix()} ----\n"
        piece = header + t
        if n + len(piece) > max_chars:
            piece = piece[: max_chars - n]
        blobs.append(piece)
        n += len(piece)
        if n >= max_chars:
            break
    return "".join(blobs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_path")
    ap.add_argument("--data_root", type=Path, default=Path("data/test/test"))
    ap.add_argument("--max_chars", type=int, default=48_000)
    ap.add_argument("--max_findings", type=int, default=5)
    args = ap.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("请安装: pip install openai")

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("请设置环境变量 OPENAI_API_KEY")

    repo = args.repo_path.strip()
    rdir = args.data_root / repo
    if not rdir.is_dir():
        raise SystemExit(f"找不到: {rdir}")

    code = load_repo_text(rdir, args.max_chars)
    client = OpenAI(
        api_key=key,
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    user = f"Solidity codebase (truncated). Propose at most {args.max_findings} high-confidence issues.\n\n{code}"
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM.replace("N", str(args.max_findings))},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )
    raw = resp.choices[0].message.content or "[]"
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0].strip()

    data = json.loads(raw)
    if not isinstance(data, list):
        raise SystemExit("模型未返回 JSON 数组")

    out_path = Path("llm_audit_output") / f"{repo}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(data)} findings)")


if __name__ == "__main__":
    main()
