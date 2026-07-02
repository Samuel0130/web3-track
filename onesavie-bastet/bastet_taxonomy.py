"""
OneSavie Bastet 官方 Tag → Related subtags（机器可读）。

- 数据文件：`bastet_official_tag_subtags.json`（由 `_gen_official_taxonomy_json.py` 生成，可手改）。
- 人读说明：`docs/BASTET_TAG_TAXONOMY.md`
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_TAXONOMY_JSON = ROOT / "bastet_official_tag_subtags.json"


@dataclass
class OfficialTaxonomy:
    """官方 taxonomy；文件缺失时各字段为空。"""

    tag_to_subtags: dict[str, set[str]] = field(default_factory=dict)
    tag_lower_to_canonical: dict[str, str] = field(default_factory=dict)
    all_subtags: set[str] = field(default_factory=set)


def load_official_taxonomy(path: Path | None = None) -> OfficialTaxonomy:
    p = path if path is not None else DEFAULT_TAXONOMY_JSON
    if not p.is_file():
        return OfficialTaxonomy()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return OfficialTaxonomy()
    if not isinstance(data, dict):
        return OfficialTaxonomy()
    tag_to_subtags: dict[str, set[str]] = {}
    all_subtags: set[str] = set()
    for k, v in data.items():
        if not isinstance(k, str) or not isinstance(v, list):
            continue
        tag_to_subtags[k] = {str(x) for x in v if str(x).strip()}
        all_subtags |= tag_to_subtags[k]
    tag_lower_to_canonical = {k.lower(): k for k in tag_to_subtags}
    return OfficialTaxonomy(
        tag_to_subtags=tag_to_subtags,
        tag_lower_to_canonical=tag_lower_to_canonical,
        all_subtags=all_subtags,
    )


def merge_official_into_vocab(vocab: object, tax: OfficialTaxonomy) -> None:
    """将官方 tag/subtag 并入 TrainVocab（扩充合法集合与规范化映射）。"""
    if not tax.tag_to_subtags:
        return
    for canon, subs in tax.tag_to_subtags.items():
        low = canon.lower()
        if low not in vocab.tag_token_canonical:
            vocab.tag_token_canonical[low] = canon
        for sub in subs:
            vocab.all_subtags_exact.add(sub)
            sl = sub.lower()
            if sl not in vocab.subtag_canonical:
                vocab.subtag_canonical[sl] = sub


def fuzzy_pick_subtag(candidate: str, pool: set[str]) -> str | None:
    if not candidate.strip() or not pool:
        return None
    st = candidate.strip()
    best: tuple[int, str] = (0, "")
    for exact in pool:
        el = exact.lower()
        sl = st.lower()
        if sl == el or sl in el or el in sl:
            score = min(len(exact), len(st))
            if score > best[0]:
                best = (score, exact)
    return best[1] if best[0] > 0 else None
