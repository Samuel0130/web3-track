# web3-track — OneSavie Bastet Submission Pipelines

Local tooling for the **OneSavie Bastet** smart-contract audit competition: generate competition-ready CSV submissions for **53 test repositories**, aligned with the training label distribution and the official tag taxonomy.

> **Detailed scoring notes, CLI flags, and agent context:** see [`onesavie-bastet/BASTET_CONTEXT.md`](onesavie-bastet/BASTET_CONTEXT.md).

---

## What This Repo Contains

This project evolved from simple frequency baselines into a multi-strategy pipeline that combines:

| Layer | Scripts | Idea |
|-------|---------|------|
| **Heuristic baselines** | `build_baseline.py` → `v2` → `v3` → `v4` | Keyword signals, train **pattern bank**, per-repo budgets, `empty` padding to 400 rows |
| **No-API retrieval** | `build_baseline_knn.py` | Cosine KNN over repo text → copy neighbor findings from `train.csv`; optional rule blending |
| **LLM + rules (Poe)** | `build_baseline_poe.py`, `poe_v1.py`, `poe_v2.py` | Poe API + rule detector + few-shot + fp-check gating |
| **Taxonomy alignment** | `bastet_taxonomy.py`, `bastet_official_tag_subtags.json` | Official Tag → related Subtag mapping merged into vocab |
| **Offline eval** | `eval_lofo_greedy.py` | Leave-one-repo-out / greedy pair scoring for quick local comparison |
| **Manual review** | `gen_audit_handoff.py`, `llm_audit_optional.py` | Per-repo Markdown handoff or optional OpenAI-compatible audit |

### Poe v1 → v2 (main LLM track)

**Poe v1** tightens label quality:

- Train + example vocabulary + official taxonomy JSON
- v4 `pattern_bank` in the prompt
- Similar-train-repo few-shot and enhanced fingerprints
- Priority-ordered `.sol` loading (important contracts first)
- Default **single primary tag**; optional `--strict-fp-gate`
- Conservative v4-style budgets; `empty` rows pad to 400 in aggressive mode

**Poe v2** merges **v3 coverage ideas** and a **high-scoring Kaggle notebook** workflow on top of v1:

- Higher defaults: `target_non_empty=320`, `per_repo_cap=8`
- **Median per-repo cap** from train stats (`median(findings/repo)+2`, hard cap 12)
- **Alloc boost** toward the target budget within per-repo caps
- **Aux text scan** (`.md` / `.txt` / `.json`) for richer signals
- **Train description overlay** from pattern bank (`--train-desc-overlay short|all|none`) to help `bge-large-en-v1.5` similarity scoring

### Scoring-aware design choices

Submissions are tuned for the competition greedy matcher:

- **PairScore** = Tag + Subtag + Severity + Description (cosine via `bge-large-en-v1.5`, threshold **0.7**) − **over-reporting penalty**
- Prefer **fewer, high-quality matches** over spamming weak findings
- Use **`empty` placeholder rows** to reach 400 total rows when controlling volume
- Descriptions aim for train-like, concrete English (functions, contracts, data flow)

---

## Repository Layout

```
web3-track/
├── README.md
├── .gitignore
└── onesavie-bastet/
    ├── train.csv, test.csv, submission_example.csv
    ├── build_baseline*.py          # heuristic + Poe + KNN pipelines
    ├── bastet_taxonomy.py
    ├── bastet_official_tag_subtags.json
    ├── eval_lofo_greedy.py
    ├── BASTET_CONTEXT.md           # full context for agents / new sessions
    ├── docs/BASTET_TAG_TAXONOMY.md
    ├── submission_*.csv            # generated outputs (examples in repo)
    ├── data/                       # NOT in git — see Setup below
    └── vendor/                     # NOT in git — Trail of Bits skills clone
```

---

## Setup

### 1. Python dependencies

```bash
cd onesavie-bastet
pip install pandas numpy openai
```

(`openai` is only required for Poe pipelines.)

### 2. Competition data (local only)

Large archives are **not** tracked in git. Download from the competition and extract:

```
onesavie-bastet/data/train/train/<repo_path>/
onesavie-bastet/data/test/test/<repo_path>/
```

Or unzip `train.zip` / `test.zip` into `onesavie-bastet/data/` if you have them locally.

### 3. Optional: Trail of Bits skills vendor

```bash
git clone https://github.com/trailofbits/skills onesavie-bastet/vendor/trailofbits-skills
```

Used conceptually by v4 / Poe (entry-point analysis, fp-check mindset). Cursor rules under `.cursor/rules/` point to the relevant `SKILL.md` files.

### 4. Poe API (LLM pipelines only)

Set environment variables — **never commit keys**:

```bash
export POE_API_KEY="sk-poe-..."   # Windows: set POE_API_KEY=...
export POE_BOT="claude-opus-4.6"  # optional
```

Without a valid key, Poe scripts automatically fall back to **dry-run** (rules + similarity only).

---

## Quick Start

All commands assume `cd onesavie-bastet`.

### Heuristic baselines (no API)

```bash
python build_baseline_v3.py -o submission_baseline_v3.csv
python build_baseline_v4.py -o submission_baseline_v4.csv
python build_baseline_knn.py -o submission_baseline_knn.csv
python build_baseline_knn.py --blend-rules -o submission_knn_rules.csv
```

### Poe pipelines (recommended)

```bash
# Conservative Poe + v4 budget
python build_baseline_poe.py -o submission_poe.csv

# Train-aligned taxonomy + pattern bank (v1)
python build_baseline_poe_v1.py -o submission_poe_v1.csv

# v3 + Kaggle-style coverage (v2) — recommended starting point
python build_baseline_poe_v2.py -o submission_poe_v2.csv

# Dry-run (no API)
python build_baseline_poe_v2.py --dry-run --limit 2
```

### Local evaluation

```bash
python eval_lofo_greedy.py --limit-repos 15
python eval_lofo_greedy.py --submission_csv submission_baseline_knn.csv
```

> LOFO only scores rows whose `repo_path` exists in `train.csv`. Official test repos have no public labels.

---

## Submission Format

CSV columns (400 rows typical):

| Column | Notes |
|--------|--------|
| `Property` | 1…N |
| `repo_path` | Test repo ID, or `empty` for padding |
| `severity` | `High` or `Medium` |
| `tag` | Official / train-aligned label |
| `subtag` | Related subtag from taxonomy or train |
| `description` | English technical description |

See `submission_example.csv` for the exact template.

---

## Security

- Do **not** commit `POE_API_KEY`, OpenAI keys, or `.env` files.
- Rotate any key that was ever pasted into a notebook or chat.
- Competition `data/` and `vendor/` are gitignored due to size.

---

## License & Attribution

Competition data and labels belong to the OneSavie Bastet organizers.  
Trail of Bits skills vendor: [trailofbits/skills](https://github.com/trailofbits/skills).
