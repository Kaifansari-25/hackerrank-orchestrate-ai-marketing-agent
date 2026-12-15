# AI Marketing Campaign Allocation Agent & Evaluator

> **HackerRank Orchestrate (December 2026 — "Are the Campaigns Working?")**
> **Result: Top 18% — Rank #766 / 4,448 participants**
> **Calibration & Scored Validation:** 37/37 (100%) exact worked-sample match · 500/500 deterministic & selective LLM evaluator PASS · \$0.00 actual spend (Free Tier)

An autonomous, cutoff-enforcing multimodal AI agent and end-to-end evaluator that recommends cross-market marketing budget allocations, creative edits, and controlled A/B tests across **30 client campaigns** and **500 scored requests**—backed by 8 SQLite performance databases, campaign briefs, and 88 creative image/video assets.

---

## 3-Layer Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1: Deterministic Tools (code/tools/)"]
        DB["db_tools.py<br/>Read-only SQLite + briefs<br/>Strict reported_on <= as_of cutoff<br/>Active/Superseded/Future ad_limits"]
        MATH["math_tools.py<br/>Exact primary & secondary metrics<br/>Multi-delivery A/B arm pooling<br/>Greedy cap solver & test calendar math"]
        MEDIA["media_tools.py<br/>Disk-cached multimodal index<br/>7-image batching + video timelines<br/>Multi-slide carousel splitting"]
    end

    subgraph L2["Layer 2: Grounded Gemini Planner (code/agent/)"]
        PLAN["runner.py & prompts.py<br/>Gemini Flash-Lite / Flash (google-genai)<br/>Structured JSON plan + tool trace logging<br/>Free-Tier PerDay automatic model spillover"]
    end

    subgraph L3["Layer 3: Deterministic Verifier & Evaluator (code/tools/ + code/evaluation/)"]
        VER["In-Loop Deterministic Verifier<br/>Budget math, caps, shared caps, cutoffs,<br/>secondary limits, null vs 0 + self-repair"]
        EVAL["evaluation/main.py<br/>500/500 deterministic DB/constraint audit<br/>+ Selective Gemini rubric judge (279/500)"]
    end

    DB --> PLAN
    MATH --> PLAN
    MEDIA --> PLAN
    PLAN --> VER
    VER -- "Violation -> targeted repair (<=2x)" --> PLAN
    VER -- "Verified Plan" --> OUT["output.csv + code/traces/ + usage_report.md"]
    OUT --> EVAL
    EVAL --> REP["code/evaluation/evaluation.md (500/500 PASS)"]
```

### Layer 1 — Deterministic Retrieval, Math & Multimodal Tools (`code/tools/`)
- **Strict Temporal Cutoffs (`db_tools.py`)**: Queries all 8 SQLite databases (`case_scopes`, `ads`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`) strictly at `reported_on <= as_of`. Classifies `ad_limits` by `effective_on <= as_of` into `active` (latest signed terms), `superseded` (provisional quotes), and `future_not_yet_effective` (upcoming releases visible in advance but not bookable today).
- **Exact Quantitative Engine (`math_tools.py`)**: Computes primary objectives (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value` with incentives), secondary limit checks (`<=`, `>=`, exact boundary equality), multi-delivery A/B arm pooling, video segment CTA clicks per 100 starts, test delivery + review calendar math, and a baseline greedy allocation solver—preventing LLM mental-math errors.
- **Batched & Cached Multimodal Indexing (`media_tools.py`)**: Analyzes all 88 unique creative assets (60 `.jpg` images across standalone and multi-slide carousels + 28 `.mp4` videos) **once** into a persistent disk cache, batching 7 static images per API call and extracting verbatim on-screen text, prices/qualifiers, item counts, languages, audio, and segment-aligned video timelines.

### Layer 2 — Grounded Multimodal Reasoning (`code/agent/`)
- Synthesizes structured, single-line JSON plans (`allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, `rationale`) at `temperature=0.0`.
- Handles domain-specific overrides embedded in requests and active `ad_limits.reason`: visual/on-screen legibility and served playback-window clearance gates, body-copy language requirements, indivisible full-block bookings, per-ad signed contribution terms, worst-case pending cohort adjudication, confounded multi-change A/B attribution, peer benchmark caveats, and follow-up test cost/deadline feasibility.
- **Free-Tier Resilience (`config.py`)**: Uses automatic `PerDay` 429 spillover across models (`gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite` -> `gemini-3.5-flash` -> `gemini-3.6-flash` -> `gemini-3.7-flash`), client-side RPM pacing, per-case disk checkpoint/resume, and thinking-level capping (`MEDIUM` on `gemini-3.1-flash-lite` to avoid 64k-token runaway loops, accelerating throughput ~20x).

### Layer 3 — Deterministic Verifier, Self-Repair & Selective Evaluator (`code/evaluation/`)
- **In-Loop Deterministic Verification**: Every plan is audited against the raw SQLite tables before acceptance—enforcing exact budget reconciliation (`sum(allocations) + unallocated_budget_usd == budget_usd`), scope/ad/shared caps, confirmed secondary limits, zero post-cutoff citation leakage, `null` (pending) vs. `0` (confirmed zero), and schema integrity, triggering up to 2 targeted self-repair retries on any failure.
- **End-to-End Evaluator (`code/evaluation/main.py`)**: Audits all 500 cases across **Evidence**, **Reasoning**, and **Decision** deterministically and selectively applies a Gemini rubric judge (`--judge-mode selective`) on complex, creative, A/B comparison, non-standard-allocation, or flagged cases.

---

## Key Evaluation & Calibration Results

| Benchmark | Result |
| --- | --- |
| **HackerRank Orchestrate Leaderboard** | **Top 18% (#766 / 4,448)** |
| **37 Worked Sample Calibration** (`sample_output.csv`) | **37 / 37 (100.0%)** exact match across allocations, unallocated budget, decision-metrics coverage, creative recommendation presence, and comparison statuses |
| **500 Scored Cases Evaluation** ([evaluation.md](code/evaluation/evaluation.md)) | **500 / 500 PASS** (0 WARN, 0 FAIL · 500/500 deterministic audit + 279/500 selectively LLM-judged) |
| **Full-Run Token Efficiency** ([usage_report.md](code/evaluation/usage_report.md)) | **576 total calls** · **8,104,127 tokens** (`16,208.3` avg/req) · **\$2.3621** list-rate equivalent (**\$0.00** Free Tier) |

### Root-Cause Failure Modes Caught & Fixed via Evaluation
1. **Historical Spend vs. New Caps (12 cases)**: Prevented models from subtracting past `delivery_report.spend_usd` from today's new `scope.max_spend_usd` / `ad_limits.max_spend_usd` caps.
2. **Dated Shared Caps in Prompts (3 cases)**: Added deterministic parsing & enforcement of multi-ad shared caps effective on or before `as_of`.
3. **CSV-Omitted Contribution Terms & Boundary Equality (3 cases)**: Handled `net_value` requests supplying per-ad contributions inside text/limits and enforced exact `<=` / `>=` boundary passes.
4. **Worst-Case Pending Adjudication (`case_642` vs. `case_643`)**: Supported explicit cohort worst-case risk authorization (`(observed + unresolved) / fixed_denominator <= limit`).
5. **Conditional Settled-Zero vs. Pending Tests (8 cases)**: Distinguished settled `0` outcomes from `pending` (`null`) cohorts for `"only if settled count of zero"` account rules.
6. **Multimodal Carousel & Media-Type Fidelity**: Split newline-delimited carousel `media_path` entries across all tools and enforced strict image vs. video accuracy.

---

## Repository Structure

```text
.
├── .env.example                    # Safe environment template (never commit .env)
├── .gitignore                      # Excludes secrets, datasets, outputs, caches, zips
├── README.md                       # Architecture & results overview
├── code/
│   ├── main.py                     # CLI entry point (batched media index + 500-case runner)
│   ├── config.py                   # BOM-safe .env loader, Gemini client, spillover & pacing
│   ├── writer.py                   # Contract-validated UTF-8/LF CSV & usage report writer
│   ├── requirements.txt            # Python dependencies (google-genai, pydantic)
│   ├── .env.example                # Local config template
│   ├── README.md                   # Detailed technical & reproduction instructions
│   ├── tools/
│   │   ├── db_tools.py             # Cutoff-enforcing SQLite & brief retrieval
│   │   ├── math_tools.py           # Exact metrics, pooling, solver & deterministic verifier
│   │   └── media_tools.py          # Batched & disk-cached multimodal creative indexer
│   ├── agent/
│   │   ├── prompts.py              # System prompt, evidence payload & self-repair prompts
│   │   └── runner.py               # Per-case retrieval -> planning -> verification loop
│   └── evaluation/
│       ├── main.py                 # Deterministic + selective LLM judge evaluator
│       ├── evaluation.md           # Full 500-case evaluation verdicts (500/500 PASS)
│       └── usage_report.md         # Full-run token & cost breakdown
```

*(Note: Competition input files under `dataset/`, generated `output.csv`, local runtime caches, traces, logs, and `.env` are intentionally excluded via `.gitignore`.)*

---

## Quickstart

1. **Install dependencies** (Python 3.11+):
   ```bash
   pip install -r code/requirements.txt
   ```
2. **Configure your Gemini API key**:
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=<your_key>
   ```
3. **Place the challenge dataset under `dataset/`** and run the agent + evaluator:
   ```bash
   python code/main.py
   python code/evaluation/main.py
   ```
   - See [code/README.md](code/README.md) for CLI flags (`--workers`, `--image-batch-size`, `--judge-mode`, `--model`, `--input`, `--output`, and checkpoint/resume options).
