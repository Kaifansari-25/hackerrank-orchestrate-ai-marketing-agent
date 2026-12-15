# Marketing Campaign Allocation Agent & Evaluator

Solution for **HackerRank Orchestrate · December 2026 ("Are the Campaigns Working?")**.

## Architecture

```text
code/
├── main.py                 # CLI entry point: indexes media, runs agent across requests, writes output.csv & usage_report.md
├── config.py               # .env loader (UTF-8 BOM safe), google-genai client, retry/backoff, token & cost tracking
├── writer.py               # Strict output.csv writer/validator (UTF-8, LF, compact single-line JSON) & usage_report.md generator
├── requirements.txt        # Python dependencies (google-genai, pydantic)
├── .env.example            # Runtime configuration template (copy to .env; never commit credentials)
├── tools/
│   ├── db_tools.py         # Cutoff-enforcing (`reported_on <= as_of`) SQLite & campaign-brief retrieval layer
│   ├── math_tools.py       # Exact primary/secondary metric calculator, multi-delivery arm pooling, greedy budget solver, deterministic verifier
│   └── media_tools.py      # Persistent disk-cached multimodal creative analyzer (images + videos with segment-aligned timelines)
├── agent/
│   ├── prompts.py          # System instruction, structured evidence prompt builder, and deterministic repair prompt builder
│   └── runner.py           # Per-case tool-retrieval -> Gemini planner -> deterministic verifier -> self-repair -> trace logger
├── evaluation/
│   ├── main.py             # End-to-end evaluator (deterministic DB/constraint audit + Gemini rubric judge)
│   ├── evaluation.md       # One verdict per scored case_id across Evidence, Reasoning, and Decision
│   └── usage_report.md     # Full-run model calls, input/output/thinking tokens, averages per request, and estimated USD cost
└── traces/                 # Per-case structured JSON agent traces for the scored run
```

## Setup

1. Ensure Python 3.11+ is installed and run from the repository root (`dataset/` must be present at `./dataset/`).
2. Install dependencies:

```bash
pip install -r code/requirements.txt
```

3. Provide your Gemini API key via environment variable `GEMINI_API_KEY` (see `.env.example` — never commit or zip `.env`).

## Reproduce `output.csv` and Evaluation Reports

Run the full scored pipeline (500 requests in `dataset/marketing_requests.csv`) with one command from the repository root (or `python main.py` if extracted flat from `code.zip` beside `dataset/`):

```bash
python code/main.py
```

This generates:
- `output.csv` at the repository root (validated against the 8-column output contract)
- `code/traces/<case_id>.json` (per-case structured traces)
- `code/evaluation/usage_report.md` (token & cost report for the full run)

Run the evaluator over the scored run:

```bash
python code/evaluation/main.py
```

This generates `code/evaluation/evaluation.md` with one verdict (`PASS`, `WARN`, or `FAIL`) per scored `case_id`.

### Useful Options

- Run on the 37 sample requests and calibrate against `dataset/sample_output.csv`:
  ```bash
  python code/main.py --input dataset/sample_marketing_requests.csv --output code/cache/sample_pred_output.csv --traces-dir code/cache/sample_traces --usage-report code/cache/sample_usage_report.md
  python code/evaluation/main.py --input dataset/sample_marketing_requests.csv --output-csv code/cache/sample_pred_output.csv --traces-dir code/cache/sample_traces --gold dataset/sample_output.csv --report code/cache/sample_evaluation.md --eval-cache-dir code/cache/sample_eval_traces
  ```
- Adjust concurrency with `--workers N` (default `4`). Runs checkpoint per case and automatically resume; pass `--no-resume` to force a fresh rerun.

## How the Solution Uses Comparisons, Media, and Constraints

- **Strict `as_of` Temporal Cutoff**: All SQLite retrieval queries (`outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`, `delivery_report`) filter strictly by `reported_on <= as_of`. For `ad_limits`, records are further classified into `active` (`effective_on <= as_of`, latest effective), `superseded`, and `future_not_yet_effective` (`effective_on > as_of`).
- **Completed & Proposed A/B Comparisons**: Completed `ab_tests` visible at `as_of` are joined with deliveries and pooled across multi-delivery arms where applicable. The planner inspects actual ad copy, creative media, and video playback windows to avoid crediting a single element when multiple attributes changed. Proposed tests isolate one variable, hold confounders fixed, define primary + secondary decision rules, and compute test budget (`estimated_cost_usd` vs `available_for_test_usd`) and delivery + review settlement deadlines when specified.
- **Multimodal Creative Caching**: All 88 individual creative asset files (60 `.jpg` images across standalone & multi-slide carousel ads + 28 `.mp4` videos) referenced in `ads.sqlite` are analyzed once with `MEDIUM` thinking into `code/cache/media_index.json`—batching static images (`--image-batch-size 7`) to minimize API calls—extracting verbatim on-screen text, qualifiers, visual counts/elements, spoken audio, language, and timestamped video timelines aligned with `video_segment_metrics`.
- **Deterministic Verification & Self-Repair**: Every drafted plan is verified deterministically against the raw SQLite databases for budget reconciliation, scope eligibility, scope/ad caps, confirmed secondary limits, exact primary/secondary metric calculations, schema validity, `null` vs `0`, and zero post-cutoff leakage. Any violation triggers up to 2 targeted self-repair iterations.

## How the Evaluator Reviews Decisions

`code/evaluation/main.py` audits every case trace and `output.csv` row across three pillars:
1. **Evidence**: Verifies tool retrieval completeness, valid in-scope citations, and zero post-cutoff (`reported_on > as_of`) leakage.
2. **Reasoning**: Recomputes metrics and test budget constraints deterministically from raw SQLite tables on all cases, and in default `--judge-mode selective` invokes a `HIGH`-thinking Gemini rubric judge on complex, creative, A/B comparison, non-standard-allocation, or flagged cases to verify creative/timestamp claims, non-confounded A/B attribution, test design quality, peer benchmark caveats, and completeness of answers in `rationale`.
3. **Decision**: Audits eligibility, spend caps, active `ad_limits` compliance rules, secondary limit passes, budget reconciliation, and optimality against confirmed alternatives. Hard deterministic violations automatically force a `FAIL` verdict.

## Model Costs and Nondeterminism

- **Models**: Defaults to `gemini-3.5-flash-lite` via the official `google-genai` SDK (`MEDIUM` thinking for one-time batched creative media indexing; `HIGH` thinking for per-case planning, targeted repair, and selective evaluator judging), with automatic per-day quota fallback to `gemini-3.1-flash-lite` and `gemini-3.5-flash` (override via `--model`). Client-side pacing (~14 RPM) avoids Free Tier burst throttling.
- **Reproducibility & Nondeterminism**: All LLM calls use `temperature=0.0` and deterministic precomputed metrics/allocations where standard rules apply. Minor phrasing differences in `rationale`, `comparisons_json`, or `creative_recommendations_json` can still occur across runs due to LLM sampling and API nondeterminism, while numerical allocations, budget reconciliation, and metric values are deterministically verified.
- **Costs**: Exact call counts, input/output/thinking tokens, per-request averages, and estimated USD costs for the final run are recorded in `evaluation/usage_report.md`.
