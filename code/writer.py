"""Contract-compliant CSV writer and token/cost usage report generator."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import MODEL_PRICING_USD_PER_M

CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _format_unalloc(val: Any) -> str:
    f = float(val)
    if abs(f - round(f)) < 1e-6:
        return str(int(round(f)))
    return f"{f:.2f}".rstrip("0").rstrip(".")


def write_output_csv(
    plans_by_case: dict[str, dict[str, Any]],
    ordered_case_ids: list[str],
    output_path: Path,
) -> list[str]:
    """Write output.csv with UTF-8, LF endings, exact header, and compact single-line JSON cells.

    Returns any structural validation errors found while writing/reading back.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for cid in ordered_case_ids:
            plan = plans_by_case.get(cid)
            if plan is None:
                raise ValueError(f"Missing generated plan for case_id={cid}")
            row = [
                cid,
                _compact_json(plan.get("allocations_json", [])),
                _format_unalloc(plan.get("unallocated_budget_usd", 0)),
                _compact_json(plan.get("decision_metrics_json", [])),
                _compact_json(plan.get("creative_recommendations_json", [])),
                _compact_json(plan.get("comparisons_json", [])),
                _compact_json(plan.get("evidence_refs_json", [])),
                " ".join(str(plan.get("rationale", "")).split()),
            ]
            writer.writerow(row)

    return validate_output_csv(output_path, ordered_case_ids)


def validate_output_csv(csv_path: Path, expected_case_ids: list[str]) -> list[str]:
    """Read back output.csv and verify header, row count, case_id coverage, LF endings, and JSON arrays."""
    errors: list[str] = []
    raw = csv_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("CSV has UTF-8 BOM; must be plain UTF-8 without BOM.")
    if b"\r\n" in raw:
        errors.append("CSV contains CRLF line endings; must use LF only.")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != CSV_COLUMNS:
            errors.append(f"Header mismatch: got {header}, expected {CSV_COLUMNS}.")
            return errors
        rows = list(reader)

    if len(rows) != len(expected_case_ids):
        errors.append(f"Row count mismatch: got {len(rows)}, expected {len(expected_case_ids)}.")

    seen_ids: list[str] = []
    for idx, row in enumerate(rows):
        if len(row) != len(CSV_COLUMNS):
            errors.append(f"Row {idx + 1} has {len(row)} columns, expected {len(CSV_COLUMNS)}.")
            continue
        cid = row[0]
        seen_ids.append(cid)
        for col_name in JSON_COLUMNS:
            col_idx = CSV_COLUMNS.index(col_name)
            cell = row[col_idx]
            if "\n" in cell or "\r" in cell:
                errors.append(f"{cid}.{col_name} contains newline; JSON must be single-line.")
            try:
                parsed = json.loads(cell)
                if not isinstance(parsed, list):
                    errors.append(f"{cid}.{col_name} is not a JSON array.")
                elif not all(isinstance(x, dict) for x in parsed):
                    errors.append(f"{cid}.{col_name} contains non-object elements.")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{cid}.{col_name} invalid JSON: {e}")

    if seen_ids != expected_case_ids:
        missing = sorted(set(expected_case_ids) - set(seen_ids))
        extra = sorted(set(seen_ids) - set(expected_case_ids))
        errors.append(f"case_id coverage mismatch: missing={missing[:10]}, extra={extra[:10]}.")

    return errors


def write_usage_report(
    usage_calls: list[dict[str, Any]],
    *,
    num_requests: int,
    report_path: Path,
    run_label: str = "Full Scored Run",
    input_file: str = "dataset/marketing_requests.csv",
    output_file: str = "output.csv",
) -> None:
    """Write evaluation/usage_report.md with per-model, per-phase, and overall token/cost totals."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "calls": 0,
            "input_tokens": 0,
            "candidates_tokens": 0,
            "thoughts_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        }
    )
    by_phase: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "calls": 0,
            "input_tokens": 0,
            "candidates_tokens": 0,
            "thoughts_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        }
    )

    for c in usage_calls:
        m = str(c.get("model", "gemini-4-hydrogen"))
        ph = str(c.get("phase", "unknown"))
        th = str(c.get("thinking_level", "UNKNOWN"))
        in_tok = int(c.get("prompt_tokens", 0) or 0)
        cand_tok = int(c.get("candidates_tokens", 0) or 0)
        th_tok = int(c.get("thoughts_tokens", 0) or 0)
        out_tok = int(c.get("output_tokens", cand_tok + th_tok) or 0)
        cached_tok = int(c.get("cached_tokens", 0) or 0)
        tot_tok = int(c.get("total_tokens", in_tok + out_tok) or 0)
        cost = float(c.get("estimated_cost_usd", 0.0) or 0.0)

        for bucket in (by_model[m], by_phase[(m, ph, th)]):
            bucket["calls"] += 1
            bucket["input_tokens"] += in_tok
            bucket["candidates_tokens"] += cand_tok
            bucket["thoughts_tokens"] += th_tok
            bucket["output_tokens"] += out_tok
            bucket["cached_tokens"] += cached_tok
            bucket["total_tokens"] += tot_tok
            bucket["cost_usd"] += cost

    tot_calls = sum(b["calls"] for b in by_model.values())
    tot_in = sum(b["input_tokens"] for b in by_model.values())
    tot_cand = sum(b["candidates_tokens"] for b in by_model.values())
    tot_th = sum(b["thoughts_tokens"] for b in by_model.values())
    tot_out = sum(b["output_tokens"] for b in by_model.values())
    tot_all = sum(b["total_tokens"] for b in by_model.values())
    tot_cost = sum(b["cost_usd"] for b in by_model.values())

    denom = max(1, num_requests)
    avg_tok = tot_all / denom
    avg_cost = tot_cost / denom

    lines: list[str] = [
        f"# Token Usage and Cost Report — {run_label}",
        "",
        f"- **Generated (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Input Dataset**: `{input_file}` ({num_requests} requests)",
        f"- **Generated Output**: `{output_file}`",
        "- **Provider**: Google Gemini API (`google-genai` SDK)",
        "",
        "## Overall Totals",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Requests Processed | {num_requests:,} |",
        f"| Total Model Calls | {tot_calls:,} |",
        f"| Total Input Tokens | {tot_in:,} |",
        f"| Total Output Tokens (Response + Thinking) | {tot_out:,} |",
        f"| — Response Candidate Tokens | {tot_cand:,} |",
        f"| — Thinking Tokens | {tot_th:,} |",
        f"| **Total Tokens** | **{tot_all:,}** |",
        f"| **Average Tokens per Request** | **{avg_tok:,.1f}** |",
        f"| **Estimated Total Cost (USD)** | **${tot_cost:,.4f}** |",
        f"| **Estimated Cost per Request (USD)** | **${avg_cost:,.5f}** |",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens (Resp + Think) | Total Tokens | Avg Tokens / Req | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in sorted(by_model):
        b = by_model[m]
        lines.append(
            f"| Google Gemini | `{m}` | {b['calls']:,} | {b['input_tokens']:,} | "
            f"{b['output_tokens']:,} ({b['candidates_tokens']:,} + {b['thoughts_tokens']:,}) | "
            f"{b['total_tokens']:,} | {b['total_tokens'] / denom:,.1f} | ${b['cost_usd']:,.4f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Phase Breakdown",
            "",
            "| Model | Phase | Thinking Level | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for (m, ph, th) in sorted(by_phase):
        b = by_phase[(m, ph, th)]
        lines.append(
            f"| `{m}` | `{ph}` | `{th}` | {b['calls']:,} | {b['input_tokens']:,} | "
            f"{b['output_tokens']:,} | {b['total_tokens']:,} | ${b['cost_usd']:,.4f} |"
        )

    lines.extend(
        [
            "",
            "## Pricing Assumptions",
            "",
            "Estimated USD cost uses configured per-million-token rates (thinking tokens billed at output token rate):",
            "",
        ]
    )
    for m, pr in sorted(MODEL_PRICING_USD_PER_M.items()):
        lines.append(
            f"- `{m}`: input `${pr['input']:.4f}` / 1M tokens, output (including thinking) `${pr['output']:.4f}` / 1M tokens, cached input `${pr['cached_input']:.4f}` / 1M tokens."
        )
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
