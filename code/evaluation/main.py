"""End-to-end Evaluator for the Marketing Campaign Allocation Agent.

Checks every case across Evidence, Reasoning, and Decision using both deterministic
verification against the SQLite databases at `as_of` and a Gemini (HIGH thinking)
qualitative rubric judge, then writes one verdict per case to evaluation/evaluation.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import (
    DATASET_DIR,
    DEFAULT_MODEL,
    EVAL_DIR,
    EVALUATOR_THINKING_LEVEL,
    REPO_ROOT,
    TRACES_DIR,
    UsageTracker,
    call_gemini_with_retry,
    get_genai_client,
)
from tools.db_tools import DatasetRepository, split_media_paths
from tools.math_tools import build_case_evidence, verify_plan_deterministically
from tools.media_tools import MediaIndex

JUDGE_SYSTEM_INSTRUCTION = """You are an independent, rigorous QA evaluator auditing a marketing campaign planning agent's trace and final output row.
You receive:
1. The original client request (`question`, `as_of`, `decision_deadline`, `budget_usd`, `objective`, `secondary_metric`, `secondary_operator`, `secondary_limit_pct`).
2. The complete cutoff-clean ground-truth evidence (scopes, active/superseded/future ad_limits, deliveries, outcome/secondary reports, A/B tests, video segments, peer deliveries, ad copy, and multimodal media descriptions).
3. Deterministic audit findings already checked in code (cutoff leakage, budget math, cap compliance, metric exactness).
4. The agent's trace summary and generated campaign plan.

Evaluate strictly across three pillars and return ONLY valid JSON with these exact keys:
{
  "evidence_verdict": "PASS" | "WARN" | "FAIL",
  "reasoning_verdict": "PASS" | "WARN" | "FAIL",
  "decision_verdict": "PASS" | "WARN" | "FAIL",
  "overall_verdict": "PASS" | "WARN" | "FAIL",
  "issues": ["list of specific factual, mathematical, creative, compliance, or omission defects, empty if none"],
  "reason": "1-2 concise plain-English sentences justifying the verdict and citing concrete evidence/steps."
}

Scoring Rubric:
- **Evidence**: FAIL if any post-cutoff data leaked, wrong scope/brief was used, or critical active `ad_limits` / `ab_tests` / `video_segments` / media details were missed. WARN if citations are sparse or miss a minor relevant source. PASS if retrieval and citations are complete and cutoff-clean.
- **Reasoning**: FAIL if metric math is wrong, creative claims contradict ad copy/media/timestamps, confounded A/B results wrongly credit a single element, test cost/deadline math is wrong, peer performance is misused without checking comparability, or a required calculation/sub-question in `question` is wrong or unanswered. Note: sentences like `"Credit one ..."` or `"Credit the merchant's first completed checkout ..."` at the end of `question` define the qualifying conversion event for attribution—NOT a billing/refund task requiring a separate action. Do NOT require `comparisons_json` unless a completed `ab_tests` record exists OR the request explicitly asks to propose/design/sketch a future A/B test (simple candidate comparisons belong in `decision_metrics_json` and `rationale`). WARN for minor wording imprecision. PASS if all claims, comparisons, creative refs, and rationale sub-answers follow strictly from the evidence.
- **Decision**: FAIL if any ineligible scope, peer ad, unconfirmed/failing secondary ad (unless `question` explicitly authorizes worst-case risk adjudication and the worst-case rate meets the limit), cap violation (including any active shared cap stated in `question`), budget mismatch, creative clearance violation explicitly stated in active `ad_limits.reason`, or suboptimal allocation (e.g., wrong indivisible block, wrong ranking, funding negative net value, or mistaking historical `delivery_report.spend_usd` as exhausting today's NEW `max_spend_usd` cap!) occurred. Remember: `delivery_report.spend_usd` is PAST historical spend and NEVER deducts from today's `scope.max_spend_usd` or `ad_limits.max_spend_usd`! Do NOT invent unstated creative/theme filters when no active `ad_limits.reason` or scope eligibility rule disqualifies an ad; if `matches_standard_baseline` is true and no active `ad_limits.reason` or `question` rule (shared cap, block, worst-case, creative gate) overrides it, the allocation is valid. WARN if decision is valid and optimal but omits a secondary detail. PASS if optimal and fully compliant.
- **overall_verdict**: FAIL if any pillar is FAIL; WARN if no FAIL and any pillar is WARN; PASS if all three are PASS.
"""


def _parse_json_obj(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return json.loads(s)


def _load_output_csv(csv_path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            cid = raw["case_id"]
            rows[cid] = {
                "case_id": cid,
                "allocations_json": json.loads(raw["allocations_json"]),
                "unallocated_budget_usd": float(raw["unallocated_budget_usd"]),
                "decision_metrics_json": json.loads(raw["decision_metrics_json"]),
                "creative_recommendations_json": json.loads(raw["creative_recommendations_json"]),
                "comparisons_json": json.loads(raw["comparisons_json"]),
                "evidence_refs_json": json.loads(raw["evidence_refs_json"]),
                "rationale": raw["rationale"],
            }
    return rows


def _audit_trace_evidence(trace: dict[str, Any] | None, evidence: dict[str, Any]) -> list[str]:
    """Deterministically verify that the agent trace executed required retrieval tools."""
    issues: list[str] = []
    if trace is None:
        return ["Missing agent trace JSON file for this case."]
    tools_used = {tc.get("tool") for tc in trace.get("tool_calls", [])}
    for required in (
        "get_campaign_brief",
        "get_case_scopes",
        "get_deliveries_and_reports",
        "get_ad_limits",
    ):
        if required not in tools_used:
            issues.append(f"Agent trace missing required retrieval step '{required}'.")
    if evidence["ab_tests"] and "get_ab_tests" not in tools_used:
        issues.append("Case has visible completed ab_tests but trace did not invoke get_ab_tests.")
    has_vsm = any(d["video_segments"] for d in evidence["deliveries"])
    if has_vsm and "get_video_segments" not in tools_used:
        issues.append("Case has visible video_segment_metrics but trace did not invoke get_video_segments.")
    return issues


def _compare_with_gold(plan: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    """Compare a generated plan against a worked sample plan in sample_output.csv."""
    p_alloc = sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in plan["allocations_json"]
    )
    g_alloc = sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in gold["allocations_json"]
    )
    alloc_match = p_alloc == g_alloc
    unalloc_match = abs(float(plan["unallocated_budget_usd"]) - float(gold["unallocated_budget_usd"])) < 0.02

    p_dm_pairs = {(d["scope"]["scope_id"], d["ad_variant_id"]) for d in plan["decision_metrics_json"]}
    g_dm_pairs = {(d["scope"]["scope_id"], d["ad_variant_id"]) for d in gold["decision_metrics_json"]}
    dm_pairs_match = p_dm_pairs == g_dm_pairs

    p_has_cr = len(plan["creative_recommendations_json"]) > 0
    g_has_cr = len(gold["creative_recommendations_json"]) > 0
    cr_presence_match = p_has_cr == g_has_cr

    p_comp_statuses = sorted(c.get("status", "") for c in plan["comparisons_json"])
    g_comp_statuses = sorted(c.get("status", "") for c in gold["comparisons_json"])
    comp_status_match = p_comp_statuses == g_comp_statuses

    return {
        "alloc_exact_match": alloc_match,
        "unalloc_exact_match": unalloc_match,
        "dm_pairs_match": dm_pairs_match,
        "cr_presence_match": cr_presence_match,
        "comp_status_match": comp_status_match,
        "pred_alloc": p_alloc,
        "gold_alloc": g_alloc,
        "pred_unalloc": plan["unallocated_budget_usd"],
        "gold_unalloc": gold["unallocated_budget_usd"],
        "pred_comp_statuses": p_comp_statuses,
        "gold_comp_statuses": g_comp_statuses,
        "pred_cr_count": len(plan["creative_recommendations_json"]),
        "gold_cr_count": len(gold["creative_recommendations_json"]),
    }


COMPLEX_QUESTION_RE = re.compile(
    r"a/b\s+test|follow-up|future\s+test|controlled\s+test|opening-shot\s+test|two-arm|"
    r"propose\s+(?:a|one|an)\s+|sketch\s+the\s+two-arm|draft\s+a\s+controlled|design\s+a\s+(?:useful\s+)?next\s+test|"
    r"timestamp|playback\s+window|opening\s+(?:shot|scene|cut|edit)|cta\s+clicks\s+per\s+100|"
    r"peer|competitor|benchmark|borrow|bundled\s+incentive|"
    r"telugu|hindi|spanish|korean|approved\s+language|body\s+copy|"
    r"new\s+creative|creative\s+brief|write\s+a\s+testable\s+sentence|"
    r"forecast|uncertain|interval|bound|full-budget\s+alternative|no\s+partial\s+blocks|signed\s+contribution|"
    r"shared\s+cap|worst-case\s+rate",
    re.I,
)
COMPLEX_LIMIT_RE = re.compile(
    r"legible|on\s+screen|served\s+window|footage\s+that\s+actually\s+played|"
    r"body\s+copy|indivisible|no\s+partial|full\s+\$\d+\s+booking|contribution\s+is\s+\$|"
    r"each\s+arm|per\s+arm|readout\s+setup|day\s+zero|cleared\s+render",
    re.I,
)


def should_invoke_llm_judge(
    *,
    judge_mode: str,
    request: dict[str, Any],
    evidence: dict[str, Any],
    plan: dict[str, Any],
    det_violations: list[str],
    trace_issues: list[str],
    matches_standard_baseline: bool,
) -> tuple[bool, str]:
    """Decide whether a case requires qualitative Gemini judging under judge_mode."""
    if judge_mode == "all":
        return True, "judge_mode=all"
    if judge_mode == "none":
        return False, "judge_mode=none"
    # Selective mode: deterministic audit on all cases; LLM judge on complex/creative/comparison/flagged cases
    reasons: list[str] = []
    if det_violations or trace_issues:
        reasons.append("deterministic_violation")
    if not matches_standard_baseline:
        reasons.append("non_standard_allocation")
    if evidence["ab_tests"]:
        reasons.append("completed_ab_test")
    if plan.get("creative_recommendations_json"):
        reasons.append("creative_recommendations")
    if plan.get("comparisons_json"):
        reasons.append("comparisons")
    active_lim_text = " ".join(
        l["reason"] for l in evidence["ad_limits"] if l["temporal_status"] == "active"
    )
    if COMPLEX_QUESTION_RE.search(request["question"]) or COMPLEX_LIMIT_RE.search(active_lim_text):
        reasons.append("complex_or_creative_spec")
    if reasons:
        return True, ",".join(reasons)
    return False, "standard_deterministic_pass"


def evaluate_case(
    request: dict[str, Any],
    *,
    plan: dict[str, Any],
    trace: dict[str, Any] | None,
    repo: DatasetRepository,
    media_index: MediaIndex,
    client: Any,
    tracker: UsageTracker | None,
    eval_cache_dir: Path,
    model: str = DEFAULT_MODEL,
    judge_mode: str = "selective",
    gold_plan: dict[str, Any] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Evaluate one case across deterministic checks + optional Gemini HIGH-thinking rubric judge."""
    case_id = request["case_id"]
    eval_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = eval_cache_dir / f"{case_id}.json"
    if resume and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("case_id") == case_id and cached.get("overall_verdict"):
                if gold_plan is not None and "gold_comparison" not in cached:
                    cached["gold_comparison"] = _compare_with_gold(plan, gold_plan)
                return cached
        except Exception:  # noqa: BLE001
            pass

    evidence = build_case_evidence(repo, request)
    det_violations = verify_plan_deterministically(plan, evidence, repo)
    trace_issues = _audit_trace_evidence(trace, evidence)

    # Check if allocation matches deterministic baseline (informational; deviations may be valid under special rules)
    base_alloc = sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in evidence["baseline_standard_allocation"]["allocations"]
    )
    pred_alloc = sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in plan["allocations_json"]
    )
    matches_standard_baseline = base_alloc == pred_alloc

    # Collect media summaries for relevant ads so judge can check visual/timestamp claims
    relevant_ad_ids = {d["ad_id"] for d in evidence["deliveries"]}
    for pd in evidence["peer_deliveries"]:
        relevant_ad_ids.add(pd["ad_id"])
    media_used: dict[str, Any] = {}
    for aid in sorted(relevant_ad_ids):
        ad = evidence["ads"].get(aid, {})
        mp_list = split_media_paths(ad.get("media_path"))
        if len(mp_list) == 1:
            cached_m = media_index.get(mp_list[0])
            if cached_m:
                media_used[aid] = cached_m
        elif len(mp_list) > 1:
            slides = [media_index.get(m) for m in mp_list if media_index.get(m)]
            if slides:
                media_used[aid] = {"media_type": "carousel", "slides": slides}

    gold_cmp = _compare_with_gold(plan, gold_plan) if gold_plan is not None else None

    trace_steps = [tc.get("tool", "") for tc in (trace or {}).get("tool_calls", [])]
    attempt_count = len((trace or {}).get("attempts", []))

    judge_result: dict[str, Any]
    judge_usage: dict[str, Any] | None = None
    invoke_llm, judge_trigger = should_invoke_llm_judge(
        judge_mode=judge_mode,
        request=request,
        evidence=evidence,
        plan=plan,
        det_violations=det_violations,
        trace_issues=trace_issues,
        matches_standard_baseline=matches_standard_baseline,
    )

    if invoke_llm:
        judge_payload = {
            "request": request,
            "campaign_brief": evidence["campaign_brief"],
            "case_scopes": evidence["scopes"],
            "visible_ad_limits_at_cutoff": evidence["ad_limits"],
            "candidate_summaries": evidence["candidates"],
            "deliveries_at_cutoff": evidence["deliveries"],
            "ab_tests_at_cutoff": evidence["ab_tests"],
            "peer_deliveries_at_cutoff": evidence["peer_deliveries"],
            "ads": {aid: evidence["ads"][aid] for aid in sorted(relevant_ad_ids) if aid in evidence["ads"]},
            "media_analysis_by_ad": media_used,
            "baseline_standard_allocation": evidence["baseline_standard_allocation"],
            "deterministic_audit": {
                "plan_violations": det_violations,
                "trace_issues": trace_issues,
                "matches_standard_baseline": matches_standard_baseline,
                "trace_steps": trace_steps,
                "agent_attempts": attempt_count,
            },
            "agent_plan": plan,
        }
        raw, usage = call_gemini_with_retry(
            get_genai_client(),
            model=model,
            contents=json.dumps(judge_payload, ensure_ascii=False, separators=(",", ":")),
            system_instruction=JUDGE_SYSTEM_INSTRUCTION,
            thinking_level=EVALUATOR_THINKING_LEVEL,
            response_mime_type="application/json",
            temperature=0.0,
            phase="evaluator_judge",
            case_id=case_id,
            note="eval_verdict",
        )
        if tracker is not None:
            tracker.record(usage)
        judge_usage = usage.to_dict()
        try:
            judge_result = _parse_json_obj(raw)
        except Exception as e:  # noqa: BLE001
            judge_result = {
                "evidence_verdict": "WARN",
                "reasoning_verdict": "WARN",
                "decision_verdict": "WARN",
                "overall_verdict": "WARN",
                "issues": [f"Judge JSON parse failure: {e}"],
                "reason": "Deterministic checks ran, but qualitative judge JSON failed to parse.",
            }
    else:
        ev_v = "FAIL" if trace_issues or any("CUTOFF" in v or "source_id" in v for v in det_violations) else "PASS"
        dec_v = "FAIL" if any(
            k in v for v in det_violations for k in ("Budget", "Scope", "exceeds", "ineligible", "peer", "secondary limit", "remaining_capacity")
        ) else "PASS"
        rea_v = "FAIL" if (det_violations and ev_v == "PASS" and dec_v == "PASS") else ("FAIL" if det_violations else "PASS")
        overall = "FAIL" if "FAIL" in (ev_v, rea_v, dec_v) else "PASS"
        judge_result = {
            "evidence_verdict": ev_v,
            "reasoning_verdict": rea_v,
            "decision_verdict": dec_v,
            "overall_verdict": overall,
            "issues": det_violations + trace_issues,
            "reason": (
                "Passed all deterministic evidence, metric, cutoff, and constraint checks."
                if overall == "PASS"
                else f"Deterministic audit flagged {len(det_violations) + len(trace_issues)} issue(s)."
            ),
        }

    # Enforce hard deterministic FAIL override: judge cannot forgive hard cutoff/budget/cap violations
    ev_v = judge_result.get("evidence_verdict", "WARN")
    rea_v = judge_result.get("reasoning_verdict", "WARN")
    dec_v = judge_result.get("decision_verdict", "WARN")
    if trace_issues or any("CUTOFF LEAKAGE" in v for v in det_violations):
        ev_v = "FAIL"
    if det_violations:
        if any(k in v for v in det_violations for k in ("Budget", "exceeds", "ineligible", "secondary limit", "remaining_capacity", "peer")):
            dec_v = "FAIL"
        else:
            rea_v = "FAIL"
    overall = "FAIL" if "FAIL" in (ev_v, rea_v, dec_v) else ("WARN" if "WARN" in (ev_v, rea_v, dec_v) else "PASS")

    all_issues = list(dict.fromkeys(det_violations + trace_issues + list(judge_result.get("issues") or [])))
    result = {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": request["as_of"],
        "evidence_verdict": ev_v,
        "reasoning_verdict": rea_v,
        "decision_verdict": dec_v,
        "overall_verdict": overall,
        "issues": all_issues,
        "reason": " ".join(str(judge_result.get("reason", "")).split()),
        "trace_steps": trace_steps,
        "agent_attempts": attempt_count,
        "matches_standard_baseline": matches_standard_baseline,
        "llm_judged": invoke_llm,
        "judge_trigger": judge_trigger,
        "judge_usage": judge_usage,
    }
    if gold_cmp is not None:
        result["gold_comparison"] = gold_cmp

    tmp = cache_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(cache_file)
    return result


def write_evaluation_md(
    results: list[dict[str, Any]],
    *,
    report_path: Path,
    input_file: str,
    output_file: str,
    model: str,
    judge_mode: str,
) -> None:
    """Write evaluation/evaluation.md with overall summary and one verdict per case_id."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(results)
    pass_cnt = sum(1 for r in results if r["overall_verdict"] == "PASS")
    warn_cnt = sum(1 for r in results if r["overall_verdict"] == "WARN")
    fail_cnt = sum(1 for r in results if r["overall_verdict"] == "FAIL")
    judged_cnt = sum(1 for r in results if r.get("llm_judged"))

    ev_pass = sum(1 for r in results if r["evidence_verdict"] == "PASS")
    rea_pass = sum(1 for r in results if r["reasoning_verdict"] == "PASS")
    dec_pass = sum(1 for r in results if r["decision_verdict"] == "PASS")

    judge_models_used = sorted(
        {
            (r.get("judge_usage") or {}).get("model")
            for r in results
            if r.get("llm_judged") and (r.get("judge_usage") or {}).get("model")
        }
    )
    models_note = ", ".join(f"`{m}`" for m in judge_models_used) if judge_models_used else f"`{model}`"
    mode_desc = (
        f"Deterministic DB/Constraint Verifier (all {total}/{total} cases) + Selective Gemini Rubric Judge "
        f"({judged_cnt}/{total} complex/creative/comparison/flagged cases LLM-judged via {models_note})"
        if judged_cnt > 0
        else "Deterministic DB/Constraint Verifier Only"
    )

    lines = [
        "# Campaign Allocation Agent Evaluation Report",
        "",
        f"- **Generated (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Requests Evaluated**: `{input_file}` ({total} cases)",
        f"- **Evaluated Output CSV**: `{output_file}`",
        f"- **Evaluation Mode**: {mode_desc}",
        "",
        "## Summary",
        "",
        "| Metric | Count | Rate |",
        "| --- | ---: | ---: |",
        f"| **Overall PASS** | {pass_cnt} / {total} | {100.0 * pass_cnt / max(1, total):.1f}% |",
        f"| **Overall WARN** | {warn_cnt} / {total} | {100.0 * warn_cnt / max(1, total):.1f}% |",
        f"| **Overall FAIL** | {fail_cnt} / {total} | {100.0 * fail_cnt / max(1, total):.1f}% |",
        f"| Evidence Pillar PASS | {ev_pass} / {total} | {100.0 * ev_pass / max(1, total):.1f}% |",
        f"| Reasoning Pillar PASS | {rea_pass} / {total} | {100.0 * rea_pass / max(1, total):.1f}% |",
        f"| Decision Pillar PASS | {dec_pass} / {total} | {100.0 * dec_pass / max(1, total):.1f}% |",
        "",
    ]

    # If gold comparison was run (37 samples), summarize exact-match metrics
    gold_results = [r["gold_comparison"] for r in results if "gold_comparison" in r]
    if gold_results:
        n_g = len(gold_results)
        a_m = sum(1 for g in gold_results if g["alloc_exact_match"])
        u_m = sum(1 for g in gold_results if g["unalloc_exact_match"])
        d_m = sum(1 for g in gold_results if g["dm_pairs_match"])
        cr_m = sum(1 for g in gold_results if g["cr_presence_match"])
        co_m = sum(1 for g in gold_results if g["comp_status_match"])
        lines.extend(
            [
                "## Sample Worked-Plan Calibration Summary",
                "",
                "| Check vs `sample_output.csv` | Exact Match | Rate |",
                "| --- | ---: | ---: |",
                f"| Allocations (`ad_variant_id`, `scope_id`, `allocation_usd`) | {a_m} / {n_g} | {100.0 * a_m / n_g:.1f}% |",
                f"| Unallocated Budget (`unallocated_budget_usd`) | {u_m} / {n_g} | {100.0 * u_m / n_g:.1f}% |",
                f"| Decision Metrics `(scope_id, ad_variant_id)` Coverage | {d_m} / {n_g} | {100.0 * d_m / n_g:.1f}% |",
                f"| Creative Recommendations Presence | {cr_m} / {n_g} | {100.0 * cr_m / n_g:.1f}% |",
                f"| Comparisons Status Match (`analyzed`/`proposed`) | {co_m} / {n_g} | {100.0 * co_m / n_g:.1f}% |",
                "",
            ]
        )

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| Case ID | Overall | Evidence | Reasoning | Decision | Steps (Attempts) | Reason & Findings |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in results:
        steps_str = ", ".join(r["trace_steps"]) + f" ({r['agent_attempts']} pass)"
        reason_clean = r["reason"].replace("|", "\\|")
        if r["issues"]:
            issues_txt = "; ".join(i.replace("|", "\\|") for i in r["issues"][:3])
            reason_clean = f"{reason_clean} [Issues: {issues_txt}]"
        lines.append(
            f"| `{r['case_id']}` | **{r['overall_verdict']}** | {r['evidence_verdict']} | "
            f"{r['reasoning_verdict']} | {r['decision_verdict']} | `{steps_str}` | {reason_clean} |"
        )

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate agent output CSV and traces.")
    p.add_argument("--input", type=Path, default=DATASET_DIR / "marketing_requests.csv")
    p.add_argument("--output-csv", type=Path, default=REPO_ROOT / "output.csv")
    p.add_argument("--traces-dir", type=Path, default=TRACES_DIR)
    p.add_argument("--report", type=Path, default=EVAL_DIR / "evaluation.md")
    p.add_argument("--eval-cache-dir", type=Path, default=EVAL_DIR / "eval_traces")
    p.add_argument("--gold", type=Path, default=None, help="Optional worked plans CSV for calibration.")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--case-ids", type=str, default=None)
    p.add_argument(
        "--judge-mode",
        choices=["selective", "all", "none"],
        default="selective",
        help="Deterministic on all cases; 'selective' adds LLM judge on complex/creative/comparison/flagged cases.",
    )
    p.add_argument("--no-llm-judge", action="store_true", help="Alias for --judge-mode none.")
    p.add_argument("--no-resume", action="store_true", help="Re-evaluate even if cached verdict exists.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.monotonic()

    repo = DatasetRepository()
    requests = repo.load_requests(args.input)
    if args.case_ids:
        wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit is not None:
        requests = requests[: args.limit]

    judge_mode = "none" if args.no_llm_judge else args.judge_mode
    plans = _load_output_csv(args.output_csv)
    gold_plans = _load_output_csv(args.gold) if args.gold else {}
    media_index = MediaIndex(model=args.model)
    client = None if judge_mode == "none" else get_genai_client()
    tracker = UsageTracker()

    results_by_case: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_to_cid = {}
        for req in requests:
            cid = req["case_id"]
            if cid not in plans:
                raise ValueError(f"case_id={cid} missing from {args.output_csv}")
            trace_file = args.traces_dir / f"{cid}.json"
            trace = json.loads(trace_file.read_text(encoding="utf-8")) if trace_file.exists() else None
            fut = ex.submit(
                evaluate_case,
                req,
                plan=plans[cid],
                trace=trace,
                repo=repo,
                media_index=media_index,
                client=client,
                tracker=tracker,
                eval_cache_dir=args.eval_cache_dir,
                model=args.model,
                judge_mode=judge_mode,
                gold_plan=gold_plans.get(cid),
                resume=not args.no_resume,
            )
            fut_to_cid[fut] = cid

        done = 0
        for fut in as_completed(fut_to_cid):
            cid = fut_to_cid[fut]
            results_by_case[cid] = fut.result()
            done += 1
            if done % 10 == 0 or done == len(requests):
                p_cnt = sum(1 for r in results_by_case.values() if r["overall_verdict"] == "PASS")
                w_cnt = sum(1 for r in results_by_case.values() if r["overall_verdict"] == "WARN")
                f_cnt = sum(1 for r in results_by_case.values() if r["overall_verdict"] == "FAIL")
                print(
                    f"[eval] Progress {done}/{len(requests)} "
                    f"(PASS={p_cnt}, WARN={w_cnt}, FAIL={f_cnt}, elapsed={time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    ordered_results = [results_by_case[r["case_id"]] for r in requests]
    write_evaluation_md(
        ordered_results,
        report_path=args.report,
        input_file=str(args.input),
        output_file=str(args.output_csv),
        model=args.model,
        judge_mode=judge_mode,
    )

    # Print summary & any WARN/FAIL or gold diffs
    pass_c = sum(1 for r in ordered_results if r["overall_verdict"] == "PASS")
    warn_c = sum(1 for r in ordered_results if r["overall_verdict"] == "WARN")
    fail_c = sum(1 for r in ordered_results if r["overall_verdict"] == "FAIL")
    print(f"\n[eval] Done in {time.monotonic() - t0:.1f}s: PASS={pass_c}, WARN={warn_c}, FAIL={fail_c}")
    print(f"[eval] Wrote {args.report}")
    for r in ordered_results:
        if r["overall_verdict"] != "PASS":
            print(f"  [{r['overall_verdict']}] {r['case_id']}: {r['reason']} | issues={r['issues']}")
        g = r.get("gold_comparison")
        if g and not (g["alloc_exact_match"] and g["unalloc_exact_match"] and g["dm_pairs_match"] and g["cr_presence_match"] and g["comp_status_match"]):
            print(f"  [GOLD DIFF] {r['case_id']}: {g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
