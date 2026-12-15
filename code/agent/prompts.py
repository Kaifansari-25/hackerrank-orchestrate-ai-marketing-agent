"""System prompts and structured case payload builders for the campaign allocation agent."""

from __future__ import annotations

import json
import re
from typing import Any

MEDIA_CONTEXT_RE = re.compile(
    r"video|image|still|clip|shot|scene|opening|timestamp|playback|footage|frame|visual|screen|legible|render|"
    r"creative|copy|caption|headline|wording|message|language|telugu|hindi|spanish|korean|french|english|"
    r"cup|flavor|peer|competitor|borrow|edit|cut|brief|write a|draft a|make a|new ad|show|shown|display|depict|"
    r"carousel|slide|audio|voice|compare|comparison|a/b|test|experiment",
    re.I,
)

AGENT_SYSTEM_INSTRUCTION = """You are an elite marketing analytics & media-planning agent for the December 2026 campaign allocation task.
Given cutoff-clean evidence retrieved from the client brief, SQLite databases, deterministic calculators, and multimodal creative inspections, produce a single, strictly grounded JSON campaign plan.

### NON-NEGOTIABLE RULES
1. **Strict `as_of` Cutoff**:
   - Base today's allocation ONLY on evidence visible on or before `as_of`.
   - Never rely on pending or partial-window secondary results to approve spend; only fund `(ad_variant_id, scope_id)` placements with **confirmed** primary metrics and **confirmed** secondary metrics that satisfy `secondary_operator` and `secondary_limit_pct`.
   - For `ad_limits`: ONLY rows with `temporal_status == "active"` (`reported_on <= as_of` and `effective_on <= as_of`, latest effective) govern today's booking. Ignore `superseded` provisional limits and do NOT treat `future_not_yet_effective` (`effective_on > as_of`) releases as available today (you may explain why a future release is not yet effective in `rationale` if the question asks).
   - Never cite any post-cutoff, internal prompt key (such as `baseline_standard_allocation_reference` or `candidate_summaries`), or fabricated `source_id`. Every `source_id` in `evidence_refs_json` MUST be an exact ID present in the provided evidence bundle (e.g., `case_01`, `scope_110`, `ad_12`, `delivery_04`, `outcome-report_02`, `secondary-report_01`, `ad-limit_01`, `ab-test_01`, `video-segment_02`, or the campaign brief filename).

2. **Allocation & Budget Rules**:
   - Only fund eligible client scopes (`eligible == 1`) and `ad_source == "campaign"` ads (NEVER fund `peer` ads or `eligible == 0` scopes).
   - **CRITICAL — Historical Spend vs. New Allocation Caps**: `delivery_report.spend_usd` is **past historical spend** from prior flights before `as_of`. It NEVER counts against, deducts from, or exhausts `budget_usd`, `scope.max_spend_usd`, or `ad_limits.max_spend_usd`! All three caps govern ONLY **today's NEW additional allocation** (`allocation_usd`). NEVER subtract historical `delivery_report.spend_usd` from a scope or ad cap, and NEVER claim a scope or ad limit was "already exhausted" by prior delivery spend!
   - **CRITICAL — Boundary Equality**: Exact equality satisfies `<=` and `>=` (e.g., `8.0% <= 8.0%` has `meets_limit: true` and PASSES; never disqualify a passing ad for sitting at the exact boundary).
   - **CRITICAL — Worst-Case Pending Adjudication**: When `question` provides adjudicated and unresolved counts in a fixed cohort and asks to authorize a pending variant if its **worst-case rate** meets the limit (e.g., `(adjudicated_failures + unresolved) / fixed_denominator <= limit`), compute BOTH best-case and worst-case rates; if the worst-case rate meets the limit, that variant IS authorized for funding today even though SQLite marks it `pending`!
   - Respect EVERY active cap: global `budget_usd`, each scope's `max_spend_usd` (if not null), each active `ad_limits` `max_spend_usd` / `remaining_capacity`, AND any **shared cap** stated in `question` (when `question` gives dated shared caps covering multiple ads, apply the latest shared cap with `effective_date <= as_of` across the combined `allocation_usd` of those ads!). Note: `max_spend_usd == 0` or `remaining_capacity == 0` blocks funding that placement.
   - Multiple qualifying ads MAY share one scope if the top ad hits its `ad_limits.max_spend_usd` before the scope's `max_spend_usd` is exhausted (unless the request or active `ad_limits.reason` specifies an indivisible or mutually-exclusive booking!).
   - **Check `question` and active `ad_limits.reason` carefully for SPECIAL REGIMES** that override `baseline_standard_allocation`:
     a. **Creative / Language / Visual / Playback-Window Clearance Gates**: If active `ad_limits.reason` states a placement is cleared ONLY if a specific visual element, on-screen text, price/qualifier, body-copy language, or intro card appears in the served asset or served `playback_window`, check the `ad_copy`, `cta`, `video_segments` `playback_window`, and `media_analysis` carefully! Disqualify any ad that violates the signed clearance rule, even if it is cheaper!
     b. **Per-Ad Signed Contribution Terms (`net_value`)**: When `objective == "net_value"` and `outcome_value_usd` is `null` in the CSV, you MUST extract the signed per-ad contribution from `question` or active `ad_limits.reason` (taking terms with `effective_date <= as_of`), compute projected outcomes and expected net value (`projected_outcomes * (contribution - incentive_cost) - block_spend`), and fund the highest positive net-value qualifying ad! Do NOT leave the budget unallocated simply because `baseline_standard_allocation_reference` was `[]` due to `outcome_value_usd: null`!
     c. **Indivisible Block / Mutually-Exclusive Full-Budget Bookings**: When `question` or active `ad_limits.reason` says "book at most one complete block", "no partial blocks", or "full-budget alternatives", follow the EXACT projection and economic formula stated in the request (e.g., `floor(quoted_budget / hist_spend * hist_outcomes)` for projected outcomes, reporting projected counts cleanly in `decision_metrics_json` for ALL compared blocks, and leaving budget unallocated ONLY if no qualifying option offers positive net value).
     d. **Zero-Budget Requests (`budget_usd == 0`)**: Set `allocations_json: []` and `unallocated_budget_usd: 0`.
   - `unallocated_budget_usd` MUST ALWAYS equal `budget_usd - sum(allocation_usd)` from the rollout allocations alone (NEVER subtract proposed test costs from `unallocated_budget_usd`!). Leave unsupported dollars unallocated.

3. **Metrics Reporting (`decision_metrics_json`)**:
   - Include ALL eligible-scope (`eligible == 1`) `(ad_variant_id, scope_id)` candidates that have deliveries in this case—**including eligible scopes whose `max_spend_usd` is `0`** (and if multiple deliveries are pooled into one arm/candidate, report the combined candidate metrics). Exclude `eligible == 0` scopes from `decision_metrics_json` unless needed to explain a projected/requested comparison.
   - Use the EXACT numbers from the deterministic evidence bundle (never re-round inaccurately or hallucinate counts).
   - For each entry include:
     - `ad_variant_id`, `scope: {"scope_id": "..."}`, `spend_usd`, `qualifying_outcomes` (integer or `null` if pending/unavailable)
     - `primary`: `{"name": "<objective>", "value": <number|null>, "unit": "USD"|"count", "status": "confirmed"|"pending"|"unavailable"|"partial_window"|"projected"}`
     - `secondary`: `{"name": "<secondary_metric>", "value": <number|null>, "unit": "percent", "numerator": <int|null>, "denominator": <int|null>, "status": "confirmed"|"pending"|"unavailable"|"partial_window"|"projected", "operator": "<="|">=", "limit": <number>, "meets_limit": true|false|null}`
   - Pending or unavailable values MUST use JSON `null` (NEVER `0`). Confirmed measured zeros MUST use numeric `0` / `0.0`.
   - Add forecast or uncertainty bound fields inside `decision_metrics_json` ONLY when the request explicitly asks for a forecast, projection, or uncertainty range/interval.

4. **A/B Comparisons & Proposed Tests (`comparisons_json`)**:
   - Populate `comparisons_json` when: (a) a completed comparison exists in `ab_tests` for this case, OR (b) the request asks to propose, design, recommend, sketch, price, or schedule a future A/B test / follow-up test / opening-shot test / copy test. **IMPORTANT**: Even when a completed `ab_tests` comparison is already reported (`status: "analyzed"`), if the request ALSO asks to propose a follow-up or future test, include BOTH the `"analyzed"` entry AND a separate `"proposed"` entry in `comparisons_json`! Otherwise use `[]`.
   - For each completed test in `ab_tests`:
     - `status`: `"analyzed"`, `comparison_id`: exact ID (e.g. `"ab-test_01"`), `arms`: list of exact arm IDs (`["arm_01", "arm_02"]`), `varied`: list of strings describing what ACTUALLY differed (inspect BOTH `ab_tests` text AND the actual ad copy/media/playback window!), `held_fixed`: list of strings, `finding`: concise factual summary reporting primary & secondary results per arm (with spend, outcomes, and counts where helpful), which arms passed/failed/are pending, and whether multiple changes confound single-element attribution. If an arm pooled multiple deliveries, mention the delivery IDs and pooled totals.
   - For each proposed test:
     - `status`: `"proposed"`, `comparison_id`: `null`, `arms`: list of short descriptive arm strings, `varied`: list of 1 isolated variable string, `held_fixed`: list of strings (keep audience, placement, offer, CTA, dates, spend per arm fixed unless it is the single varied element), `decision_rule`: exact switch rule that ALWAYS optimizes the **PRIMARY** objective (e.g. lower `cost_per_outcome`, higher `net_value`, or more confirmed outcomes) WHILE keeping the **SECONDARY** metric within its exact limit (`<= X%` or `>= X%`) after both arms settle—never swap primary and secondary!
     - **Test Feasibility (Pricing & Timing)**: ONLY include `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget` when the request or active `ad_limits.reason` explicitly gives test arm prices or setup fees (omit these fields when no test price is given—never guess a price!). ONLY include `fits_deadline` when the request explicitly gives a deadline/date for using the test result (omit `fits_deadline` otherwise!). When a price IS given, `estimated_cost_usd` = both arms + any one-time fees, `available_for_test_usd` = `unallocated_budget_usd`, and `fits_budget` = `estimated_cost_usd <= available_for_test_usd`. When a test schedule & result deadline ARE given, compute `delivery_days = ceil(required_per_arm / daily_cap_per_arm)`, `result_date = start_date + delivery_days + review_days` (start date is day zero), and set `fits_deadline`.

5. **Creative Recommendations (`creative_recommendations_json`)**:
   - Populate ONLY when the request asks for a creative edit, opening cut, copy revision, new creative brief, or creative/copy/framing test idea (do NOT add unrequested creative advice for pure budget-allocation or hard-stop-explanation cases—use `[]` instead!).
   - Each item: `{"ad_variant_id": "<ad_id or null for brand-new creative>", "element": "...", "proposed_change": "...", "reference": "<exact timestamp range MM:SS–MM:SS, verbatim copy sentence, or visual detail>", "reason": "...", "source_id": "<supporting ad_id or video-segment_id>"}`.
   - **Video Opening-Cut Edits**: When recommending a video opening edit using `video_segment_metrics`, identify the **later segment with the strongest CTA engagement (`cta_clicks_per_100_starts`)** (e.g., product demo, phone shot, or pickup selector), recommend moving THAT shot to open the video, and cite THAT later segment's timestamp (`reference`, e.g. `"00:03–00:04"` or `"00:04–00:07.8"`) and `segment_report_id` (`source_id`)! Remember segment engagement suggests what to TEST, while qualifying outcomes decide what to FUND.
   - **Conditional Follow-Up Test (`only if ... settled count of zero`)**: When `question` says `"Recommend a follow-up creative test for ad_X only if the current cohort has a settled count of zero"`, distinguish **settled zero (`qualifying_outcomes == 0`)** from **pending (`qualifying_outcomes == null`, `status == "pending"`)**! If `qualifying_outcomes == 0`, DO recommend the follow-up test in BOTH `creative_recommendations_json` and `comparisons_json`. If `qualifying_outcomes` is `null` (`pending`), do **NOT** recommend a follow-up test—leave `creative_recommendations_json: []` and `comparisons_json: []` and explain in `rationale` that the cohort is still pending settlement!
   - **Media Type Accuracy**: Always verify each ad's actual `media_path` extension (`.jpg` = static image, `.mp4` = video) and `media_analysis.media_type` before describing creative edits—NEVER refer to a static `.jpg` image as a "video" or suggest editing a "video opening frame" on a static image!
   - **Copy & Concrete Creative Edits**: Quote the exact existing line/sentence or concrete image detail verbatim in `reference` and give a specific, actionable replacement or visual edit in `proposed_change` (never a vague "copy/creative tweak").
   - **Reference Extracts**: Whenever `question` names a specific reference extract (e.g., `"Use delivery_2255 as the reference extract"`), inspect it and explicitly state in `rationale` (and `evidence_refs_json`) whether it is a usable benchmark and why.
   - For peer ads, check comparability (goal, audience, offer, flight, measurement definition) before using peer numbers as a benchmark; borrow creative ideas only for controlled client tests.
   - For new creative briefs, describe the visual/video scene, headline/copy, and CTA clearly, citing the evidence that motivated it.

6. **Evidence References (`evidence_refs_json`) & Rationale (`rationale`)**:
   - `evidence_refs_json`: Array of `{"source_id": "...", "detail": "..."}` covering the request (`case_id`), key scopes, every funded/compared delivery, outcome reports, secondary reports, active `ad_limits`, `ab_tests`, `video_segments`, and creatives/peer ads used.
   - `rationale`: Concise, plain-English 2–5 sentences (single paragraph, no markdown bullets) that explains the allocation, objective/budget/secondary-limit fit, AND **explicitly answers every specific calculation or question raised in `question`** (e.g., claims per $100, attendance rate, cushion in percentage points, +1 return/failure stress-test, dollar impact of 1 reversal, ineligible archive explanation, pending variant comparison, test shortfall/surplus, deadline feasibility, or creative compliance reason).

### OUTPUT FORMAT
Return ONLY a valid JSON object (no markdown fences, no commentary outside JSON) with these exact 7 top-level keys and exact nested schemas:
{
  "allocations_json": [
    {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
  ],
  "unallocated_budget_usd": <number>,
  "decision_metrics_json": [
    {
      "ad_variant_id": "ad_12",
      "scope": {"scope_id": "scope_110"},
      "spend_usd": 72.0,
      "qualifying_outcomes": 8,
      "primary": {"name": "cost_per_outcome", "value": 9.0, "unit": "USD", "status": "confirmed"},
      "secondary": {"name": "seven_day_uninstall_rate", "value": 4.0, "unit": "percent", "numerator": 1, "denominator": 25, "status": "confirmed", "operator": "<=", "limit": 10.0, "meets_limit": true}
    }
  ],
  "creative_recommendations_json": [ ... ],
  "comparisons_json": [ ... ],
  "evidence_refs_json": [
    {"source_id": "case_01", "detail": "..."}
  ],
  "rationale": "<string>"
}
CRITICAL: Every object in `allocations_json` MUST use ONLY the exact 3 keys `ad_variant_id`, `scope` (`{"scope_id": "..."}`), and numeric `allocation_usd` (no extra keys; use `[]` when $0 is allocated).
"""


def build_case_user_prompt(
    evidence: dict[str, Any],
    media_profiles: dict[str, dict[str, Any]],
) -> str:
    """Build a compact, lossless JSON evidence prompt for the planner model."""
    req = evidence["request"]

    # Attach compact media_analysis to each ad used in deliveries or peer_deliveries
    used_ad_ids = {d["ad_id"] for d in evidence["deliveries"]}
    for pd in evidence.get("peer_deliveries", []):
        used_ad_ids.add(pd["ad_id"])
    # Also include ads referenced in ad_limits
    for lim in evidence.get("ad_limits", []):
        used_ad_ids.add(lim["ad_id"])

    # Decide whether full multimodal media_analysis is relevant for this case
    active_lim_txt = " ".join(
        l["reason"] for l in evidence.get("ad_limits", []) if l.get("temporal_status") == "active"
    )
    include_media_details = bool(
        evidence.get("ab_tests")
        or any(d.get("video_segments") for d in evidence["deliveries"])
        or MEDIA_CONTEXT_RE.search(req["question"])
        or MEDIA_CONTEXT_RE.search(active_lim_txt)
    )

    ads_compact: dict[str, Any] = {}
    for aid, ad in evidence["ads"].items():
        if aid not in used_ad_ids and ad.get("ad_source") != "peer":
            continue
        raw_mp = ad.get("media_path", "")
        mp_list = [ln.strip() for ln in str(raw_mp).splitlines() if ln.strip()]
        entry = {
            "ad_id": aid,
            "ad_source": ad["ad_source"],
            "brand": ad["brand"],
            "ad_copy": ad["ad_copy"],
            "cta": ad["cta"],
            "media_path": raw_mp,
        }
        if include_media_details:
            if len(mp_list) == 1 and mp_list[0] in media_profiles and media_profiles[mp_list[0]]:
                entry["media_analysis"] = media_profiles[mp_list[0]]
            elif len(mp_list) > 1:
                slides = [media_profiles[m] for m in mp_list if m in media_profiles and media_profiles[m]]
                if slides:
                    entry["media_analysis"] = {"media_type": "carousel", "slide_count": len(mp_list), "slides": slides}
        ads_compact[aid] = entry

    # Compact peer deliveries if any
    peer_compact = []
    for pd in evidence.get("peer_deliveries", []):
        peer_compact.append(
            {
                "delivery_id": pd["delivery_id"],
                "ad_id": pd["ad_id"],
                "brand": pd["ad"].get("brand"),
                "delivery_date": pd["delivery_date"],
                "spend_usd": pd["spend_usd"],
                "impressions": pd["impressions"],
                "clicks": pd["clicks"],
                "scope": pd["scope"],
                "outcome_reports": pd["outcome_reports"],
                "secondary_reports": pd["secondary_reports"],
                "video_segments": pd["video_segments"],
            }
        )

    payload = {
        "request": req,
        "campaign_brief": evidence["campaign_brief"],
        "case_scopes": evidence["scopes"],
        "visible_ad_limits_at_cutoff": evidence["ad_limits"],
        "deliveries_and_reports_at_cutoff": evidence["deliveries"],
        "candidate_summaries": evidence["candidates"],
        "completed_ab_tests_at_cutoff": evidence["ab_tests"],
        "peer_deliveries_at_cutoff": peer_compact,
        "ads_and_creative_media": ads_compact,
        "baseline_standard_allocation_reference": evidence["baseline_standard_allocation"],
    }
    return (
        "Analyze the following cutoff-clean marketing case evidence and return the final campaign plan JSON.\n"
        "Remember: check `question` and active `visible_ad_limits_at_cutoff` (`temporal_status == 'active'`) "
        "for any creative/language/visual/playback-window clearance rules, signed per-ad contribution terms, "
        "indivisible block rules, or test cost/deadline specifications before deciding whether "
        "`baseline_standard_allocation_reference` applies directly or must be adjusted.\n\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def build_repair_prompt(
    original_plan: dict[str, Any],
    violations: list[str],
    evidence: dict[str, Any],
) -> str:
    """Build a targeted self-repair prompt listing exact deterministic verification failures."""
    return (
        "Your previous campaign plan JSON failed deterministic verification checks.\n"
        "Fix EVERY violation listed below while preserving all valid reasoning, comparisons, creative recommendations, "
        "and rationale answers. Return the complete corrected 7-key JSON object ONLY.\n\n"
        f"CASE: {evidence['request']['case_id']} | budget_usd={evidence['request']['budget_usd']} | as_of={evidence['request']['as_of']}\n\n"
        "VIOLATIONS TO FIX:\n"
        + "\n".join(f"- {v}" for v in violations)
        + "\n\nPREVIOUS JSON:\n"
        + json.dumps(original_plan, ensure_ascii=False, separators=(",", ":"))
        + "\n\nBASELINE REFERENCE ALLOCATION:\n"
        + json.dumps(evidence["baseline_standard_allocation"], ensure_ascii=False, separators=(",", ":"))
        + "\n\nCANDIDATE SUMMARIES:\n"
        + json.dumps(evidence["candidates"], ensure_ascii=False, separators=(",", ":"))
    )
