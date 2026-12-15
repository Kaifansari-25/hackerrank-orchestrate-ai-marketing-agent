"""Deterministic metric calculation, constraint resolution, budget solver, and plan verifier."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any

from tools.db_tools import DatasetRepository

SHARED_CAP_ADS_RE = re.compile(r"shared\s+cap\s+covers\s+(ad_\d+)\s+and\s+(ad_\d+)\s+together", re.I)
SHARED_CAP_TERM_RE = re.compile(
    r"shared\s+cap\s+published\s+and\s+effective\s+on\s+(\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
    re.I,
)
HIST_SPEND_HALLUC_RE = re.compile(
    r"already\s+(?:been\s+)?(?:fully\s+)?(?:exhausted|exceeded|over-?spent)|"
    r"exhausted\s+by\s+(?:prior|existing|historical)\s+spend|"
    r"exceeded\s+(?:its|the)\s+(?:active\s+)?(?:scope|max_spend|\$\d+)|"
    r"-\s*\$?\d+(?:\.\d+)?\s*(?:historical|prior|existing)\s+spend",
    re.I,
)
SETTLED_ZERO_TEST_RE = re.compile(
    r"recommend\s+a\s+follow-up\s+creative\s+test\s+for\s+(ad_\d+)\s+only\s+if\s+the\s+current\s+cohort\s+has\s+a\s+settled\s+count\s+of\s+zero",
    re.I,
)
PROPOSED_TEST_REQ_RE = re.compile(
    r"propose\s+(?:a|one|an)\s+(?:single\s+|follow-up\s+|controlled\s+|approved\s+|future\s+|opening-shot\s+|delivery-message\s+)?[\w-]*\s*test|"
    r"recommend\s+(?:a|one)\s+[\w\s-]{0,30}for\s+a\s+future\s+test|"
    r"specify\s+a\s+follow-up|"
    r"draft\s+a\s+controlled\s+test|"
    r"sketch\s+the\s+two-arm|"
    r"design\s+a\s+(?:useful\s+)?next\s+test|"
    r"what\s+should\s+a\s+follow-up\s+isolate|"
    r"propose\s+one\s+follow-up\s+a/b\s+test",
    re.I,
)


def round2(val: float | None) -> float | None:
    if val is None:
        return None
    return round(float(val), 2)


def check_secondary_limit(value_pct: float | None, operator: str, limit_pct: float) -> bool | None:
    """Evaluate secondary metric limit check with floating-point tolerance."""
    if value_pct is None:
        return None
    eps = 1e-9
    if operator == "<=":
        return value_pct <= limit_pct + eps
    if operator == ">=":
        return value_pct >= limit_pct - eps
    if operator == "<":
        return value_pct < limit_pct - eps
    if operator == ">":
        return value_pct > limit_pct + eps
    raise ValueError(f"Unsupported secondary_operator: {operator}")


def select_latest_report(reports: list[dict[str, Any]], key_field: str, key_value: str) -> dict[str, Any] | None:
    """Pick the latest report (by reported_on, report_id) matching key_field == key_value."""
    matches = [r for r in reports if r[key_field] == key_value]
    if not matches:
        return None
    matches.sort(key=lambda r: (r["reported_on"], r["report_id"]))
    return matches[-1]


def expected_window_days_from_metric(metric_name: str) -> int | None:
    """Infer expected full review window if encoded in metric name (e.g. seven_day_...)."""
    m = metric_name.lower()
    if "seven_day" in m or "7_day" in m or "7d_" in m:
        return 7
    if "fourteen_day" in m or "14_day" in m:
        return 14
    if "thirty_day" in m or "30_day" in m:
        return 30
    return None


def compute_primary_metric(
    *,
    objective: str,
    spend_usd: float,
    qualifying_outcomes: int | None,
    outcome_status: str,
    outcome_value_usd: float | None,
    incentive_cost_usd: float | None,
) -> dict[str, Any]:
    """Compute standardized primary metric object matching dataset/output_json.md."""
    inc = incentive_cost_usd or 0.0

    if objective == "cost_per_outcome":
        if outcome_status == "pending":
            return {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "pending"}
        if outcome_status != "confirmed" or qualifying_outcomes is None or qualifying_outcomes <= 0:
            return {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "unavailable"}
        return {
            "name": "cost_per_outcome",
            "value": round2(spend_usd / qualifying_outcomes),
            "unit": "USD",
            "status": "confirmed",
        }

    if objective == "max_confirmed_outcomes":
        if outcome_status == "pending":
            return {"name": "max_confirmed_outcomes", "value": None, "unit": "count", "status": "pending"}
        if outcome_status != "confirmed" or qualifying_outcomes is None:
            return {"name": "max_confirmed_outcomes", "value": None, "unit": "count", "status": "unavailable"}
        return {
            "name": "max_confirmed_outcomes",
            "value": int(qualifying_outcomes),
            "unit": "count",
            "status": "confirmed",
        }

    if objective == "net_value":
        if outcome_status == "pending":
            return {"name": "net_value", "value": None, "unit": "USD", "status": "pending"}
        if outcome_status != "confirmed" or qualifying_outcomes is None or outcome_value_usd is None:
            return {"name": "net_value", "value": None, "unit": "USD", "status": "unavailable"}
        nv = qualifying_outcomes * (outcome_value_usd - inc) - spend_usd
        return {
            "name": "net_value",
            "value": round2(nv),
            "unit": "USD",
            "status": "confirmed",
        }

    raise ValueError(f"Unknown objective: {objective}")


def compute_secondary_metric(
    *,
    metric_name: str,
    operator: str,
    limit_pct: float,
    sec_report: dict[str, Any] | None,
    all_case_windows: set[int] | None = None,
) -> dict[str, Any]:
    """Compute standardized secondary metric object matching dataset/output_json.md."""
    base = {
        "name": metric_name,
        "unit": "percent",
        "operator": operator,
        "limit": limit_pct,
    }
    if sec_report is None:
        return {**base, "value": None, "status": "unavailable", "meets_limit": None}

    num = sec_report["numerator"]
    den = sec_report["denominator"]
    win = sec_report["window_days"]
    settles_on = sec_report["settles_on"]

    if num is None:
        status = "pending" if settles_on is not None else "unavailable"
        return {
            **base,
            "value": None,
            "numerator": None,
            "denominator": den,
            "window_days": win,
            "settles_on": settles_on,
            "status": status,
            "meets_limit": None,
        }

    if den is None or den <= 0:
        return {
            **base,
            "value": None,
            "numerator": num,
            "denominator": den,
            "window_days": win,
            "settles_on": settles_on,
            "status": "unavailable",
            "meets_limit": None,
        }

    raw_pct = 100.0 * num / den
    val_pct = round2(raw_pct)
    # Detect partial window: e.g., metric expects 7 days but report has smaller window_days,
    # or other deliveries in the same case for the same metric use a longer window_days.
    expected_w = expected_window_days_from_metric(metric_name)
    is_partial = False
    if expected_w is not None and win < expected_w:
        is_partial = True
    elif all_case_windows and len(all_case_windows) > 1 and win < max(all_case_windows):
        is_partial = True

    if is_partial:
        return {
            **base,
            "value": val_pct,
            "numerator": num,
            "denominator": den,
            "window_days": win,
            "settles_on": settles_on,
            "status": "partial_window",
            "meets_limit": None,
        }

    # Evaluate limit on exact unrounded ratio to avoid rounding boundary mistakes
    meets = check_secondary_limit(raw_pct, operator, limit_pct)
    return {
        **base,
        "value": val_pct,
        "numerator": num,
        "denominator": den,
        "window_days": win,
        "settles_on": settles_on,
        "status": "confirmed",
        "meets_limit": meets,
    }


def build_case_evidence(repo: DatasetRepository, request: dict[str, Any]) -> dict[str, Any]:
    """Assemble complete cutoff-clean structured evidence and deterministic calculations for a case."""
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]

    brief = repo.get_campaign_brief(campaign_id)
    scopes = repo.get_case_scopes(case_id)
    scope_map = {s["scope_id"]: s for s in scopes}
    sids = [s["scope_id"] for s in scopes]

    campaign_ads = repo.get_campaign_ads(campaign_id)
    ad_map = {a["ad_id"]: a for a in campaign_ads}

    deliveries = repo.get_deliveries_for_scopes(sids, as_of=as_of)
    # Include any ads appearing in deliveries that might not be in campaign_ads
    missing_ad_ids = [d["ad_id"] for d in deliveries if d["ad_id"] not in ad_map]
    if missing_ad_ids:
        ad_map.update(repo.get_ads_by_ids(missing_ad_ids))

    dids = [d["delivery_id"] for d in deliveries]
    outcome_by_del = repo.get_outcome_reports(dids, as_of=as_of)
    secondary_by_del = repo.get_secondary_reports(dids, as_of=as_of)
    ad_limits = repo.get_ad_limits(sids, as_of=as_of)
    ab_tests = repo.get_ab_tests(dids, as_of=as_of)
    video_segments_by_del = repo.get_video_segments(dids, as_of=as_of)
    peer_deliveries = repo.get_peer_deliveries_for_campaign(campaign_id, as_of=as_of)

    # Collect window_days observed across deliveries for request.secondary_metric
    observed_sec_windows: set[int] = set()
    for reps in secondary_by_del.values():
        latest = select_latest_report(reps, "metric", request["secondary_metric"])
        if latest is not None:
            observed_sec_windows.add(latest["window_days"])

    # Map active ad_limits by (scope_id, ad_id)
    active_limit_map: dict[tuple[str, str], dict[str, Any]] = {}
    all_limits_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for lim in ad_limits:
        key = (lim["scope_id"], lim["ad_id"])
        all_limits_map.setdefault(key, []).append(lim)
        if lim["temporal_status"] == "active":
            active_limit_map[key] = lim

    # Enrich each delivery with exact primary/secondary calculations
    delivery_records: list[dict[str, Any]] = []
    del_by_id: dict[str, dict[str, Any]] = {}
    for d in deliveries:
        did = d["delivery_id"]
        sid = d["scope_id"]
        aid = d["ad_id"]
        scope = scope_map.get(sid, {})
        ad = ad_map.get(aid, {})
        outs = outcome_by_del.get(did, [])
        secs = secondary_by_del.get(did, [])

        latest_outcome = select_latest_report(outs, "event", request["success_event"])
        if latest_outcome is None:
            out_status = "unavailable"
            qual_count = None
            out_report_id = None
            out_settles_on = None
            out_meas_def = None
        elif latest_outcome["count"] is None:
            out_status = "pending" if latest_outcome["settles_on"] else "unavailable"
            qual_count = None
            out_report_id = latest_outcome["report_id"]
            out_settles_on = latest_outcome["settles_on"]
            out_meas_def = latest_outcome["measurement_definition"]
        else:
            out_status = "confirmed"
            qual_count = int(latest_outcome["count"])
            out_report_id = latest_outcome["report_id"]
            out_settles_on = None
            out_meas_def = latest_outcome["measurement_definition"]

        latest_sec = select_latest_report(secs, "metric", request["secondary_metric"])
        primary = compute_primary_metric(
            objective=request["objective"],
            spend_usd=d["spend_usd"],
            qualifying_outcomes=qual_count,
            outcome_status=out_status,
            outcome_value_usd=request["outcome_value_usd"],
            incentive_cost_usd=request["incentive_cost_usd"],
        )
        secondary = compute_secondary_metric(
            metric_name=request["secondary_metric"],
            operator=request["secondary_operator"],
            limit_pct=request["secondary_limit_pct"],
            sec_report=latest_sec,
            all_case_windows=observed_sec_windows,
        )

        # Funnel and non-matching reports for transparency
        other_outcomes = [
            {
                "report_id": r["report_id"],
                "event": r["event"],
                "stage": r["stage"],
                "count": r["count"],
                "reported_on": r["reported_on"],
                "settles_on": r["settles_on"],
                "measurement_definition": r["measurement_definition"],
            }
            for r in outs
            if r["report_id"] != out_report_id
        ]
        other_secondaries = [
            {
                "report_id": r["report_id"],
                "metric": r["metric"],
                "numerator": r["numerator"],
                "denominator": r["denominator"],
                "window_days": r["window_days"],
                "reported_on": r["reported_on"],
                "settles_on": r["settles_on"],
            }
            for r in secs
            if latest_sec is None or r["report_id"] != latest_sec["report_id"]
        ]

        # Video playback window if segments exist
        segs = video_segments_by_del.get(did, [])
        playback_window = None
        if segs:
            min_ms = min(s["segment_start_ms"] for s in segs)
            max_ms = max(s["segment_end_ms"] for s in segs)
            playback_window = {
                "start_ms": min_ms,
                "end_ms": max_ms,
                "start_sec": round(min_ms / 1000.0, 3),
                "end_sec": round(max_ms / 1000.0, 3),
                "segment_count": len(segs),
            }

        # Useful derived analytics (claims per $100, net value per $1, cushion, +1 stress test)
        derived: dict[str, Any] = {}
        if qual_count is not None and d["spend_usd"] > 0:
            derived["outcomes_per_100_usd"] = round2(100.0 * qual_count / d["spend_usd"])
            derived["outcomes_per_usd"] = round(qual_count / d["spend_usd"], 6)
            if request["outcome_value_usd"] is not None:
                inc = request["incentive_cost_usd"] or 0.0
                nv = qual_count * (request["outcome_value_usd"] - inc) - d["spend_usd"]
                derived["net_value_usd"] = round2(nv)
                derived["net_value_per_usd_spend"] = round2(nv / d["spend_usd"])
        if secondary["status"] == "confirmed" and secondary.get("denominator"):
            num = secondary["numerator"]
            den = secondary["denominator"]
            exact_pct = 100.0 * num / den
            if request["secondary_operator"] == "<=":
                derived["secondary_cushion_pp"] = round2(request["secondary_limit_pct"] - exact_pct)
                derived["max_tolerated_numerator"] = int(math.floor(request["secondary_limit_pct"] * den / 100.0 + 1e-9))
                if num + 1 <= den:
                    plus1_pct = 100.0 * (num + 1) / den
                    derived["plus_one_event_rate_pct"] = round2(plus1_pct)
                    derived["plus_one_event_meets_limit"] = check_secondary_limit(
                        plus1_pct, request["secondary_operator"], request["secondary_limit_pct"]
                    )
            elif request["secondary_operator"] == ">=":
                derived["secondary_cushion_pp"] = round2(exact_pct - request["secondary_limit_pct"])
                if num - 1 >= 0:
                    minus1_pct = 100.0 * (num - 1) / den
                    derived["minus_one_success_rate_pct"] = round2(minus1_pct)
                    derived["minus_one_success_meets_limit"] = check_secondary_limit(
                        minus1_pct, request["secondary_operator"], request["secondary_limit_pct"]
                    )

        rec = {
            "delivery_id": did,
            "scope_id": sid,
            "scope_eligible": bool(scope.get("eligible")),
            "scope_region": scope.get("region"),
            "scope_max_spend_usd": scope.get("max_spend_usd"),
            "ad_id": aid,
            "ad_source": ad.get("ad_source", "campaign"),
            "delivery_date": d["delivery_date"],
            "spend_usd": d["spend_usd"],
            "impressions": d["impressions"],
            "clicks": d["clicks"],
            "interactions": d["interactions"],
            "video_starts": d["video_starts"],
            "qualifying_outcomes": qual_count,
            "outcome_report_id": out_report_id,
            "outcome_reported_on": latest_outcome["reported_on"] if latest_outcome else None,
            "outcome_settles_on": out_settles_on,
            "outcome_measurement_definition": out_meas_def,
            "secondary_report_id": latest_sec["report_id"] if latest_sec else None,
            "secondary_reported_on": latest_sec["reported_on"] if latest_sec else None,
            "primary": primary,
            "secondary": secondary,
            "derived": derived,
            "active_ad_limit": active_limit_map.get((sid, aid)),
            "all_visible_ad_limits": all_limits_map.get((sid, aid), []),
            "other_outcome_reports": other_outcomes,
            "other_secondary_reports": other_secondaries,
            "video_segments": segs,
            "playback_window": playback_window,
        }
        delivery_records.append(rec)
        del_by_id[did] = rec

    # Build pooled (scope_id, ad_id) summaries when multiple deliveries share (scope_id, ad_id)
    by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in delivery_records:
        by_scope_ad.setdefault((rec["scope_id"], rec["ad_id"]), []).append(rec)

    candidate_summaries: list[dict[str, Any]] = []
    for (sid, aid), group in by_scope_ad.items():
        if len(group) == 1:
            g0 = group[0]
            cand = {
                "scope_id": sid,
                "ad_id": aid,
                "scope_eligible": g0["scope_eligible"],
                "scope_max_spend_usd": g0["scope_max_spend_usd"],
                "active_ad_limit": g0["active_ad_limit"],
                "delivery_ids": [g0["delivery_id"]],
                "pooled": False,
                "spend_usd": g0["spend_usd"],
                "qualifying_outcomes": g0["qualifying_outcomes"],
                "primary": g0["primary"],
                "secondary": g0["secondary"],
                "derived": g0["derived"],
            }
        else:
            cand = _pool_deliveries(sid, aid, group, request)
        candidate_summaries.append(cand)

    # Enrich A/B tests with per-arm pooled metrics
    enriched_ab_tests: list[dict[str, Any]] = []
    for ab in ab_tests:
        enriched_arms = []
        for arm in ab["arms"]:
            arm_dels = [del_by_id[did] for did in arm["delivery_ids"] if did in del_by_id]
            if not arm_dels:
                # Could reference a delivery in another scope—load directly if needed
                enriched_arms.append({**arm, "deliveries": [], "pooled_metrics": None})
                continue
            sid0 = arm_dels[0]["scope_id"]
            aid0 = arm_dels[0]["ad_id"]
            pooled = _pool_deliveries(sid0, aid0, arm_dels, request)
            enriched_arms.append(
                {
                    **arm,
                    "scope_id": sid0,
                    "ad_id": aid0,
                    "pooled_metrics": {
                        "spend_usd": pooled["spend_usd"],
                        "qualifying_outcomes": pooled["qualifying_outcomes"],
                        "primary": pooled["primary"],
                        "secondary": pooled["secondary"],
                        "outcome_report_ids": [d["outcome_report_id"] for d in arm_dels if d["outcome_report_id"]],
                        "secondary_report_ids": [d["secondary_report_id"] for d in arm_dels if d["secondary_report_id"]],
                    },
                }
            )
        enriched_ab_tests.append(
            {
                "comparison_id": ab["comparison_id"],
                "reported_on": ab["reported_on"],
                "arms": enriched_arms,
            }
        )

    # Compute deterministic baseline greedy allocation (for standard non-block, non-creative-blocked cases)
    baseline_allocation = solve_standard_allocation(request, scopes, candidate_summaries)

    return {
        "request": request,
        "campaign_brief": brief,
        "scopes": scopes,
        "ads": {aid: ad_map[aid] for aid in sorted(ad_map)},
        "ad_limits": ad_limits,
        "deliveries": delivery_records,
        "candidates": candidate_summaries,
        "ab_tests": enriched_ab_tests,
        "peer_deliveries": peer_deliveries,
        "baseline_standard_allocation": baseline_allocation,
    }


def _pool_deliveries(
    scope_id: str,
    ad_id: str,
    group: list[dict[str, Any]],
    request: dict[str, Any],
) -> dict[str, Any]:
    """Pool spend, outcomes, and secondary numerator/denominator across multiple deliveries."""
    tot_spend = round2(sum(d["spend_usd"] for d in group)) or 0.0
    out_statuses = [d["primary"]["status"] for d in group]
    if all(d["qualifying_outcomes"] is not None for d in group):
        tot_out: int | None = sum(int(d["qualifying_outcomes"]) for d in group)
        out_status = "confirmed"
    elif any(s == "pending" for s in out_statuses):
        tot_out = None
        out_status = "pending"
    else:
        tot_out = None
        out_status = "unavailable"

    primary = compute_primary_metric(
        objective=request["objective"],
        spend_usd=tot_spend,
        qualifying_outcomes=tot_out,
        outcome_status=out_status,
        outcome_value_usd=request["outcome_value_usd"],
        incentive_cost_usd=request["incentive_cost_usd"],
    )

    sec_statuses = [d["secondary"]["status"] for d in group]
    if all(s == "confirmed" for s in sec_statuses):
        tot_num = sum(int(d["secondary"]["numerator"]) for d in group)
        tot_den = sum(int(d["secondary"]["denominator"]) for d in group)
        win = max(int(d["secondary"]["window_days"]) for d in group)
        if tot_den > 0:
            raw_pct = 100.0 * tot_num / tot_den
            secondary = {
                "name": request["secondary_metric"],
                "unit": "percent",
                "value": round2(raw_pct),
                "numerator": tot_num,
                "denominator": tot_den,
                "window_days": win,
                "operator": request["secondary_operator"],
                "limit": request["secondary_limit_pct"],
                "status": "confirmed",
                "meets_limit": check_secondary_limit(
                    raw_pct, request["secondary_operator"], request["secondary_limit_pct"]
                ),
            }
        else:
            secondary = {
                "name": request["secondary_metric"],
                "unit": "percent",
                "value": None,
                "numerator": tot_num,
                "denominator": tot_den,
                "window_days": win,
                "operator": request["secondary_operator"],
                "limit": request["secondary_limit_pct"],
                "status": "unavailable",
                "meets_limit": None,
            }
    elif any(s == "pending" for s in sec_statuses):
        secondary = {
            "name": request["secondary_metric"],
            "unit": "percent",
            "value": None,
            "operator": request["secondary_operator"],
            "limit": request["secondary_limit_pct"],
            "status": "pending",
            "meets_limit": None,
        }
    elif any(s == "partial_window" for s in sec_statuses):
        secondary = {
            "name": request["secondary_metric"],
            "unit": "percent",
            "value": None,
            "operator": request["secondary_operator"],
            "limit": request["secondary_limit_pct"],
            "status": "partial_window",
            "meets_limit": None,
        }
    else:
        secondary = {
            "name": request["secondary_metric"],
            "unit": "percent",
            "value": None,
            "operator": request["secondary_operator"],
            "limit": request["secondary_limit_pct"],
            "status": "unavailable",
            "meets_limit": None,
        }

    return {
        "scope_id": scope_id,
        "ad_id": ad_id,
        "scope_eligible": group[0]["scope_eligible"],
        "scope_max_spend_usd": group[0]["scope_max_spend_usd"],
        "active_ad_limit": group[0]["active_ad_limit"],
        "delivery_ids": [d["delivery_id"] for d in group],
        "pooled": True,
        "spend_usd": tot_spend,
        "qualifying_outcomes": tot_out,
        "primary": primary,
        "secondary": secondary,
        "derived": {},
    }


def _candidate_efficiency_score(cand: dict[str, Any], request: dict[str, Any]) -> float | None:
    """Return higher-is-better efficiency score per $1 of incremental spend, or None if ineligible."""
    if not cand["scope_eligible"]:
        return None
    if cand["secondary"]["status"] != "confirmed" or cand["secondary"]["meets_limit"] is not True:
        return None
    if cand["primary"]["status"] != "confirmed" or cand["primary"]["value"] is None:
        return None
    spend = cand["spend_usd"]
    outcomes = cand["qualifying_outcomes"]
    if spend <= 0 or outcomes is None:
        return None

    obj = request["objective"]
    if obj == "cost_per_outcome":
        if outcomes <= 0:
            return None
        # Minimize cost_per_outcome == maximize outcomes / spend
        return outcomes / spend
    if obj == "max_confirmed_outcomes":
        if outcomes <= 0:
            return None
        return outcomes / spend
    if obj == "net_value":
        nv = cand["primary"]["value"]
        if nv <= 0:
            return None
        return nv / spend
    return None


def solve_standard_allocation(
    request: dict[str, Any],
    scopes: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic greedy allocation respecting scope eligibility, scope caps, and active ad_limits.

    NOTE: This baseline ignores text-only creative compliance gates or indivisible block rules
    described in question / ad_limits.reason; the agent adjusts when those special rules apply.
    """
    budget = float(request["budget_usd"])
    if budget <= 0:
        return {"allocations": [], "unallocated_budget_usd": 0.0, "notes": "Zero budget request."}

    remaining_scope_cap: dict[str, float] = {}
    for s in scopes:
        if s["eligible"]:
            cap = s["max_spend_usd"]
            remaining_scope_cap[s["scope_id"]] = float("inf") if cap is None else float(cap)
        else:
            remaining_scope_cap[s["scope_id"]] = 0.0

    scored: list[tuple[float, str, str, dict[str, Any]]] = []
    for c in candidates:
        score = _candidate_efficiency_score(c, request)
        if score is None:
            continue
        lim = c.get("active_ad_limit")
        if lim is not None:
            if lim["max_spend_usd"] is not None and lim["max_spend_usd"] <= 0:
                continue
            if lim["remaining_capacity"] is not None and lim["remaining_capacity"] <= 0:
                continue
        scored.append((score, c["scope_id"], c["ad_id"], c))

    # Highest efficiency first; deterministic tie-break
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))

    remaining_budget = budget
    allocations: list[dict[str, Any]] = []
    for _score, sid, aid, cand in scored:
        if remaining_budget <= 1e-9:
            break
        s_cap = remaining_scope_cap.get(sid, 0.0)
        if s_cap <= 1e-9:
            continue
        lim = cand.get("active_ad_limit")
        a_cap = float(lim["max_spend_usd"]) if (lim is not None and lim["max_spend_usd"] is not None) else float("inf")
        alloc = min(remaining_budget, s_cap, a_cap)
        if alloc <= 1e-9:
            continue
        alloc_clean = int(alloc) if abs(alloc - round(alloc)) < 1e-9 else round(alloc, 2)
        allocations.append(
            {
                "ad_variant_id": aid,
                "scope": {"scope_id": sid},
                "allocation_usd": alloc_clean,
            }
        )
        remaining_budget = round(remaining_budget - alloc, 6)
        if not math.isinf(s_cap):
            remaining_scope_cap[sid] = round(s_cap - alloc, 6)

    unalloc_clean = (
        int(round(remaining_budget))
        if abs(remaining_budget - round(remaining_budget)) < 1e-6
        else round(remaining_budget, 2)
    )
    return {
        "allocations": allocations,
        "unallocated_budget_usd": unalloc_clean,
        "notes": "Standard fractional/capped greedy allocation (before any text-only creative/block gates).",
    }


def compute_test_schedule(
    *,
    start_date_iso: str,
    required_per_arm: int,
    daily_capacity_per_arm: int,
    review_days: int,
    deadline_iso: str | None = None,
) -> dict[str, Any]:
    """Deterministic calendar calculator for A/B test delivery + review settlement."""
    start = date.fromisoformat(start_date_iso)
    delivery_days = math.ceil(required_per_arm / daily_capacity_per_arm)
    total_days = delivery_days + review_days
    result_date = start + timedelta(days=total_days)
    fits_deadline = None
    if deadline_iso:
        fits_deadline = result_date <= date.fromisoformat(deadline_iso)
    return {
        "start_date": start_date_iso,
        "delivery_days": delivery_days,
        "review_days": review_days,
        "total_days": total_days,
        "result_date": result_date.isoformat(),
        "deadline": deadline_iso,
        "fits_deadline": fits_deadline,
    }


def verify_plan_deterministically(
    plan: dict[str, Any],
    evidence: dict[str, Any],
    repo: DatasetRepository,
) -> list[str]:
    """Run strict deterministic contract, cutoff, cap, and metric checks on a drafted plan.

    Returns a list of violation strings (empty list == passed all deterministic checks).
    """
    violations: list[str] = []
    req = evidence["request"]
    case_id = req["case_id"]
    as_of = req["as_of"]
    budget = float(req["budget_usd"])

    # 1. Required keys & array types
    array_fields = [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]
    for f in array_fields:
        if f not in plan or not isinstance(plan[f], list):
            violations.append(f"Field '{f}' must be a JSON array.")
    if "unallocated_budget_usd" not in plan or not isinstance(
        plan["unallocated_budget_usd"], (int, float)
    ):
        violations.append("Field 'unallocated_budget_usd' must be a number.")
    if "rationale" not in plan or not isinstance(plan["rationale"], str) or not plan["rationale"].strip():
        violations.append("Field 'rationale' must be a non-empty string.")
    if violations:
        return violations

    allocs = plan["allocations_json"]
    unalloc = float(plan["unallocated_budget_usd"])
    dms = plan["decision_metrics_json"]
    crs = plan["creative_recommendations_json"]
    comps = plan["comparisons_json"]
    evs = plan["evidence_refs_json"]

    # 2. Budget reconciliation
    if unalloc < -1e-6:
        violations.append(f"unallocated_budget_usd ({unalloc}) cannot be negative.")
    total_alloc = 0.0
    scope_map = {s["scope_id"]: s for s in evidence["scopes"]}
    cand_map = {(c["scope_id"], c["ad_id"]): c for c in evidence["candidates"]}
    active_lim_map = {
        (l["scope_id"], l["ad_id"]): l
        for l in evidence["ad_limits"]
        if l["temporal_status"] == "active"
    }
    scope_spend_used: dict[str, float] = {}
    ad_spend_used: dict[tuple[str, str], float] = {}

    for i, a in enumerate(allocs):
        if not isinstance(a, dict):
            violations.append(f"allocations_json[{i}] is not an object.")
            continue
        aid = a.get("ad_variant_id")
        scope_obj = a.get("scope")
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt = a.get("allocation_usd")
        if not aid or not sid or not isinstance(amt, (int, float)):
            violations.append(
                f"allocations_json[{i}] must have ad_variant_id, scope.scope_id, and numeric allocation_usd."
            )
            continue
        if amt <= 0:
            violations.append(
                f"allocations_json[{i}] has non-positive allocation_usd={amt}; omit unfunded placements."
            )
            continue
        total_alloc += float(amt)
        scope_spend_used[sid] = scope_spend_used.get(sid, 0.0) + float(amt)
        ad_spend_used[(sid, aid)] = ad_spend_used.get((sid, aid), 0.0) + float(amt)

        # Eligibility check
        sc = scope_map.get(sid)
        if sc is None:
            violations.append(f"Allocation references unknown scope_id '{sid}' for {case_id}.")
        elif not sc["eligible"]:
            violations.append(f"Allocation funds ineligible scope_id '{sid}'.")

        # Ad existence & peer check
        ad_obj = evidence["ads"].get(aid)
        if ad_obj is not None and ad_obj.get("ad_source") == "peer":
            violations.append(f"Allocation funds peer ad '{aid}'; only campaign ads may be funded.")

        # Secondary limit & settled check
        cand = cand_map.get((sid, aid))
        if cand is None:
            violations.append(
                f"Allocation funds ({aid}, {sid}) which has no delivery/performance record in this case."
            )
        else:
            sec = cand["secondary"]
            allows_worst_case_pending = (
                sec["status"] == "pending" and "worst-case rate" in req["question"].lower()
            )
            if sec["status"] != "confirmed" and not allows_worst_case_pending:
                violations.append(
                    f"Allocation funds ({aid}, {sid}) whose secondary metric status is '{sec['status']}' (must be 'confirmed')."
                )
            elif sec["status"] == "confirmed" and sec["meets_limit"] is not True:
                violations.append(
                    f"Allocation funds ({aid}, {sid}) which fails secondary limit ({sec['value']}% vs {sec['operator']} {sec['limit']}%)."
                )
            if cand["primary"]["status"] != "confirmed":
                # Allow net_value cases where outcome_value_usd is supplied in question/ad_limits.reason
                if not (
                    req["objective"] == "net_value"
                    and req["outcome_value_usd"] is None
                    and cand["qualifying_outcomes"] is not None
                ):
                    violations.append(
                        f"Allocation funds ({aid}, {sid}) whose primary metric status is '{cand['primary']['status']}'."
                    )

    if abs(total_alloc + unalloc - budget) > 0.02:
        violations.append(
            f"Budget mismatch: sum(allocations)={total_alloc} + unallocated={unalloc} != budget_usd={budget}."
        )

    # Scope cap & active ad_limit cap checks
    for sid, used in scope_spend_used.items():
        sc = scope_map.get(sid)
        if sc and sc["max_spend_usd"] is not None and used > float(sc["max_spend_usd"]) + 0.02:
            violations.append(
                f"Scope '{sid}' allocated ${used} exceeds scope max_spend_usd=${sc['max_spend_usd']}."
            )
    for (sid, aid), used in ad_spend_used.items():
        lim = active_lim_map.get((sid, aid))
        if lim is not None:
            if lim["max_spend_usd"] is not None and used > float(lim["max_spend_usd"]) + 0.02:
                violations.append(
                    f"({aid}, {sid}) allocated ${used} exceeds active {lim['limit_id']} max_spend_usd=${lim['max_spend_usd']}."
                )
            if lim["remaining_capacity"] is not None and lim["remaining_capacity"] <= 0:
                violations.append(
                    f"({aid}, {sid}) has remaining_capacity=0 in active {lim['limit_id']}."
                )

    # Check shared cap stated in question (latest effective date <= as_of)
    m_ads = SHARED_CAP_ADS_RE.search(req["question"])
    if m_ads:
        covered_ads = {m_ads.group(1), m_ads.group(2)}
        cap_terms = [
            (dt, float(amt))
            for dt, amt in SHARED_CAP_TERM_RE.findall(req["question"])
            if dt <= as_of
        ]
        if cap_terms:
            cap_terms.sort(key=lambda x: x[0])
            active_shared_cap = cap_terms[-1][1]
            shared_used = sum(
                float(a["allocation_usd"])
                for a in allocs
                if isinstance(a, dict) and a.get("ad_variant_id") in covered_ads and isinstance(a.get("allocation_usd"), (int, float))
            )
            if shared_used > active_shared_cap + 0.02:
                violations.append(
                    f"Combined allocation ${shared_used} across {sorted(covered_ads)} exceeds active shared cap ${active_shared_cap}."
                )

    # Guard against mistaking historical delivery_report.spend_usd as exhausting new allocation caps
    base_tot = sum(float(a["allocation_usd"]) for a in evidence["baseline_standard_allocation"]["allocations"])
    if total_alloc + 0.02 < base_tot and HIST_SPEND_HALLUC_RE.search(plan["rationale"]):
        violations.append(
            "Historical delivery_report.spend_usd NEVER deducts from or exhausts scope.max_spend_usd or ad_limits.max_spend_usd; allocate today's NEW budget up to the active caps."
        )

    # 3. decision_metrics_json checks
    valid_statuses = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
    for i, dm in enumerate(dms):
        if not isinstance(dm, dict):
            violations.append(f"decision_metrics_json[{i}] is not an object.")
            continue
        p = dm.get("primary")
        s = dm.get("secondary")
        if not isinstance(p, dict) or not isinstance(s, dict):
            violations.append(f"decision_metrics_json[{i}] must contain primary and secondary objects.")
            continue
        if p.get("status") not in valid_statuses:
            violations.append(f"decision_metrics_json[{i}].primary.status invalid: {p.get('status')}.")
        if s.get("status") not in valid_statuses:
            violations.append(f"decision_metrics_json[{i}].secondary.status invalid: {s.get('status')}.")
        # Pending must use null, not 0
        if p.get("status") == "pending" and p.get("value") is not None:
            violations.append(f"decision_metrics_json[{i}].primary is pending so value must be null.")
        if s.get("status") == "pending" and (s.get("value") is not None or s.get("meets_limit") is not None):
            violations.append(
                f"decision_metrics_json[{i}].secondary is pending so value and meets_limit must be null."
            )
        # Cross-check against ground-truth candidate if same (scope_id, ad_id) and not projected
        sid = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
        aid = dm.get("ad_variant_id")
        cand = cand_map.get((sid, aid))
        if cand is not None and p.get("status") != "projected":
            gt_p = cand["primary"]
            gt_s = cand["secondary"]
            if p.get("status") != gt_p["status"]:
                # Allow net_value when CSV omitted outcome_value_usd (supplied in question or ad_limits)
                if not (req["objective"] == "net_value" and req["outcome_value_usd"] is None and p.get("status") == "confirmed"):
                    violations.append(
                        f"decision_metrics_json[{i}] ({aid}, {sid}) primary.status={p.get('status')} != expected {gt_p['status']}."
                    )
            elif gt_p["value"] is not None and p.get("value") is not None:
                if abs(float(p["value"]) - float(gt_p["value"])) > 0.05:
                    violations.append(
                        f"decision_metrics_json[{i}] ({aid}, {sid}) primary.value={p['value']} != expected {gt_p['value']}."
                    )
            if s.get("status") != gt_s["status"]:
                violations.append(
                    f"decision_metrics_json[{i}] ({aid}, {sid}) secondary.status={s.get('status')} != expected {gt_s['status']}."
                )
            elif gt_s["value"] is not None and s.get("value") is not None:
                if abs(float(s["value"]) - float(gt_s["value"])) > 0.05:
                    violations.append(
                        f"decision_metrics_json[{i}] ({aid}, {sid}) secondary.value={s['value']} != expected {gt_s['value']}."
                    )
            if s.get("meets_limit") != gt_s["meets_limit"]:
                violations.append(
                    f"decision_metrics_json[{i}] ({aid}, {sid}) secondary.meets_limit={s.get('meets_limit')} != expected {gt_s['meets_limit']}."
                )

    # Ensure every eligible-scope candidate with deliveries is included in decision_metrics_json
    dm_pairs = {
        ((dm.get("scope") or {}).get("scope_id"), dm.get("ad_variant_id"))
        for dm in dms
        if isinstance(dm, dict) and isinstance(dm.get("scope"), dict)
    }
    for (sid, aid), cand in cand_map.items():
        if cand["scope_eligible"] and (sid, aid) not in dm_pairs:
            violations.append(
                f"decision_metrics_json is missing eligible-scope candidate ({aid}, {sid}); include all eligible scopes with deliveries (even if max_spend_usd is 0)."
            )

    # 4. comparisons_json schema & test budget check
    if evidence["ab_tests"] and not any(isinstance(c, dict) and c.get("status") == "analyzed" for c in comps):
        violations.append(
            "Case has completed visible ab_tests, so comparisons_json must include a status='analyzed' entry."
        )
    if PROPOSED_TEST_REQ_RE.search(req["question"]) and not any(
        isinstance(c, dict) and c.get("status") == "proposed" for c in comps
    ):
        violations.append(
            "Request asks to propose/design a future or follow-up test, so comparisons_json must include a status='proposed' entry."
        )

    # Conditional settled-zero test rule: pending (null) != settled count of 0
    m_sz = SETTLED_ZERO_TEST_RE.search(req["question"])
    if m_sz:
        target_ad = m_sz.group(1)
        elig_target_cands = [
            c for c in evidence["candidates"] if c["scope_eligible"] and c["ad_id"] == target_ad
        ]
        if elig_target_cands:
            is_settled_zero = any(c["qualifying_outcomes"] == 0 for c in elig_target_cands)
            if not is_settled_zero:
                if crs or any(isinstance(c, dict) and c.get("status") == "proposed" for c in comps):
                    violations.append(
                        f"Account note allows a follow-up creative test for {target_ad} ONLY if it has a settled count of zero; its outcome is pending (null), so creative_recommendations_json and proposed comparisons_json must be []."
                    )
    for i, comp in enumerate(comps):
        if not isinstance(comp, dict):
            violations.append(f"comparisons_json[{i}] is not an object.")
            continue
        st = comp.get("status")
        if st not in ("analyzed", "proposed"):
            violations.append(f"comparisons_json[{i}].status must be 'analyzed' or 'proposed', got {st!r}.")
        for lf in ("arms", "varied", "held_fixed"):
            v = comp.get(lf)
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                violations.append(f"comparisons_json[{i}].{lf} must be a list of strings.")
        if st == "analyzed":
            if not comp.get("comparison_id"):
                violations.append(f"comparisons_json[{i}] analyzed comparison must include comparison_id.")
            if not comp.get("finding"):
                violations.append(f"comparisons_json[{i}] analyzed comparison must include finding.")
        elif st == "proposed":
            if comp.get("comparison_id") is not None:
                violations.append(f"comparisons_json[{i}] proposed comparison must set comparison_id to null.")
            if not comp.get("decision_rule"):
                violations.append(f"comparisons_json[{i}] proposed comparison must include decision_rule.")
            if "available_for_test_usd" in comp and comp["available_for_test_usd"] is not None:
                if abs(float(comp["available_for_test_usd"]) - unalloc) > 0.02:
                    violations.append(
                        f"comparisons_json[{i}].available_for_test_usd ({comp['available_for_test_usd']}) != unallocated_budget_usd ({unalloc})."
                    )
            if (
                "estimated_cost_usd" in comp
                and comp["estimated_cost_usd"] is not None
                and "available_for_test_usd" in comp
                and comp["available_for_test_usd"] is not None
                and "fits_budget" in comp
                and comp["fits_budget"] is not None
            ):
                expected_fits = float(comp["estimated_cost_usd"]) <= float(comp["available_for_test_usd"]) + 1e-6
                if bool(comp["fits_budget"]) != expected_fits:
                    violations.append(
                        f"comparisons_json[{i}].fits_budget={comp['fits_budget']} contradicts estimated_cost_usd={comp['estimated_cost_usd']} vs available={comp['available_for_test_usd']}."
                    )

    # 5. creative_recommendations_json schema
    for i, cr in enumerate(crs):
        if not isinstance(cr, dict):
            violations.append(f"creative_recommendations_json[{i}] is not an object.")
            continue
        if "ad_variant_id" not in cr or not cr.get("element") or not cr.get("proposed_change"):
            violations.append(
                f"creative_recommendations_json[{i}] must include ad_variant_id (or null), element, and proposed_change."
            )

    # 6. Cutoff leakage & valid source_id check
    post_cutoff_ids = repo.get_post_cutoff_source_ids(case_id, as_of)
    valid_ids = repo.get_all_valid_source_ids(req)
    cited_ids: list[str] = []
    for i, ev in enumerate(evs):
        if not isinstance(ev, dict) or not ev.get("source_id") or not ev.get("detail"):
            violations.append(f"evidence_refs_json[{i}] must have non-empty source_id and detail.")
            continue
        sid_ref = str(ev["source_id"]).strip()
        cited_ids.append(sid_ref)
        if sid_ref in post_cutoff_ids:
            violations.append(f"CUTOFF LEAKAGE: evidence_refs_json cites post-cutoff source_id '{sid_ref}'.")
        elif sid_ref not in valid_ids:
            violations.append(f"evidence_refs_json cites invalid or out-of-scope source_id '{sid_ref}'.")

    # Also check rationale/comparisons for any accidental mention of post-cutoff IDs
    full_text = plan["rationale"] + " " + str(comps) + " " + str(crs)
    for pid in post_cutoff_ids:
        if pid in full_text:
            violations.append(f"CUTOFF LEAKAGE: plan text references post-cutoff record '{pid}'.")

    return violations
