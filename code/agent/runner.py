"""Single-case agent runner with tool logging, deterministic verification, self-repair, and trace persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai

from agent.prompts import AGENT_SYSTEM_INSTRUCTION, build_case_user_prompt, build_repair_prompt
from config import (
    DEFAULT_MODEL,
    PLANNER_THINKING_LEVEL,
    TRACES_DIR,
    CallUsage,
    UsageTracker,
    call_gemini_with_retry,
    get_genai_client,
)
from tools.db_tools import DatasetRepository, split_media_paths
from tools.math_tools import build_case_evidence, verify_plan_deterministically
from tools.media_tools import MediaIndex


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


def _normalize_number(val: Any) -> int | float:
    f = float(val)
    if abs(f - round(f)) < 1e-6:
        return int(round(f))
    return round(f, 2)


def _normalize_plan(plan: dict[str, Any], case_id: str) -> dict[str, Any]:
    """Ensure clean types and compact formatting for all 7 output columns."""
    out = dict(plan)
    out["case_id"] = case_id
    if "unallocated_budget_usd" in out and isinstance(out["unallocated_budget_usd"], (int, float)):
        out["unallocated_budget_usd"] = _normalize_number(out["unallocated_budget_usd"])
    if isinstance(out.get("allocations_json"), list):
        clean_allocs = []
        for a in out["allocations_json"]:
            if isinstance(a, dict) and isinstance(a.get("allocation_usd"), (int, float)):
                scope_obj = a.get("scope")
                sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
                if a.get("ad_variant_id") and sid:
                    clean_allocs.append(
                        {
                            "ad_variant_id": a["ad_variant_id"],
                            "scope": {"scope_id": sid},
                            "allocation_usd": _normalize_number(a["allocation_usd"]),
                        }
                    )
                    continue
            clean_allocs.append(a)
        out["allocations_json"] = clean_allocs
    if isinstance(out.get("rationale"), str):
        # Single-line clean rationale
        out["rationale"] = " ".join(out["rationale"].split())
    return out


def run_case(
    request: dict[str, Any],
    *,
    repo: DatasetRepository,
    media_index: MediaIndex,
    client: genai.Client,
    tracker: UsageTracker | None = None,
    traces_dir: Path | None = None,
    model: str = DEFAULT_MODEL,
    max_repairs: int = 2,
    resume: bool = True,
) -> dict[str, Any]:
    """Run the full tool-retrieval -> planning -> deterministic verification loop for one case."""
    case_id = request["case_id"]
    out_dir = traces_dir or TRACES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{case_id}.json"

    if resume and trace_path.exists():
        try:
            cached_trace = json.loads(trace_path.read_text(encoding="utf-8"))
            if cached_trace.get("status") == "ok" and cached_trace.get("plan"):
                return cached_trace
        except Exception:  # noqa: BLE001
            pass

    started_at = datetime.now(timezone.utc).isoformat()
    tool_calls: list[dict[str, Any]] = []
    case_usages: list[CallUsage] = []

    # Step 1: Execute deterministic retrieval tools with strict as_of cutoff
    evidence = build_case_evidence(repo, request)
    tool_calls.append(
        {
            "tool": "get_campaign_brief",
            "args": {"campaign_id": request["campaign_id"]},
            "result_summary": {
                "brief_file": evidence["campaign_brief"]["brief_file"],
                "chars": len(evidence["campaign_brief"]["content"]),
            },
        }
    )
    tool_calls.append(
        {
            "tool": "get_case_scopes",
            "args": {"case_id": case_id},
            "result_summary": {
                "total_scopes": len(evidence["scopes"]),
                "eligible_scope_ids": [s["scope_id"] for s in evidence["scopes"] if s["eligible"]],
                "ineligible_scope_ids": [s["scope_id"] for s in evidence["scopes"] if not s["eligible"]],
            },
        }
    )
    tool_calls.append(
        {
            "tool": "get_deliveries_and_reports",
            "args": {
                "case_id": case_id,
                "as_of": request["as_of"],
                "success_event": request["success_event"],
                "secondary_metric": request["secondary_metric"],
            },
            "result_summary": {
                "delivery_count": len(evidence["deliveries"]),
                "candidate_count": len(evidence["candidates"]),
                "delivery_ids": [d["delivery_id"] for d in evidence["deliveries"]],
            },
        }
    )
    tool_calls.append(
        {
            "tool": "get_ad_limits",
            "args": {"scope_ids": [s["scope_id"] for s in evidence["scopes"]], "as_of": request["as_of"]},
            "result_summary": {
                "visible_limit_count": len(evidence["ad_limits"]),
                "active_limit_ids": [
                    l["limit_id"] for l in evidence["ad_limits"] if l["temporal_status"] == "active"
                ],
                "future_limit_ids": [
                    l["limit_id"]
                    for l in evidence["ad_limits"]
                    if l["temporal_status"] == "future_not_yet_effective"
                ],
            },
        }
    )
    if evidence["ab_tests"]:
        tool_calls.append(
            {
                "tool": "get_ab_tests",
                "args": {"as_of": request["as_of"]},
                "result_summary": {
                    "comparison_ids": [ab["comparison_id"] for ab in evidence["ab_tests"]],
                },
            }
        )
    vsm_deliveries = [d["delivery_id"] for d in evidence["deliveries"] if d["video_segments"]]
    if vsm_deliveries:
        tool_calls.append(
            {
                "tool": "get_video_segments",
                "args": {"delivery_ids": vsm_deliveries, "as_of": request["as_of"]},
                "result_summary": {
                    "segment_count": sum(len(d["video_segments"]) for d in evidence["deliveries"]),
                },
            }
        )
    if evidence["peer_deliveries"]:
        tool_calls.append(
            {
                "tool": "get_peer_evidence",
                "args": {"campaign_id": request["campaign_id"], "as_of": request["as_of"]},
                "result_summary": {
                    "peer_delivery_ids": [p["delivery_id"] for p in evidence["peer_deliveries"]],
                },
            }
        )

    # Step 2: Inspect relevant creative media via disk-cached multimodal tool
    relevant_ad_ids = {d["ad_id"] for d in evidence["deliveries"]}
    for pd in evidence["peer_deliveries"]:
        relevant_ad_ids.add(pd["ad_id"])
    for lim in evidence["ad_limits"]:
        relevant_ad_ids.add(lim["ad_id"])

    media_paths = sorted(
        {
            mp
            for aid in relevant_ad_ids
            if aid in evidence["ads"]
            for mp in split_media_paths(evidence["ads"][aid].get("media_path"))
        }
    )
    media_profiles: dict[str, dict[str, Any]] = {}
    for mp in media_paths:
        media_profiles[mp] = media_index.analyze_media(client, mp, tracker=tracker)
    if media_paths:
        tool_calls.append(
            {
                "tool": "inspect_creative_media",
                "args": {"media_paths": media_paths},
                "result_summary": {"inspected_count": len(media_paths)},
            }
        )

    tool_calls.append(
        {
            "tool": "compute_baseline_allocation",
            "args": {"objective": request["objective"], "budget_usd": request["budget_usd"]},
            "result_summary": evidence["baseline_standard_allocation"],
        }
    )

    # Step 3: Call Gemini planner (high thinking) to produce structured JSON plan
    user_prompt = build_case_user_prompt(evidence, media_profiles)
    raw_response, usage = call_gemini_with_retry(
        get_genai_client(),
        model=model,
        contents=user_prompt,
        system_instruction=AGENT_SYSTEM_INSTRUCTION,
        thinking_level=PLANNER_THINKING_LEVEL,
        response_mime_type="application/json",
        temperature=0.0,
        phase="case_planning",
        case_id=case_id,
        note="initial_plan",
    )
    case_usages.append(usage)
    if tracker is not None:
        tracker.record(usage)

    plan: dict[str, Any] = {}
    violations: list[str] = []
    attempts: list[dict[str, Any]] = []

    for attempt_idx in range(max_repairs + 1):
        try:
            plan = _parse_json_object(raw_response)
            violations = verify_plan_deterministically(plan, evidence, repo)
        except Exception as e:  # noqa: BLE001
            violations = [f"JSON parse error: {e}"]

        attempts.append(
            {
                "attempt": attempt_idx + 1,
                "violations": violations,
                "usage": case_usages[-1].to_dict(),
            }
        )

        if not violations or attempt_idx == max_repairs:
            break

        # Targeted self-repair pass
        repair_prompt = build_repair_prompt(plan, violations, evidence)
        raw_response, repair_usage = call_gemini_with_retry(
            get_genai_client(),
            model=model,
            contents=repair_prompt,
            system_instruction=AGENT_SYSTEM_INSTRUCTION,
            thinking_level=PLANNER_THINKING_LEVEL,
            response_mime_type="application/json",
            temperature=0.0,
            phase="case_repair",
            case_id=case_id,
            note=f"repair_{attempt_idx + 1}",
        )
        case_usages.append(repair_usage)
        if tracker is not None:
            tracker.record(repair_usage)

    final_plan = _normalize_plan(plan, case_id) if plan else {}
    actual_model = case_usages[-1].model if case_usages else model
    trace = {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "as_of": request["as_of"],
        "model": actual_model,
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok" if not violations else "needs_review",
        "tool_calls": tool_calls,
        "attempts": attempts,
        "final_violations": violations,
        "usage_calls": [u.to_dict() for u in case_usages],
        "plan": final_plan,
    }

    tmp = trace_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(trace_path)
    return trace
