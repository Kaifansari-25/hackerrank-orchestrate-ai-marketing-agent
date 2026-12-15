"""Cutoff-enforcing SQLite and campaign-brief retrieval tools."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any

from config import DATASET_DIR


def split_media_paths(media_path: str | None) -> list[str]:
    """Split newline-delimited carousel media_path values into individual file paths."""
    if not media_path:
        return []
    return [line.strip() for line in str(media_path).splitlines() if line.strip()]


class DatasetRepository:
    """Read-only interface to all dataset SQLite databases, CSVs, and campaign briefs."""

    def __init__(self, dataset_dir: Path | None = None) -> None:
        self.dataset_dir = dataset_dir or DATASET_DIR
        self._briefs_by_campaign: dict[str, dict[str, str]] | None = None

    def _connect(self, db_name: str) -> sqlite3.Connection:
        path = self.dataset_dir / db_name
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def load_requests(self, csv_path: Path) -> list[dict[str, Any]]:
        """Load marketing requests CSV with typed numeric fields."""
        rows: list[dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for raw in csv.DictReader(f):
                rows.append(
                    {
                        "case_id": raw["case_id"].strip(),
                        "campaign_id": raw["campaign_id"].strip(),
                        "question": raw["question"].strip(),
                        "as_of": raw["as_of"].strip(),
                        "decision_deadline": raw["decision_deadline"].strip(),
                        "budget_usd": float(raw["budget_usd"]),
                        "objective": raw["objective"].strip(),
                        "success_event": raw["success_event"].strip(),
                        "outcome_value_usd": (
                            float(raw["outcome_value_usd"])
                            if raw.get("outcome_value_usd", "").strip() != ""
                            else None
                        ),
                        "incentive_cost_usd": (
                            float(raw["incentive_cost_usd"])
                            if raw.get("incentive_cost_usd", "").strip() != ""
                            else None
                        ),
                        "secondary_metric": raw["secondary_metric"].strip(),
                        "secondary_operator": raw["secondary_operator"].strip(),
                        "secondary_limit_pct": float(raw["secondary_limit_pct"]),
                    }
                )
        return rows

    def get_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        """Return brief filename and markdown content for a campaign_id."""
        if self._briefs_by_campaign is None:
            self._briefs_by_campaign = {}
            briefs_dir = self.dataset_dir / "campaign_briefs"
            for p in sorted(briefs_dir.glob("*.md")):
                text = p.read_text(encoding="utf-8")
                m = re.search(r"campaign_\d+", text)
                if m:
                    self._briefs_by_campaign[m.group(0)] = {
                        "campaign_id": m.group(0),
                        "brief_file": p.name,
                        "content": text.strip(),
                    }
        return self._briefs_by_campaign.get(
            campaign_id,
            {"campaign_id": campaign_id, "brief_file": "", "content": ""},
        )

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        """Fetch all client scopes belonging to case_id (eligible and ineligible)."""
        with self._connect("case_scopes.sqlite") as con:
            rows = con.execute(
                """
                SELECT scope_id, case_id, country, region, audience, platform, channel,
                       device, os, language, age_band, eligible, max_spend_usd
                FROM case_scopes
                WHERE case_id = ?
                ORDER BY scope_id
                """,
                (case_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_scopes_by_ids(self, scope_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not scope_ids:
            return {}
        ph = ",".join("?" * len(scope_ids))
        with self._connect("case_scopes.sqlite") as con:
            rows = con.execute(
                f"""
                SELECT scope_id, case_id, country, region, audience, platform, channel,
                       device, os, language, age_band, eligible, max_spend_usd
                FROM case_scopes
                WHERE scope_id IN ({ph})
                """,
                scope_ids,
            ).fetchall()
        return {r["scope_id"]: dict(r) for r in rows}

    def get_campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        """Fetch all ads (campaign and peer) tied to campaign_id."""
        with self._connect("ads.sqlite") as con:
            rows = con.execute(
                """
                SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand
                FROM ads
                WHERE campaign_id = ?
                ORDER BY ad_source, ad_id
                """,
                (campaign_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_ads_by_ids(self, ad_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not ad_ids:
            return {}
        ph = ",".join("?" * len(ad_ids))
        with self._connect("ads.sqlite") as con:
            rows = con.execute(
                f"""
                SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand
                FROM ads
                WHERE ad_id IN ({ph})
                """,
                ad_ids,
            ).fetchall()
        return {r["ad_id"]: dict(r) for r in rows}

    def get_all_unique_media_paths(self) -> list[str]:
        """Return sorted list of all individual non-empty media file paths in ads.sqlite."""
        with self._connect("ads.sqlite") as con:
            rows = con.execute(
                "SELECT DISTINCT media_path FROM ads WHERE media_path != '' ORDER BY media_path"
            ).fetchall()
        paths: set[str] = set()
        for (raw_mp,) in rows:
            paths.update(split_media_paths(raw_mp))
        return sorted(paths)

    def get_deliveries_for_scopes(
        self, scope_ids: list[str], as_of: str | None = None
    ) -> list[dict[str, Any]]:
        """Fetch deliveries for scope_ids, filtered by delivery_date <= as_of if given."""
        if not scope_ids:
            return []
        ph = ",".join("?" * len(scope_ids))
        sql = f"""
            SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                   interactions, video_starts, spend_usd, ad_id
            FROM delivery_report
            WHERE scope_id IN ({ph})
        """
        params: list[Any] = list(scope_ids)
        if as_of is not None:
            sql += " AND delivery_date <= ?"
            params.append(as_of)
        sql += " ORDER BY delivery_id"
        with self._connect("delivery_report.sqlite") as con:
            rows = con.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_peer_deliveries_for_campaign(
        self, campaign_id: str, as_of: str
    ) -> list[dict[str, Any]]:
        """Fetch peer ad deliveries (ad_source='peer') for campaign_id visible by as_of."""
        peer_ads = [
            a for a in self.get_campaign_ads(campaign_id) if a["ad_source"] == "peer"
        ]
        if not peer_ads:
            return []
        ad_ids = [a["ad_id"] for a in peer_ads]
        ph = ",".join("?" * len(ad_ids))
        with self._connect("delivery_report.sqlite") as con:
            rows = con.execute(
                f"""
                SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                       interactions, video_starts, spend_usd, ad_id
                FROM delivery_report
                WHERE ad_id IN ({ph}) AND delivery_date <= ?
                ORDER BY delivery_id
                """,
                ad_ids + [as_of],
            ).fetchall()
        deliveries = [dict(r) for r in rows]
        if not deliveries:
            return []
        scope_map = self.get_scopes_by_ids(list({d["scope_id"] for d in deliveries}))
        ad_map = {a["ad_id"]: a for a in peer_ads}
        out_by_del = self.get_outcome_reports([d["delivery_id"] for d in deliveries], as_of)
        sec_by_del = self.get_secondary_reports([d["delivery_id"] for d in deliveries], as_of)
        vsm_by_del = self.get_video_segments([d["delivery_id"] for d in deliveries], as_of)
        enriched = []
        for d in deliveries:
            did = d["delivery_id"]
            enriched.append(
                {
                    **d,
                    "scope": scope_map.get(d["scope_id"], {}),
                    "ad": ad_map.get(d["ad_id"], {}),
                    "outcome_reports": out_by_del.get(did, []),
                    "secondary_reports": sec_by_del.get(did, []),
                    "video_segments": vsm_by_del.get(did, []),
                }
            )
        return enriched

    def get_outcome_reports(
        self,
        delivery_ids: list[str],
        as_of: str | None = None,
        *,
        include_post_cutoff: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch outcome_reports per delivery_id, strictly <= as_of unless include_post_cutoff=True."""
        if not delivery_ids:
            return {}
        ph = ",".join("?" * len(delivery_ids))
        sql = f"""
            SELECT report_id, delivery_id, event, stage, count, reported_on,
                   settles_on, measurement_definition
            FROM outcome_reports
            WHERE delivery_id IN ({ph})
        """
        params: list[Any] = list(delivery_ids)
        if as_of is not None and not include_post_cutoff:
            sql += " AND reported_on <= ?"
            params.append(as_of)
        sql += " ORDER BY delivery_id, event, reported_on ASC, report_id ASC"
        with self._connect("outcome_reports.sqlite") as con:
            rows = con.execute(sql, params).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            grouped.setdefault(r["delivery_id"], []).append(dict(r))
        return grouped

    def get_secondary_reports(
        self,
        delivery_ids: list[str],
        as_of: str | None = None,
        *,
        include_post_cutoff: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch secondary_reports per delivery_id, strictly <= as_of unless include_post_cutoff=True."""
        if not delivery_ids:
            return {}
        ph = ",".join("?" * len(delivery_ids))
        sql = f"""
            SELECT report_id, delivery_id, metric, numerator, denominator,
                   window_days, reported_on, settles_on
            FROM secondary_reports
            WHERE delivery_id IN ({ph})
        """
        params: list[Any] = list(delivery_ids)
        if as_of is not None and not include_post_cutoff:
            sql += " AND reported_on <= ?"
            params.append(as_of)
        sql += " ORDER BY delivery_id, metric, reported_on ASC, report_id ASC"
        with self._connect("secondary_reports.sqlite") as con:
            rows = con.execute(sql, params).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            grouped.setdefault(r["delivery_id"], []).append(dict(r))
        return grouped

    def get_ad_limits(
        self,
        scope_ids: list[str],
        as_of: str | None = None,
        *,
        include_post_cutoff: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch ad_limits for scope_ids with active/superseded/future status resolution."""
        if not scope_ids:
            return []
        ph = ",".join("?" * len(scope_ids))
        sql = f"""
            SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                   effective_on, reported_on, reason
            FROM ad_limits
            WHERE scope_id IN ({ph})
        """
        params: list[Any] = list(scope_ids)
        if as_of is not None and not include_post_cutoff:
            sql += " AND reported_on <= ?"
            params.append(as_of)
        sql += " ORDER BY scope_id, ad_id, effective_on ASC, reported_on ASC, limit_id ASC"
        with self._connect("ad_limits.sqlite") as con:
            rows = [dict(r) for r in con.execute(sql, params).fetchall()]

        if as_of is None:
            return rows

        # Annotate each visible row with temporal status relative to as_of.
        by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            by_key.setdefault((row["scope_id"], row["ad_id"]), []).append(row)

        annotated: list[dict[str, Any]] = []
        for (_sid, _aid), group in by_key.items():
            visible_active_candidates = [
                r for r in group if r["reported_on"] <= as_of and r["effective_on"] <= as_of
            ]
            # Latest by (effective_on, reported_on, limit_id) is active
            active_id: str | None = None
            if visible_active_candidates:
                visible_active_candidates.sort(
                    key=lambda x: (x["effective_on"], x["reported_on"], x["limit_id"])
                )
                active_id = visible_active_candidates[-1]["limit_id"]

            for r in group:
                if r["reported_on"] > as_of:
                    status = "post_cutoff"
                elif r["effective_on"] > as_of:
                    status = "future_not_yet_effective"
                elif r["limit_id"] == active_id:
                    status = "active"
                else:
                    status = "superseded"
                annotated.append({**r, "temporal_status": status})

        annotated.sort(key=lambda x: (x["scope_id"], x["ad_id"], x["effective_on"], x["reported_on"], x["limit_id"]))
        return annotated

    def get_ab_tests(
        self,
        delivery_ids: list[str],
        as_of: str | None = None,
        *,
        include_post_cutoff: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch completed A/B test definitions involving any of delivery_ids."""
        if not delivery_ids:
            return []
        ph = ",".join("?" * len(delivery_ids))
        sql = f"""
            SELECT DISTINCT comparison_id
            FROM ab_tests
            WHERE delivery_id IN ({ph})
        """
        params: list[Any] = list(delivery_ids)
        if as_of is not None and not include_post_cutoff:
            sql += " AND reported_on <= ?"
            params.append(as_of)

        with self._connect("ab_tests.sqlite") as con:
            comp_ids = [r[0] for r in con.execute(sql, params).fetchall()]
            if not comp_ids:
                return []
            cph = ",".join("?" * len(comp_ids))
            sql2 = f"""
                SELECT comparison_id, arm_id, delivery_id, assignment_method,
                       changed_element, held_fixed, reported_on
                FROM ab_tests
                WHERE comparison_id IN ({cph})
            """
            params2: list[Any] = list(comp_ids)
            if as_of is not None and not include_post_cutoff:
                sql2 += " AND reported_on <= ?"
                params2.append(as_of)
            sql2 += " ORDER BY comparison_id, arm_id, delivery_id"
            rows = [dict(r) for r in con.execute(sql2, params2).fetchall()]

        # Group by comparison_id -> arms
        grouped: dict[str, dict[str, Any]] = {}
        for r in rows:
            cid = r["comparison_id"]
            if cid not in grouped:
                grouped[cid] = {
                    "comparison_id": cid,
                    "reported_on": r["reported_on"],
                    "arms": {},
                }
            aid = r["arm_id"]
            arm = grouped[cid]["arms"].setdefault(
                aid,
                {
                    "arm_id": aid,
                    "delivery_ids": [],
                    "assignment_method": r["assignment_method"],
                    "changed_element": r["changed_element"],
                    "held_fixed": r["held_fixed"],
                },
            )
            arm["delivery_ids"].append(r["delivery_id"])

        result: list[dict[str, Any]] = []
        for cid in sorted(grouped):
            entry = grouped[cid]
            entry["arms"] = [entry["arms"][a] for a in sorted(entry["arms"])]
            result.append(entry)
        return result

    def get_video_segments(
        self,
        delivery_ids: list[str],
        as_of: str | None = None,
        *,
        include_post_cutoff: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch video_segment_metrics per delivery_id visible by as_of."""
        if not delivery_ids:
            return {}
        ph = ",".join("?" * len(delivery_ids))
        sql = f"""
            SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                   playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
            FROM video_segment_metrics
            WHERE delivery_id IN ({ph})
        """
        params: list[Any] = list(delivery_ids)
        if as_of is not None and not include_post_cutoff:
            sql += " AND reported_on <= ?"
            params.append(as_of)
        sql += " ORDER BY delivery_id, segment_start_ms ASC, segment_end_ms ASC"
        with self._connect("video_segment_metrics.sqlite") as con:
            rows = con.execute(sql, params).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            starts = d["playbacks_at_start"]
            ends = d["playbacks_at_end"]
            clicks = d["cta_clicks"]
            d["start_sec"] = round(d["segment_start_ms"] / 1000.0, 3)
            d["end_sec"] = round(d["segment_end_ms"] / 1000.0, 3)
            d["timestamp_label"] = _format_ms_range(d["segment_start_ms"], d["segment_end_ms"])
            d["retention_pct"] = round(100.0 * ends / starts, 2) if starts > 0 else None
            d["cta_clicks_per_100_starts"] = (
                round(100.0 * clicks / starts, 2)
                if (clicks is not None and starts > 0)
                else None
            )
            grouped.setdefault(d["delivery_id"], []).append(d)
        return grouped

    def get_post_cutoff_source_ids(self, case_id: str, as_of: str) -> set[str]:
        """Return ALL record IDs associated with case_id that were reported strictly AFTER as_of.

        Used ONLY by the verifier/evaluator to detect cutoff leakage—never exposed to the agent.
        """
        scopes = self.get_case_scopes(case_id)
        sids = [s["scope_id"] for s in scopes]
        if not sids:
            return set()
        deliveries = self.get_deliveries_for_scopes(sids, as_of=None)
        dids = [d["delivery_id"] for d in deliveries]
        post_ids: set[str] = set()

        for d in deliveries:
            if d["delivery_date"] > as_of:
                post_ids.add(d["delivery_id"])

        for lim in self.get_ad_limits(sids, as_of=as_of, include_post_cutoff=True):
            if lim["reported_on"] > as_of:
                post_ids.add(lim["limit_id"])

        for did, reps in self.get_outcome_reports(dids, as_of=as_of, include_post_cutoff=True).items():
            for r in reps:
                if r["reported_on"] > as_of:
                    post_ids.add(r["report_id"])

        for did, reps in self.get_secondary_reports(dids, as_of=as_of, include_post_cutoff=True).items():
            for r in reps:
                if r["reported_on"] > as_of:
                    post_ids.add(r["report_id"])

        for ab in self.get_ab_tests(dids, as_of=as_of, include_post_cutoff=True):
            if ab["reported_on"] > as_of:
                post_ids.add(ab["comparison_id"])

        for did, segs in self.get_video_segments(dids, as_of=as_of, include_post_cutoff=True).items():
            for s in segs:
                if s["reported_on"] > as_of:
                    post_ids.add(s["segment_report_id"])

        return post_ids

    def get_all_valid_source_ids(self, request: dict[str, Any]) -> set[str]:
        """Return all valid source_ids visible at as_of for this case (for citation checking)."""
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]
        valid: set[str] = {case_id, campaign_id}
        brief = self.get_campaign_brief(campaign_id)
        if brief["brief_file"]:
            valid.add(brief["brief_file"])
            valid.add(brief["brief_file"].removesuffix(".md"))

        scopes = self.get_case_scopes(case_id)
        sids = [s["scope_id"] for s in scopes]
        valid.update(sids)

        for a in self.get_campaign_ads(campaign_id):
            valid.add(a["ad_id"])

        deliveries = self.get_deliveries_for_scopes(sids, as_of=as_of)
        dids = [d["delivery_id"] for d in deliveries]
        valid.update(dids)
        valid.update(d["ad_id"] for d in deliveries)

        for lim in self.get_ad_limits(sids, as_of=as_of):
            valid.add(lim["limit_id"])
        for reps in self.get_outcome_reports(dids, as_of=as_of).values():
            valid.update(r["report_id"] for r in reps)
        for reps in self.get_secondary_reports(dids, as_of=as_of).values():
            valid.update(r["report_id"] for r in reps)
        for ab in self.get_ab_tests(dids, as_of=as_of):
            valid.add(ab["comparison_id"])
            for arm in ab["arms"]:
                valid.add(arm["arm_id"])
                valid.update(arm["delivery_ids"])
        for segs in self.get_video_segments(dids, as_of=as_of).values():
            valid.update(s["segment_report_id"] for s in segs)

        # Peer deliveries and their reports/scopes
        for pd in self.get_peer_deliveries_for_campaign(campaign_id, as_of=as_of):
            valid.add(pd["delivery_id"])
            if pd["scope"].get("scope_id"):
                valid.add(pd["scope"]["scope_id"])
            valid.update(r["report_id"] for r in pd["outcome_reports"])
            valid.update(r["report_id"] for r in pd["secondary_reports"])
            valid.update(s["segment_report_id"] for s in pd["video_segments"])

        return valid


def _format_ms(ms: int) -> str:
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def _format_ms_range(start_ms: int, end_ms: int) -> str:
    return f"{_format_ms(start_ms)}–{_format_ms(end_ms)}"
