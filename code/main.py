"""CLI entry point for the Marketing Campaign Allocation Agent."""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure code/ is importable when invoked as `python code/main.py` from repo root
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.runner import run_case
from config import (
    DATASET_DIR,
    DEFAULT_MODEL,
    EVAL_DIR,
    REPO_ROOT,
    TRACES_DIR,
    UsageTracker,
    get_genai_client,
)
from tools.db_tools import DatasetRepository, split_media_paths
from tools.media_tools import MediaIndex
from writer import write_output_csv, write_usage_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the campaign budget allocation agent.")
    p.add_argument(
        "--input",
        type=Path,
        default=DATASET_DIR / "marketing_requests.csv",
        help="Path to marketing requests CSV (default: dataset/marketing_requests.csv).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output.csv",
        help="Output CSV path (default: output.csv at repository root).",
    )
    p.add_argument(
        "--traces-dir",
        type=Path,
        default=TRACES_DIR,
        help="Directory to write per-case JSON traces (default: code/traces).",
    )
    p.add_argument(
        "--usage-report",
        type=Path,
        default=EVAL_DIR / "usage_report.md",
        help="Path to write usage_report.md (default: code/evaluation/usage_report.md).",
    )
    p.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Gemini model ID.")
    p.add_argument("--workers", type=int, default=3, help="Concurrent worker threads.")
    p.add_argument("--image-batch-size", type=int, default=7, help="Static images per media-indexing API call.")
    p.add_argument("--limit", type=int, default=None, help="Optional max number of requests.")
    p.add_argument("--case-ids", type=str, default=None, help="Comma-separated subset of case_ids.")
    p.add_argument("--no-resume", action="store_true", help="Re-run cases even if trace exists.")
    p.add_argument(
        "--index-media-only",
        action="store_true",
        help="Only index all dataset media assets into cache and exit.",
    )
    p.add_argument("--max-repairs", type=int, default=2, help="Max self-repair retries per case.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.monotonic()

    repo = DatasetRepository()
    client = get_genai_client()
    tracker = UsageTracker()
    media_index = MediaIndex(model=args.model)

    if args.index_media_only:
        all_media = repo.get_all_unique_media_paths()
        print(f"[main] Indexing {len(all_media)} unique creative media assets with {args.model} (MEDIUM thinking)...", flush=True)
        media_index.ensure_indexed(
            client,
            all_media,
            tracker=tracker,
            workers=args.workers,
            image_batch_size=args.image_batch_size,
        )
        print(f"[main] Media indexing complete in {time.monotonic() - t_start:.1f}s.", flush=True)
        return 0

    requests = repo.load_requests(args.input)
    if args.case_ids:
        wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit is not None:
        requests = requests[: args.limit]

    if not requests:
        print("[main] No requests selected.", file=sys.stderr)
        return 1

    # Pre-index all unique media files needed by the selected requests once
    needed_campaigns = {r["campaign_id"] for r in requests}
    needed_media: set[str] = set()
    for camp_id in needed_campaigns:
        for ad in repo.get_campaign_ads(camp_id):
            needed_media.update(split_media_paths(ad["media_path"]))
    media_index.ensure_indexed(
        client,
        sorted(needed_media),
        tracker=tracker,
        workers=args.workers,
        image_batch_size=args.image_batch_size,
    )

    print(
        f"[main] Running {len(requests)} requests from {args.input} "
        f"with model={args.model} (HIGH thinking), workers={args.workers}, resume={not args.no_resume}",
        flush=True,
    )

    traces_by_case: dict[str, dict[str, Any]] = {}
    errors: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_to_cid = {
            ex.submit(
                run_case,
                req,
                repo=repo,
                media_index=media_index,
                client=client,
                tracker=tracker,
                traces_dir=args.traces_dir,
                model=args.model,
                max_repairs=args.max_repairs,
                resume=not args.no_resume,
            ): req["case_id"]
            for req in requests
        }
        completed = 0
        for fut in as_completed(fut_to_cid):
            cid = fut_to_cid[fut]
            try:
                tr = fut.result()
                traces_by_case[cid] = tr
            except Exception as e:  # noqa: BLE001
                errors.append((cid, str(e)))
                print(f"[ERROR] {cid}: {e}", file=sys.stderr)
            completed += 1
            if completed % 10 == 0 or completed == len(requests):
                ok_cnt = sum(1 for t in traces_by_case.values() if t.get("status") == "ok")
                print(
                    f"[main] Progress {completed}/{len(requests)} "
                    f"(clean={ok_cnt}, needs_review={len(traces_by_case) - ok_cnt}, errors={len(errors)}, "
                    f"elapsed={time.monotonic() - t_start:.1f}s)",
                    flush=True,
                )

    if errors:
        print(f"[main] {len(errors)} cases failed with exceptions; fix and rerun with resume.", file=sys.stderr)
        return 1

    ordered_ids = [r["case_id"] for r in requests]
    plans_by_case = {cid: traces_by_case[cid]["plan"] for cid in ordered_ids}
    csv_errors = write_output_csv(plans_by_case, ordered_ids, args.output)
    if csv_errors:
        print(f"[main] CSV validation errors ({len(csv_errors)}):", file=sys.stderr)
        for err in csv_errors[:20]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    # Aggregate ALL usage calls: cached media indexing + all per-case planning/repair calls
    all_usage_calls: list[dict[str, Any]] = []
    # Include all cached media indexing calls (both single-asset and batched image calls)
    for mc in media_index.get_cached_usage_calls():
        note = str(mc.get("note", ""))
        if note in needed_media or note.startswith("batch_images("):
            all_usage_calls.append(mc)
    for cid in ordered_ids:
        all_usage_calls.extend(traces_by_case[cid].get("usage_calls", []))

    run_label = "Sample Calibration Run" if "sample" in args.input.name else "Full Scored Run"
    write_usage_report(
        all_usage_calls,
        num_requests=len(ordered_ids),
        report_path=args.usage_report,
        run_label=run_label,
        input_file=str(args.input),
        output_file=str(args.output),
    )

    print(
        f"[main] Done in {time.monotonic() - t_start:.1f}s. "
        f"Wrote {args.output} ({len(ordered_ids)} rows) and {args.usage_report}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
