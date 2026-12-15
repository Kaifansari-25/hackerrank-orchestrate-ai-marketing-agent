"""Multimodal creative media indexer & cache using Gemini (gemini-4-hydrogen, medium thinking)."""

from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from config import (
    CACHE_DIR,
    DATASET_DIR,
    DEFAULT_MODEL,
    MEDIA_THINKING_LEVEL,
    CallUsage,
    UsageTracker,
    call_gemini_with_retry,
    get_genai_client,
)

MEDIA_INDEX_VERSION = "v1"
MEDIA_CACHE_PATH = CACHE_DIR / "media_index.json"

MEDIA_ANALYSIS_PROMPT_IMAGE = """You are a forensic marketing creative analyst inspecting a static ad image for a compliance and A/B test review.
Inspect the image carefully and return a JSON object with these exact keys:
{
  "media_type": "image",
  "summary": "2-3 sentence objective description of what the image depicts.",
  "on_screen_text": ["every legible text string/headline/price/qualifier/badge/label in the image verbatim, preserving language and numbers"],
  "languages_detected": ["list of languages seen in on-screen text, e.g., English, Spanish, Telugu, Korean"],
  "visual_elements": ["key objects, people, products, cup/item counts, device screens, backgrounds, UI labels, branding"],
  "offers_and_qualifiers": ["any prices, discounts, free delivery, multi-line requirements, dates, or legal qualifiers shown"],
  "cta_or_buttons": ["any visual button or call-to-action elements inside the graphic"]
}
Be 100% factual and exhaustive on legible text, counts (e.g. 1 cup vs 2 cups), product names, prices, and exact labels. Never invent text that is not clearly visible."""

MEDIA_BATCH_IMAGE_PROMPT = """You are a forensic marketing creative analyst inspecting a batch of static ad images for a compliance and A/B test review.
Above, you were given {count} labeled images, each preceded by its exact `media_path`.
Return ONLY a JSON object whose top-level keys are the EXACT `media_path` strings listed below:
{path_list}

For EVERY `media_path` key, the value MUST be a JSON object with these exact keys:
{{
  "media_type": "image",
  "summary": "2-3 sentence objective description of what the image depicts.",
  "on_screen_text": ["every legible text string/headline/price/qualifier/badge/label in the image verbatim, preserving language and numbers"],
  "languages_detected": ["list of languages seen in on-screen text, e.g., English, Spanish, Telugu, Korean"],
  "visual_elements": ["key objects, people, products, cup/item counts, device screens, backgrounds, UI labels, branding"],
  "offers_and_qualifiers": ["any prices, discounts, free delivery, multi-line requirements, dates, or legal qualifiers shown"],
  "cta_or_buttons": ["any visual button or call-to-action elements inside the graphic"]
}}
Be 100% factual and exhaustive per image. Never mix details between images and never invent text that is not clearly visible."""

MEDIA_ANALYSIS_PROMPT_VIDEO = """You are a forensic marketing creative analyst inspecting a video ad for a compliance, playback-window, and A/B test review.
Pay extreme attention to exact timestamps (in seconds, e.g. 00:00.0–00:03.0) because downstream decisions check which exact visual elements, intro cards, UI screens, prices, or text appear within specific served playback windows!
{segment_hint}
Return a JSON object with these exact keys:
{{
  "media_type": "video",
  "duration_approx_sec": <number>,
  "summary": "2-3 sentence objective description of the video flow from start to end.",
  "on_screen_text": ["all distinct legible on-screen text/captions/titles/prices/labels verbatim"],
  "spoken_audio_transcript": "brief verbatim or faithful summary of spoken voiceover/dialogue/audio cues (or 'none / music only')",
  "languages_detected": ["languages in on-screen text and speech"],
  "visual_elements": ["key people, products, devices, UI screens, objects, item counts, logos"],
  "offers_and_qualifiers": ["any prices, discounts, free delivery, qualifiers, or legal terms shown or spoken"],
  "timeline": [
    {{
      "start_sec": <number>,
      "end_sec": <number>,
      "timestamp_label": "MM:SS–MM:SS or MM:SS.s–MM:SS.s",
      "visual_scene": "exact visual action/shot/UI screen shown in this interval",
      "on_screen_text": ["exact text visible during this interval"],
      "audio": "voiceover/audio during this interval"
    }}
  ]
}}
Cover the ENTIRE video from 0.0s to the end without gaps, paying special attention to the opening 0-5s, any intro title cards (e.g., brand 'presents'), product demo moments, UI labels, prices, and ending CTA cards."""


def _collect_segment_hints_by_media(dataset_dir: Path) -> dict[str, list[tuple[float, float]]]:
    """Find all video_segment_metrics timestamp windows per media_path to align timeline extraction."""
    con_ads = sqlite3.connect(f"file:{dataset_dir / 'ads.sqlite'}?mode=ro", uri=True)
    con_del = sqlite3.connect(f"file:{dataset_dir / 'delivery_report.sqlite'}?mode=ro", uri=True)
    con_vsm = sqlite3.connect(f"file:{dataset_dir / 'video_segment_metrics.sqlite'}?mode=ro", uri=True)
    try:
        ad_to_media = dict(con_ads.execute("SELECT ad_id, media_path FROM ads WHERE media_path != ''").fetchall())
        del_to_ad = dict(con_del.execute("SELECT delivery_id, ad_id FROM delivery_report").fetchall())
        hints: dict[str, set[tuple[float, float]]] = {}
        for did, s_ms, e_ms in con_vsm.execute(
            "SELECT delivery_id, segment_start_ms, segment_end_ms FROM video_segment_metrics"
        ):
            aid = del_to_ad.get(did)
            raw_mp = ad_to_media.get(aid or "")
            if raw_mp:
                for mp in (ln.strip() for ln in raw_mp.splitlines() if ln.strip()):
                    hints.setdefault(mp, set()).add((round(s_ms / 1000.0, 2), round(e_ms / 1000.0, 2)))
        return {k: sorted(v) for k, v in hints.items()}
    finally:
        con_ads.close()
        con_del.close()
        con_vsm.close()


class MediaIndex:
    """Thread-safe disk-cached multimodal creative index."""

    def __init__(
        self,
        cache_path: Path | None = None,
        dataset_dir: Path | None = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.cache_path = cache_path or MEDIA_CACHE_PATH
        self.dataset_dir = dataset_dir or DATASET_DIR
        self.model = model
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._load()
        self._segment_hints: dict[str, list[tuple[float, float]]] | None = None

    def _load(self) -> dict[str, Any]:
        if self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if raw.get("version") == MEDIA_INDEX_VERSION:
                    return raw
            except Exception:  # noqa: BLE001
                pass
        return {"version": MEDIA_INDEX_VERSION, "model": self.model, "items": {}, "usage_calls": []}

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.cache_path)

    def get(self, media_path: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._data["items"].get(media_path)
            if isinstance(item, dict) and item.get("parse_error"):
                return None
            return item

    def get_cached_usage_calls(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._data.get("usage_calls", []))

    def _get_segment_hint(self, media_path: str) -> str:
        if self._segment_hints is None:
            self._segment_hints = _collect_segment_hints_by_media(self.dataset_dir)
        segs = self._segment_hints.get(media_path, [])
        if not segs:
            return ""
        formatted = ", ".join(f"{a:.2f}s–{b:.2f}s" for a, b in segs[:16])
        return (
            f"IMPORTANT: Downstream playback/engagement reports reference these exact timestamp windows: "
            f"[{formatted}]. Make sure your timeline explicitly reports what is visible and readable during each of those intervals."
        )

    def analyze_media(
        self,
        client: genai.Client,
        media_path: str,
        *,
        tracker: UsageTracker | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Inspect one media asset (cached on disk) using Gemini medium thinking."""
        if not media_path:
            return {"media_type": "none", "summary": "Text-only ad with no image or video attachment."}
        if not force:
            cached = self.get(media_path)
            if cached is not None:
                return cached

        full_path = self.dataset_dir / media_path
        if not full_path.exists():
            return {"media_type": "missing", "summary": f"Media file not found: {media_path}"}

        ext = full_path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            mime = "image/jpeg"
            prompt = MEDIA_ANALYSIS_PROMPT_IMAGE
        elif ext == ".png":
            mime = "image/png"
            prompt = MEDIA_ANALYSIS_PROMPT_IMAGE
        elif ext == ".mp4":
            mime = "video/mp4"
            prompt = MEDIA_ANALYSIS_PROMPT_VIDEO.format(segment_hint=self._get_segment_hint(media_path))
        else:
            return {"media_type": "unknown", "summary": f"Unsupported media extension: {ext}"}

        raw_bytes = full_path.read_bytes()
        parts = [
            types.Part.from_bytes(data=raw_bytes, mime_type=mime),
            types.Part.from_text(text=prompt),
        ]
        text, usage = call_gemini_with_retry(
            get_genai_client(),
            model=self.model,
            contents=parts,
            thinking_level=MEDIA_THINKING_LEVEL,
            response_mime_type="application/json",
            temperature=0.0,
            phase="media_indexing",
            note=media_path,
        )
        if tracker is not None:
            tracker.record(usage)

        parsed = _safe_parse_json(text)
        parsed["media_path"] = media_path
        with self._lock:
            self._data["items"][media_path] = parsed
            self._data.setdefault("usage_calls", []).append(usage.to_dict())
            self._save()
        return parsed

    def analyze_image_batch(
        self,
        client: genai.Client,
        media_paths: list[str],
        *,
        tracker: UsageTracker | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Inspect multiple static image assets in a single multimodal Gemini API call."""
        to_process = [mp for mp in media_paths if mp and self.get(mp) is None]
        if not to_process:
            return {mp: self.get(mp) or {} for mp in media_paths}

        parts: list[Any] = []
        valid_paths: list[str] = []
        for idx, mp in enumerate(to_process, start=1):
            full_path = self.dataset_dir / mp
            if not full_path.exists():
                continue
            ext = full_path.suffix.lower()
            mime = "image/png" if ext == ".png" else "image/jpeg"
            parts.append(types.Part.from_text(text=f"=== IMAGE {idx}: media_path = {mp} ==="))
            parts.append(types.Part.from_bytes(data=full_path.read_bytes(), mime_type=mime))
            valid_paths.append(mp)

        if not valid_paths:
            return {}

        prompt = MEDIA_BATCH_IMAGE_PROMPT.format(
            count=len(valid_paths),
            path_list=json.dumps(valid_paths, ensure_ascii=False),
        )
        parts.append(types.Part.from_text(text=prompt))
        note = f"batch_images({len(valid_paths)}):{valid_paths[0]}..{valid_paths[-1]}"

        text, usage = call_gemini_with_retry(
            get_genai_client(),
            model=self.model,
            contents=parts,
            thinking_level=MEDIA_THINKING_LEVEL,
            response_mime_type="application/json",
            temperature=0.0,
            phase="media_indexing_batch",
            note=note,
        )
        if tracker is not None:
            tracker.record(usage)

        parsed_batch = _safe_parse_json(text)
        # Support either {media_path: {...}} or {"items": {media_path: {...}}}
        if isinstance(parsed_batch.get("items"), dict) and not any(p in parsed_batch for p in valid_paths):
            parsed_batch = parsed_batch["items"]

        saved_now: list[str] = []
        missing_after: list[str] = []
        with self._lock:
            self._data.setdefault("usage_calls", []).append(usage.to_dict())
            for mp in valid_paths:
                item = parsed_batch.get(mp)
                if isinstance(item, dict) and item.get("summary"):
                    item["media_path"] = mp
                    item.setdefault("media_type", "image")
                    item["indexed_by_model"] = self.model
                    self._data["items"][mp] = item
                    saved_now.append(mp)
                else:
                    missing_after.append(mp)
            self._save()

        # Fallback to single-image call only for any item omitted from batch response
        for mp in missing_after:
            self.analyze_media(client, mp, tracker=tracker)

        return {mp: self.get(mp) or {} for mp in media_paths}

    def ensure_indexed(
        self,
        client: genai.Client,
        media_paths: list[str],
        *,
        tracker: UsageTracker | None = None,
        workers: int = 3,
        image_batch_size: int = 7,
        verbose: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Ensure all requested media_paths are cached, batching static images to minimize API calls."""
        unique = sorted({m for m in media_paths if m})
        missing = [m for m in unique if self.get(m) is None]
        if missing:
            missing_images = [
                m for m in missing if Path(m).suffix.lower() in (".jpg", ".jpeg", ".png")
            ]
            missing_videos = [m for m in missing if m not in set(missing_images)]

            image_batches = [
                missing_images[i : i + image_batch_size]
                for i in range(0, len(missing_images), max(1, image_batch_size))
            ]
            if verbose:
                print(
                    f"[media] Indexing {len(missing)} uncached assets ({len(unique) - len(missing)} cached): "
                    f"{len(missing_images)} images in {len(image_batches)} batches (size={image_batch_size}), "
                    f"{len(missing_videos)} videos individually using model={self.model}...",
                    flush=True,
                )

            tasks: list[tuple[str, Any]] = []
            for idx, batch in enumerate(image_batches, start=1):
                tasks.append((f"image_batch_{idx}/{len(image_batches)} ({len(batch)} imgs)", ("batch", batch)))
            for idx, vp in enumerate(missing_videos, start=1):
                tasks.append((f"video_{idx}/{len(missing_videos)} ({vp})", ("video", vp)))

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {}
                for label, (kind, payload) in tasks:
                    if kind == "batch":
                        fut = ex.submit(self.analyze_image_batch, client, payload, tracker=tracker)
                    else:
                        fut = ex.submit(self.analyze_media, client, payload, tracker=tracker)
                    futs[fut] = label

                done = 0
                for fut in as_completed(futs):
                    label = futs[fut]
                    fut.result()
                    done += 1
                    if verbose:
                        print(f"[media] Completed {done}/{len(tasks)}: {label}", flush=True)
        return {m: self.get(m) or {} for m in unique}


def _safe_parse_json(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {"raw": obj}
    except Exception:  # noqa: BLE001
        return {"raw_text": text[:2000], "parse_error": True}
