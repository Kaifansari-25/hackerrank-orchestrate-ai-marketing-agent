"""Configuration, environment loading, pricing, and shared Gemini client utilities."""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

CODE_DIR = Path(__file__).resolve().parent


def _resolve_repo_root() -> Path:
    """Support running both from repo root (`code/main.py`) and flat extracted `code.zip` (`main.py`)."""
    for candidate in (CODE_DIR.parent, CODE_DIR, Path.cwd()):
        if (candidate / "dataset").is_dir():
            return candidate
    return CODE_DIR.parent


REPO_ROOT = _resolve_repo_root()
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
)
MEDIA_THINKING_LEVEL = types.ThinkingLevel.MEDIUM
PLANNER_THINKING_LEVEL = types.ThinkingLevel.HIGH
EVALUATOR_THINKING_LEVEL = types.ThinkingLevel.HIGH

# Standard Google AI Studio list pricing per 1M tokens (USD) for usage_report.md estimation.
# (Free Tier incurs $0.00 actual billing; list rates are used for comparable cost estimates.)
MODEL_PRICING_USD_PER_M: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {
        "input": float(os.environ.get("GEMINI_FLASH_LITE_INPUT_PRICE_PER_M", "0.10")),
        "output": float(os.environ.get("GEMINI_FLASH_LITE_OUTPUT_PRICE_PER_M", "0.40")),
        "cached_input": float(os.environ.get("GEMINI_FLASH_LITE_CACHED_PRICE_PER_M", "0.025")),
    },
    "gemini-3.1-flash-lite": {
        "input": float(os.environ.get("GEMINI_FLASH_LITE_INPUT_PRICE_PER_M", "0.10")),
        "output": float(os.environ.get("GEMINI_FLASH_LITE_OUTPUT_PRICE_PER_M", "0.40")),
        "cached_input": float(os.environ.get("GEMINI_FLASH_LITE_CACHED_PRICE_PER_M", "0.025")),
    },
    "gemini-3.5-flash": {
        "input": 0.30,
        "output": 2.50,
        "cached_input": 0.075,
    },
    "gemini-3.6-flash": {
        "input": 0.30,
        "output": 2.50,
        "cached_input": 0.075,
    },
    "gemini-3.7-flash": {
        "input": 0.30,
        "output": 2.50,
        "cached_input": 0.075,
    },
    "gemini-4-hydrogen": {
        "input": float(os.environ.get("GEMINI_INPUT_PRICE_PER_M", "1.25")),
        "output": float(os.environ.get("GEMINI_OUTPUT_PRICE_PER_M", "10.00")),
        "cached_input": float(os.environ.get("GEMINI_CACHED_INPUT_PRICE_PER_M", "0.3125")),
    },
}

# Track models whose daily (PerDay) quota is exhausted in this process so we skip straight to fallback
_exhausted_models_lock = threading.Lock()
_exhausted_models: set[str] = set()

# Gentle client-side RPM pacer (~20 RPM = 3.0s spacing across threads to stay smooth on Free Tier)
_pacer_lock = threading.Lock()
_last_call_ts: float = 0.0
MIN_CALL_INTERVAL_SEC = float(os.environ.get("GEMINI_MIN_INTERVAL_SEC", "3.0"))


def _pace_request() -> None:
    global _last_call_ts
    if MIN_CALL_INTERVAL_SEC <= 0:
        return
    with _pacer_lock:
        now = time.monotonic()
        wait = MIN_CALL_INTERVAL_SEC - (now - _last_call_ts)
        if wait > 0:
            time.sleep(wait)
        _last_call_ts = time.monotonic()


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env using utf-8-sig (strips BOM if present)."""
    path = env_path or (REPO_ROOT / ".env")
    if not path.exists():
        return
    with path.open("r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if (val.startswith('"') and val.endswith('"')) or (
                val.startswith("'") and val.endswith("'")
            ):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val


_thread_local = threading.local()


def get_genai_client() -> genai.Client:
    """Create a thread-local authenticated google-genai Client with explicit HTTP timeout."""
    client = getattr(_thread_local, "genai_client", None)
    if client is not None:
        return client
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in environment or .env."
        )
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=180_000),
    )
    _thread_local.genai_client = client
    return client


@dataclass
class CallUsage:
    """Token and latency record for a single Gemini API call."""

    model: str
    phase: str
    thinking_level: str
    prompt_tokens: int = 0
    candidates_tokens: int = 0
    thoughts_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    case_id: str | None = None
    note: str = ""

    @property
    def billable_output_tokens(self) -> int:
        return self.candidates_tokens + self.thoughts_tokens

    def estimated_cost_usd(self) -> float:
        pricing = MODEL_PRICING_USD_PER_M.get(
            self.model, {"input": 1.25, "output": 10.0, "cached_input": 0.3125}
        )
        uncached_input = max(0, self.prompt_tokens - self.cached_tokens)
        cost_in = (uncached_input / 1_000_000.0) * pricing["input"]
        cost_cached = (self.cached_tokens / 1_000_000.0) * pricing["cached_input"]
        cost_out = (self.billable_output_tokens / 1_000_000.0) * pricing["output"]
        return cost_in + cost_cached + cost_out

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "phase": self.phase,
            "thinking_level": self.thinking_level,
            "prompt_tokens": self.prompt_tokens,
            "candidates_tokens": self.candidates_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "output_tokens": self.billable_output_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": self.total_tokens,
            "latency_sec": round(self.latency_sec, 3),
            "estimated_cost_usd": round(self.estimated_cost_usd(), 6),
            "case_id": self.case_id,
            "note": self.note,
        }


@dataclass
class UsageTracker:
    """Thread-safe accumulator for API call token usage."""

    calls: list[CallUsage] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, call: CallUsage) -> None:
        with self._lock:
            self.calls.append(call)

    def extend(self, calls: list[CallUsage]) -> None:
        with self._lock:
            self.calls.extend(calls)

    def snapshot(self) -> list[CallUsage]:
        with self._lock:
            return list(self.calls)


def call_gemini_with_retry(
    client: genai.Client,
    *,
    model: str = DEFAULT_MODEL,
    fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS,
    contents: Any,
    system_instruction: str | None = None,
    thinking_level: types.ThinkingLevel = PLANNER_THINKING_LEVEL,
    response_mime_type: str | None = None,
    response_schema: Any = None,
    temperature: float = 0.0,
    max_output_tokens: int | None = None,
    phase: str = "planner",
    case_id: str | None = None,
    note: str = "",
    max_retries: int = 6,
    base_delay: float = 3.0,
) -> tuple[str, CallUsage]:
    """Invoke Gemini API with RPM pacing, exponential backoff on transient errors, and PerDay fallback."""
    cfg_kwargs: dict[str, Any] = {
        "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
        "temperature": temperature,
    }
    if system_instruction is not None:
        cfg_kwargs["system_instruction"] = system_instruction
    if response_mime_type is not None:
        cfg_kwargs["response_mime_type"] = response_mime_type
    if response_schema is not None:
        cfg_kwargs["response_schema"] = response_schema
    if max_output_tokens is not None:
        cfg_kwargs["max_output_tokens"] = max_output_tokens

    config = types.GenerateContentConfig(**cfg_kwargs)
    model_chain = [model] + [m for m in fallback_models if m and m != model]
    last_err: Exception | None = None

    for candidate_model in model_chain:
        with _exhausted_models_lock:
            if candidate_model in _exhausted_models:
                continue

        # gemini-3.1-flash-lite enters 64k-token runaway loops under HIGH thinking; cap at MEDIUM
        eff_thinking = (
            types.ThinkingLevel.MEDIUM
            if (candidate_model == "gemini-3.1-flash-lite" and thinking_level == types.ThinkingLevel.HIGH)
            else thinking_level
        )
        call_cfg_kwargs = dict(cfg_kwargs)
        call_cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=eff_thinking)
        call_config = types.GenerateContentConfig(**call_cfg_kwargs)

        for attempt in range(max_retries):
            _pace_request()
            t0 = time.monotonic()
            try:
                active_client = get_genai_client() if client is None else client
                resp = active_client.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=call_config,
                )
                elapsed = time.monotonic() - t0
                um = resp.usage_metadata
                prompt_tok = int(getattr(um, "prompt_token_count", 0) or 0)
                cand_tok = int(getattr(um, "candidates_token_count", 0) or 0)
                thought_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
                cached_tok = int(getattr(um, "cached_content_token_count", 0) or 0)
                total_tok = int(
                    getattr(um, "total_token_count", 0) or (prompt_tok + cand_tok + thought_tok)
                )
                usage = CallUsage(
                    model=candidate_model,
                    phase=phase,
                    thinking_level=eff_thinking.name,
                    prompt_tokens=prompt_tok,
                    candidates_tokens=cand_tok,
                    thoughts_tokens=thought_tok,
                    cached_tokens=cached_tok,
                    total_tokens=total_tok,
                    latency_sec=elapsed,
                    case_id=case_id,
                    note=note,
                )
                text = resp.text or ""
                return text, usage
            except genai_errors.APIError as e:
                last_err = e
                status_code = getattr(e, "code", None) or getattr(e, "status_code", None)
                err_msg = str(e)
                # Daily quota exhausted: mark this model exhausted and move immediately to next fallback
                if status_code == 429 and (
                    "PerDay" in err_msg or "requests per day" in err_msg.lower()
                ):
                    with _exhausted_models_lock:
                        _exhausted_models.add(candidate_model)
                    print(
                        f"[quota] {candidate_model} hit daily RPD quota; switching to fallback if available.",
                        flush=True,
                    )
                    break
                retryable = status_code in (408, 429, 500, 502, 503, 504) or (
                    status_code is None
                )
                if not retryable or attempt == max_retries - 1:
                    if candidate_model == model_chain[-1]:
                        raise
                    print(
                        f"[fallback] {candidate_model} failed ({status_code}); trying next fallback.",
                        flush=True,
                    )
                    break
                delay = min(45.0, base_delay * (2**attempt)) + random.uniform(0.5, 2.0)
                print(
                    f"[retry] model={candidate_model} phase={phase} note={note or case_id} "
                    f"status={status_code} attempt={attempt + 1}/{max_retries} sleep={delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)
            except Exception as e:  # noqa: BLE001
                last_err = e
                err_str = str(e).lower()
                retryable = any(
                    k in err_str
                    for k in (
                        "timeout",
                        "timed out",
                        "temporarily",
                        "unavailable",
                        "connection",
                        "reset",
                        "503",
                        "429",
                        "502",
                        "504",
                        "overloaded",
                    )
                )
                if not retryable or attempt == max_retries - 1:
                    if candidate_model == model_chain[-1]:
                        raise
                    break
                delay = min(45.0, base_delay * (2**attempt)) + random.uniform(0.5, 2.0)
                print(
                    f"[retry] model={candidate_model} phase={phase} note={note or case_id} "
                    f"err={type(e).__name__} attempt={attempt + 1}/{max_retries} sleep={delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)

    assert last_err is not None
    raise last_err
