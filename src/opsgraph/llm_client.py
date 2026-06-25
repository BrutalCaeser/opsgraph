"""
Unified LLM client for OpsGraph.

Provider cascade (all OpenAI-compatible):
  1. OpenRouter   — primary; 20 RPM, 200 req/day free
  2. Google AI Studio — fallback; 15 RPM, 1 500 req/day free
  3. Groq         — last resort; very high RPM, no daily req limit (token cap only)

Key behaviours:
  - Token-bucket rate limiter per provider (RPM ceiling).
  - Disk-based extraction cache keyed by SHA-256. Re-running skips already-processed docs.
  - Per-provider daily usage counter (data/extracted/_usage.json).
    When a provider's daily cap is detected, it is skipped for the rest of the day.
  - Retry-after: Google/Groq 429s include a retry delay; we sleep it before retrying.
  - DailyLimitExhausted: raised when ALL providers are dry. Clear message with reset hint.
  - Secrets hygiene: API keys never appear in logs or exceptions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIStatusError

load_dotenv()
logger = logging.getLogger(__name__)


# ── Constants ──────────────────────────────────────────────────────────────────

OPENROUTER_BASE_URL    = "https://openrouter.ai/api/v1"
GOOGLE_AI_STUDIO_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GROQ_BASE_URL          = "https://api.groq.com/openai/v1"

DEFAULT_EXTRACT_MODEL  = os.getenv("EXTRACT_MODEL",   "nvidia/nemotron-nano-9b-v2:free")
DEFAULT_AGENT_MODEL    = os.getenv("AGENT_MODEL",     "nvidia/nemotron-3-super-120b-a12b:free")
DEFAULT_FALLBACK_MODEL = os.getenv("FALLBACK_MODEL",  "gemini-2.0-flash")
DEFAULT_GROQ_MODEL     = os.getenv("GROQ_MODEL",      "llama-3.1-8b-instant")

# Daily request caps (conservative — actual limits are higher but we stay safe)
DAILY_CAPS = {
    "openrouter": int(os.getenv("OPENROUTER_DAILY_CAP", "190")),   # actual: 200
    "google":     int(os.getenv("GOOGLE_DAILY_CAP",     "1400")),  # actual: 1500
    "groq":       int(os.getenv("GROQ_DAILY_CAP",       "9999")),  # no req limit, token-capped
}

CACHE_DIR  = Path(os.getenv("DATA_EXTRACTED_DIR", "data/extracted")) / "_cache"
USAGE_FILE = Path(os.getenv("DATA_EXTRACTED_DIR", "data/extracted")) / "_usage.json"


# ── Custom exception ───────────────────────────────────────────────────────────

class DailyLimitExhausted(RuntimeError):
    """All configured providers have hit their daily request cap."""


# ── Token-bucket rate limiter ──────────────────────────────────────────────────

class _TokenBucket:
    """Thread-safe token bucket: `rate` tokens per `per` seconds."""

    def __init__(self, rate: float = 20.0, per: float = 60.0) -> None:
        self._rate = rate
        self._per = per
        self._tokens = rate
        self._last = time.monotonic()
        self._lock = Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            self._tokens = min(self._rate, self._tokens + elapsed * (self._rate / self._per))
            self._last = now
            if self._tokens < 1:
                sleep_for = (1 - self._tokens) * (self._per / self._rate)
                logger.debug("Rate limit: sleeping %.2fs", sleep_for)
                time.sleep(sleep_for)
                self._tokens = 0
            else:
                self._tokens -= 1


_openrouter_bucket = _TokenBucket(rate=20.0, per=60.0)
_google_bucket     = _TokenBucket(rate=14.0, per=60.0)   # 15 RPM with headroom
_groq_bucket       = _TokenBucket(rate=25.0, per=60.0)


# ── Daily usage counter ────────────────────────────────────────────────────────

_usage_lock = Lock()


def _load_usage() -> dict:
    today = str(date.today())
    if USAGE_FILE.exists():
        data = json.loads(USAGE_FILE.read_text())
        if data.get("date") == today:
            return data
    return {"date": today, "openrouter": 0, "google": 0, "groq": 0}


def _save_usage(usage: dict) -> None:
    USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    USAGE_FILE.write_text(json.dumps(usage))


def _increment_usage(provider: str) -> int:
    with _usage_lock:
        usage = _load_usage()
        usage[provider] = usage.get(provider, 0) + 1
        _save_usage(usage)
        return usage[provider]


def _provider_available(provider: str) -> bool:
    usage = _load_usage()
    return usage.get(provider, 0) < DAILY_CAPS[provider]


def usage_report() -> str:
    usage = _load_usage()
    lines = [f"Daily usage ({usage['date']}):"]
    for p in ("openrouter", "google", "groq"):
        used = usage.get(p, 0)
        cap  = DAILY_CAPS[p]
        lines.append(f"  {p:12s}: {used:4d} / {cap}")
    return "\n".join(lines)


# ── Disk cache ─────────────────────────────────────────────────────────────────

def _cache_key(messages: list[dict], model: str, response_format: dict | None) -> str:
    payload = json.dumps({"messages": messages, "model": model, "response_format": response_format},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _cache_read(key: str) -> str | None:
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())["content"]
    return None


def _cache_write(key: str, content: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{key}.json").write_text(json.dumps({"content": content}))


# ── Clients (lazy-initialized) ─────────────────────────────────────────────────

_openrouter_client: OpenAI | None = None
_google_client:     OpenAI | None = None
_groq_client:       OpenAI | None = None


def _get_openrouter() -> OpenAI:
    global _openrouter_client
    if _openrouter_client is None:
        key = os.getenv("OPENROUTER_API_KEY", "")
        if not key:
            raise EnvironmentError("OPENROUTER_API_KEY is not set.")
        _openrouter_client = OpenAI(api_key=key, base_url=OPENROUTER_BASE_URL)
    return _openrouter_client


def _get_google() -> OpenAI:
    global _google_client
    if _google_client is None:
        key = os.getenv("GOOGLE_AI_STUDIO_API_KEY", "")
        if not key:
            raise EnvironmentError("GOOGLE_AI_STUDIO_API_KEY is not set.")
        _google_client = OpenAI(api_key=key, base_url=GOOGLE_AI_STUDIO_BASE_URL)
    return _google_client


def _get_groq() -> OpenAI | None:
    global _groq_client
    if _groq_client is None:
        key = os.getenv("GROQ_API_KEY", "")
        if not key:
            return None   # Groq is optional
        _groq_client = OpenAI(api_key=key, base_url=GROQ_BASE_URL)
    return _groq_client


# ── Public interface ───────────────────────────────────────────────────────────

def chat(
    messages: list[dict[str, str]],
    model: str = DEFAULT_AGENT_MODEL,
    *,
    response_format: dict | None = None,
    use_cache: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> str:
    """
    Send a chat completion request.

    Args:
        messages:        OpenAI-format message list.
        model:           OpenRouter model ID (primary).
        response_format: e.g. {"type": "json_object"} for JSON mode.
        use_cache:       If True, check disk cache before calling the API.
        temperature:     0.0 for extraction/matching; higher for generation.
        max_tokens:      Max tokens in the response.

    Returns:
        The assistant's message content as a string.
    """
    if use_cache:
        key = _cache_key(messages, model, response_format)
        cached = _cache_read(key)
        if cached is not None:
            logger.debug("Cache hit: %s", key[:16])
            return cached

    content = _call_with_fallback(messages, model, response_format, temperature, max_tokens)

    if use_cache:
        _cache_write(key, content)

    return content


def _parse_retry_after(exc: Exception) -> float:
    """Extract retry-after seconds from a 429 error message. Returns 0 if not found."""
    msg = str(exc)
    # Google format: "retry in 11.332173137s"
    m = re.search(r"retry(?:Delay)?['\"]?\s*[:\s]+['\"]?(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1)) + 1.0   # +1s buffer
    # X-RateLimit-Reset-Requests style: just wait 60s if nothing parseable
    return 60.0 if "quota" in msg.lower() or "daily" in msg.lower() else 15.0


def _is_daily_exhausted(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "daily" in msg or ("quota" in msg and "day" in msg) or "limit: 0" in msg


def _call_provider(
    client: OpenAI,
    bucket: _TokenBucket,
    provider: str,
    kwargs: dict,
    model_override: str | None = None,
) -> str:
    """
    Call one provider with rate-limiting, daily-cap check, and retry-after sleep.
    Returns the content string.
    Raises DailyLimitExhausted if the provider's daily cap is confirmed hit.
    Raises the underlying exception for non-rate-limit errors.
    """
    if not _provider_available(provider):
        raise DailyLimitExhausted(f"{provider} daily cap reached (local counter).")

    call_kwargs = {**kwargs}
    if model_override:
        call_kwargs["model"] = model_override

    bucket.acquire()
    try:
        resp = client.chat.completions.create(**call_kwargs)
        _increment_usage(provider)
        return resp.choices[0].message.content or ""
    except (RateLimitError, APIStatusError) as e:
        if _is_daily_exhausted(e):
            # Mark locally so we don't retry this provider for the rest of the day
            with _usage_lock:
                usage = _load_usage()
                usage[provider] = DAILY_CAPS[provider]   # saturate the counter
                _save_usage(usage)
            raise DailyLimitExhausted(f"{provider} daily quota confirmed exhausted.") from e

        # RPM / transient 429 — sleep the retry-after, then let caller decide
        wait = _parse_retry_after(e)
        logger.warning("%s 429 (transient) — sleeping %.0fs before fallback.", provider, wait)
        time.sleep(wait)
        raise   # re-raise so caller can try the next provider


def _call_with_fallback(
    messages: list[dict],
    model: str,
    response_format: dict | None,
    temperature: float,
    max_tokens: int,
) -> str:
    base_kwargs: dict[str, Any] = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if response_format:
        base_kwargs["response_format"] = response_format

    exhausted: list[str] = []

    # ── 1. OpenRouter ──────────────────────────────────────────────────────────
    try:
        return _call_provider(_get_openrouter(), _openrouter_bucket, "openrouter", base_kwargs)
    except DailyLimitExhausted:
        logger.warning("OpenRouter daily limit — trying Google AI Studio.")
        exhausted.append("openrouter")
    except Exception as e:
        logger.warning("OpenRouter error (%s) — trying Google AI Studio.", type(e).__name__)

    # ── 2. Google AI Studio ────────────────────────────────────────────────────
    try:
        return _call_provider(
            _get_google(), _google_bucket, "google", base_kwargs,
            model_override=DEFAULT_FALLBACK_MODEL,
        )
    except DailyLimitExhausted:
        logger.warning("Google AI Studio daily limit — trying Groq.")
        exhausted.append("google")
    except Exception as e:
        logger.warning("Google AI Studio error (%s) — trying Groq.", type(e).__name__)

    # ── 3. Groq ────────────────────────────────────────────────────────────────
    groq = _get_groq()
    if groq:
        try:
            return _call_provider(
                groq, _groq_bucket, "groq", base_kwargs,
                model_override=DEFAULT_GROQ_MODEL,
            )
        except DailyLimitExhausted:
            exhausted.append("groq")
        except Exception as e:
            logger.warning("Groq error (%s).", type(e).__name__)
    else:
        logger.debug("Groq not configured (GROQ_API_KEY not set).")

    # ── All providers exhausted ────────────────────────────────────────────────
    raise DailyLimitExhausted(
        "All LLM providers have hit their daily request cap.\n"
        f"  Exhausted: {exhausted}\n"
        "  OpenRouter resets at UTC midnight. Google AI Studio resets at UTC midnight.\n"
        "  Re-run tomorrow — already-extracted docs are cached and will be skipped.\n"
        f"  {usage_report()}"
    )


def extract(
    document_text: str,
    system_prompt: str,
    model: str = DEFAULT_EXTRACT_MODEL,
) -> str:
    """
    Schema-guided extraction call. Always uses JSON mode. Always cached.

    The system_prompt should embed the ontology schema and demand JSON output.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": document_text},
    ]
    return chat(messages, model=model, response_format={"type": "json_object"},
                use_cache=True, temperature=0.0)
