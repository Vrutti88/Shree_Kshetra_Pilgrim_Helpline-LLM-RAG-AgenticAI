"""LLM Gateway handling Gemini provider calls, local rate-limit simulation, retries, and request tracking."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_NORMAL_RPM = 3_000
FESTIVAL_UPGRADED_RPM = 9_000


def sanitize_error_message(msg: str) -> str:
    """Redact potential API key patterns from logs and status payloads."""
    cleaned = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED_KEY]", str(msg))
    cleaned = re.sub(r"(api[_-]?key=)[^\s&]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:240]


def classify_llm_error(exc: Exception) -> Tuple[str, str]:
    """Classify Gemini SDK / network exceptions into clear auditable error codes."""
    msg = sanitize_error_message(str(exc))
    low = msg.lower()
    cls_name = type(exc).__name__.lower()

    if any(k in low for k in ["api_key_invalid", "api key not valid", "unauthenticated", "permission_denied", "401 ", "403 "]):
        return "invalid_api_key", f"Invalid or unauthorized Gemini API key ({type(exc).__name__})."
    if any(k in low for k in ["404", "not_found", "is no longer available", "not found for api version", "model_not_found"]):
        return "model_not_found", f"Configured Gemini model not found or deprecated ({type(exc).__name__}: {msg})."
    if any(k in low for k in ["429", "resource_exhausted", "rate limit", "quota", "too many requests"]):
        return "rate_limit_exceeded", f"LLM API rate limit or quota exceeded ({type(exc).__name__})."
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)) or any(
        k in cls_name or k in low for k in ["timeout", "connect", "dns", "network", "unreachable", "ssl"]
    ):
        return "network_failure", f"Network failure contacting LLM provider ({type(exc).__name__})."
    return "other_llm_error", f"LLM provider error ({type(exc).__name__}: {msg})."


class LLMGateway:
    """Centralized gateway for Gemini API requests, local rate limiting, retries, and stats.

    Important Architecture Note:
    - The sliding-window RPM limiter inside this class tracks requests within THIS local
      Python process only. Across multiple deployed containers, a shared distributed
      rate limiter (e.g., Redis token bucket or external API gateway) is required.
    - `actual_provider_requests` tracks real calls sent to Gemini, completely separate
      from CO3 planning assumptions (1.8 req/turn) or queue simulation counts.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        scenario_mode: Optional[str] = None,
        rate_limit_rpm: Optional[int] = None,
        max_retries: int = 2,
        base_backoff_sec: float = 0.25,
    ) -> None:
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.scenario_mode = (scenario_mode or os.getenv("HELPLINE_TRAFFIC_MODE") or "normal").strip().lower()
        self.festival_upgrade_approved = (
            os.getenv("FESTIVAL_RATE_LIMIT_UPGRADED", "false").strip().lower() == "true"
            or self.scenario_mode == "festival"
        )

        # Enforce 3,000 RPM by default; 9,000 RPM only for approved festival mode (2-week notice rule)
        if rate_limit_rpm is not None:
            self.rate_limit_rpm = int(rate_limit_rpm)
        elif self.festival_upgrade_approved:
            env_rpm = os.getenv("LLM_API_RATE_LIMIT_RPM")
            self.rate_limit_rpm = int(env_rpm) if env_rpm else FESTIVAL_UPGRADED_RPM
        else:
            self.rate_limit_rpm = DEFAULT_NORMAL_RPM

        self.max_retries = max(0, int(max_retries))
        self.base_backoff_sec = float(base_backoff_sec)
        self._lock = threading.Lock()
        self._window_start = time.monotonic()
        self._window_requests = 0

        # Actual provider telemetry (strictly distinct from 1.8 planning assumption)
        self.actual_provider_requests = 0
        self.actual_provider_successes = 0
        self.actual_provider_failures = 0
        self.local_rate_limited_count = 0
        self.provider_rate_limited_count = 0
        self.retries_performed = 0

        key_present = bool((os.getenv("GEMINI_API_KEY") or "").strip())
        self.last_status: Dict[str, Any] = {
            "key_configured": key_present,
            "model": self.model,
            "scenario_mode": self.scenario_mode,
            "rate_limit_rpm": self.rate_limit_rpm,
            "rate_limit_scope": "local_process_only",
            "status": "not_attempted" if key_present else "api_key_missing",
            "available": None if key_present else False,
            "last_error": None if key_present else "GEMINI_API_KEY is not set; using local fallback.",
            "last_checked_utc": None,
        }

    def configure_rate_limit(self, scenario_mode: str = "normal", festival_upgrade_approved: bool = False) -> int:
        """Switch between default 3,000 RPM and festival-upgraded 9,000 RPM."""
        mode = scenario_mode.strip().lower()
        with self._lock:
            self.scenario_mode = mode
            self.festival_upgrade_approved = festival_upgrade_approved or (mode == "festival")
            self.rate_limit_rpm = FESTIVAL_UPGRADED_RPM if self.festival_upgrade_approved else DEFAULT_NORMAL_RPM
            self.last_status["scenario_mode"] = self.scenario_mode
            self.last_status["rate_limit_rpm"] = self.rate_limit_rpm
            return self.rate_limit_rpm

    def _try_acquire_local_quota(self) -> bool:
        """Check local per-process 60-second sliding budget."""
        with self._lock:
            now = time.monotonic()
            if now - self._window_start >= 60.0:
                self._window_start = now
                self._window_requests = 0
            if self._window_requests >= self.rate_limit_rpm:
                self.local_rate_limited_count += 1
                return False
            self._window_requests += 1
            return True

    def generate(
        self,
        prompt: str,
        client_override: Any = None,
    ) -> Dict[str, Any]:
        """Execute a Gemini generation request with local rate check, retries, and clean fallback status."""
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        self.last_status["key_configured"] = bool(api_key)
        self.last_status["model"] = self.model

        if not api_key and client_override is None:
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            err = "GEMINI_API_KEY is not configured; using local fallback."
            self.last_status.update(
                {"status": "api_key_missing", "available": False, "last_error": err, "last_checked_utc": now_utc}
            )
            return {
                "ok": False,
                "text": None,
                "used_external_llm": False,
                "actual_requests_made": 0,
                "llm_status": "api_key_missing",
                "llm_error": err,
                "model": self.model,
            }

        if not self._try_acquire_local_quota():
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            err = f"Local process rate limit ({self.rate_limit_rpm} RPM) reached."
            self.last_status.update(
                {"status": "rate_limit_exceeded", "available": False, "last_error": err, "last_checked_utc": now_utc}
            )
            return {
                "ok": False,
                "text": None,
                "used_external_llm": False,
                "actual_requests_made": 0,
                "llm_status": "rate_limit_exceeded",
                "llm_error": err,
                "model": self.model,
            }

        try:
            if client_override is not None:
                client = client_override
            else:
                from google import genai  # type: ignore

                client = genai.Client(api_key=api_key)
        except Exception as exc:
            err_code, safe_msg = classify_llm_error(exc)
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            self.last_status.update(
                {"status": err_code, "available": False, "last_error": safe_msg, "last_checked_utc": now_utc}
            )
            return {
                "ok": False,
                "text": None,
                "used_external_llm": False,
                "actual_requests_made": 0,
                "llm_status": err_code,
                "llm_error": safe_msg,
                "model": self.model,
            }

        attempts = 0
        last_code = "other_llm_error"
        last_msg = "Unknown error"

        while attempts <= self.max_retries:
            attempts += 1
            with self._lock:
                self.actual_provider_requests += 1

            try:
                resp = client.models.generate_content(model=self.model, contents=prompt)
                text = (getattr(resp, "text", None) or "").strip()
                if not text:
                    raise RuntimeError("Empty response received from Gemini API.")

                with self._lock:
                    self.actual_provider_successes += 1
                now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                self.last_status.update(
                    {"status": "ok", "available": True, "last_error": None, "last_checked_utc": now_utc}
                )
                return {
                    "ok": True,
                    "text": text,
                    "used_external_llm": True,
                    "actual_requests_made": attempts,
                    "llm_status": "ok",
                    "llm_error": None,
                    "model": self.model,
                }
            except Exception as exc:
                err_code, safe_msg = classify_llm_error(exc)
                last_code, last_msg = err_code, safe_msg
                if err_code == "rate_limit_exceeded":
                    with self._lock:
                        self.provider_rate_limited_count += 1

                # Do not repeatedly call the LLM on HTTP 429 rate-limit; only retry transient network failures.
                retryable = err_code == "network_failure"
                if retryable and attempts <= self.max_retries:
                    with self._lock:
                        self.retries_performed += 1
                    time.sleep(self.base_backoff_sec * (2 ** (attempts - 1)))
                    continue
                break

        with self._lock:
            self.actual_provider_failures += 1
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.last_status.update(
            {"status": last_code, "available": False, "last_error": last_msg, "last_checked_utc": now_utc}
        )
        logger.warning("LLMGateway fallback [%s]: %s", last_code, last_msg)
        return {
            "ok": False,
            "text": None,
            "used_external_llm": False,
            "actual_requests_made": attempts,
            "llm_status": last_code,
            "llm_error": last_msg,
            "model": self.model,
        }

    def check_health(self, probe: bool = False, client_override: Any = None) -> Dict[str, Any]:
        """Report API key presence separately from live provider reachability."""
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        self.last_status["key_configured"] = bool(api_key)
        self.last_status["model"] = self.model
        if not api_key and client_override is None:
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            self.last_status.update(
                {
                    "status": "api_key_missing",
                    "available": False,
                    "last_error": "GEMINI_API_KEY is not configured.",
                    "last_checked_utc": now_utc,
                }
            )
            return dict(self.last_status)

        if probe:
            self.generate("Reply with OK", client_override=client_override)
        return dict(self.last_status)

    def get_stats(self) -> Dict[str, Any]:
        """Return actual runtime provider statistics (distinct from 1.8 planning assumptions)."""
        with self._lock:
            return {
                "model": self.model,
                "scenario_mode": self.scenario_mode,
                "festival_upgrade_approved": self.festival_upgrade_approved,
                "rate_limit_rpm": self.rate_limit_rpm,
                "rate_limit_scope": "local_process_only",
                "actual_provider_requests": self.actual_provider_requests,
                "actual_provider_successes": self.actual_provider_successes,
                "actual_provider_failures": self.actual_provider_failures,
                "local_rate_limited_count": self.local_rate_limited_count,
                "provider_rate_limited_count": self.provider_rate_limited_count,
                "retries_performed": self.retries_performed,
                "last_status": dict(self.last_status),
            }
