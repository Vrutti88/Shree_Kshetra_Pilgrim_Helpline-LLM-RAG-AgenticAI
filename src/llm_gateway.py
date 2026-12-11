"""Logical LLM Gateway with centralized RPM rate limiting, status tracking, and credential hygiene."""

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


def sanitize_error_message(msg: str) -> str:
    """Redact accidental key strings and truncate error text for safe logging/API output."""
    cleaned = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED_KEY]", str(msg))
    cleaned = re.sub(r"(api[_-]?key=)[^\s&]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:240]


def classify_gemini_error(exc: Exception) -> Tuple[str, str]:
    """Categorize Gemini SDK/network exceptions into clear, auditable status codes."""
    msg = sanitize_error_message(str(exc))
    low = msg.lower()
    cls_name = type(exc).__name__.lower()

    if any(
        k in low
        for k in ["api_key_invalid", "api key not valid", "unauthenticated", "permission_denied", "401 ", "403 "]
    ):
        return "invalid_api_key", f"Invalid or unauthorized Gemini API key ({type(exc).__name__})."
    if any(
        k in low
        for k in ["404", "not_found", "is no longer available", "not found for api version", "model_not_found"]
    ):
        return "model_not_found", f"Configured Gemini model not found or deprecated ({type(exc).__name__}: {msg})."
    if any(k in low for k in ["429", "resource_exhausted", "rate limit", "quota", "too many requests"]):
        return "rate_limit_exceeded", f"Gemini API rate limit or quota exceeded ({type(exc).__name__})."
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)) or any(
        k in cls_name or k in low
        for k in ["timeout", "connect", "dns", "nameresolution", "network", "unreachable", "ssl", "remoteprotocol"]
    ):
        return "network_failure", f"Network failure while contacting Gemini API ({type(exc).__name__})."
    return "other_llm_error", f"LLM call failed ({type(exc).__name__}: {msg})."


class GatewayRateLimitError(RuntimeError):
    """Raised when the logical LLM Gateway RPM budget is exhausted (HTTP 429 equivalent)."""


class LLMGateway:
    """Single logical LLM Gateway routing all model requests with RPM throttling and health telemetry."""

    def __init__(
        self,
        model: Optional[str] = None,
        rate_limit_rpm: Optional[int] = None,
        window_seconds: float = 60.0,
    ) -> None:
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        env_rpm = os.getenv("LLM_API_RATE_LIMIT_RPM")
        if rate_limit_rpm is not None:
            self.rate_limit_rpm = max(0, int(rate_limit_rpm))
        else:
            self.rate_limit_rpm = int(env_rpm) if env_rpm else 9000
        self.window_seconds = float(window_seconds)

        self._lock = threading.Lock()
        self._window_start = time.monotonic()
        self._window_requests = 0

        self.total_requests = 0
        self.accepted_requests = 0
        self.rate_limited_requests = 0
        self.failed_requests = 0

        key_present = bool((os.getenv("GEMINI_API_KEY") or "").strip())
        self.last_status: Dict[str, Any] = {
            "key_configured": key_present,
            "model": self.model,
            "rate_limit_rpm": self.rate_limit_rpm,
            "status": "not_attempted" if key_present else "api_key_missing",
            "available": None if key_present else False,
            "last_error": None if key_present else "GEMINI_API_KEY is not set in environment.",
            "last_checked_utc": None,
        }

    def set_rate_limit(self, rate_limit_rpm: int, reset_window: bool = False) -> None:
        """Update RPM limit (e.g. 3,000 vs 9,000 RPM) cleanly."""
        with self._lock:
            self.rate_limit_rpm = max(0, int(rate_limit_rpm))
            self.last_status["rate_limit_rpm"] = self.rate_limit_rpm
            if reset_window:
                self._window_start = time.monotonic()
                self._window_requests = 0

    def _refresh_window_locked(self) -> None:
        now = time.monotonic()
        if (now - self._window_start) >= self.window_seconds:
            self._window_start = now
            self._window_requests = 0

    def is_rate_limited(self) -> bool:
        """Return True if gateway RPM window is currently exhausted or last external call hit 429."""
        with self._lock:
            self._refresh_window_locked()
            if self.rate_limit_rpm <= 0 or self._window_requests >= self.rate_limit_rpm:
                return True
        return False

    def try_acquire(self) -> Tuple[bool, int]:
        """Acquire one logical LLM request slot under the configured RPM limit."""
        with self._lock:
            self._refresh_window_locked()
            self.total_requests += 1
            if self.rate_limit_rpm <= 0 or self._window_requests >= self.rate_limit_rpm:
                self.rate_limited_requests += 1
                self.last_status.update(
                    {
                        "status": "rate_limit_exceeded",
                        "available": False,
                        "last_error": f"LLM Gateway local quota reached ({self.rate_limit_rpm} RPM).",
                        "last_checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                )
                return False, 429
            self._window_requests += 1
            self.accepted_requests += 1
            return True, 200

    def generate_content(
        self,
        contents: Any,
        config: Any = None,
        model: Optional[str] = None,
        client_override: Any = None,
    ) -> Any:
        """Send all LLM requests through this gateway with RPM throttling and sanitized errors."""
        target_model = model or self.model
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key and client_override is None:
            self.last_status.update(
                {
                    "key_configured": False,
                    "model": target_model,
                    "status": "api_key_missing",
                    "available": False,
                    "last_error": "GEMINI_API_KEY is not configured.",
                    "last_checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        allowed, status_code = self.try_acquire()
        if not allowed:
            raise GatewayRateLimitError(
                f"429 RESOURCE_EXHAUSTED: LLM Gateway rate limit reached ({self.rate_limit_rpm} RPM, HTTP {status_code})."
            )

        try:
            if client_override is not None:
                client = client_override
            else:
                from google import genai  # type: ignore

                client = genai.Client(api_key=api_key)

            kwargs: Dict[str, Any] = {"model": target_model, "contents": contents}
            if config is not None:
                kwargs["config"] = config
            resp = client.models.generate_content(**kwargs)

            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            self.last_status.update(
                {
                    "key_configured": bool(api_key),
                    "model": target_model,
                    "status": "ok",
                    "available": True,
                    "last_error": None,
                    "last_checked_utc": now_utc,
                }
            )
            return resp
        except Exception as exc:
            self.failed_requests += 1
            err_code, safe_msg = classify_gemini_error(exc)
            if err_code == "rate_limit_exceeded":
                with self._lock:
                    self.rate_limited_requests += 1
            self.last_status.update(
                {
                    "key_configured": bool(api_key),
                    "model": target_model,
                    "status": err_code,
                    "available": False,
                    "last_error": safe_msg,
                    "last_checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            raise

    def probe_health(self, probe: bool = False, model: Optional[str] = None) -> Dict[str, Any]:
        """Return key configuration & gateway health status, optionally executing a live probe."""
        target_model = model or self.model
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        self.last_status["key_configured"] = bool(api_key)
        self.last_status["model"] = target_model
        self.last_status["rate_limit_rpm"] = self.rate_limit_rpm

        if not api_key:
            self.last_status.update(
                {
                    "status": "api_key_missing",
                    "available": False,
                    "last_error": "GEMINI_API_KEY is not configured.",
                    "last_checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            return dict(self.last_status)

        if not probe:
            return dict(self.last_status)

        try:
            resp = self.generate_content(contents="Reply with exactly OK", model=target_model)
            if not (resp and getattr(resp, "text", None)):
                self.last_status.update(
                    {
                        "status": "other_llm_error",
                        "available": False,
                        "last_error": "Empty response returned from Gemini API.",
                        "last_checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                )
        except Exception as exc:
            err_code, safe_msg = classify_gemini_error(exc)
            logger.warning("Gemini health probe failed [%s]: %s", err_code, safe_msg)
        return dict(self.last_status)

    def get_metrics(self) -> Dict[str, Any]:
        """Return logical gateway telemetry counters."""
        with self._lock:
            self._refresh_window_locked()
            return {
                "model": self.model,
                "rate_limit_rpm": self.rate_limit_rpm,
                "current_window_requests": self._window_requests,
                "total_requests": self.total_requests,
                "accepted_requests": self.accepted_requests,
                "rate_limited_requests": self.rate_limited_requests,
                "failed_requests": self.failed_requests,
                "status": self.last_status["status"],
                "available": self.last_status["available"],
            }
