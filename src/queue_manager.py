"""Asynchronous message queue, rate-limit, retry, and FAQ fallback simulator."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from src.faq_cache import FAQCache


@dataclass(order=True)
class QueuedItem:
    """Priority-ordered wrapper for asyncio.PriorityQueue."""

    priority: int
    sequence: int
    message: "WebhookMessage" = field(compare=False)


@dataclass
class WebhookMessage:
    """Simulated incoming WhatsApp webhook payload."""

    message_id: str
    user_id: str
    text: str
    is_emergency: bool = False
    simulate_transient_failure: bool = False
    idempotency_key: Optional[str] = None
    attempts: int = 0


class SimulatedRateLimiter:
    """Simulated LLM Gateway rate limiter with HTTP 429 burst enforcement."""

    def __init__(self, limit_per_minute: int = 3_000, window_seconds: float = 0.05) -> None:
        """
        Args:
            limit_per_minute: Production rate limit (e.g., 3000 or 9000 req/min).
            window_seconds: Discrete micro-window duration used to model per-second
                            token replenishment proportionally inside fast notebook runs.
        """
        self.limit_per_minute = limit_per_minute
        self.requests_per_second_budget = limit_per_minute / 60.0
        self.window_seconds = window_seconds
        self.max_window_requests = max(1.0, self.requests_per_second_budget * window_seconds)
        self._window_start = time.monotonic()
        self._window_count = 0.0
        self.rate_limit_429_count = 0
        self.accepted_count = 0

    def try_acquire(self, llm_requests_needed: float = 1.8) -> Tuple[bool, int]:
        """Attempt to acquire API quota; returns (allowed, http_status_code)."""
        now = time.monotonic()
        elapsed = now - self._window_start
        if elapsed >= self.window_seconds:
            self._window_start = now
            self._window_count = 0.0

        if self._window_count + llm_requests_needed > self.max_window_requests:
            self.rate_limit_429_count += 1
            return False, 429

        self._window_count += llm_requests_needed
        self.accepted_count += 1
        return True, 200


class AsyncQueueProcessor:
    """Simulates WhatsApp webhook ingestion -> PriorityQueue -> Async workers."""

    def __init__(
        self,
        num_workers: int = 8,
        api_limit_rpm: int = 3_000,
        max_retries: int = 3,
        base_backoff_sec: float = 0.04,
        faq_cache: Optional[FAQCache] = None,
        rate_window_sec: float = 0.05,
    ) -> None:
        self.num_workers = num_workers
        self.api_limit_rpm = api_limit_rpm
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.faq_cache = faq_cache

        self.queue: asyncio.PriorityQueue[QueuedItem] = asyncio.PriorityQueue()
        self._sequence = 0
        self._seen_keys: Set[str] = set()
        self._finalized_ids: Set[str] = set()

        self.rate_limiter = SimulatedRateLimiter(
            limit_per_minute=api_limit_rpm,
            window_seconds=rate_window_sec,
        )

        # Lifecycle state counters
        self.enqueued_count = 0
        self.deduplicated_count = 0
        self.processing_count = 0
        self.completed_count = 0
        self.failed_count = 0
        self.retried_count = 0
        self.cache_served_count = 0
        self.emergency_prioritized_count = 0

        self.dequeue_order: List[Dict[str, Any]] = []
        self.results: List[Dict[str, Any]] = []
        self.dead_letter_queue: List[Dict[str, Any]] = []

    async def ingest_webhook(self, msg: WebhookMessage) -> bool:
        """Validate idempotency and enqueue incoming WhatsApp message."""
        dedup_key = msg.idempotency_key or msg.message_id
        if dedup_key in self._seen_keys:
            self.deduplicated_count += 1
            return False

        self._seen_keys.add(dedup_key)
        self._sequence += 1
        priority = 1 if msg.is_emergency else 2
        if msg.is_emergency:
            self.emergency_prioritized_count += 1
        await self.queue.put(QueuedItem(priority=priority, sequence=self._sequence, message=msg))
        self.enqueued_count += 1
        return True

    def _record_final_result(self, payload: Dict[str, Any]) -> None:
        """Guarantee each message_id is finalized at most once (no duplicate completion)."""
        msg_id = payload["message_id"]
        if msg_id in self._finalized_ids:
            return
        self._finalized_ids.add(msg_id)
        self.results.append(payload)

    async def _process_single(self, worker_id: int, msg: WebhookMessage) -> None:
        """Process one queued message with FAQ cache check, rate limit, and backoff retry."""
        dedup_key = msg.idempotency_key or msg.message_id
        self.dequeue_order.append(
            {
                "dequeue_seq": len(self.dequeue_order) + 1,
                "message_id": msg.message_id,
                "idempotency_key": dedup_key,
                "priority": "EMERGENCY (P1)" if msg.is_emergency else "NORMAL (P2)",
                "worker_id": worker_id,
            }
        )

        # Step 1: Check FAQ cache first (emergencies always bypass cache for priority alert)
        if self.faq_cache is not None and not msg.is_emergency:
            cache_res = self.faq_cache.lookup(msg.text)
            if cache_res["hit"]:
                self.cache_served_count += 1
                self.completed_count += 1
                self._record_final_result(
                    {
                        "message_id": msg.message_id,
                        "idempotency_key": dedup_key,
                        "worker_id": worker_id,
                        "priority": "NORMAL",
                        "status": "COMPLETED_FAQ_CACHE",
                        "attempts": msg.attempts + 1,
                        "faq_id": cache_res["faq_id"],
                    }
                )
                return

        # Step 2: Process with transient fault + rate-limit handling & exponential backoff
        while msg.attempts <= self.max_retries:
            msg.attempts += 1

            # Simulated transient error on first attempt if requested
            if msg.simulate_transient_failure and msg.attempts == 1:
                if msg.attempts <= self.max_retries:
                    self.retried_count += 1
                    await asyncio.sleep(self.base_backoff_sec)
                    continue

            # Emergency messages use priority lane (bypass normal throttling)
            if msg.is_emergency:
                await asyncio.sleep(0.005)
                self.completed_count += 1
                self._record_final_result(
                    {
                        "message_id": msg.message_id,
                        "idempotency_key": dedup_key,
                        "worker_id": worker_id,
                        "priority": "EMERGENCY",
                        "status": "COMPLETED_PRIORITY_LANE",
                        "attempts": msg.attempts,
                        "faq_id": None,
                    }
                )
                return

            allowed, status_code = self.rate_limiter.try_acquire(llm_requests_needed=1.8)
            if allowed:
                await asyncio.sleep(0.01)
                self.completed_count += 1
                self._record_final_result(
                    {
                        "message_id": msg.message_id,
                        "idempotency_key": dedup_key,
                        "worker_id": worker_id,
                        "priority": "NORMAL",
                        "status": "COMPLETED_LLM_API",
                        "attempts": msg.attempts,
                        "faq_id": None,
                    }
                )
                return

            # HTTP 429 received -> exponential backoff retry up to max_retries
            if msg.attempts <= self.max_retries:
                self.retried_count += 1
                backoff = self.base_backoff_sec * (2 ** (msg.attempts - 1))
                await asyncio.sleep(backoff)
            else:
                self.failed_count += 1
                dlq_entry = {
                    "message_id": msg.message_id,
                    "idempotency_key": dedup_key,
                    "user_id": msg.user_id,
                    "text": msg.text,
                    "attempts": msg.attempts,
                    "reason": f"HTTP {status_code} Rate Limit Exhausted after {msg.attempts} attempts",
                }
                self.dead_letter_queue.append(dlq_entry)
                self._record_final_result(
                    {
                        "message_id": msg.message_id,
                        "idempotency_key": dedup_key,
                        "worker_id": worker_id,
                        "priority": "NORMAL",
                        "status": "FAILED_429_DLQ",
                        "attempts": msg.attempts,
                        "faq_id": None,
                    }
                )
                return

    async def _worker(self, worker_id: int) -> None:
        while True:
            item = await self.queue.get()
            self.processing_count += 1
            try:
                await self._process_single(worker_id, item.message)
            finally:
                self.processing_count -= 1
                self.queue.task_done()

    async def run_batch(self, messages: List[WebhookMessage]) -> Dict[str, Any]:
        """Ingest a batch of webhook messages and process them concurrently."""
        t0 = time.perf_counter()
        # Enqueue burst first so PriorityQueue pops Priority-1 emergencies ahead of normal items
        for msg in messages:
            await self.ingest_webhook(msg)

        workers = [asyncio.create_task(self._worker(i + 1)) for i in range(self.num_workers)]
        await self.queue.join()
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

        elapsed_sec = time.perf_counter() - t0
        return {
            "num_workers": self.num_workers,
            "api_limit_rpm": self.api_limit_rpm,
            "incoming_webhooks": len(messages),
            "enqueued_unique": self.enqueued_count,
            "deduplicated": self.deduplicated_count,
            "pending_remaining": self.queue.qsize(),
            "processing_remaining": self.processing_count,
            "completed": self.completed_count,
            "failed_dlq": self.failed_count,
            "retried": self.retried_count,
            "http_429_events": self.rate_limiter.rate_limit_429_count,
            "served_by_faq_cache": self.cache_served_count,
            "emergency_prioritized": self.emergency_prioritized_count,
            "elapsed_seconds": round(elapsed_sec, 3),
        }
