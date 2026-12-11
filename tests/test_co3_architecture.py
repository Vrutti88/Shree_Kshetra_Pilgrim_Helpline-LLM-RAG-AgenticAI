"""Verification tests for CO3 capacity sizing, costs, autoscaling, queue, release hygiene, and LLMGateway."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.autoscaler import simulate_autoscaling  # noqa: E402
from src.cost_calculator import calculate_container_cost, calculate_daily_llm_cost  # noqa: E402
from src.faq_cache import FAQCache  # noqa: E402
from src.llm_gateway import DEFAULT_NORMAL_RPM, FESTIVAL_UPGRADED_RPM, LLMGateway  # noqa: E402
from src.queue_manager import AsyncQueueProcessor, WebhookMessage  # noqa: E402
from src.release_hygiene import PromptRegistry, RequestTracer, simulate_canary_release  # noqa: E402
from src.traffic_simulator import (  # noqa: E402
    FESTIVAL_DAY_CONVERSATIONS,
    NORMAL_DAY_CONVERSATIONS,
    TOP_20_FAQ_SHARE,
    calculate_capacity_metrics,
    generate_traffic_spike_timeline,
)


class TestCO3CalculationsAndInfrastructureSim(unittest.TestCase):
    """Verify exact CO3 sizing, costs, queue, autoscaling, release hygiene, and gateway RPM config."""

    def test_peak_hour_capacity_calculations(self) -> None:
        normal = calculate_capacity_metrics(NORMAL_DAY_CONVERSATIONS, scenario="Normal Day")
        self.assertEqual(normal.peak_hour_conversations, 3_600)
        self.assertEqual(normal.total_peak_turns, 10_800)
        self.assertEqual(normal.turns_per_second, 3.0)
        self.assertEqual(normal.concurrent_turns, 12.0)
        self.assertEqual(normal.containers_without_headroom, 1)  # ceil(0.3) = 1; raw is 12/40 = 0.3
        self.assertAlmostEqual(normal.concurrent_turns / 40.0, 0.3, places=3)
        self.assertEqual(normal.containers_with_headroom, 1)
        self.assertEqual(normal.llm_requests_per_minute, 324.0)
        self.assertTrue(normal.fits_current_api_limit)

        festival = calculate_capacity_metrics(FESTIVAL_DAY_CONVERSATIONS, scenario="Festival Day")
        self.assertEqual(festival.peak_hour_conversations, 72_000)
        self.assertEqual(festival.total_peak_turns, 216_000)
        self.assertEqual(festival.turns_per_second, 60.0)
        self.assertEqual(festival.concurrent_turns, 240.0)
        self.assertEqual(festival.containers_without_headroom, 6)
        self.assertEqual(festival.containers_with_headroom, 9)
        self.assertEqual(festival.llm_requests_per_minute, 6_480.0)
        self.assertFalse(festival.fits_current_api_limit)
        self.assertTrue(festival.fits_upgraded_api_limit)

    def test_cost_calculations(self) -> None:
        uncached = calculate_daily_llm_cost(FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=0.0)
        self.assertEqual(uncached["total_turns"], 1_800_000)
        self.assertEqual(uncached["uncached_requests"], 3_240_000)
        self.assertEqual(uncached["uncached_cost_inr"], 972_000.0)

        cached = calculate_daily_llm_cost(FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=TOP_20_FAQ_SHARE)
        self.assertEqual(cached["effective_requests"], 1_458_000)
        self.assertEqual(cached["effective_cost_inr"], 437_400.0)
        self.assertEqual(cached["daily_savings_inr"], 534_600.0)

        containers = calculate_container_cost(num_containers=9, days=7)
        self.assertEqual(containers["total_period_container_cost_inr"], 13_608.0)

    def test_autoscaler_and_async_queue_simulations(self) -> None:
        timeline = generate_traffic_spike_timeline()
        reactive = simulate_autoscaling(timeline, strategy="reactive")
        prewarm = simulate_autoscaling(timeline, strategy="predictive_prewarm")
        self.assertLessEqual(prewarm["queue_depth"].max(), reactive["queue_depth"].max())

        faq_cache = FAQCache(PROJECT_ROOT / "data" / "temple_faqs.csv")
        proc = AsyncQueueProcessor(num_workers=4, api_limit_rpm=9_000, max_retries=2, base_backoff_sec=0.005, faq_cache=faq_cache)
        msgs = [
            WebhookMessage("m1", "u1", "What are the daily darshan timings at Shree Kshetra Temple?", idempotency_key="k1"),
            WebhookMessage("m1_dup", "u1", "What are the daily darshan timings at Shree Kshetra Temple?", idempotency_key="k1"),
            WebhookMessage("m2", "u2", "Emergency injured pilgrim near Gate 1", is_emergency=True, idempotency_key="k2"),
            WebhookMessage("m3", "u3", "Are baby feeding rooms available?", simulate_transient_failure=True, idempotency_key="k3"),
        ]
        summary = asyncio.run(proc.run_batch(msgs))
        self.assertEqual(summary["enqueued_unique"], 3)
        self.assertEqual(summary["deduplicated"], 1)
        self.assertEqual(summary["completed"], 3)
        self.assertEqual(summary["failed_dlq"], 0)
        self.assertGreaterEqual(summary["served_by_faq_cache"], 1)

    def test_release_hygiene_and_llm_gateway_modes(self) -> None:
        reg = PromptRegistry()
        self.assertEqual(reg.active.version, "v2")
        reg.activate("v3")
        self.assertEqual(reg.rollback().version, "v2")

        canary = simulate_canary_release()
        self.assertIn(canary["decision"], {"PROMOTE_CANARY", "ROLLBACK_TO_STABLE"})

        tracer = RequestTracer()
        out = tracer.trace_stage("rag_retrieve", lambda: "ok")
        self.assertEqual(out, "ok")
        self.assertEqual(len(tracer.spans), 1)

        gw = LLMGateway(scenario_mode="normal")
        self.assertEqual(gw.rate_limit_rpm, DEFAULT_NORMAL_RPM)
        self.assertEqual(gw.configure_rate_limit("festival", festival_upgrade_approved=True), FESTIVAL_UPGRADED_RPM)
        stats = gw.get_stats()
        self.assertEqual(stats["rate_limit_scope"], "local_process_only")
        self.assertEqual(stats["actual_provider_requests"], 0)


if __name__ == "__main__":
    unittest.main()
