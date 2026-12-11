"""Verification tests aligned with University Problem Statement CO3 (Tasks 133.1–133.5)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import PilgrimAgent  # noqa: E402
from src.api import app  # noqa: E402
from src.autoscaler import simulate_autoscaling  # noqa: E402
from src.cost_calculator import calculate_container_cost, calculate_daily_llm_cost  # noqa: E402
from src.llm_gateway import LLMGateway  # noqa: E402
from src.release_hygiene import PromptRegistry, RequestTracer, simulate_canary_release  # noqa: E402
from src.traffic_simulator import (  # noqa: E402
    FESTIVAL_DAY_CONVERSATIONS,
    NORMAL_DAY_CONVERSATIONS,
    TOP_20_FAQ_SHARE,
    calculate_capacity_metrics,
    generate_traffic_spike_timeline,
)

DATA_DIR = PROJECT_ROOT / "data"


class TestCO3ArchitectureAndRequirements(unittest.TestCase):
    """Verify Tasks 133.1–133.5 end-to-end against CO3 specifications."""

    def test_1_webhook_to_message_queue_and_dedup(self) -> None:
        with TestClient(app) as client:
            r1 = client.post(
                "/webhook",
                json={"message_id": "co3_q_001", "user_id": "pilgrim_q", "text": "What are the daily darshan timings at Shree Kshetra Temple?"},
            )
            self.assertEqual(r1.status_code, 200)
            body = r1.json()
            self.assertEqual(body["status"], "processed")
            self.assertEqual(body["queued_via"], "asyncio.PriorityQueue")
            self.assertTrue(body["grounded"])
            self.assertTrue(body["cache_hit"])

            # Duplicate retry must be deduplicated cleanly
            r_dup = client.post(
                "/webhook",
                json={"message_id": "co3_q_001", "user_id": "pilgrim_q", "text": "What are the daily darshan timings at Shree Kshetra Temple?"},
            )
            self.assertEqual(r_dup.status_code, 200)
            self.assertEqual(r_dup.json()["status"], "duplicate_ignored")

    def test_2_external_state_persists_across_separate_containers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "shared_state.db"
            # Container 1 receives first turn and stops ("deleted")
            c1 = PilgrimAgent(DATA_DIR, use_faq_cache=False, state_db_path=db_file)
            self.assertEqual(c1.state_store.backend_mode, "external_sqlite")
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                r1 = c1.handle_message("pilgrim_shared_user", "How can I reach the temple?")
            self.assertTrue(r1.grounded)
            del c1

            # Brand new Container 2 resumes same pilgrim conversation externally
            c2 = PilgrimAgent(DATA_DIR, use_faq_cache=False, state_db_path=db_file)
            history = c2.state_store.get_history("pilgrim_shared_user")
            self.assertEqual(len(history), 2)
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                r2 = c2.handle_message("pilgrim_shared_user", "What about from the railway station?")
            self.assertTrue(r2.grounded)
            self.assertIn("railway station", (r2.resolved_query or "").lower())

    def test_3_all_llm_calls_route_through_gateway_and_rate_limit_faq_fallback(self) -> None:
        # Confirm no direct genai.Client instantiation left outside src/llm_gateway.py
        rag_src = (PROJECT_ROOT / "src" / "rag_engine.py").read_text(encoding="utf-8")
        agent_src = (PROJECT_ROOT / "src" / "agent.py").read_text(encoding="utf-8")
        self.assertNotIn("genai.Client", rag_src)
        self.assertNotIn("genai.Client", agent_src)

        gw = LLMGateway(rate_limit_rpm=0)
        agent = PilgrimAgent(DATA_DIR, use_faq_cache=True, llm_gateway=gw)
        self.assertIs(agent.rag.llm_gateway, agent.llm_gateway)

        # Even with bypass_cache=True, rate-limited gateway must use FAQ fallback with 0 LLM calls
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake_key_not_called"}):
            faq_resp = agent.handle_message(
                "co3_rl_u1",
                "What are the daily darshan timings at Shree Kshetra Temple?",
                bypass_cache=True,
            )
        self.assertTrue(faq_resp.cache_hit)
        self.assertEqual(faq_resp.llm_calls_made, 0.0)
        self.assertFalse(faq_resp.used_external_llm)
        self.assertEqual(faq_resp.planning_mode, "rate_limit_faq_fallback")
        self.assertEqual(gw.accepted_requests, 0)

        # Non-FAQ question while rate-limited degrades cleanly without calling LLM or pretending LLM generated it
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake_key_not_called"}):
            non_faq = agent.handle_message(
                "co3_rl_u2",
                "Are baby feeding and infant care rooms available inside the campus?",
                bypass_cache=True,
            )
        self.assertFalse(non_faq.used_external_llm)
        self.assertEqual(gw.accepted_requests, 0)
        self.assertTrue(non_faq.grounded)

    def test_4_exact_task_133_2_sizing_and_133_4_costs(self) -> None:
        norm = calculate_capacity_metrics(NORMAL_DAY_CONVERSATIONS, scenario="Normal")
        fest = calculate_capacity_metrics(FESTIVAL_DAY_CONVERSATIONS, scenario="Festival")

        self.assertEqual(norm.peak_hour_conversations, 3_600)
        self.assertEqual(norm.total_peak_turns, 10_800)
        self.assertEqual(norm.turns_per_second, 3.0)
        self.assertEqual(norm.concurrent_turns, 12.0)
        self.assertAlmostEqual(norm.concurrent_turns / 40.0, 0.3)
        self.assertAlmostEqual((norm.concurrent_turns / 40.0) * 1.5, 0.45)
        self.assertEqual(norm.containers_with_headroom, 1)
        self.assertEqual(norm.llm_requests_per_minute, 324.0)
        self.assertTrue(norm.fits_current_api_limit)

        self.assertEqual(fest.peak_hour_conversations, 72_000)
        self.assertEqual(fest.total_peak_turns, 216_000)
        self.assertEqual(fest.turns_per_second, 60.0)
        self.assertEqual(fest.concurrent_turns, 240.0)
        self.assertEqual(fest.containers_without_headroom, 6)
        self.assertEqual(fest.containers_with_headroom, 9)
        self.assertEqual(fest.llm_requests_per_minute, 6_480.0)
        self.assertFalse(fest.fits_current_api_limit)
        self.assertTrue(fest.fits_upgraded_api_limit)

        llm_uncached = calculate_daily_llm_cost(FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=0.0)
        llm_cached = calculate_daily_llm_cost(FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=TOP_20_FAQ_SHARE)
        cont_week = calculate_container_cost(num_containers=9, days=7)

        self.assertEqual(llm_uncached["total_turns"], 1_800_000)
        self.assertEqual(llm_uncached["uncached_requests"], 3_240_000)
        self.assertEqual(llm_uncached["uncached_cost_inr"], 972_000.0)
        self.assertEqual(llm_cached["avoided_requests"], 1_782_000)
        self.assertEqual(llm_cached["effective_requests"], 1_458_000)
        self.assertEqual(llm_cached["effective_cost_inr"], 437_400.0)
        self.assertEqual(llm_cached["daily_savings_inr"], 534_600.0)
        self.assertEqual(cont_week["total_period_container_cost_inr"], 13_608.0)

    def test_5_autoscaler_prewarm_release_hygiene_and_configs(self) -> None:
        tl = generate_traffic_spike_timeline()
        df_pre = simulate_autoscaling(tl, strategy="predictive_prewarm", prewarm_containers=9)
        df_reac = simulate_autoscaling(tl, strategy="reactive")
        self.assertGreaterEqual(int(df_pre["active_containers"].max()), 9)
        self.assertEqual(float(df_pre["queue_depth"].max()), 0.0)
        self.assertGreater(float(df_reac["queue_depth"].max()), 0.0)

        # Prompt versioning & rollback + canary + tracing
        reg = PromptRegistry()
        self.assertEqual(reg.active.version, "v2")
        reg.activate("v3")
        self.assertEqual(reg.active.version, "v3")
        reg.rollback()
        self.assertEqual(reg.active.version, "v2")

        canary_ok = simulate_canary_release(canary_error_rate=0.005)
        self.assertEqual(canary_ok["decision"], "PROMOTE_CANARY")
        canary_bad = simulate_canary_release(canary_error_rate=0.08)
        self.assertEqual(canary_bad["decision"], "ROLLBACK_TO_STABLE")

        tracer = RequestTracer()
        tracer.trace_stage("webhook", lambda: "ok")
        self.assertEqual(len(tracer.to_dataframe()), 1)

        # YAML syntax checks & zero RabbitMQ service left in docker-compose
        for yf in ["docker-compose.yml", "k8s-deployment.yaml", "k8s-hpa.yaml"]:
            parsed = yaml.safe_load((PROJECT_ROOT / "deployment" / yf).read_text(encoding="utf-8"))
            self.assertIsNotNone(parsed)
        dc = yaml.safe_load((PROJECT_ROOT / "deployment" / "docker-compose.yml").read_text(encoding="utf-8"))
        self.assertNotIn("rabbitmq", dc.get("services", {}))


if __name__ == "__main__":
    unittest.main()
