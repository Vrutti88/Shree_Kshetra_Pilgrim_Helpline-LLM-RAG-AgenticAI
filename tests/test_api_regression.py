"""Regression tests for FastAPI probes, queue-backed /webhook, static UI files, and request accounting."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api import app  # noqa: E402


class TestApiQueueAndStaticFrontend(unittest.TestCase):
    """Verify /, /static/*, /health, /ready, /api/status, and queue-backed /webhook."""

    def test_static_frontend_health_readiness_and_queue_webhook(self) -> None:
        with TestClient(app) as client:
            # 1. Frontend HTML, CSS, JS served cleanly
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("Shree Kshetra Pilgrim Helpline", home.text)
            self.assertIn("AI-powered Pilgrim Assistance", home.text)
            self.assertIn("Namaste! Welcome to Shree Kshetra Pilgrim Helpline.", home.text)

            css = client.get("/static/style.css")
            self.assertEqual(css.status_code, 200)
            self.assertIn("--accent-primary", css.text)

            js = client.get("/static/script.js")
            self.assertEqual(js.status_code, 200)
            self.assertIn('fetch("/webhook"', js.text)
            self.assertNotIn("AIza", js.text)

            # 2. Health & Readiness probes
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["status"], "alive")
            self.assertGreaterEqual(h.json()["queue_workers_active"], 1)

            r = client.get("/ready")
            self.assertEqual(r.status_code, 200)
            ready_data = r.json()
            self.assertEqual(ready_data["status"], "ready")
            self.assertEqual(ready_data["queue_backend"], "local_asyncio_priority_queue")
            self.assertIn(ready_data["conversation_state_backend"], {"redis", "sqlite_local", "local_dict"})

            # Verify REQUIRE_EXTERNAL_REDIS=true enforces 503 when Redis is absent
            if not ready_data["redis_connected"]:
                os.environ["REQUIRE_EXTERNAL_REDIS"] = "true"
                try:
                    self.assertEqual(client.get("/ready").status_code, 503)
                finally:
                    os.environ["REQUIRE_EXTERNAL_REDIS"] = "false"

            # 3. FAQ cache hit via queue-backed /webhook -> actual_llm_requests == 0
            w1 = client.post(
                "/webhook",
                json={
                    "message_id": "reg_faq_001",
                    "user_id": "ui_test_u1",
                    "text": "What are the daily darshan timings at Shree Kshetra Temple?",
                    "is_emergency": False,
                    "bypass_cache": False,
                },
            )
            self.assertEqual(w1.status_code, 200)
            d1 = w1.json()
            self.assertEqual(d1["status"], "processed")
            self.assertEqual(d1["queue_backend"], "local_asyncio_priority_queue")
            self.assertEqual(d1["queue_priority"], 2)
            self.assertTrue(d1["cache_hit"])
            self.assertEqual(d1["actual_llm_requests"], 0)
            self.assertTrue(d1["grounded"])

            # 4. Duplicate message_id ignored idempotently
            dup = client.post(
                "/webhook",
                json={
                    "message_id": "reg_faq_001",
                    "user_id": "ui_test_u1",
                    "text": "What are the daily darshan timings at Shree Kshetra Temple?",
                },
            )
            self.assertEqual(dup.status_code, 200)
            self.assertEqual(dup.json()["status"], "duplicate_ignored")

            # 5. Emergency Priority 1 queue route
            em = client.post(
                "/webhook",
                json={
                    "message_id": "reg_em_001",
                    "user_id": "ui_test_u2",
                    "text": "Someone is injured near Gate 1",
                    "is_emergency": True,
                },
            )
            self.assertEqual(em.status_code, 200)
            em_data = em.json()
            self.assertEqual(em_data["queue_priority"], 1)
            self.assertEqual(em_data["tool_used"], "get_emergency_assistance")
            self.assertEqual(em_data["actual_llm_requests"], 0)

            # 6. Invalid / blank payload rejected cleanly
            bad = client.post(
                "/webhook",
                json={"message_id": "bad_001", "user_id": "u", "text": "   "},
            )
            self.assertEqual(bad.status_code, 422)

            # 7. /api/status telemetry check
            st = client.get("/api/status")
            self.assertEqual(st.status_code, 200)
            st_data = st.json()
            self.assertGreaterEqual(st_data["queue_metrics"]["processed"], 2)
            self.assertGreaterEqual(st_data["queue_metrics"]["deduplicated"], 1)


if __name__ == "__main__":
    unittest.main()
