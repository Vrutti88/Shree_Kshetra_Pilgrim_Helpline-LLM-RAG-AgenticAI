"""Regression tests for capacity sizing, UI binding, monitoring, and webhook security."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app


class TestApiCapacityAndSecurityRegression(unittest.TestCase):
    """Verify /api/architecture, /api/dashboard, /api/monitoring, UI bindings, and /webhook modes."""

    @staticmethod
    def _sign(secret: str, raw_body: bytes) -> str:
        return "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()

    def test_architecture_sizing_dashboard_monitoring_and_ui_binding(self) -> None:
        with TestClient(app) as client:
            arch_res = client.get("/api/architecture")
            self.assertEqual(arch_res.status_code, 200)
            sizing_rows = {row["metric"]: row for row in arch_res.json()["sizing_table"]}

            self.assertEqual(sizing_rows["Conversations / day"]["normal"], "30,000")
            self.assertEqual(sizing_rows["Conversations / day"]["festival"], "600,000")
            self.assertEqual(sizing_rows["Peak-hour conversations (12%)"]["normal"], "3,600")
            self.assertEqual(sizing_rows["Peak-hour conversations (12%)"]["festival"], "72,000")
            self.assertEqual(sizing_rows["Peak-hour turns (x3)"]["normal"], "10,800")
            self.assertEqual(sizing_rows["Peak-hour turns (x3)"]["festival"], "216,000")
            self.assertEqual(sizing_rows["Turns / second"]["normal"], "3")
            self.assertEqual(sizing_rows["Turns / second"]["festival"], "60")
            self.assertEqual(sizing_rows["Concurrent turns (x4s)"]["normal"], "12")
            self.assertEqual(sizing_rows["Concurrent turns (x4s)"]["festival"], "240")
            # Raw decimal precision (0.3 / 6.0) + headroom (1 / 9) + RPM (324 / 6,480)
            self.assertEqual(sizing_rows["Containers before headroom (/40)"]["normal"], "0.3")
            self.assertEqual(sizing_rows["Containers before headroom (/40)"]["festival"], "6.0")
            self.assertEqual(sizing_rows["Containers with 50% headroom"]["normal"], "1")
            self.assertEqual(sizing_rows["Containers with 50% headroom"]["festival"], "9")
            self.assertEqual(sizing_rows["LLM requests / minute"]["normal"], "324")
            self.assertEqual(sizing_rows["LLM requests / minute"]["festival"], "6,480")

            # Verify /api/dashboard
            dash_res = client.get("/api/dashboard")
            self.assertEqual(dash_res.status_code, 200)
            dash = dash_res.json()
            self.assertEqual(dash["normal_day"]["containers_with_headroom"], 1)
            self.assertEqual(dash["normal_day"]["llm_requests_per_minute"], 324.0)
            self.assertEqual(dash["festival_day"]["containers_without_headroom"], 6)
            self.assertEqual(dash["festival_day"]["containers_with_headroom"], 9)
            self.assertEqual(dash["festival_day"]["llm_requests_per_minute"], 6480.0)

            # Verify /api/monitoring
            mon_res = client.get("/api/monitoring")
            self.assertEqual(mon_res.status_code, 200)
            mon = mon_res.json()
            self.assertEqual(mon["llm_gateway"]["original_limit_rpm"], 3000)
            self.assertEqual(mon["llm_gateway"]["festival_peak_rpm"], 6480)
            self.assertEqual(mon["llm_gateway"]["upgraded_limit_rpm"], 9000)
            self.assertEqual(mon["faq_cache_and_fallback"]["faq_simulation_summary"]["faq_eligible_messages"], 33)
            self.assertEqual(len(mon["release_hygiene"]), 6)

            # Confirm UI renders archSizingBody directly from arch.sizing_table
            ui_html = client.get("/").text
            self.assertIn("archSizingBody", ui_html)
            self.assertIn("arch.sizing_table.map", ui_html)
            self.assertIn("r.normal", ui_html)
            self.assertIn("r.festival", ui_html)

    def test_whatsapp_webhook_production_and_demo_signature_modes(self) -> None:
        orig_mode = os.environ.pop("WHATSAPP_WEBHOOK_MODE", None)
        orig_env = os.environ.pop("APP_ENV", None)
        orig_secret = os.environ.pop("WHATSAPP_APP_SECRET", None)
        secret = "test_webhook_secret_key"

        try:
            with TestClient(app) as client:
                # 1. Production mode WITHOUT secret must fail closed (503)
                os.environ["WHATSAPP_WEBHOOK_MODE"] = "production"
                r_no_secret = client.post(
                    "/webhook",
                    json={"message_id": "sec_prod_001", "user_id": "u1", "text": "What are today's darshan timings?"},
                )
                self.assertEqual(r_no_secret.status_code, 503)

                # 2. Production mode WITH secret: missing, invalid, and valid HMAC SHA-256 signatures
                os.environ["WHATSAPP_APP_SECRET"] = secret
                body_missing = json.dumps({"message_id": "sec_prod_002", "user_id": "u1", "text": "What are today's darshan timings?"}).encode("utf-8")
                r_missing = client.post("/webhook", content=body_missing, headers={"Content-Type": "application/json"})
                self.assertEqual(r_missing.status_code, 401)

                r_invalid = client.post(
                    "/webhook",
                    content=body_missing,
                    headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=deadbeef"},
                )
                self.assertEqual(r_invalid.status_code, 403)

                body_valid = json.dumps({"message_id": "sec_prod_003", "user_id": "u1", "text": "What are today's darshan timings?"}).encode("utf-8")
                r_valid = client.post(
                    "/webhook",
                    content=body_valid,
                    headers={"Content-Type": "application/json", "X-Hub-Signature-256": self._sign(secret, body_valid)},
                )
                self.assertEqual(r_valid.status_code, 200)
                self.assertEqual(r_valid.json()["webhook_mode"], "production")
                self.assertTrue(r_valid.json()["signature_verified"])

                # 3. Demo mode WITHOUT secret: explicitly allowed for offline demos
                os.environ["WHATSAPP_WEBHOOK_MODE"] = "demo"
                os.environ.pop("WHATSAPP_APP_SECRET", None)
                r_demo_open = client.post(
                    "/webhook",
                    json={"message_id": "sec_demo_001", "user_id": "u2", "text": "What are today's darshan timings?"},
                )
                self.assertEqual(r_demo_open.status_code, 200)
                self.assertEqual(r_demo_open.json()["webhook_mode"], "demo")
                self.assertFalse(r_demo_open.json()["signature_verified"])

                # 4. Demo mode WITH secret configured: rejects missing/invalid, accepts valid signature
                os.environ["WHATSAPP_APP_SECRET"] = secret
                body_demo = json.dumps({"message_id": "sec_demo_002", "user_id": "u2", "text": "What are today's darshan timings?"}).encode("utf-8")
                self.assertEqual(
                    client.post("/webhook", content=body_demo, headers={"Content-Type": "application/json"}).status_code,
                    401,
                )
                self.assertEqual(
                    client.post(
                        "/webhook",
                        content=body_demo,
                        headers={"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=bad"},
                    ).status_code,
                    403,
                )
                r_demo_signed = client.post(
                    "/webhook",
                    content=body_demo,
                    headers={"Content-Type": "application/json", "X-Hub-Signature-256": self._sign(secret, body_demo)},
                )
                self.assertEqual(r_demo_signed.status_code, 200)
                self.assertEqual(r_demo_signed.json()["webhook_mode"], "demo")
                self.assertTrue(r_demo_signed.json()["signature_verified"])
        finally:
            os.environ.pop("WHATSAPP_WEBHOOK_MODE", None)
            os.environ.pop("APP_ENV", None)
            os.environ.pop("WHATSAPP_APP_SECRET", None)
            if orig_mode is not None:
                os.environ["WHATSAPP_WEBHOOK_MODE"] = orig_mode
            if orig_env is not None:
                os.environ["APP_ENV"] = orig_env
            if orig_secret is not None:
                os.environ["WHATSAPP_APP_SECRET"] = orig_secret


if __name__ == "__main__":
    unittest.main()
