"""Regression tests for capacity sizing and architecture/dashboard API endpoints."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from src.api import app


class TestApiCapacityRegression(unittest.TestCase):
    """Verify /api/architecture and /api/dashboard report accurate Normal vs Festival metrics."""

    def test_architecture_sizing_table_and_dashboard_values(self) -> None:
        with TestClient(app) as client:
            arch_res = client.get("/api/architecture")
            self.assertEqual(arch_res.status_code, 200)
            sizing_rows = {row["metric"]: row for row in arch_res.json()["sizing_table"]}

            # Independent check of all sizing_table rows (especially the 3 previously buggy festival rows)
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
            self.assertEqual(sizing_rows["Containers before headroom (/40)"]["normal"], "1")
            self.assertEqual(sizing_rows["Containers before headroom (/40)"]["festival"], "6")
            self.assertEqual(sizing_rows["Containers with 50% headroom"]["normal"], "1")
            self.assertEqual(sizing_rows["Containers with 50% headroom"]["festival"], "9")
            self.assertEqual(sizing_rows["LLM requests / minute"]["normal"], "324")
            self.assertEqual(sizing_rows["LLM requests / minute"]["festival"], "6,480")

            dash_res = client.get("/api/dashboard")
            self.assertEqual(dash_res.status_code, 200)
            dash = dash_res.json()
            self.assertEqual(dash["normal_day"]["containers_without_headroom"], 1)
            self.assertEqual(dash["normal_day"]["containers_with_headroom"], 1)
            self.assertEqual(dash["normal_day"]["llm_requests_per_minute"], 324.0)
            self.assertEqual(dash["festival_day"]["containers_without_headroom"], 6)
            self.assertEqual(dash["festival_day"]["containers_with_headroom"], 9)
            self.assertEqual(dash["festival_day"]["llm_requests_per_minute"], 6480.0)


if __name__ == "__main__":
    unittest.main()
