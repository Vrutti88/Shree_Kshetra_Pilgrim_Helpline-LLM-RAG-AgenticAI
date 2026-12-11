# Shree Kshetra Pilgrim Helpline — Results Summary

## 1. Capacity & Quota Verification (Task 133.2)
| Metric | Normal Day | Festival Day | Decision / Note |
| :--- | :---: | :---: | :--- |
| Daily Conversations | 30,000 | 600,000 | 20× festival surge |
| Peak-Hour Conversations (12%) | 3,600 | 72,000 | Matches specification |
| Peak-Hour Total Turns (×3) | 10,800 | 216,000 | Matches specification |
| Turns per Second (TPS) | 3 | 60 | `Total Turns / 3600` |
| Concurrent Turns (×4s) | 12 | 240 | Little's Law |
| Containers Before Headroom (÷40) | 1 | 6 | Bare compute capacity |
| **Containers After 50% Headroom** | **1** | **9** | **Target pre-warmed fleet** |
| **LLM Requests / Minute** | **324** | **6,480** | `3,000` RPM fails (216%); `9,000` RPM (72%) required 2 weeks early |

## 2. LLM, RAG & Domain Restriction Verification
- **Live Gemini API (`gemini-3.5-flash-lite`):** Verified working via `TempleRAGEngine.check_llm_health(probe=True)` (`status="ok"`, `available=True`).
- **Gemini Error-Path Coverage:** Tested `api_key_missing`, `invalid_api_key` (key redacted), `model_not_found` (`gemini-2.5-flash` 404 caught cleanly), `rate_limit_exceeded` (simulated HTTP 429), `network_failure` (simulated `TimeoutError`), and hallucinated price rejection (`validate_llm_response`).
- **12-Case Domain & Guardrail Suite:** **12/12 passed** (`6` supported domain queries grounded = `True`; `6` unsupported / false-premise / out-of-scope / prompt-injection queries including helicopter/WiFi price & 24-hour booking premise rejected with grounded = `False`).
- **All 5 Agent Tools Verified:** `search_temple_information`, `check_darshan_timings`, `search_routes`, `register_lost_and_found`, and `get_emergency_assistance`.

## 3. Queue, Caching & Fallback Results (Task 133.3)
- **Dataset Scope:** `55` total FAQs (`20` Top-20 cached + `35` long-tail RAG FAQs), `14` darshan sessions, `15` routes/closures, and `26` KB chunks (`90` total ChromaDB documents).
- **Controlled 1,000-Query FAQ Cache Test (Notebook 04 — `550` Top-20 FAQ / `450` non-Top-20 incl. 35 long-tail FAQs):**
  - Intended FAQ workload share: `55.0%` | Observed cache hit rate: `55.0%` (`550` hits, `450` misses, `0` false positives, `0` false negatives, `990.0` LLM requests avoided, `₹297.00` sample savings).
- **API Dashboard 60-Message Burst Simulation (`src/api.py`):**
  - Deterministic split: **`33` FAQ-eligible (`55.0%`)** and **`27` non-FAQ (`45.0%`, including `4` Priority-1 emergencies bypassing cache)**.
  - Observed cache counters (`9,000 RPM` batch): `56` cache lookup attempts, `33` cache hits (`58.93%` lookup hit rate; `55.0%` of total unique messages), `23` cache misses, and `59.4` LLM requests avoided.
- **Notebook 04 Asyncio Priority Queue (`125` incoming webhooks → `120` unique: `66` FAQ-eligible [`55.0%`] + `54` non-FAQ [`45.0%`], `5` deduplicated, `6` Priority-1 emergencies bypassing cache):**
  - `3,000 RPM` (No Cache, 3 retries): `57` completed, `63` failed/DLQ, `299` HTTP 429s, `240` retries.
  - `3,000 RPM` + FAQ Cache (3 retries): `95` completed, `25` failed/DLQ, `125` HTTP 429s, `103` retries, `66` served by FAQ cache.
  - `9,000 RPM` + FAQ Cache (4 retries): `120` completed, `0` failed/DLQ, `53` HTTP 429s (all absorbed by backoff retries), `56` retries, `66` served by FAQ cache (`114` cache lookups, `66` hits, `48` misses, `57.89%` measured lookup hit rate, `118.8` LLM requests avoided).

## 4. Autoscaling, Webhook & Release Hygiene (Task 133.5)
- **Autoscaling (90-min surge with 45s cold start):** Reactive peak queue = `89.2 turns` (`8.93s` wait) vs. Predictive pre-warmed (`9` pods) peak queue = `0.0 turns` (`0.00s` wait).
- **FastAPI & Queue-Backed Webhook Endpoints:** `GET /health` (`200`), `GET /ready` (`200` healthy / `503` when `REQUIRE_EXTERNAL_REDIS=true` & Redis unreachable), `POST /webhook` routed through `asyncio.PriorityQueue` (`200` valid / Meta envelope / deduplication, `422` invalid), `GET /webhook` Meta verify challenge (`503` unconfigured / `403` wrong token / `200` valid challenge), `/api/rag/kb`, and `/api/rag/retrieve`. *(Live Meta WhatsApp outbound delivery remains `skipped_no_credentials` because live Meta credentials are not configured.)*
- **Prompt Versioning & Canary:** `v1`/`v2`/`v3` immutable registry with rollback; canary `95%/5%` gate promoted `0.00%`-error candidate and rolled back `6.45%`-error candidate.
- **Distributed Tracing:** `6`-stage trace (`145.71 ms`) identified `5_llm_gateway_inference` (`93.01 ms`) as slowest hop; `/api/chat` and `/webhook` propagate unique `trace_id`s.

## 5. Cost Summary (Task 133.4 — Excludes Storage, Network & Monitoring)
| Cost Component | Scope | Formula | Amount (INR) |
| :--- | :---: | :--- | :---: |
| Uncached LLM Cost | 1 Festival Day | `600,000 × 3 × 1.8 × ₹0.30` | **₹9,72,000** |
| Cached LLM Cost (55% FAQ Assumption) | 1 Festival Day | `3,240,000 × 0.45 × ₹0.30` | **₹4,37,400** |
| Daily LLM Savings | 1 Festival Day | `₹9,72,000 − ₹4,37,400` | **₹5,34,600** |
| Container Fleet Cost (9 Pods Continuously) | 7-Day Festival Week | `9 × ₹9 × 24 × 7` | **₹13,608** |
