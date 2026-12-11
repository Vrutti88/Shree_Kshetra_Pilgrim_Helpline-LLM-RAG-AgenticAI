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

## 2. Queue, Caching & Fallback Results (Task 133.3)
- **Dataset Scope:** `55` total FAQs (`20` Top-20 cached + `35` long-tail RAG FAQs), `14` darshan sessions, `15` routes/closures, and `26` KB chunks (`90` total ChromaDB documents).
- **Controlled 1,000-Query FAQ Cache Test (`550` Top-20 FAQ / `450` non-Top-20 incl. 35 long-tail FAQs):**
  - Intended FAQ workload share: `55.0%` | Observed cache hit rate: `55.0%` (`550` hits, `450` misses, `0` false positives, `0` false negatives, `990.0` LLM requests avoided, `₹297.00` sample savings).
- **Asyncio Priority Queue (`125` incoming webhooks → `120` unique, `5` deduplicated, `6` Priority-1 emergencies):**
  - `3,000 RPM` (No Cache, 3 retries): `58` completed, `62` failed/DLQ, `302` HTTP 429s.
  - `3,000 RPM` + FAQ Cache (3 retries): `96` completed, `24` failed/DLQ, `118` HTTP 429s, `71` served by FAQ cache.
  - `9,000 RPM` + FAQ Cache (4 retries): `120` completed, `0` failed/DLQ, `50` HTTP 429s (all absorbed by backoff retries), `71` served by FAQ cache.

## 3. Autoscaling & Release Hygiene (Task 133.5)
- **Autoscaling (90-min surge with 45s cold start):** Reactive peak queue = `89.2 turns` (`8.93s` wait) vs. Predictive pre-warmed (`9` pods) peak queue = `0.0 turns` (`0.00s` wait).
- **FastAPI Endpoints:** `/health` (`200`), `/ready` (`200` healthy / `503` when external Redis required & unreachable), `/webhook` (`200` valid, `422` blank input).
- **Prompt Versioning & Canary:** `v1`/`v2`/`v3` immutable registry with rollback; canary `95%/5%` gate promoted `0.00%`-error candidate and rolled back `6.45%`-error candidate.
- **Distributed Tracing:** `6`-stage trace (`145.71 ms`) identified `5_llm_gateway_inference` (`93.01 ms`) as slowest hop.

## 4. Cost Summary (Task 133.4 — Excludes Storage, Network & Monitoring)
| Cost Component | Scope | Formula | Amount (INR) |
| :--- | :---: | :--- | :---: |
| Uncached LLM Cost | 1 Festival Day | `600,000 × 3 × 1.8 × ₹0.30` | **₹9,72,000** |
| Cached LLM Cost (55% FAQ Assumption) | 1 Festival Day | `3,240,000 × 0.45 × ₹0.30` | **₹4,37,400** |
| Daily LLM Savings | 1 Festival Day | `₹9,72,000 − ₹4,37,400` | **₹5,34,600** |
| Container Fleet Cost (9 Pods Continuously) | 7-Day Festival Week | `9 × ₹9 × 24 × 7` | **₹13,608** |
