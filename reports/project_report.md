# Final Project Report
## Shree Kshetra Pilgrim Helpline – Deploying an Agent Service for Festival Peaks: Containers, Concurrency, Queues and Autoscaling

> **Demonstration Data Disclaimer:** All temple details, darshan timings, entry gates, routes, accommodation rules, and emergency numbers used throughout this project are **fictional demonstration data** created exclusively for academic study.

---

## 1. Introduction
Religious pilgrimage centers experience extreme demand variability between normal days and annual festivals. **Shree Kshetra Pilgrim Helpline** provides a 24/7 WhatsApp-based conversational AI assistant to guide pilgrims with darshan timings, accommodation, routes, parking, road closures, crowd advisories, lost-and-found reporting, and emergency help. Designing an AI service that remains responsive, grounded, and cost-effective during a **20× festival traffic surge** combines **LLM, RAG, and Agentic AI** with **stateless containers, concurrency, priority queues, caching, predictive autoscaling, and release hygiene**.

---

## 2. Problem Statement
- **Traffic:** Normal day = `30,000` conversations/day; Festival day = `600,000` conversations/day; `12%` occurs in the busiest hour.
- **Conversation & Turn Parameters:** `3` turns/conversation, `4 seconds`/turn, `1.8` LLM requests/turn (`₹0.30/request`).
- **Container Parameters:** `40` concurrent turns/container, `45-second` cold-start time, `₹9/hour`.
- **API & Cache Parameters:** `3,000 req/min` current limit (upgradable to `9,000 req/min` with two weeks' notice); `55%` of festival questions belong to the **Top-20 FAQs**.
- The previous system crashed during the main festival due to heavy traffic.

---

## 3. Objectives
1. **Task 133.1 (Architecture):** Design a stateless, queue-buffered, externally stateful RAG + Agentic AI architecture.
2. **Task 133.2 (Sizing):** Derive normal vs. festival peak concurrency, container counts (with 50% headroom), and LLM request rates.
3. **Task 133.3 (Spikes & Fallback):** Implement Top-20 FAQ caching, priority queuing, duplicate prevention, HTTP `429` throttling with exponential backoff, and emergency priority routing.
4. **Task 133.4 (Cost):** Quantify 1-day LLM API savings from 55% FAQ caching against 7-day festival container costs.
5. **Task 133.5 (Release Hygiene):** Demonstrate health checks, versioned prompts, canary releases, secrets management, distributed tracing, and a festival change freeze.

---

## 4. Existing System and Limitations
The previous helpline architecture suffered from four critical flaws:
- **Synchronous Webhook Blocking:** Holding HTTP requests open during 4-second turns caused timeouts under spikes.
- **Account-Level API Rate-Limit Bottleneck:** Sending `6,480 req/min` against a `3,000 req/min` quota triggered HTTP `429` cascades even if compute containers were healthy.
- **No FAQ Caching:** Calling the LLM repeatedly for Top-20 festival questions wasted quota and money.
- **Reactive-Only Scaling:** Starting containers reactively with a 45-second cold start caused severe queue buildup during sudden surges.

---

## 5. Proposed System
The redesigned system separates ingestion, state, caching, retrieval, and inference into decoupled stateless layers:
- **FastAPI Webhook Service (`src/api.py`) + Priority Queue:** Immediately validates and acknowledges requests (`/webhook` is a simulated WhatsApp endpoint), deduplicates retries, and prioritizes emergencies.
- **Top-20 FAQ Cache (Redis / local fallback):** Serves common questions without calling the LLM API.
- **Stateless Agent Containers + External Redis State Store:** Stores multi-turn conversation history externally in Redis (`REDIS_URL`) so any pod can continue any pilgrim's conversation; local in-memory storage (`local_dict`) is strictly a single-process notebook/offline fallback and is not used for multi-pod production.
- **Grounded RAG + 5 Agent Tools:** Retrieves verified temple knowledge from ChromaDB and structured CSV tools, refusing out-of-scope queries safely.
- **Upgraded LLM Gateway (`9,000 RPM`) + Predictive Pre-Warming:** Pre-launches `9` containers ahead of festival hours and absorbs transient bursts with exponential backoff.

---

## 6. Architecture (Task 133.1)
Reference diagrams in `diagrams/`:
- [deployment_architecture.png](../diagrams/deployment_architecture.png): Complete flow (`Pilgrim/WhatsApp → Webhook → Message Queue → Stateless Agent Containers ↔ External Redis State Store / Top-20 FAQ Cache / ChromaDB RAG → LLM Gateway → External LLM API → Response`), monitored by the Autoscaler.
- [agent_workflow.png](../diagrams/agent_workflow.png): Intent routing across 5 tools and grounding verification.
- [fallback_workflow.png](../diagrams/fallback_workflow.png): Idempotency deduplication, priority lanes, HTTP `429` exponential backoff, and Dead-Letter Queue fallback.

---

## 7. Technology Stack
- **Core:** Python 3, Jupyter Notebooks, Pandas, NumPy, Matplotlib, Scikit-learn
- **Web Service:** FastAPI, Uvicorn, Pydantic (simulated WhatsApp webhook + `/health` & `/ready` probes)
- **AI / RAG:** ChromaDB, TF-IDF + TruncatedSVD local dense embeddings, LangChain text splitter support, optional `google-genai` via `.env`
- **Caching & Concurrency:** Redis (with local Python dictionary fallback for offline demos), `asyncio.PriorityQueue` (modeling RabbitMQ)
- **Deployment Templates:** Docker, Docker Compose, Kubernetes Deployment & HPA YAML (validated locally; not deployed to a live remote cluster)

---

## 8. Implementation
Modular Python components reside in `src/`:
- `src/traffic_simulator.py`: Capacity formulas, 24-hour curves, and 90-minute spike timelines.
- `src/rag_engine.py`: Document chunking, ChromaDB vector indexing, hybrid candidate retrieval with concept-coverage domain guardrails (`assess_query`), live Google Gemini integration (`gemini-3.5-flash-lite` default via `GEMINI_MODEL`) with classified error handling (`api_key_missing`, `invalid_api_key`, `model_not_found`, `rate_limit_exceeded`, `network_failure`, `other_llm_error`), response grounding validation, and local fallback synthesis.
- `src/agent.py`: `ConversationStateStore` and `PilgrimAgent` with prompt-injection/false-premise guardrails, intent detection, 5 explicit tools, and prompt versioning support.
- `src/faq_cache.py`: Top-20 FAQ cache with Redis support and conservative TF-IDF matching fallback (`threshold=0.63`).
- `src/queue_manager.py`: `AsyncQueueProcessor`, idempotency filter, priority lanes, `SimulatedRateLimiter`, and backoff retries.
- `src/autoscaler.py`: Discrete-time simulator modeling 45s cold starts, 40-turn capacity, and 50% headroom.
- `src/cost_calculator.py`: Unit-cost and 1-day LLM vs. 7-day container comparison utilities.
- `src/release_hygiene.py`: `PromptRegistry`, `simulate_canary_release`, and `RequestTracer`.
- `src/api.py` & `src/static/index.html`: FastAPI service and lightweight 4-section UI (`1. AI Agent Demo`, `2. RAG & Knowledge Base`, `3. Deployment Monitoring`, `4. Capacity & Cost Analysis`) exposing `/health`, `/ready`, `/api/chat`, `/api/rag/kb`, `/api/rag/retrieve`, `/api/llm/test`, and queue-backed `GET`/`POST /webhook`.

---

## 9. Traffic and Capacity Calculations (Task 133.2 – Notebook 02)
Applying Little's Law ($\text{Concurrent Turns} = \text{TPS} \times 4\text{ s}$) and upward ceiling rounding:

| Metric | Formula | Normal Day | Festival Day |
| :--- | :--- | :---: | :---: |
| Daily Conversations | Given | 30,000 | 600,000 |
| Peak-Hour Conversations | $\text{Daily} \times 0.12$ | **3,600** | **72,000** |
| Total Peak-Hour Turns | $\text{Peak Convos} \times 3$ | **10,800** | **216,000** |
| Turns per Second (TPS) | $\text{Total Turns} / 3600$ | **3.00** | **60.00** |
| Concurrent Turns | $\text{TPS} \times 4$ | **12.0** | **240.0** |
| Containers (Before Headroom) | $\lceil \text{Concurrent} / 40 \rceil$ | **1** | **6** |
| Containers (After 50% Headroom) | $\lceil (\text{Concurrent} / 40) \times 1.5 \rceil$ | **1** | **9** |
| LLM Requests / Minute | $\text{TPS} \times 1.8 \times 60$ | **324** | **6,480** |
| % of 3,000 RPM Limit | $\text{RPM} / 3000$ | 10.8% (OK) | **216.0% (BOTTLENECK)** |
| % of 9,000 RPM Limit | $\text{RPM} / 9000$ | 3.6% (OK) | **72.0% (SUFFICIENT)** |

**Key Bottleneck Finding:** Even with all **9 containers** running, the shared external LLM API rate limit (`3,000 RPM`) bottlenecks the system at `6,480 RPM`. Upgrading to **`9,000 RPM` at least two weeks before the festival** is mandatory.

---

## 10. RAG and Agent Implementation (Notebook 03)
- Indexed `temple_information.txt` (`26` chunks), `darshan_timings.csv` (`14` sessions), `routes.csv` (`15` routes/closures), and `temple_faqs.csv` long-tail FAQs (`35` non-Top-20 FAQs) = `90` ChromaDB documents using `48`-dim offline dense embeddings.
- Implemented 5 tools (`search_temple_information`, `check_darshan_timings`, `search_routes`, `register_lost_and_found`, `get_emergency_assistance`) with `PromptRegistry` instruction wiring, FAQ caching, and `14`-message multi-turn state history.
- Verified out-of-scope queries return `"Verified information is unavailable..."` with `grounded=False`.

---

## 11. Queue, Caching & Fallback Results (Task 133.3 – Notebook 04)
- **Top-20 vs. Long-Tail Separation:** `temple_faqs.csv` holds `55` total FAQs (`20` with `is_top_20=True` loaded into `FAQCache`, and `35` with `is_top_20=False` indexed into ChromaDB RAG).
- **Controlled 1,000-Query FAQ Cache Test:** Using `550` Top-20 FAQ queries (`55.0%` intended workload share) and `450` non-Top-20 queries (including all `35` long-tail FAQs + custom queries), `FAQCache` achieved **550 hits (`55.0%` observed hit rate)**, **450 misses**, **0 false positives**, and **0 false negatives**, avoiding **990.0 LLM requests** (`₹297.00` saved in the 1,000-query sample).
- **Asyncio Priority Queue Simulation (`125` webhooks: `120` unique [`66` FAQ-eligible = `55.0%`, `54` non-FAQ = `45.0%`], `5` deduplicated retries, `6` Priority-1 emergencies bypassing cache):**

| Scenario | Completed | Failed / DLQ | HTTP 429 Events | Retries | Served by FAQ Cache |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A: `3,000 RPM` (No Cache, `max_retries=3`) | 57 | 63 | 299 | 240 | 0 |
| B: `3,000 RPM` + FAQ Cache (`max_retries=3`) | 95 | 25 | 125 | 103 | 66 |
| C: `9,000 RPM` + FAQ Cache (`max_retries=4`) | 120 | 0 | 53 | 56 | 66 |

Measured Scenario C cache lookup stats (separate from the `55.0%` eligibility designation): `114` lookups, `66` hits, `48` misses (`57.89%` measured lookup hit rate), avoiding `118.8` LLM requests. All `6` `EMERGENCY (P1)` messages were dequeued ahead of `NORMAL (P2)` messages (`dequeue_seq` 1–6), and every message was finalized once (`pending_remaining=0`, `processing_remaining=0`).

---

## 12. Autoscaling & Release Hygiene (Task 133.5 – Notebook 05)
- **Autoscaling Simulation:** Across a 90-minute traffic profile (`3 TPS → 60 TPS → 82 TPS spike → cooldown`), reactive scaling (`45s` cold start) built a **89.2-turn peak queue backlog** (`8.93s` estimated wait), whereas predictive pre-warming (`9` pods) kept peak queue backlog at **0.0 turns** (`0.00s` wait).
- **Release Hygiene & Production Readiness:**
  - **Health Checks:** Verified `GET /health` (`200`), `GET /ready` (`200` when ready, `503` when `REQUIRE_EXTERNAL_REDIS=true` and Redis is unavailable), and `POST /webhook` (`200` valid, `422` invalid).
  - **Versioned Prompts:** Demonstrated `v1`/`v2`/`v3` registry, activation (`v2 → v3`), rollback (`v3 → v2`), and immutability enforcement.
  - **Canary Releases:** Simulated `95%/5%` rollout: healthy canary (`0.00%` error) → `PROMOTE_CANARY`; degraded canary (`6.45%` error vs `2.5%` gate) → `ROLLBACK_TO_STABLE`.
  - **Secrets Management:** Verified `.env` in `.gitignore`, placeholders in `.env.example`, and Kubernetes `secretKeyRef`.
  - **Distributed Tracing:** Traced a request across all 6 stages (`tr-54a97c0d8c64`, `145.71 ms` total), pinpointing `5_llm_gateway_inference` (`93.01 ms`) as the bottleneck.
  - **Festival Change Freeze:** Documented 7-control festival-week release policy.

---

## 13. Cost Analysis (Task 133.4 – Notebook 06)
Distinguishing **one festival day of LLM costs** from **seven days of container runtime** (and excluding additional storage, network, monitoring, and auxiliary infrastructure expenses):

| Cost Component | Scope | Calculation | Amount (INR) |
| :--- | :---: | :--- | :---: |
| Festival-Day Total Turns | 1 Festival Day | `600,000 × 3` | `1,800,000 turns` |
| Uncached LLM Requests & Cost | 1 Festival Day | `1,800,000 × 1.8 = 3,240,000 req × ₹0.30` | **₹9,72,000** |
| Cached LLM Requests & Cost (55% FAQ Assumption) | 1 Festival Day | `3,240,000 × 0.45 = 1,458,000 req × ₹0.30` | **₹4,37,400** |
| Daily LLM Savings | 1 Festival Day | `₹9,72,000 − ₹4,37,400` | **₹5,34,600** |
| Festival-Week Container Cost (9 Pods Continuously) | 7-Day Festival Week | `9 × ₹9 × 24 × 7` | **₹13,608** |

---

## 14. Testing and Results
- All Python modules passed `py_compile`, deployment YAML manifests passed `yaml.safe_load`, and UI JavaScript passed `node --check`.
- Verified live `gemini-3.5-flash-lite` integration plus all 6 Gemini failure/fallback paths (`api_key_missing`, `invalid_api_key`, `model_not_found`, simulated `rate_limit_exceeded`, simulated `network_failure`, and hallucinated price rejection).
- Verified 12/12 domain-restriction regression cases (including helicopter/WiFi price refusal and 24-hour/helicopter false-assumption correction) and all 5 agent tools.
- Verified FastAPI endpoints via `TestClient` (`/health`, `/ready`, `/api/chat`, `/api/rag/kb`, `/api/rag/retrieve`, `/api/dashboard`, `/api/monitoring` `33/60` = `55%` FAQ-eligible split, `/api/architecture`, and `asyncio.PriorityQueue`-backed `GET`/`POST /webhook`), and executed all 6 Jupyter notebooks (`01`–`06`) top-to-bottom without errors.

---

## 15. Limitations
- Queueing, rate limiting, canary traffic, tracing, and autoscaling are local Python simulations rather than live multi-node cloud deployments.
- Live Meta WhatsApp Cloud API outbound delivery is implemented behind environment credentials (`WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`), but remains unverified without real Meta credentials (`outbound_delivery_status: "skipped_no_credentials"` in demo runs).
- Docker (`docker` not installed locally), Kubernetes deployment (`kubectl` not installed locally), live Redis/RabbitMQ daemons, and live headless Chrome UI rendering remain unverified at runtime on this machine.
- All temple data and helpline numbers are fictional academic demonstration data.
- Cost estimates cover direct LLM requests and container hours only, excluding storage, networking, and monitoring costs.

---

## 16. Future Scope
- Multilingual Indic voice and text support for regional pilgrims.
- Live IoT crowd-counter feeds for real-time queue wait-time predictions.
- Redis semantic vector caching and live OpenTelemetry exporter integration.

---

## 17. Conclusion
By combining capacity sizing (`9` pre-warmed pods with 50% headroom), a `9,000 RPM` LLM quota upgrade requested 2+ weeks ahead, external Redis session state, priority queueing with exponential backoff, 55% Top-20 FAQ caching (`₹5,34,600/day` saved), grounded RAG + Agentic tools, and disciplined release hygiene, the Shree Kshetra Pilgrim Helpline provides a complete, resilient blueprint for festival-scale AI operations.
