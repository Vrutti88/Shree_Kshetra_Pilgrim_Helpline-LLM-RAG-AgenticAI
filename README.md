# Shree Kshetra Pilgrim Helpline
### Deploying an Agent Service for Festival Peaks: Containers, Concurrency, Queues and Autoscaling (CO3)

> **Demonstration Data Disclaimer:** All temple details, darshan timings, gates, accommodation facilities, routes, and helpline numbers (`1800-000-9100`, etc.) in this academic project are **fictional demonstration data** and do not represent any real temple or official emergency service.

---

## 1. Project Overview
This project addresses **Task 133.1 – Task 133.5 (CO3)** for the **Shree Kshetra Pilgrim Helpline** WhatsApp agent serving four core helpline areas:
- **Darshan timings**
- **Accommodation**
- **Lost-and-found**
- **Crowd advisories**

It models scaling from **30,000 conversations/day (Normal)** to **600,000 conversations/day (Festival Peak)** across **six sequential Jupyter Notebooks** backed by modular Python components in `src/`, demonstration datasets in `data/`, architecture/workflow diagrams in `diagrams/`, reports in `reports/`, and automated tests in `tests/`.

---

## 2. Deployment Architecture (Task 133.1)

```text
Pilgrim / WhatsApp
  -> WhatsApp Webhook (FastAPI /webhook)
  -> Message Queue (asyncio.PriorityQueue with idempotency dedup & emergency priority)
  -> Stateless Agent Containers (1 normal / 9 festival pre-warmed, 40 turns/container)
       <-> External Conversation-State Store (Shared SQLite outside container memory; optional Redis)
       <-> Top-20 FAQ Cache & Local Knowledge Base (ChromaDB + CSV tools)
  -> LLM Gateway (src/llm_gateway.py: single gateway enforcing 3,000 / 9,000 RPM + 429 guard)
  -> External LLM API (Gemini, optional via .env) -> Grounded Response
Autoscaler (src/autoscaler.py): Queue depth & concurrency scaling + pre-warming
```

### Why Conversation State Is Stored Outside Container Memory
Containers can restart or scale down at any time, and subsequent turns from the same pilgrim may hit different containers. Keeping history in container-local RAM breaks multi-turn continuity. Our `ConversationStateStore` (`src/agent.py`) persists turns externally in a shared SQLite store (or optional Redis when `REDIS_URL` is configured) so any container handles any turn seamlessly.

---

## 3. Peak-Hour Sizing, Handling Spikes & Costs (Tasks 133.2 – 133.4)

| Metric | Normal Day (`30,000`/day) | Festival Day (`600,000`/day) |
| :--- | :---: | :---: |
| Peak-hour conversations (`12%`) | `3,600` | `72,000` |
| Peak-hour turns (`× 3`) | `10,800` | `216,000` |
| Turns per second (`÷ 3,600`) | `3` | `60` |
| Concurrent turns (`× 4 s`) | `12` | `240` |
| Containers before headroom (`÷ 40`) | `0.3` | `6` |
| Containers after `+50%` headroom | `0.45` (`1` rounded) | **`9`** (`9` rounded) |
| **LLM requests / minute** | **`324`** | **`6,480`** |

- **Rate Limit & Pre-Warming:** `6,480` RPM exceeds the `3,000` RPM limit, requiring an upgrade to **`9,000` RPM requested at least two weeks before the festival**. Pre-warming all **9 containers** ahead of festival peak prevents overload during the **45-second cold start**.
- **FAQ Fallback:** When the `LLMGateway` rate limit is reached (or proactively for `55%` Top-20 FAQs), `FAQCache` answers timings, routes, and closure FAQs with **0 LLM calls**. Non-FAQ queries fall back cleanly without fabricating LLM responses.
- **Cost Comparison (Full-Day LLM vs. 7-Day Container Runtime):**
  - Festival-day LLM cost **without caching** (1 day): `600,000 × 3 × 1.8 × ₹0.30` = **`₹9,72,000`**
  - Festival-day LLM cost **with 55% FAQ caching** (1 day): `1,458,000 × ₹0.30` = **`₹4,37,400`** (**`₹5,34,600`/day saved**)
  - Festival-week container cost (7 days, 9 containers): `9 × ₹9 × 24 × 7` = **`₹13,608`**
  - **Key Insight:** One day of LLM inference (`₹4,37,400`) vastly exceeds seven days of container hosting (`₹13,608`).

---

## 4. Release Hygiene Practices (Task 133.5)
1. **Health checks** (`GET /health` liveness, `GET /ready` readiness)
2. **Versioned prompts** (`v1`, `v2`, `v3` immutable `PromptRegistry` + rollback)
3. **Canary releases** (`95% / 5%` traffic simulation with promote/rollback gate)
4. **Secrets management** (`.env` excluded via `.gitignore`, `.env.example` placeholders only)
5. **Tracing** (end-to-end `trace_id` propagation across webhook, queue, agent, and gateway)
6. **Freeze changes during festival week** (no routine deployments; emergency-only fixes)

---

## 5. Repository Structure

```text
Shree_Kshetra_Pilgrim_Helpline/
├── notebooks/       # 01_Project_Overview .. 06_Cost_and_Final_Analysis (.ipynb)
├── data/            # darshan_timings.csv, routes.csv, temple_faqs.csv, temple_information.txt
├── src/             # llm_gateway.py, agent.py, rag_engine.py, faq_cache.py,
│                    # queue_manager.py, traffic_simulator.py, autoscaler.py,
│                    # cost_calculator.py, release_hygiene.py, api.py, static/index.html
├── diagrams/        # deployment_architecture.png, agent_workflow.png, fallback_workflow.png
├── deployment/      # Reference Dockerfile, docker-compose.yml, k8s YAML templates
├── reports/         # project_report.md, results_summary.md
├── tests/           # test_api_regression.py, test_llm_rag_agent_eval.py
├── requirements.txt
└── README.md
```

---

## 6. Setup, Running & Verification

```bash
cd Shree_Kshetra_Pilgrim_Helpline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

- **Run Project Tests (Queue, External State, LLMGateway, FAQ Fallback, Capacity & Sizing):**
  ```bash
  ./venv/bin/python -m unittest discover -s tests -v
  ```
- **Run Optional Live Gemini Test (requires `GEMINI_API_KEY` in `.env`):**
  ```bash
  RUN_LIVE_GEMINI_TESTS=1 ./venv/bin/python -m unittest discover -s tests -v
  ```
- **Run Notebooks:** `jupyter notebook notebooks/`
- **Run Local Demo Service:** `./venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000`

### Honest Verification Status
- **Verified locally:** Capacity/cost arithmetic, message-queue ingestion (`POST /webhook` via `asyncio.PriorityQueue`), shared cross-container external state (`external_sqlite`), unified `LLMGateway` throttling & Top-20 FAQ fallback, release hygiene practices, and automated tests.
- **Not verified at runtime:** External Redis servers, Docker image execution (`docker` not installed locally), remote Kubernetes cluster autoscaling (`kubectl` not installed locally), and live Meta WhatsApp Cloud delivery (requires real Meta credentials).
