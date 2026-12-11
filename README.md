# Shree Kshetra Pilgrim Helpline
### Deploying an AI Agent Service for Festival Peaks: Containers, Concurrency, Queues and Autoscaling (CO3)

> **Academic Demonstration Disclaimer:** All temple names, darshan timings, entry gates, routes, accommodation facilities, and emergency helpline numbers (`1800-000-9100`, etc.) in this project are **fictional demonstration data** created solely for academic evaluation. They do not represent any real temple or official emergency service.

---

## 1. Project Overview
**Shree Kshetra Pilgrim Helpline** is an academic **LLM + RAG + Agentic AI** and systems-sizing project demonstrating how a WhatsApp-style pilgrim assistance agent scales from normal daily traffic (**30,000 conversations/day**) to festival peaks (**600,000 conversations/day** — a **20× surge**) without crashing or overspending on LLM API calls.

The primary learning interface remains the **six Jupyter notebooks (`notebooks/01`–`06`)**, supported by modular Python engines in `src/`, demonstration datasets in `data/`, a lightweight HTML/CSS/Vanilla JS chat UI in `src/static/`, and automated tests in `tests/`.

---

## 2. Core AI & System Architecture

### A. LLM Integration & Gateway (`src/llm_gateway.py`)
- Uses the `google-genai` SDK (default `gemini-3.5-flash-lite`) via `LLMGateway`.
- Enforces configurable rate limits (**3,000 RPM** default; **9,000 RPM** only for approved festival mode after two weeks' notice) and clean error classification (`api_key_missing`, `invalid_api_key`, `model_not_found`, `rate_limit_exceeded`, `network_failure`, `other_llm_error`).
- **Retry & Rate-Limit Fallback Behavior:** Transient `network_failure` errors may retry with exponential backoff, whereas HTTP 429 `rate_limit_exceeded` errors are **not** retried. When rate-limited, `PilgrimAgent` checks the pre-approved Top-20 FAQ cache first and returns a matching cached answer without making another LLM request; if no FAQ matches, it returns a safe temporary-unavailability message rather than inventing details.
- Separates **`actual_llm_requests`** (real external API requests made at runtime) from the **CO3 planning assumption (`1.8` LLM requests/turn)** and simulation counts.
- *Scope note:* `LLMGateway`'s rate counter enforces limits locally within a single process; distributed multi-container quota enforcement requires an external gateway or shared Redis token bucket.

### B. RAG Architecture (`src/rag_engine.py`)
- Loads `data/temple_information.txt`, `data/darshan_timings.csv`, `data/routes.csv`, and long-tail FAQs from `data/temple_faqs.csv`.
- Splits prose via `split_text_into_chunks()` (`RecursiveCharacterTextSplitter` with built-in paragraph/window fallback).
- Generates local L2-normalized dense embeddings (`LocalDenseEmbeddingFunction`: TF-IDF bigrams + `TruncatedSVD`) indexed in **ChromaDB** (`hnsw:space: cosine`).
- Hybrid `retrieve()` combines dense cosine similarity and TF-IDF lexical scoring (`0.50 * dense + 0.50 * lex`) plus token-overlap checks to filter out-of-domain queries (`Tell me a joke`, prompt injections, etc.).
- When Gemini is unavailable or fails, `generate_grounded_answer()` returns a deterministic grounded KB synthesis (`fallback_used=True`, `actual_llm_requests=0`) with source attribution.

### C. Tool-Based Agentic AI Workflow (`src/agent.py`)
`PilgrimAgent` is a tool-based Agentic AI assistant using **rule-based intent detection (`detect_intent`)** to route between **five tools**:
1. `tool_search_temple_information`: Hybrid RAG search + Gemini/fallback grounded answer synthesis.
2. `tool_check_darshan_timings`: Structured lookup in `darshan_timings.csv`; returns `grounded=False` when asked about missing events or unavailable dates like tomorrow.
3. `tool_search_routes`: Lookup in `routes.csv`; rejects unsupported external locations (e.g., `Mumbai Airport`) cleanly instead of returning unrelated routes.
4. `tool_register_lost_and_found`: Logs a simulated Lost & Found demonstration ticket (`LF-XXXXXX`) in memory.
5. `tool_get_emergency_assistance`: Priority lane for injury, breathing difficulty, fainting, dizziness, missing child, or urgent safety alerts with fictional campus aid locations and `112` reference.

### D. Top-20 FAQ Cache & Fallback (`src/faq_cache.py`)
- Stores the 20 approved `is_top_20 == True` FAQs from `data/temple_faqs.csv` in Redis (if reachable) or a local dictionary + TF-IDF cosine similarity matcher.
- Cache hits bypass the LLM (`cache_hit=True`, `actual_llm_requests=0`), while emergency and active Lost & Found reports skip cache lookup cleanly.

### E. Conversation-State Storage (`src/agent.py` — `ConversationStateStore`)
- Connects to **Redis** when `REDIS_URL` is configured and reachable (`backend_mode="redis"`).
- Falls back cleanly to a **local SQLite database** (`data/.runtime_state/conversation_state.sqlite3`, `backend_mode="sqlite_local"`) so local single-host turns survive restarts without requiring Redis, and degrades safely to `local_dict` only if SQLite cannot write.
- *Multi-container note:* Local SQLite is NOT shared across independent containers; shared Redis is required for stateless multi-pod scaling (`REQUIRE_EXTERNAL_REDIS=true`).

### F. Queue-Backed Webhook (`src/api.py`)
`POST /webhook` validates payloads via Pydantic, enforces idempotency (`message_id`), enqueues messages into a local **`asyncio.PriorityQueue`** (Priority `1` for emergency, `2` for normal), and dispatches work asynchronously via worker tasks to `PilgrimAgent` without blocking the FastAPI event loop (with retries and dead-letter queue tracking).

### G. Release Hygiene (Task 133.5 — `src/release_hygiene.py`, `src/api.py`)
1. **Health Checks:** `GET /health` (liveness + active workers) and `GET /ready` (vector KB, FAQ cache, `LLMGateway`, and optional `REQUIRE_EXTERNAL_REDIS` readiness).
2. **Versioned Prompts:** `PromptRegistry` manages immutable `v1`, `v2` (default active), and `v3` prompts with switching and `rollback()`.
3. **Canary Releases:** `simulate_canary_release()` models a `95%/5%` traffic split and promotes or rolls back based on error-rate thresholds.
4. **Secrets Management:** Credentials live in `.env` (gitignored, `.env.example` placeholders only), never hardcoded in frontend/logs, and redacted via `sanitize_error_message()`.
5. **Tracing & Observability:** `RequestTracer` attaches unique `trace_id` values and captures per-stage UTC timestamps and latency in milliseconds.
6. **Festival Change Freeze:** Festival-week policy (covered in `notebooks/05_Autoscaling_and_Deployment.ipynb`) freezes routine deployments and prompt edits, permits emergency-approved fixes only, requires pre-festival load tests/pre-warming, and defines NOC rollback gates.

---

## 3. Folder Structure

```text
Shree_Kshetra_Pilgrim_Helpline/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── temple_information.txt
│   ├── temple_faqs.csv
│   ├── darshan_timings.csv
│   └── routes.csv
├── notebooks/
│   ├── 01_Project_Overview.ipynb
│   ├── 02_Traffic_and_Capacity_Analysis.ipynb
│   ├── 03_RAG_and_AI_Agent.ipynb
│   ├── 04_Queue_Caching_and_Fallback.ipynb
│   ├── 05_Autoscaling_and_Deployment.ipynb
│   └── 06_Cost_and_Final_Analysis.ipynb
├── src/
│   ├── agent.py
│   ├── api.py
│   ├── rag_engine.py
│   ├── llm_gateway.py
│   ├── queue_manager.py
│   ├── faq_cache.py
│   ├── autoscaler.py
│   ├── traffic_simulator.py
│   ├── cost_calculator.py
│   ├── release_hygiene.py
│   └── static/
│       ├── index.html
│       ├── style.css
│       └── script.js
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── k8s-deployment.yaml
│   └── k8s-hpa.yaml
├── diagrams/
│   ├── deployment_architecture.png
│   ├── agent_workflow.png
│   └── fallback_workflow.png
├── reports/
│   ├── project_report.md
│   ├── results_summary.md
│   └── final_project_audit.md
└── tests/
    ├── test_api_regression.py
    ├── test_co3_architecture.py
    └── test_llm_rag_agent_eval.py
```

---

## 4. CO3 Capacity & Cost Summary

- **Normal Day (`30,000` convos/day):** `3,600` peak convos | `10,800` turns | `3` TPS | `12` concurrent turns | raw `0.3` -> **`1` container (50% headroom)** | **`324` LLM RPM**
- **Festival Day (`600,000` convos/day):** `72,000` peak convos | `216,000` turns | `60` TPS | `240` concurrent turns | raw `6` -> **`9` containers (50% headroom)** | **`6,480` LLM RPM** (`3,000` RPM fails; `9,000` RPM upgrade required with 2 weeks' notice)
- **Festival LLM Cost (1 Day):** `₹9,72,000` uncached → **`₹4,37,400`** with 55% FAQ cache (**`₹5,34,600/day` saved**)
- **Festival Container Cost (7 Days, 9 Pods):** **`₹13,608`** total

---

## 5. Installation, Running the UI & Tests

### Installation
```bash
cd Shree_Kshetra_Pilgrim_Helpline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Optional: add GEMINI_API_KEY if testing live Gemini
```

### Run the FastAPI Backend & Simple Web Chat UI
```bash
source venv/bin/activate
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser to use the WhatsApp-style HTML/CSS/Vanilla JS chat demo (`GET /`, `GET /health`, `GET /ready`, `GET /api/status`, `POST /webhook`).

### Run the Jupyter Notebooks
```bash
source venv/bin/activate
jupyter notebook notebooks/
```

### Run Tests
```bash
# Offline unit, API queue/UI, CO3 math, RAG, Agent, & mocked LLM tests
./venv/bin/python -m unittest discover -s tests -v

# Include optional live Gemini API test (requires GEMINI_API_KEY in .env)
RUN_LIVE_GEMINI_TESTS=1 ./venv/bin/python -m unittest discover -s tests -v
```

---

## 6. Limitations & Simulation Details
- **Simulated WhatsApp Webhook:** `POST /webhook` is a local simulation endpoint; live Meta WhatsApp Business Cloud integration is not implemented.
- **Local UI Demo:** The `src/static/` HTML/CSS/Vanilla JS frontend is a demonstration client for local evaluation.
- **Local Queue:** Runtime webhook queuing uses Python `asyncio.PriorityQueue` inside one FastAPI process, not RabbitMQ or Kafka.
- **Optional External Services:** Redis is optional locally (`sqlite_local` persists single-host history automatically), and Gemini API requires a valid `GEMINI_API_KEY` for external LLM generation (offline grounded KB fallback runs automatically when absent).
- **No Live Cloud Deployment Required:** Docker and Kubernetes manifests in `deployment/` are reference configurations; live cloud deployment is not required by the academic assignment.
