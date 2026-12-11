# Shree Kshetra Pilgrim Helpline
### Deploying an AI Agent Service for Festival Peaks: Containers, Concurrency, Queues and Autoscaling

> **Academic Demonstration Disclaimer:** All temple names, darshan timings, entry gates, routes, accommodation facilities, and emergency helpline numbers (`1800-000-9100`, etc.) in this project are **fictional demonstration data** created solely for academic evaluation. They do not represent any real temple or official emergency service.

---

## 1. Project Overview
**Shree Kshetra Pilgrim Helpline** is an academic AI systems engineering project demonstrating how to scale a WhatsApp-based **LLM + RAG + Agentic AI** helpline from normal daily traffic (**30,000 conversations/day**) to extreme festival peaks (**600,000 conversations/day** — a **20× surge**) without crashing or overspending on LLM API calls.

The primary learning and demonstration interface consists of **six sequential Jupyter Notebooks (`.ipynb`)** backed by modular Python code in `src/`, a local demonstration knowledge base in `data/`, visual architecture diagrams in `diagrams/`, FastAPI/UI demo interface in `src/api.py` & `src/static/index.html`, and container/Kubernetes templates in `deployment/`.

---

## 2. Problem Statement
Shree Kshetra Pilgrim Helpline assists pilgrims with darshan timings, temple info, accommodation, lost-and-found assistance, routes & directions, crowd advisories, road closures, and Top-20 FAQs.

**Key Parameters:**
- Normal day: `30,000` conversations/day | Festival day: `600,000` conversations/day
- Peak hour share: `12%` | Turns/conversation: `3` | Turn duration: `4 seconds`
- LLM requests/turn: `1.8` | LLM cost: `₹0.30/request`
- Container capacity: `40 concurrent turns` | Cold-start delay: `45 seconds` | Cost: `₹9/hour`
- LLM API rate limit: `3,000 requests/minute` (upgradable to `9,000 requests/minute` with two weeks' notice)
- Top-20 FAQ share during festival: `55%` of questions

---

## 3. Objectives & Implemented Tasks (133.1 – 133.5)
- **Task 133.1 (Architecture):** Stateless agent containers decoupled via message queue, external Redis session/cache store (with `local_dict` single-process fallback), ChromaDB RAG KB, domain guardrails, and rate-limited LLM Gateway.
- **Task 133.2 (Capacity Sizing):** Peak concurrency, container sizing (`1` normal, `9` festival with 50% headroom), and quota bottleneck analysis (`3,000` vs. `9,000` RPM).
- **Task 133.3 (Spikes & Fallback):** Controlled 55% Top-20 FAQ caching, `asyncio.PriorityQueue`, idempotency deduplication, HTTP `429` exponential backoff, and emergency priority lane.
- **Task 133.4 (Cost Optimization):** 1-day festival LLM cost (`₹9,72,000` uncached vs. `₹4,37,400` cached; `₹5,34,600/day` saved) vs. 7-day container cost (`₹13,608`).
- **Task 133.5 (Release Hygiene):** `/health` and `/ready` probes, immutable prompt versioning (`v1`/`v2`/`v3`) + rollback, `95%/5%` canary simulation, secrets hygiene, distributed tracing (`trace_id`), and festival change freeze policy.

---

## 4. Technology Stack
- **Language & Notebooks:** Python 3.12+, Jupyter Notebook
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Scikit-learn
- **Web Service & UI:** FastAPI, Uvicorn, Pydantic + lightweight 4-section HTML/SVG UI (`AI Agent Demo`, `RAG & Knowledge Base`, `Deployment Monitoring`, `Capacity & Cost Analysis`)
- **RAG & Agentic AI:** ChromaDB, local dense embeddings (TF-IDF + TruncatedSVD), LangChain text-splitting support, Google Gemini API (`google-genai`, default `gemini-3.5-flash-lite`) with grounded local KB fallback & response validation
- **Caching & Queuing:** Redis (with local Python dictionary fallback for single-process offline demos), Python `asyncio.PriorityQueue` (modeling RabbitMQ and backing `/webhook`)
- **Containerization & Orchestration (Reference Configs):** Docker, Docker Compose, Kubernetes Deployment & HPA (`autoscaling/v2`)

---

## 5. Folder Structure

```text
Shree_Kshetra_Pilgrim_Helpline/
├── notebooks/
│   ├── 01_Project_Overview.ipynb
│   ├── 02_Traffic_and_Capacity_Analysis.ipynb
│   ├── 03_RAG_and_AI_Agent.ipynb
│   ├── 04_Queue_Caching_and_Fallback.ipynb
│   ├── 05_Autoscaling_and_Deployment.ipynb
│   └── 06_Cost_and_Final_Analysis.ipynb
├── data/
│   ├── temple_faqs.csv
│   ├── temple_information.txt
│   ├── darshan_timings.csv
│   └── routes.csv
├── src/
│   ├── rag_engine.py
│   ├── agent.py
│   ├── api.py
│   ├── static/
│   │   └── index.html
│   ├── faq_cache.py
│   ├── queue_manager.py
│   ├── traffic_simulator.py
│   ├── autoscaler.py
│   ├── cost_calculator.py
│   └── release_hygiene.py
├── diagrams/
│   ├── deployment_architecture.png
│   ├── agent_workflow.png
│   └── fallback_workflow.png
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── k8s-deployment.yaml
│   └── k8s-hpa.yaml
├── reports/
│   ├── project_report.md
│   ├── results_summary.md
│   ├── final_project_audit.md
│   └── post_correction_audit.md
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

---

## 6. Installation & Environment Setup

```bash
cd Shree_Kshetra_Pilgrim_Helpline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### API & Service Configuration (Optional)
All notebooks and the dashboard UI run **100% offline using grounded local KB synthesis** without paid keys. To enable live Gemini answers, external Redis, or Meta WhatsApp Cloud API delivery:
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Configure `.env` values as needed (never commit `.env`):
   - `GEMINI_API_KEY=` and `GEMINI_MODEL=gemini-3.5-flash-lite`
   - `REDIS_URL=redis://localhost:6379/0` (when running local or Docker Redis)
   - `WHATSAPP_VERIFY_TOKEN=`, `WHATSAPP_ACCESS_TOKEN=`, `WHATSAPP_PHONE_NUMBER_ID=`, `WHATSAPP_APP_SECRET=` (optional Meta Cloud API credentials)

### Running the Supporting Web UI & FastAPI Service (`src/api.py`)
```bash
cd Shree_Kshetra_Pilgrim_Helpline
source venv/bin/activate
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
- **Web UI:** Open `http://127.0.0.1:8000` (4 sections: `1. AI Agent Demo`, `2. RAG & Knowledge Base`, `3. Deployment Monitoring`, `4. Capacity & Cost Analysis`).
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Endpoints:**
  - `GET /health`, `GET /ready`
  - `POST /api/chat`, `POST /api/chat/clear`, `POST /api/llm/test`
  - `GET /api/rag/kb`, `POST /api/rag/retrieve`
  - `GET /api/dashboard`, `GET /api/monitoring`, `POST /api/monitoring/run-simulation`, `GET /api/architecture`
  - `GET /webhook` (Meta verification challenge) & queue-backed `POST /webhook` (`asyncio.PriorityQueue` + optional Meta Cloud API outbound delivery)

---

## 7. How to Run Each Notebook
```bash
source venv/bin/activate
jupyter notebook notebooks/
```
1. `01_Project_Overview.ipynb` — Problem statement, architecture diagrams, stateless container design, and concepts.
2. `02_Traffic_and_Capacity_Analysis.ipynb` — Peak load, concurrency, container sizing, API quota bottleneck, and 24-hour curves.
3. `03_RAG_and_AI_Agent.ipynb` — Document chunking, ChromaDB indexing, semantic retrieval, 5-tool Agent routing, Gemini integration, and hallucination checks.
4. `04_Queue_Caching_and_Fallback.ipynb` — Controlled 55%/45% FAQ cache benchmark, `asyncio.PriorityQueue`, deduplication, HTTP `429` retries, and emergency lane.
5. `05_Autoscaling_and_Deployment.ipynb` — Reactive vs. pre-warmed autoscaling + Release Hygiene (health checks, prompt versioning, canary rollout, secrets, tracing, festival freeze).
6. `06_Cost_and_Final_Analysis.ipynb` — Festival LLM vs. container costs (excluding storage/network/monitoring), sensitivity charts, limitations, and conclusions.

---

## 8. Expected Outputs Summary
- **Normal Day:** `3,600` peak convos | `10,800` turns | `3` TPS | `12` concurrent turns | **`1` container** | **`324` LLM req/min**
- **Festival Day:** `72,000` peak convos | `216,000` turns | `60` TPS | `240` concurrent turns | **`9` containers (50% headroom)** | **`6,480` LLM req/min** (`3,000` fails; `9,000` upgrade required 2 weeks ahead)
- **Festival LLM Cost (1 Day):** `₹9,72,000` uncached → **`₹4,37,400`** with 55% FAQ cache (**`₹5,34,600/day` saved**)
- **Festival Container Cost (7 Days, 9 Pods):** **`₹13,608`** total (excludes storage, network, and monitoring expenses)

---

## 9. Architecture & Honest Limitations
- **Stateless Scaling:** Containers do not rely on local RAM for production conversation history; external **Redis** (`REDIS_URL` + `REQUIRE_EXTERNAL_REDIS=true` in production manifests) shares session state across pods.
- **Verified vs. Unverified Components:**
  - Verified locally: All 6 notebooks, 12/12 domain-restriction regression tests, live `gemini-3.5-flash-lite` generation + error fallback tests, all FastAPI endpoints via `TestClient` (including `33/60` = `55%` FAQ-eligible queue simulation), YAML syntax checks, and UI JS syntax check.
  - Remaining limitations: Live Meta WhatsApp Cloud API delivery (`WHATSAPP_ACCESS_TOKEN` / `WHATSAPP_PHONE_NUMBER_ID` unconfigured), live Redis/RabbitMQ servers, Docker image build/run (`docker` not installed locally), Kubernetes cluster deployment (`kubectl` not installed locally), and live headless Chrome UI rendering are not verified at runtime on this machine. All temple records are fictional academic demonstration data.
