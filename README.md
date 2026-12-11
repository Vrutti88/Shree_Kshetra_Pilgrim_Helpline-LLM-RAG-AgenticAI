# Shree Kshetra Pilgrim Helpline
### LLM, RAG & Agentic AI System for Festival Peaks (Containers, Concurrency, Queues & Autoscaling)

> **Academic Demonstration Disclaimer:** All temple names, darshan timings, entry gates, routes, accommodation facilities, and helpline numbers (`1800-000-9100`, etc.) in this project are **fictional demonstration data** created solely for academic evaluation. They do not represent any real temple or official emergency service.

---

## 1. Project Overview
**Shree Kshetra Pilgrim Helpline** is a Python **LLM + RAG + Agentic AI** academic project built around a WhatsApp-style pilgrim assistance agent that scales from normal traffic (**30,000 conversations/day**) to Maha Utsav festival peaks (**600,000 conversations/day** — a **20× surge**) without crashing or violating LLM rate limits.

The core interface consists of **six sequential Jupyter Notebooks (`.ipynb`)** backed by modular Python AI & simulation engines in `src/`, a local demonstration knowledge base in `data/`, a 7-category AI test & evaluation suite in `tests/`, evaluation reports in `reports/`, and a lightweight FastAPI + UI demo wrapper (`src/api.py`, `src/static/index.html`).

---

## 2. How the AI Architecture Works (LLM, RAG, Agent, Memory & Guardrails)

### Request Pipeline
```text
User Question
  -> ConversationStateStore.get_trusted_history(user_id)
  -> PilgrimAgent._resolve_follow_up_query()   [follow-ups, topic switches, multi-topic clarification]
  -> TempleRAGEngine.assess_query()           [domain fit, prompt injection, fake emergency, 24h false premise, unavailable dates]
  -> Priority Emergency Lane OR Top-20 FAQCache (55% workload bypasses LLM)
  -> Gemini Function Calling (_plan_tools_with_llm, google-genai, gemini-3.5-flash-lite)
       ↳ Fallback to deterministic detect_intent() if offline / 429 / invalid function call
  -> _execute_tool_safely() across 5 validated tools (up to 2 tools per turn)
  -> Strict Multi-Tool Grounding Check + _synthesize_tool_answer() / RAG generation
  -> TempleRAGEngine.validate_claims()        [sentence claims, entities, polarity, overlap, claim filtering]
  -> ConversationStateStore.append_turn(..., verified=grounded)
```

### Key AI Components
- **Gemini LLM Integration (`src/rag_engine.py`, `src/agent.py`, `src/release_hygiene.py`):** Uses `google-genai` (`DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"`, credentials from `.env`) for structured native `FunctionDeclaration` tool selection (`temperature=0.0`), grounded RAG answering, and tool synthesis. Distinguishes `api_key_missing`, `invalid_api_key`, `model_not_found`, `rate_limit_exceeded`, `network_failure`, and `other_llm_error`, automatically falling back to deterministic local execution without exposing keys. Immutable prompt versions (`v1`, active `v2`, `v3`) live in `PromptRegistry`.
- **RAG Document Processing, Embeddings & Hybrid Retrieval (`src/rag_engine.py`):**
  - Loads and chunks `data/temple_information.txt` (`split_text_into_chunks`, `RecursiveCharacterTextSplitter` with built-in paragraph fallback), `data/darshan_timings.csv`, `data/routes.csv`, and long-tail rows from `data/temple_faqs.csv` (Top-20 FAQs are handled separately by `FAQCache`).
  - Generates local offline dense embeddings (`LocalDenseEmbeddingFunction`: TF-IDF bigram vectorizer + `TruncatedSVD` L2-normalized vectors) indexed in **ChromaDB** (`hnsw:space: cosine`).
  - Hybrid `retrieve()` applies typo normalization (`normalize_query_typos`), domain-safe synonym expansion (`expand_query_synonyms`), ChromaDB dense search + TF-IDF lexical scoring (`0.45 * dense + 0.45 * lex + 0.15 * specific_coverage`), conservative grounding thresholds, chunk deduplication, and ChromaDB exception fallback.
- **Five Preserved Agent Tools (`src/agent.py`):**
  1. `search_temple_information`: Semantic RAG search + claim-validated Gemini synthesis (with local KB fallback).
  2. `check_darshan_timings`: Verified normal/festival Aarti & Darshan timetable lookup; rejects unknown events/dates (`grounded=False`) and clarifies bare queries (`"Timings?"`).
  3. `search_routes`: Parses origin & destination separately (`from X to Y`), applies fuzzy campus typo matching, validates both hubs against `routes.csv`, and refuses disconnected or external places cleanly.
  4. `register_lost_and_found`: Validates item description & last-seen location, prevents duplicate submissions, and logs `[DEMO SIMULATION]` mock tickets (`LF-XXXXXX`).
  5. `get_emergency_assistance`: Priority lane triggered by urgent situations even without the word `"emergency"` (injury, breathing difficulty, fainting, dizziness, missing child, crowd danger), deriving `grounded` from actual tool output and clearly marking fictional demo numbers vs. `112`.
- **Multi-Tool Grounding & Claim Validation (`validate_claims`):** Multi-tool responses track per-tool grounding (`tool_grounding`, `partial_grounding`) and set `grounded=True` only when all executed tools succeed with grounded outputs. `validate_claims()` decomposes answers into sentences/clauses and checks prices, URLs, phones, normalized 12h/24h & dash-range clock times, distances, gates/zones/halls/IDs, negation polarity (preserving `"only/except"` clauses), and substantive overlap—classifying claims (`supported`, `partially_supported`, `unsupported`, `non_factual_framing`, `epistemic_disclaimer`) and stripping unsupported statements without adding new facts.
- **Guardrails & Prompt Injection Defense:** `assess_query()` blocks off-topic, jailbreak, key-leakage, fake-emergency-contact, and 24-hour false-premise queries. `sanitize_untrusted_text()` neutralizes injection directives embedded inside retrieved documents and tool outputs in both Gemini prompts and deterministic fallback outputs.
- **Conversation Memory (`ConversationStateStore`):** Uses Redis when `REDIS_URL` is active (local dictionary fallback for offline demos), isolates sessions per `user_id`, excludes `verified=False` turns via `get_trusted_history()`, handles topic switches cleanly, and prompts for clarification on ambiguous multi-topic follow-ups.

---

## 3. Capacity Sizing & Cost Summary (Tasks 133.1–133.5)
- **Normal Day (`30,000` convos/day):** `3,600` peak convos | `10,800` turns | `3` TPS | `12` concurrent turns | **`1` container (50% headroom)** | **`324` LLM RPM**
- **Festival Day (`600,000` convos/day):** `72,000` peak convos | `216,000` turns | `60` TPS | `240` concurrent turns | **`9` containers (50% headroom)** | **`6,480` LLM RPM** (`3,000` RPM fails; `9,000` RPM upgrade required 2 weeks ahead)
- **Festival LLM Cost (1 Day):** `₹9,72,000` uncached → **`₹4,37,400`** with 55% Top-20 FAQ caching (**`₹5,34,600/day` saved**)
- **Festival Container Cost (7 Days, 9 Pods):** **`₹13,608`** total (excludes storage, network, and monitoring infrastructure)

---

## 4. Folder Structure

```text
Shree_Kshetra_Pilgrim_Helpline/
├── notebooks/       # 01_Project_Overview .. 06_Cost_and_Final_Analysis (.ipynb)
├── data/            # temple_faqs.csv, temple_information.txt, darshan_timings.csv, routes.csv
├── src/             # rag_engine.py, agent.py, faq_cache.py, queue_manager.py,
│                    # traffic_simulator.py, autoscaler.py, cost_calculator.py,
│                    # release_hygiene.py, api.py, static/index.html
├── tests/           # test_api_regression.py, test_llm_rag_agent_eval.py (7-category suite)
├── reports/         # ai_evaluation_report.md, llm_rag_agentic_ai_improvements.md, etc.
├── diagrams/        # deployment_architecture.png, agent_workflow.png, fallback_workflow.png
└── deployment/      # Reference Dockerfile, docker-compose.yml, k8s YAML templates
```

---

## 5. Installation, Running & Verification Tests

```bash
cd Shree_Kshetra_Pilgrim_Helpline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run Offline Unit & AI Evaluation Suite (Mocked LLM + Real RAG/Agent/Memory)
```bash
./venv/bin/python -m unittest discover -s tests -v
```

### Run Optional Live Gemini Integration Test (Requires `GEMINI_API_KEY` in `.env`)
```bash
RUN_LIVE_GEMINI_TESTS=1 ./venv/bin/python -m unittest discover -s tests -v
```

### Run Web UI Demo & FastAPI Service (Optional Lightweight Interface)
```bash
./venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

### Latest Verified Evaluation Metrics (See `reports/ai_evaluation_report.md`)
- **Offline Test Suite:** `16/16` unit/mocked tests passed (`1` optional live test skipped unless enabled).
- **Full Suite With Live Gemini (`RUN_LIVE_GEMINI_TESTS=1`):** `17/17` passed.
- **RAG Retrieval Benchmark ($K=3$, $N=12$ queries):** `Precision@3 = 0.7667`, `Recall@3 = 0.8167`, `MRR = 1.0000`, `Relevance Rate = 1.0000` (`10/10`), `Unsupported Refusal Failure = 0.0000` (`0/2`).
- **Agentic AI 12-Scenario Eval:** `Tool Selection Accuracy = 1.0000` (offline & live), `Domain Restriction Accuracy = 1.0000`, `Follow-Up Resolution Accuracy = 1.0000`, `Unsupported Claim Rate = 0.0000`, `Grounded Response Rate = 1.0000` (offline) / `0.8000`–`1.0000` (live Gemini), `Fallback Success Rate = 1.0000` (offline) / `0.8571` (live Gemini).
- **Honest Limitations:** Lexical/entity claim grounder is not a neural NLI model; evaluation uses a curated small demonstration dataset; live Redis, RabbitMQ, Meta WhatsApp Cloud delivery, Docker, and Kubernetes clusters are not deployed locally.
