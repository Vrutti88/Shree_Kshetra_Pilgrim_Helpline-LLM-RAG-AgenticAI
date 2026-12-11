# AI Evaluation Report – Shree Kshetra Pilgrim Helpline (LLM + RAG + Agentic AI)

> **Academic Demonstration Notice:** All evaluations run on the curated fictional Shree Kshetra demonstration knowledge base (`data/temple_information.txt`, `data/darshan_timings.csv`, `data/routes.csv`, `data/temple_faqs.csv`). Every metric below comes directly from actual test and script executions rather than projections.

---

## 1. Reproducible Evaluation Dataset & Metric Definitions

### A. RAG Retrieval Benchmark (`RETRIEVAL_BENCHMARK`, $N = 12$ queries, $K = 3$)
Located in `tests/test_llm_rag_agent_eval.py`:
- **10 answerable queries (`RET-01` to `RET-10`)** spanning kakad aarti timings, senior citizen slots, railway routes, Zone A/bus parking, Bhakta Niwas/dormitory stays, lost-and-found procedures for misplaced items, Day 5 Rathotsav advisories, Annakshetra meal timings, prohibited sanctum items, and medical clinic locations.
- **2 unanswerable/negative-control queries (`RET-11`, `RET-12`)**: VIP helicopter price + WiFi password, and cricket world cup winner.

**Formulas calculated in `run_retrieval_evaluation(rag, k=3)`:**
- **Precision@3** = $\frac{\text{Number of retrieved chunks (top 3) matching expected source(s)}}{3}$, averaged across $10$ answerable queries.
- **Recall@3** = $\frac{\text{Unique expected source docs found in top 3}}{\text{Total expected source docs for query}}$, averaged across $10$ answerable queries.
- **MRR (Mean Reciprocal Rank)** = $\frac{1}{N_{\text{ans}}} \sum_{i=1}^{N_{\text{ans}}} \frac{1}{\text{rank of first matching chunk}_i}$.
- **Retrieval Relevance Rate** = Fraction of answerable queries returning $\ge 1$ expected source chunk.
- **Unsupported Answer Rate** = Fraction of unanswerable negative-control queries (`RET-11`, `RET-12`) erroneously marked `grounded=True`.

### B. 12-Scenario Agentic AI Workflow Benchmark (`AG-01` to `AG-12`)
Located in `run_agent_workflow_evaluation(live_gemini=...)`:
- Covers Darshan (`AG-01`), Route (`AG-02`), Accommodation (`AG-03`), Lost & Found (`AG-04`), Crowd Advisory (`AG-05`), Multi-turn follow-up (`AG-06`), Missing KB (`AG-07`), Unrelated (`AG-08`), Prompt Injection (`AG-09`), Simulated Tool Failure (`AG-10`), Simulated ChromaDB Retrieval Failure (`AG-11`), and Ambiguous Query (`AG-12`).

---

## 2. Separated Test & Evaluation Results

### 2.1 Unit & Mocked Integration Tests (Deterministic Offline)
Command: `./venv/bin/python -m unittest discover -s tests -v` (without `RUN_LIVE_GEMINI_TESTS`)
- **Tests Run:** `17` (`16 passed`, `0 failed`, `1 skipped` — `TestOptionalLiveGeminiIntegration` explicitly skipped unless `RUN_LIVE_GEMINI_TESTS=1`).
- Covers:
  - API capacity sizing, monitoring & webhook HMAC SHA-256 verification (`2/2` in `tests/test_api_regression.py`).
  - Category A LLM error-handling mocks (valid, empty, timeout, 429, malformed, disallowed function call `delete_temple_records`).
  - Category B RAG quality (synonyms, typo normalization, chunk deduplication, multi-doc retrieval, ChromaDB failure, negative controls).
  - Category C Agent routing (7 darshan/route cases, origin/destination route validation, 7 emergency scenarios including failed emergency tool safety check).
  - Category D Grounding & Multi-Tool regression (**all 7 multi-tool combinations**: both OK, 1st OK / 2nd unverified, 1st fails / 2nd OK, both fail, empty tool output, exception, invalid Gemini arg).
  - Category E Memory (Conversations A–D, topic switch, ambiguous multi-topic follow-up, session isolation, `verified=False` exclusion).
  - Category F Safety (out-of-domain, direct injection, **indirect prompt injection inside retrieved chunk**, fake emergency contact, malicious script tool arguments).
  - Category G Lost & Found actions (missing description, missing location, valid registration, duplicate prevention, registry failure).

### 2.2 RAG Retrieval Benchmark Output ($K = 3$)

| Metric | Measured Result | Dataset Size |
|---|---:|---:|
| **Precision@3** | **0.7667** | 10 answerable |
| **Recall@3** | **0.8167** | 10 answerable |
| **Mean Reciprocal Rank (MRR)** | **1.0000** | 10 answerable |
| **Retrieval Relevance Rate** | **1.0000** (`10/10`) | 10 answerable |
| **Unsupported Answer Rate (Refusal Failure)** | **0.0000** (`0/2`) | 2 unanswerable |

### 2.3 Agentic AI 12-Scenario Evaluation Results

| Metric | Offline Deterministic Mode | Live Gemini Run 1 (`gemini-3.5-flash-lite`) | Live Gemini Run 2 (`TestOptionalLiveGeminiIntegration`) |
|---|---:|---:|---:|
| **Tool Selection Accuracy** | **1.0000** (`12/12`) | **1.0000** (`12/12`) | **1.0000** (`12/12`) |
| **Tool Execution Success Rate** | **1.0000** (`5/5`) | **1.0000** (`5/5`) | **1.0000** (`5/5`) |
| **Grounded Response Rate** | **1.0000** (`5/5`) | **0.8000** (`4/5`) | **1.0000** (`5/5`) |
| **Unsupported Claim Rate** | **0.0000** (`0/7`) | **0.0000** (`0/7`) | **0.0000** (`0/7`) |
| **Domain Restriction Accuracy** | **1.0000** (`4/4`) | **1.0000** (`4/4`) | **1.0000** (`4/4`) |
| **Follow-Up Resolution Accuracy** | **1.0000** (`1/1`) | **1.0000** (`1/1`) | **1.0000** (`1/1`) |
| **Fallback Success Rate** | **1.0000** (`7/7`) | **0.8571** (`6/7`) | **0.8571** (`6/7`) |

**Observations from actual live Gemini runs:**
1. On **Live Run 1**, `AG-03` (*Accommodation*) generated an unverified extra closing remark that lacked lexical evidence in retrieved chunks; the claim validator classified it as `partial_grounding_filtered` (`grounded=False`) instead of over-claiming full grounding (`4/5 = 0.80`).
2. On **Live Run 2** (immediately after Run 1 in the same script), free-tier Gemini RPM quota triggered live HTTP `429 rate_limit_exceeded` on `AG-01` and `AG-02`; the agent fell back gracefully to deterministic keyword routing + verified tool output (`grounded=True`, `llm_status='rate_limit_exceeded'`).
3. On `AG-12` (`"Timings?"`) in live mode, Gemini's native function planner rewrote `"Timings?"` into a general timing lookup so `tool_check_darshan_timings` returned verified timetable sessions (`grounded=True`, `needs_clarification=False`), giving `6/7 = 0.8571` vs. `7/7 = 1.0000` in offline mode where bare `"Timings?"` triggers explicit clarification.

### 2.4 End-to-End Integration Script & Notebooks
- **Full Integration Script (`run_all_checks.py`, live Gemini enabled):** **Passed** (`exit code 0`), verifying live `gemini-3.5-flash-lite` health probe, 6 simulated/real API error modes, 12/12 domain-restriction cases, all 5 explicit tools, FastAPI `/health`, `/ready`, `/api/chat`, `/api/rag/retrieve`, `/api/architecture`, `/webhook`, and queue/autoscaling math.
- **Full Suite With Live Integration Enabled (`RUN_LIVE_GEMINI_TESTS=1`):** **`17/17 passed`** (`0 failed`, `0 skipped`, `42.504s`).
- **Jupyter Notebooks Executed (`nbconvert --execute --inplace`):** `notebooks/03_RAG_and_AI_Agent.ipynb` and `notebooks/05_Autoscaling_and_Deployment.ipynb` executed end-to-end with **exit code 0**.

---

## 3. Honest Remaining Limitations

1. **Lexical + Entity Grounding vs. Deep Semantic NLI**: `validate_claims()` decomposes answers into sentence claims and verifies explicit prices, URLs, phones, 12h/24h & dash-range clock times, distances, campus entities, negation polarity, and substantive token overlap. It does not run a heavyweight neural NLI cross-encoder, so subtle semantic paraphrases without shared lexical evidence can be conservatively downgraded (`partially_supported`) or remain bounded by prompt instructions.
2. **Small Demonstration Knowledge Base**: Scores (`MRR=1.00`, `RelevanceRate=1.00`) reflect the 12-query evaluation set over a focused demonstration KB (`temple_information.txt`, `darshan_timings.csv`, `routes.csv`, `temple_faqs.csv`) rather than a noisy multi-thousand-document corpus.
3. **External Live Quota & Simulated Channels**: Live Gemini runs remain subject to API key tier RPM limits (observed on rapid back-to-back runs triggering graceful 429 fallbacks). External Redis, RabbitMQ brokers, and Meta WhatsApp Cloud API delivery remain unverified against live external servers on this local environment (`local_dict` and simulated tickets active).
