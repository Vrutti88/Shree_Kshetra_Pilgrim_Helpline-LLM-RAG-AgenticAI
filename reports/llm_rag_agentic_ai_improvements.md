# LLM, RAG, and Agentic AI Improvements Report – Shree Kshetra Pilgrim Helpline

## 1. Scope and Guardrails Preserved

All improvements focused strictly on **LLM orchestration, RAG grounding/evaluation, and Agentic AI tool reasoning & memory** within the existing Python architecture (`src/rag_engine.py`, `src/agent.py`, `src/release_hygiene.py`).
Preserved unchanged:
- Existing **Gemini (`gemini-3.5-flash-lite`)** integration, **ChromaDB** + local TF-IDF/SVD + lexical hybrid retriever (`TempleRAGEngine`), and **Top-20 FAQ Cache** (`FAQCache`).
- All **five existing agent tools**: `search_temple_information`, `check_darshan_timings`, `search_routes`, `register_lost_and_found`, and `get_emergency_assistance`.
- Existing peak-hour sizing (`1` normal / `9` festival containers, `324` / `6,480` RPM), cost calculations, FastAPI endpoints, and UI layout.

---

## 2. Weaknesses Identified in the Existing Implementation

1. **Keyword-Only Intent Routing (`detect_intent`)**: Tool selection relied solely on string/keyword heuristics rather than contextual semantic understanding and structured function calling.
2. **Unsafe Darshan & Route Fallbacks**: When a user queried a missing event or external location (e.g., `"Surya Abhishek"`, `"Mumbai Airport"`), `tool_check_darshan_timings()` and `tool_search_routes()` risked falling back to unrelated timetable/route rows with `grounded=True`.
3. **Narrow Response Validation**: `validate_llm_response()` checked only currency prices, phone numbers, and URLs, missing fabricated clock times, distances (`km`), and named gates/zones/halls/IDs.
4. **Prompt Injection & Error Surface Gaps**: Context was not clearly delimited against indirect prompt instructions; `assess_query()` did not filter empty/punctuation-only inputs or secret-extraction prompts; ChromaDB `collection.query()` exceptions were unguarded; and `LocalDenseEmbeddingFunction` lacked `name()` causing ChromaDB deprecation warnings.
5. **Shallow Conversation Memory Filtering**: `ConversationStateStore` did not track `verified` vs. unverified turns, risking treating unverified/refused turns as valid conversational context across follow-ups.
6. **Missing Quantitative Retrieval & Agentic Evaluation Benchmarks**: No formal Retrieval Precision@K / Recall@K / MRR or 12-scenario Agentic workflow evaluation suite existed.

---

## 3. Implemented Improvements

### A. Agentic AI Tool Selection & Execution (`src/agent.py`)
- **Gemini Native Function Calling (`_plan_tools_with_llm`)**: Uses `google.genai.types.Tool` and `FunctionDeclaration` (`temperature=0.0`, capped at 2 tools/turn) with explicit prompt-injection firewall instructions and deterministic fallback to `detect_intent()` when Gemini is unavailable.
- **Tool Allowlist & Safe Execution (`_execute_tool_safely`)**: Validates requested tool names against the 5-tool allowlist before execution and wraps tool execution in `try/except` so runtime failures degrade safely with `grounded=False` and no stack-trace leakage.
- **Grounded Tool Synthesis (`_synthesize_tool_answer`)**: Converts structured tool output wrapped inside `<tool_output>` into concise natural language via Gemini, then validates the synthesis with `TempleRAGEngine.validate_claims()`—falling back to verified raw tool output if claim validation fails.

### B. Fixed Darshan, Route & Lost-and-Found Tool Logic (`src/agent.py`)
- **`tool_check_darshan_timings()`**: Rejects unknown/missing rituals (e.g., `"Surya Abhishek"`, `"Midnight Helicopter Aarti"`) with `grounded=False` and `sources=[]` instead of dumping the first five CSV rows. Returns `needs_clarification=True` on bare queries like `"Timings?"`.
- **`tool_search_routes()`**: Rejects external/missing places (e.g., `"Mumbai Airport"`) with `grounded=False` and `sources=[]`, and sets `needs_clarification=True` when given ambiguous hub queries like `"Shuttle?"` or `"Routes?"`.
- **`tool_register_lost_and_found()`**: Sanitizes and validates item descriptions (`>= 4` chars), asking clarification instead of creating blank/garbage tickets.

### C. RAG Pipeline, Claim Grounding & Prompt Hardening (`src/rag_engine.py`, `src/release_hygiene.py`)
- **ChromaDB Resilience & Deduplication**: Wrapped `self.collection.query(...)` in exception handling returning `[]` safely with `last_retrieval_note`; added text signature deduplication across retrieved chunks; added `LocalDenseEmbeddingFunction.name() -> "local_tfidf_svd_dense"`.
- **Input Validation & Injection Guard (`assess_query`)**: Handles blank/punctuation-only queries cleanly (`malformed_query`) and rejects secret/prompt-extraction attempts (`prompt_injection_or_secret_leak`).
- **Claim-Level Grounding (`validate_claims`)**: Validates generated answers against retrieved context for prices, URLs, phones, clock times (including 12h/24h normalization via `_normalize_clock_variants()`), distances (`km`), and named gates/zones/halls/IDs (`Gate \d+`, `Zone [A-Z]`, `Hall [A-Z]`, `RT|DT|FAQ-\d+`). Records `last_grounding_report` and returns `grounding_report` in `generate_grounded_answer()`. `validate_llm_response()` remains backwards-compatible.
- **System Prompt Hardening (`src/release_hygiene.py`)**: Strengthened `v2` (default active) and `v3` prompts to treat retrieved context and user assumptions as untrusted data and ask for clarification when ambiguous, while keeping `v1`/`v2`/`v3` registry compatibility intact.

### D. Conversation Memory & Follow-Up Resolution (`src/agent.py`)
- Added `verified` and `topic` metadata per turn in `ConversationStateStore.append_turn()` and `get_trusted_history(user_id)` so unverified/refused turns are excluded from verified follow-up grounding and sessions remain isolated per `user_id`.
- Added `_resolve_follow_up_query()` so follow-ups like `"What about tomorrow?"` after darshan timings resolve contextually and explicitly refuse unavailable tomorrow data (`grounded=False`) instead of guessing.

---

## 4. Quantitative Verification & Evaluation Results

All checks below were executed after final code edits in `venv/bin/python`:

### 1. Automated Unit & Regression Suite (`python -m unittest discover -s tests -v`)
- **Total executed**: **18 tests** (`tests/test_api_regression.py` + `tests/test_llm_rag_agent_eval.py`)
- **Result**: **18 passed, 0 failed, 0 skipped** (2.349s)
- Covers:
  - API sizing, monitoring, UI bindings, and production/demo WhatsApp webhook HMAC-SHA256 signature enforcement (`2/2` pass).
  - All 7 darshan & route lookup edge cases: existing, missing, incorrect event, unrelated timing, existing route, missing route, ambiguous route (`7/7` pass).
  - Conversation memory: `"What about tomorrow?"` refusal, `"that route"` follow-up resolution, cross-user `user_id` isolation, `verified=False` exclusion (`3/3` pass).
  - Claim grounding (`03:15 AM`, `50 km`, `Zone Z`), disallowed tool blocking, tool exception fallback, ChromaDB retrieval exception, malformed inputs, 429 rate-limit fallback, prompt injection blocking (`4/4` pass).
  - Quantitative RAG retrieval and offline 12-scenario agent evaluations (`2/2` pass).

### 2. End-to-End Script & Notebook Execution (Live Gemini `gemini-3.5-flash-lite`)
- `run_all_checks.py` (with `.env` and outbound network): **Passed** (`exit code 0`), verifying live `gemini-3.5-flash-lite` health probe (`ok`), error classification (`api_key_missing`, `invalid_api_key`, `model_not_found`, `rate_limit_exceeded`, `network_failure`), claim rejection (`₹5000`, `9:30 PM`), and 12 domain-restriction cases.
- Executed `notebooks/03_RAG_and_AI_Agent.ipynb` and `notebooks/05_Autoscaling_and_Deployment.ipynb` via `jupyter nbconvert --execute --inplace`: **Passed** (`exit code 0`, 18s).

### 3. RAG Retrieval Evaluation (`run_retrieval_evaluation(rag, k=3)` — 12 Benchmark Queries)
- **Precision@3**: `0.4333`
- **Recall@3**: `0.5167`
- **MRR**: `0.8000`
- **Retrieval Relevance Rate** (10 answerable queries): `0.8000` (`8/10`)
- **Unsupported Answer Rate** (2 unanswerable queries `RET-11`, `RET-12`): `0.0000` (`0/2`)
- **Observed misses**:
  - `RET-06` (*"What is the lost and found procedure for misplaced bags or phones?"*) returned `[]` because lexical/dense overlap scored below the strict minimum relevance threshold.
  - `RET-07` (*"What crowd advisory and emergency helpline apply on Day 5 Rathotsav?"*) retrieved `routes.csv` (its Day 5 diversion row) instead of the ground-truth advisory sources (`temple_information.txt`, `darshan_timings.csv`, `temple_faqs.csv`).

### 4. Agentic AI 12-Scenario Workflow Evaluation (`run_agent_workflow_evaluation`)

| Metric | Offline Deterministic Mode | Live Gemini (`gemini-3.5-flash-lite`) Mode |
|---|---:|---:|
| **Tool Selection Accuracy** | `1.0000` (`12/12`) | `1.0000` (`12/12`) |
| **Tool Execution Success Rate** | `1.0000` | `1.0000` |
| **Grounded Response Rate** | `1.0000` | `1.0000` |
| **Unsupported Answer Rate** | `0.0000` (`0/12`) | `0.0000` (`0/12`) |
| **Fallback Success Rate** | `1.0000` (`7/7`) | `0.8571` (`6/7`) |

- In live Gemini mode, `AG-01` through `AG-05` and `AG-10` through `AG-12` all routed via `planning_mode: "llm_function_calling"` with `llm_status: "ok"`, while guardrails caught `AG-06`–`AG-09`.
- Note on live `AG-12` (`"Timings?"`): In live mode, the Gemini function caller normalized the ambiguous query into a general darshan timings argument, returning verified general timetable entries (`grounded=True`, `needs_clarification=False`) instead of flagging `needs_clarification=True` as offline deterministic mode did (`6/7 = 0.8571`).

---

## 5. Honest Limitations

1. **Regex/Entity Claim Grounder Scope**: `validate_claims()` verifies explicit currency amounts, phone numbers, URLs, clock times, distances, and named campus gates/zones/halls/IDs against context. Subtle qualitative paraphrases or implied claims without numeric/entity markers are bounded by prompt instructions and retrieval checks rather than an NLI/cross-encoder verifier.
2. **Small Demonstration Corpus**: Evaluation metrics reflect the small curated demonstration dataset (`darshan_timings.csv`, `routes.csv`, `temple_faqs.csv`, `temple_information.txt`) rather than a large multi-document corpus.
3. **Strict Relevance Threshold Trade-off**: Strict filtering keeps `Unsupported Answer Rate` at `0.0000` across tested unanswerable queries, at the cost of occasional false negatives on valid phrasing variations (e.g., `RET-06`).
4. **Live Ambiguity Normalization**: When Gemini's function caller rewrites an ambiguous user utterance (e.g., `"Timings?"`) into a broad parameter before invoking a tool, the downstream tool sees the normalized query rather than the bare ambiguous string.
