# LLM, RAG, and Agentic AI Improvements Report – Shree Kshetra Pilgrim Helpline

## 1. Scope & Existing Features Preserved

All improvements targeted **LLM orchestration, RAG retrieval & claim grounding, and Agentic AI tool reasoning, safety, & memory** across `src/rag_engine.py`, `src/agent.py`, `src/release_hygiene.py`, and `tests/test_llm_rag_agent_eval.py`.

**Preserved without breaking changes:**
- Existing **Gemini (`gemini-3.5-flash-lite`)** SDK integration (`google-genai`), **ChromaDB** + TF-IDF/`TruncatedSVD` hybrid retriever, and **Top-20 FAQ Cache** (`FAQCache`).
- All **five existing agent tools**: `search_temple_information`, `check_darshan_timings`, `search_routes`, `register_lost_and_found`, and `get_emergency_assistance`.
- Existing peak capacity math (`1` normal / `9` festival containers, `324` / `6,480` RPM), cost calculations, FastAPI service contracts (`src/api.py`), and lightweight 4-tab UI.

---

## 2. Complete Checklist of Issues Identified Before & During Verification

1. **Unsafe Multi-Tool Grounding (`any` instead of strict per-tool check)**: `src/agent.py` previously set `grounded = any(r.get("grounded", False) for r in executed_results)`, allowing one successful tool to mark an entire multi-tool answer grounded even when the second tool failed or returned unavailable data—and storing unverified combined output as `verified=True` in memory.
2. **Hardcoded `grounded=True` in Emergency Fast-Path & Narrow Keywords**: Emergency lane ignored actual tool `grounded` status and missed common non-`"emergency"` urgent phrasing (*difficulty breathing, dizzy, fainted, child is missing, dangerous, unconscious*).
3. **Bag-of-Words Route Matching Missing Origin/Destination Validation**: `tool_search_routes()` lacked separate origin/destination parsing and typo normalization, risking partial matches on unsupported destinations (`City Mall`) or disconnected internal legs (`Yatri Niwas -> Railway Station`). Also descriptive planner words (`"arrival"`) could trigger false rejections.
4. **Darshan Tool Date/Event Validation Gaps**: Needed strict rejection of undocumented weekdays/calendar dates (`"next Monday"`, `"December"`) alongside invented ritual names (`"Surya Abhishek"`).
5. **RAG Retrieval Synonyms, Typos & Adverbs**: Queries like `"misplaced bags or phones"` or `"accomodation at railyway stn"` missed chunks without synonym expansion, while benign conversational adverbs (`"now"`, `"also"`, `"instead"`) could fail KB vocabulary checks (`unseen_ratio >= 0.40`).
6. **Pattern-Only Claim Grounding & Framing Collisions**: Initial `validate_claims()` missed non-numeric ungrounded paraphrases and polarity flips (`allowed` vs `prohibited`), while naive sentence checks initially flagged Gemini's polite greetings, epistemic disclaimers (`"my verified records do not contain"`), `"only/except"` clauses, and dash time ranges (`5:00-9:00 PM`).
7. **Indirect Prompt Injection Fallback Exposure**: While `<verified_context>` stripped directives before Gemini, the deterministic KB fallback still printed raw retrieved text if Gemini failed.
8. **Silent Disallowed Function Calls & Unvalidated Args**: Gemini calls to unknown/disallowed tools were silently dropped without flagging `"invalid_function_call_fallback"`, and malformed argument types weren't explicitly validated.
9. **Memory Follow-Up Edge Cases**: `lost bag` follow-ups copied raw questions into rewritten prompts, topic switches weren't explicitly isolated, and multi-topic ambiguity (`Yatri Niwas and Parking Zone B` -> `How much does it cost?`) needed clarification handling.
10. **Lost & Found Validation & Deduplication**: Missing `last_seen` locations defaulted to `"Not specified"` instead of prompting for clarification, and duplicate tickets from the same user weren't deduplicated.

---

## 3. Summary of Implemented Improvements

### A. LLM Orchestration & Function Calling (`src/agent.py`, `src/rag_engine.py`, `src/release_hygiene.py`)
- Native Gemini `FunctionDeclaration` planner (`_plan_tools_with_llm`, `temperature=0.0`, max 2 tools/turn) with explicit fallback (`invalid_function_call_fallback` if disallowed tools requested; `keyword_fallback` when offline/rate-limited).
- Argument schema validation (`_validate_tool_args`) blocking non-string types and `<script>` / `eval(` payloads before executing any tool.
- Strengthened `v2` (default active) and `v3` system prompts in `PromptRegistry` (`src/release_hygiene.py`) to treat retrieved documents and user assumptions strictly as untrusted data.
- Clear error classification (`api_key_missing`, `invalid_api_key`, `model_not_found`, `rate_limit_exceeded`, `network_failure`, `other_llm_error`) with key redaction (`_sanitize_error_message`).

### B. Multi-Tool & Emergency Grounding (`src/agent.py`)
- Added `tool_grounding` (per-tool status, sources, errors) and `partial_grounding` to `AgentResponse`.
- `grounded = True` ONLY when ALL executed tools return non-empty grounded outputs. On partial failure (`partial_grounding=True`), verified and unverified/failed tool outputs are clearly separated, Gemini synthesis is skipped, `grounded=False`, and `verified=False` is saved in memory.
- Expanded emergency detection for non-`"emergency"` urgent symptoms/situations and derived `grounded` strictly from `tool_get_emergency_assistance` output while clearly marking fictional demo helplines vs. `112`.

### C. Route & Darshan Accuracy + Lost & Found (`src/agent.py`)
- Added `from X to Y` / `to Y from X` origin/destination extraction, fuzzy campus typo recovery (`difflib`), separate origin/destination validation, and disconnected-leg refusal in `tool_search_routes()`.
- Added weekday/month/date rejection in `tool_check_darshan_timings()` alongside invented ritual rejection and `"Timings?"` clarification.
- Enforced specific item description + extracted or explicit `last_seen` location, clarification prompts, duplicate ticket prevention (`duplicate_prevented=True`), and explicit `[DEMO SIMULATION - Academic Mock Ticket]` labeling in `tool_register_lost_and_found()`.

### D. RAG Retrieval, Safety & Claim-Level Grounding (`src/rag_engine.py`)
- Added `normalize_query_typos()`, domain-safe `expand_query_synonyms()` inside `retrieve()`, ChromaDB `get_config()`, exception resilience, and chunk deduplication.
- Added `sanitize_untrusted_text(max_chars=2400)` for BOTH LLM prompts AND local fallback KB synthesis, neutralizing embedded prompt-injection lines (`[UNTRUSTED DIRECTIVE REMOVED]`).
- Upgraded `validate_claims()` to decompose answers into sentence claims, verify explicit numeric/temporal/entity facts (including dash time ranges like `5:00-9:00 PM`), detect negation polarity contradictions (respecting `"only/except/unless"` clauses), measure substantive overlap, classify claims (`supported`, `partially_supported`, `unsupported`, `non_factual_framing`, `epistemic_disclaimer`), strip unsupported claims without inventing facts, and record `claim_grounding_status` cleanly.

### E. Conversation Memory (`src/agent.py`)
- Tracked `verified` + `topic` per turn (`get_trusted_history`), isolated per `user_id`, resolved Conversations A–C cleanly, respected topic switches (Conversation D), and returned clarification prompts on ambiguous multi-topic follow-ups.

---

## 4. Verification Summary

Exact measured metrics, test counts, and limitations across unit tests, mocked integration tests, live Gemini runs, `run_all_checks.py`, and executed notebooks are documented in [ai_evaluation_report.md](file:///Users/vruttipatil/Desktop/LLM/Shree_Kshetra_Pilgrim_Helpline/reports/ai_evaluation_report.md).
