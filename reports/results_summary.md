# Shree Kshetra Pilgrim Helpline — Results Summary (CO3)

## 1. Peak-Hour Capacity & Quota Calculations (Task 133.2)
| Metric | Formula | Normal Day | Festival Day |
| :--- | :--- | :---: | :---: |
| Daily Conversations | Given | 30,000 | 600,000 |
| Peak-Hour Conversations | `Daily × 0.12` | **3,600** | **72,000** |
| Peak-Hour Turns | `Peak Convos × 3` | **10,800** | **216,000** |
| Turns per Second (TPS) | `Peak Turns ÷ 3,600` | **3** | **60** |
| Concurrent Turns | `TPS × 4 s` | **12** | **240** |
| Containers (Before Headroom) | `Concurrent ÷ 40` | **0.3** | **6** |
| Containers (After 50% Headroom) | `Before × 1.5` | **0.45** | **9** |
| **Required Containers (Rounded Up)** | `Ceiling(After)` | **1** | **9** |
| **LLM Requests / Minute** | `(Peak Turns × 1.8) ÷ 60` | **324** | **6,480** |

- **Rate-Limit Conclusion:** `3,000` RPM is insufficient for `6,480` RPM peak demand (`216%`); upgrade to **`9,000` RPM** must be requested **at least two weeks before the festival** (`72%` utilization).

---

## 2. Festival Cost Summary (Task 133.4)
| Component | Period | Formula | Cost (INR) |
| :--- | :---: | :--- | :---: |
| Festival-Day LLM Cost (Uncached) | **1 Festival Day** | `600,000 × 3 × 1.8 × ₹0.30` (`3,240,000` req) | **₹9,72,000** |
| Festival-Day LLM Cost (55% FAQ Cache) | **1 Festival Day** | `3,240,000 × 0.45 × ₹0.30` (`1,458,000` req) | **₹4,37,400** |
| Daily LLM Savings (`1,782,000` req avoided) | **1 Festival Day** | `₹9,72,000 − ₹4,37,400` | **₹5,34,600** |
| Festival-Week Container Cost (`9` containers) | **7 Days** | `9 × ₹9 × 24 × 7` | **₹13,608** |

---

## 3. Architecture, Fallback & Queue Verification (Tasks 133.1, 133.3, 133.5)
- **External Conversation-State Store:** Shared SQLite persistence outside container memory (`external_sqlite`, plus optional Redis when configured) verified across separate `PilgrimAgent` instances (`container_1` writes -> `container_2` resumes seamlessly).
- **Logical `LLMGateway` (`src/llm_gateway.py`):** Verified all Gemini calls route strictly through `LLMGateway`, enforcing RPM budgets (`3,000` / `9,000` RPM) and classified error fallbacks without exposing credentials.
- **Top-20 FAQ Fallback on Rate Limit:** Verified that when `LLMGateway` hits its RPM limit, matching Top-20 FAQs return pre-approved answers with **0 LLM requests**, while non-matching queries degrade safely (`used_external_llm=False`).
- **Message Queue (`asyncio.PriorityQueue`):** `1,000`-query FAQ benchmark achieved `550` hits (`55.0%` matching Top-20 share) and `450` misses (`0` false positives); Notebook 04 `125`-webhook batch simulation (`120` unique [`66` FAQ / `54` non-FAQ], `5` deduplicated, `6` P1 emergencies) completed `57/120` at `3,000 RPM` no cache, `95/120` at `3,000 RPM + cache`, and `120/120` at `9,000 RPM + cache`.
- **Autoscaling (45s Cold Start):** Predictive pre-warming (`9` containers ahead of festival rush) eliminated simulated queue wait (`0.0 turns` / `0.00s` wait vs. `89.2 turns` / `8.93s` under reactive-only scaling).
- **Release Hygiene (6 Practices):** Health probes (`/health`, `/ready`), immutable versioned prompts (`v1`/`v2`/`v3` + rollback), `95%/5%` canary simulation, `.env` secrets hygiene, `trace_id` propagation, and festival change freeze verified.
