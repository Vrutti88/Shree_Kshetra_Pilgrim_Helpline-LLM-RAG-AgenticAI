# Final Project Report
## Shree Kshetra Pilgrim Helpline – Deploying an Agent Service for Festival Peaks: Containers, Concurrency, Queues and Autoscaling (CO3)

> **Demonstration Data Disclaimer:** All temple details, darshan timings, entry gates, routes, accommodation facilities, and helpline numbers used throughout this project are **fictional demonstration data** created exclusively for academic study.

---

## 1. Problem Statement & Core Services
Shree Kshetra Pilgrim Helpline operates a WhatsApp agent covering four core services:
1. **Darshan timings**
2. **Accommodation**
3. **Lost-and-found**
4. **Crowd advisories**

**Given Deployment Facts:**
- Normal-day traffic: `30,000` conversations/day (`12%` in busiest hour)
- Festival-day traffic: `600,000` conversations/day (`12%` in busiest hour)
- Turns per conversation: `3` | Average turn duration: `4 seconds`
- LLM requests per turn: `1.8` | LLM cost: `₹0.30/request`
- Concurrent turns per container: `40` | Cold-start time: `45 seconds` | Container cost: `₹9/hour`
- LLM API rate limit: `3,000 req/min` (upgradable to `9,000 req/min` with **two weeks' notice**)
- Festival questions covered by Top-20 FAQs: `55%`

Last year the service collapsed on the main festival day. This project sizes and implements the deployment architecture cleanly to absorb festival spikes without overload or runaway LLM API failures.

---

## 2. Deployment Architecture (Task 133.1)

The system implements the exact five logical components shown in [deployment_architecture.png](../diagrams/deployment_architecture.png):

```text
Incoming WhatsApp Webhooks (FastAPI /webhook)
  -> Message Queue (asyncio.PriorityQueue, idempotency deduplication & P1 emergency priority)
  -> Stateless Agent Containers (1 normal / 9 pre-warmed festival, 40 turns/container)
       <-> External Conversation-State Store (Shared SQLite outside container RAM; optional Redis)
       <-> Top-20 FAQ Cache & Knowledge Base (55% FAQ fast-path bypasses LLM)
  -> LLM Gateway (src/llm_gateway.py: unified RPM rate limiter 3,000 -> 9,000 RPM)
  -> External LLM API (Gemini) -> Verified Response
Autoscaler (src/autoscaler.py): Monitors queue depth & concurrency + pre-warms 9 festival containers
```

### Why Conversation State Must Be Stored Externally
- **Container Restarts:** Agent containers can stop, crash, or be replaced at any moment; local RAM is lost on restart.
- **Cross-Container Routing:** Consecutive turns from the same pilgrim may be routed to different containers (`Container-1` on Turn 1, `Container-5` on Turn 2).
- **Non-Shared Local Memory:** Container-local Python memory is isolated per container instance.
- **Continuity via External Store:** Storing conversation state in an external shared store (`ConversationStateStore` backed by shared SQLite outside container RAM, or optional Redis when configured) ensures every container reads and writes the exact same session history seamlessly.

---

## 3. Peak-Hour Capacity Sizing (Task 133.2)

Applying $\text{Concurrent Turns} = \text{TPS} \times 4\text{ s}$ and upward ceiling rounding (`Ceiling(Concurrent / 40 × 1.5)`):

| Metric | Formula | Normal Day | Festival Day |
| :--- | :--- | :---: | :---: |
| Daily Conversations | Given | 30,000 | 600,000 |
| Peak-Hour Conversations | $\text{Daily} \times 0.12$ | **3,600** | **72,000** |
| Peak-Hour Turns | $\text{Peak Convos} \times 3$ | **10,800** | **216,000** |
| Turns per Second (TPS) | $\text{Peak Turns} \div 3,600$ | **3** | **60** |
| Concurrent Turns | $\text{TPS} \times 4\text{ s}$ | **12** | **240** |
| Containers (Before Headroom) | $\text{Concurrent} \div 40$ | **0.3** | **6** |
| Containers (+50% Headroom) | $\text{Before} \times 1.5$ | **0.45** | **9** |
| **Required Containers (Rounded Up)** | $\lceil \text{After Headroom} \rceil$ | **1** | **9** |
| **LLM Requests / Minute** | $(\text{Peak Turns} \times 1.8) \div 60$ | **324** | **6,480** |

**Rate-Limit Comparison:**
- Normal-day demand (`324 RPM`) easily fits under the `3,000 RPM` limit.
- Festival-day demand without FAQ caching (`6,480 RPM`) exceeds `3,000 RPM` (`216%` utilization), making the original limit insufficient.
- Requesting the **`9,000 RPM` upgrade at least two weeks before the festival** lowers utilization to `72%`, providing safe operating margin.

---

## 4. Handling Spikes: Cold Starts, Pre-Warming & FAQ Fallback (Task 133.3)

### 4.1 45-Second Cold-Start Risk & Pre-Warming
Purely reactive autoscaling starts new containers only after traffic spikes or queue depth rises. Because each container takes **45 seconds** to cold-start, a rapid surge toward `60 TPS` (`240` concurrent turns) immediately overloads existing containers while replacement containers boot. **Predictive Pre-Warming** launches all **9 festival containers** before expected peak hours, keeping simulated peak queue backlog at `0.0 turns` vs. `89.2 turns` (`8.93s` delay) under purely reactive scaling.

### 4.2 Top-20 FAQ Fallback When Rate Limit Is Reached
- `FAQCache` (`src/faq_cache.py`) holds `20` pre-approved Top-20 FAQs covering timings, routes, and closures.
- All external LLM calls route strictly through the unified `LLMGateway` (`src/llm_gateway.py`).
- When a query matches a Top-20 FAQ—either proactively (`55%` workload) OR when `LLMGateway` reaches its rate limit (`429` / `rate_limit_exceeded`)—`PilgrimAgent` returns the pre-approved cached answer immediately with **0 LLM API calls**.
- When the rate limit is reached and a query does not match a cached FAQ, the system falls back gracefully to deterministic structured lookup / local KB or a safe help-desk message (`used_external_llm=False`) without pretending an LLM answer was generated.

---

## 5. Cost Calculations (Task 133.4)

Full festival-day traffic is used for daily LLM costs (`600,000 × 3 = 1,800,000 turns/day`), explicitly separated from the seven-day container runtime:

| Cost Component | Time Period | Calculation | Amount (INR) |
| :--- | :---: | :--- | :---: |
| Festival-Day LLM Cost (No Caching) | **1 Festival Day** | `600,000 × 3 × 1.8 = 3,240,000 req × ₹0.30` | **₹9,72,000** |
| Festival-Day LLM Cost (55% FAQ Cache) | **1 Festival Day** | `3,240,000 × 0.45 = 1,458,000 req × ₹0.30` | **₹4,37,400** |
| Daily LLM Savings (`1,782,000` req avoided) | **1 Festival Day** | `₹9,72,000 − ₹4,37,400` | **₹5,34,600** |
| Festival-Week Container Cost (`9` containers) | **7 Days** | `9 × ₹9 × 24 × 7` | **₹13,608** |

**Comparison:** Even with 55% FAQ caching, **one day** of LLM API calls (`₹4,37,400`) costs over **32×** more than keeping all **9 containers** running continuously for **an entire 7-day week** (`₹13,608`). Therefore, optimizing LLM request volume dominates overall cost control. *(Note: Other cloud storage, network, and auxiliary expenses are excluded.)*

---

## 6. Release Hygiene (Task 133.5)

Implemented and demonstrated in `src/release_hygiene.py`, `src/api.py`, and `notebooks/05_Autoscaling_and_Deployment.ipynb`:
1. **Health checks:** `GET /health` (liveness) and `GET /ready` (readiness verifying KB & state store).
2. **Versioned prompts:** Immutable `v1`, `v2`, `v3` registry (`PromptRegistry`) with activation and safe rollback.
3. **Canary releases:** `95% / 5%` traffic split simulation (`simulate_canary_release`) promoting healthy releases and rolling back degraded ones.
4. **Secrets management:** API keys loaded solely from `.env` / environment variables (`.env` excluded via `.gitignore`, `.env.example` contains placeholders only, error sanitizer redacts keys).
5. **Tracing:** Unique `trace_id` propagation across webhook, queue, agent, and LLM gateway (`RequestTracer`).
6. **Freeze changes during festival week:** Strict festival change freeze blocking routine code/prompt edits outside emergency fixes.

---

## 7. Scope, Verification & Honest Limitations
- **Verified Locally:** Capacity & cost calculations (`src/traffic_simulator.py`, `src/cost_calculator.py`), queue-backed `POST /webhook` (`asyncio.PriorityQueue`), shared cross-container external `ConversationStateStore` (`external_sqlite`), unified `LLMGateway` rate limiting & Top-20 FAQ fallback (`0` LLM calls), 7-category AI & multi-tool evaluation suite, live Gemini `gemini-3.5-flash-lite` integration, and all 6 notebooks.
- **Not Verified Against External Production Infrastructure:** Live external Redis servers, Docker container image runtime (`docker` not installed locally), remote Kubernetes cluster autoscaling (`kubectl` not installed locally), and live Meta WhatsApp Cloud outbound delivery (`WHATSAPP_ACCESS_TOKEN` unconfigured) remain reference configurations / local simulations rather than live cloud deployments.
