"""FastAPI service connecting the AI Agent Demo, RAG Inspector, & Monitoring UI to the backend.

Note: The AI Agent Demo chat interface and `/webhook` endpoint support local simulation
out of the box and optional Meta WhatsApp Cloud API delivery when environment variables
(`WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN`) are configured.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import psutil
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from src.agent import PilgrimAgent
from src.autoscaler import simulate_autoscaling
from src.cost_calculator import calculate_container_cost, calculate_daily_llm_cost
from src.faq_cache import FAQCache
from src.queue_manager import AsyncQueueProcessor, WebhookMessage
from src.release_hygiene import RequestTracer
from src.traffic_simulator import (
    CONCURRENT_TURNS_PER_CONTAINER,
    CURRENT_API_LIMIT_RPM,
    FESTIVAL_DAY_CONVERSATIONS,
    NORMAL_DAY_CONVERSATIONS,
    TOP_20_FAQ_SHARE,
    UPGRADED_API_LIMIT_RPM,
    build_capacity_comparison_df,
    generate_hourly_traffic_profile,
    generate_traffic_spike_timeline,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DIAGRAMS_DIR = PROJECT_ROOT / "diagrams"
STATIC_DIR = Path(__file__).resolve().parent / "static"

load_dotenv(PROJECT_ROOT / ".env")


class WebhookPayload(BaseModel):
    """Validated incoming WhatsApp webhook payload (direct or normalized Meta envelope)."""

    message_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=2000)
    is_emergency: bool = False
    bypass_cache: bool = False

    @field_validator("message_id", "user_id", "text")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class ChatPayload(BaseModel):
    """Validated chat request from the AI Agent Demo UI."""

    conversation_id: str = Field("pilgrim_demo_1", min_length=1, max_length=64)
    message: str = Field(..., min_length=1, max_length=2000)
    bypass_cache: bool = False

    @field_validator("conversation_id", "message")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class ClearChatPayload(BaseModel):
    """Payload to clear stored conversation history for a session."""

    conversation_id: str = Field("pilgrim_demo_1", min_length=1, max_length=64)


class RagInspectPayload(BaseModel):
    """Validated query for the RAG & Knowledge Base retrieval inspector."""

    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(3, ge=1, le=5)

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")
        return cleaned


class ServiceState:
    """Holds initialized stateless agent resources, queue worker state, and simulation telemetry."""

    def __init__(self) -> None:
        self.agent: Optional[PilgrimAgent] = None
        self.seen_message_ids: Set[str] = set()
        self.started_at: float = time.time()
        self.live_chat_requests: int = 0
        self.last_queue_sim: Optional[Dict[str, Any]] = None
        self.last_autoscale_summary: Optional[Dict[str, Any]] = None

        # Queue-backed async webhook processor state
        self.webhook_queue: Optional[asyncio.PriorityQueue] = None
        self.webhook_worker_task: Optional[asyncio.Task] = None
        self.webhook_seq: int = 0
        self.webhook_metrics: Dict[str, int] = {
            "received": 0,
            "enqueued": 0,
            "deduplicated": 0,
            "processed": 0,
            "failed": 0,
            "outbound_sent": 0,
            "outbound_skipped_no_creds": 0,
            "outbound_failed": 0,
        }


state = ServiceState()


def _get_agent() -> PilgrimAgent:
    if state.agent is None:
        state.agent = PilgrimAgent(DATA_DIR, use_faq_cache=True)
    return state.agent


def _whatsapp_cloud_configured() -> bool:
    return bool(
        (os.getenv("WHATSAPP_ACCESS_TOKEN") or "").strip()
        and (os.getenv("WHATSAPP_PHONE_NUMBER_ID") or "").strip()
    )


def _send_whatsapp_cloud_reply(to_user_id: str, text: str) -> Tuple[str, Optional[str]]:
    """Send an outbound reply via Meta WhatsApp Cloud API if credentials are configured."""
    token = (os.getenv("WHATSAPP_ACCESS_TOKEN") or "").strip()
    phone_number_id = (os.getenv("WHATSAPP_PHONE_NUMBER_ID") or "").strip()
    if not (token and phone_number_id):
        state.webhook_metrics["outbound_skipped_no_creds"] += 1
        return "skipped_no_credentials", None

    url = f"https://graph.facebook.com/v20.0/{phone_number_id}/messages"
    body = json.dumps(
        {
            "messaging_product": "whatsapp",
            "to": to_user_id,
            "type": "text",
            "text": {"body": text[:4096]},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            if 200 <= resp.status < 300:
                state.webhook_metrics["outbound_sent"] += 1
                return "sent", None
            state.webhook_metrics["outbound_failed"] += 1
            return "failed", f"WhatsApp Cloud API returned HTTP {resp.status}"
    except Exception as exc:
        state.webhook_metrics["outbound_failed"] += 1
        return "failed", f"WhatsApp delivery error ({type(exc).__name__})"


async def _webhook_worker_loop() -> None:
    """Async worker draining incoming webhook messages from asyncio.PriorityQueue."""
    assert state.webhook_queue is not None
    while True:
        priority, _seq, payload, tracer, fut = await state.webhook_queue.get()
        try:
            agent = _get_agent()
            response = tracer.trace_stage(
                "agent_pipeline",
                lambda: agent.handle_message(
                    user_id=payload.user_id,
                    query=payload.text,
                    bypass_cache=payload.bypass_cache,
                ),
                metadata={"priority": priority, "intent_hint": "emergency" if payload.is_emergency else "standard"},
            )
            outbound_status, outbound_err = _send_whatsapp_cloud_reply(payload.user_id, response.answer)
            state.webhook_metrics["processed"] += 1
            if not fut.done():
                fut.set_result(
                    {
                        "response": response,
                        "outbound_delivery_status": outbound_status,
                        "outbound_error": outbound_err,
                        "priority": priority,
                    }
                )
        except Exception as exc:
            state.webhook_metrics["failed"] += 1
            if not fut.done():
                fut.set_exception(exc)
        finally:
            state.webhook_queue.task_done()


async def _ensure_webhook_worker() -> asyncio.PriorityQueue:
    """Lazily initialize the webhook PriorityQueue and worker inside the active event loop."""
    loop = asyncio.get_running_loop()
    if state.webhook_queue is None or getattr(state.webhook_queue, "_loop", loop) is not loop:
        state.webhook_queue = asyncio.PriorityQueue()
        if state.webhook_worker_task is not None and not state.webhook_worker_task.done():
            state.webhook_worker_task.cancel()
        state.webhook_worker_task = asyncio.create_task(_webhook_worker_loop())
    elif state.webhook_worker_task is None or state.webhook_worker_task.done():
        state.webhook_worker_task = asyncio.create_task(_webhook_worker_loop())
    return state.webhook_queue


async def _run_queue_and_autoscale_simulation() -> Dict[str, Any]:
    """Run deterministic 55% FAQ / 45% non-FAQ queue, fallback, and autoscaler simulations."""
    agent = _get_agent()
    top20 = agent.faq_cache.faq_df["question"].tolist() if agent.faq_cache else []
    long_tail = agent.faq_cache.long_tail_faq_df["question"].tolist() if agent.faq_cache else []

    def build_sample_burst(n_total: int = 60) -> Tuple[List[WebhookMessage], Dict[str, int]]:
        # Exact 55% FAQ-eligible workload (33 / 60) and 45% non-FAQ (27 / 60)
        faq_slots = {i for i in range(n_total) if (i * 11) % 20 < 11}
        non_faq_slots = [i for i in range(n_total) if i not in faq_slots]
        emergency_slots = set(non_faq_slots[:4])

        msgs: List[WebhookMessage] = []
        faq_idx = 0
        non_faq_idx = 0
        for i in range(n_total):
            is_em = i in emergency_slots
            if is_em:
                txt = "Emergency! Pilgrim fainted near Gate 1 holding pandal"
            elif i in faq_slots and top20:
                txt = top20[faq_idx % len(top20)]
                faq_idx += 1
            elif long_tail:
                txt = long_tail[non_faq_idx % len(long_tail)]
                non_faq_idx += 1
            else:
                txt = "Is battery cart operating near Gate 3?"
                non_faq_idx += 1

            msgs.append(
                WebhookMessage(
                    message_id=f"sim_{i:03d}",
                    user_id=f"pilgrim_{i % 20}",
                    text=txt,
                    is_emergency=is_em,
                    simulate_transient_failure=(i in {5, 19}),
                    idempotency_key=f"sim_idem_{i:03d}",
                )
            )

        # Include 2 duplicate retries (1 FAQ + 1 non-FAQ) to verify idempotency deduplication
        for dup_idx in (non_faq_slots[0], min(faq_slots)):
            orig = msgs[dup_idx]
            msgs.append(
                WebhookMessage(
                    message_id=f"{orig.message_id}_dup",
                    user_id=orig.user_id,
                    text=orig.text,
                    is_emergency=orig.is_emergency,
                    idempotency_key=orig.idempotency_key,
                )
            )

        counts = {
            "total_unique": n_total,
            "faq_eligible": len(faq_slots),
            "non_faq_total": len(non_faq_slots),
            "emergency_count": len(emergency_slots),
            "non_faq_non_emergency": len(non_faq_slots) - len(emergency_slots),
        }
        return msgs, counts

    burst_old, burst_meta = build_sample_burst(60)
    sim_cache_old = FAQCache(DATA_DIR / "temple_faqs.csv")
    proc_old = AsyncQueueProcessor(
        num_workers=6,
        api_limit_rpm=CURRENT_API_LIMIT_RPM,
        max_retries=3,
        base_backoff_sec=0.02,
        faq_cache=sim_cache_old,
        rate_window_sec=0.05,
    )
    res_old = await proc_old.run_batch(burst_old)

    burst_upg, _ = build_sample_burst(60)
    sim_cache_upg = FAQCache(DATA_DIR / "temple_faqs.csv")
    proc_upg = AsyncQueueProcessor(
        num_workers=6,
        api_limit_rpm=UPGRADED_API_LIMIT_RPM,
        max_retries=4,
        base_backoff_sec=0.02,
        faq_cache=sim_cache_upg,
        rate_window_sec=0.05,
    )
    res_upg = await proc_upg.run_batch(burst_upg)
    upg_cache_stats = sim_cache_upg.get_stats()

    faq_sim_summary = {
        "total_unique_messages": burst_meta["total_unique"],
        "faq_eligible_messages": burst_meta["faq_eligible"],
        "non_faq_messages": burst_meta["non_faq_total"],
        "emergency_bypassed_cache": burst_meta["emergency_count"],
        "intended_faq_share_pct": round(burst_meta["faq_eligible"] / burst_meta["total_unique"] * 100.0, 2),
        "cache_lookup_attempts": upg_cache_stats["total_queries"],
        "cache_hits": upg_cache_stats["cache_hits"],
        "cache_misses": upg_cache_stats["cache_misses"],
        "llm_requests_avoided": upg_cache_stats["avoided_llm_requests"],
        "actual_hit_rate_on_lookups_pct": upg_cache_stats["hit_rate_pct"],
        "actual_cache_share_of_total_pct": round(
            upg_cache_stats["cache_hits"] / burst_meta["total_unique"] * 100.0, 2
        ),
    }

    timeline = generate_traffic_spike_timeline(total_minutes=90, step_seconds=15)
    reactive_df = simulate_autoscaling(timeline, strategy="reactive", min_containers=1, max_containers=15)
    prewarm_df = simulate_autoscaling(
        timeline,
        strategy="predictive_prewarm",
        min_containers=1,
        max_containers=15,
        prewarm_containers=9,
        prewarm_start_min=10.0,
    )

    state.last_queue_sim = {
        "is_simulation": True,
        "burst_incoming_webhooks": res_upg["incoming_webhooks"],
        "deduplicated": res_upg["deduplicated"],
        "upgraded_9000_rpm": res_upg,
        "original_3000_rpm": res_old,
        "cache_stats_during_burst": upg_cache_stats,
        "faq_simulation_summary": faq_sim_summary,
    }
    state.last_autoscale_summary = {
        "is_simulation": True,
        "reactive_peak_queue_turns": float(reactive_df["queue_depth"].max()),
        "reactive_max_wait_sec": float(reactive_df["est_queue_wait_sec"].max()),
        "reactive_max_containers": int(reactive_df["active_containers"].max()),
        "prewarm_peak_queue_turns": float(prewarm_df["queue_depth"].max()),
        "prewarm_max_wait_sec": float(prewarm_df["est_queue_wait_sec"].max()),
        "prewarm_max_containers": int(prewarm_df["active_containers"].max()),
    }
    return {
        "queue": state.last_queue_sim,
        "autoscaler": state.last_autoscale_summary,
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    _get_agent()
    await _ensure_webhook_worker()
    await _run_queue_and_autoscale_simulation()
    yield
    if state.webhook_worker_task is not None and not state.webhook_worker_task.done():
        state.webhook_worker_task.cancel()
        try:
            await state.webhook_worker_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Shree Kshetra Pilgrim Helpline API & Admin Dashboard",
    version="1.2.0",
    description=(
        "FastAPI service connecting the AI Agent Demo, RAG & Knowledge Base Inspector, "
        "Deployment Monitoring, and Capacity/Cost Analysis UI to the Python backend."
    ),
    lifespan=lifespan,
)


def _resolve_source_label(cache_hit: bool, used_external_llm: bool, grounded: bool) -> str:
    if cache_hit:
        return "FAQ Cache"
    if used_external_llm:
        return "LLM"
    if grounded:
        return "RAG"
    return "Fallback"


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> FileResponse:
    """Serve the minimal 4-section Pilgrim Helpline UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard static UI not found.")
    return FileResponse(index_path)


@app.get("/diagrams/{filename}")
def serve_diagram(filename: str) -> FileResponse:
    """Serve existing architecture and workflow PNG diagrams."""
    allowed = {
        "deployment_architecture.png",
        "agent_workflow.png",
        "fallback_workflow.png",
    }
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Diagram not found.")
    file_path = DIAGRAMS_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Diagram file missing.")
    return FileResponse(file_path, media_type="image/png")


@app.get("/health")
def health_liveness() -> Dict[str, Any]:
    """Liveness probe: confirms the HTTP server process is alive and responsive."""
    return {
        "status": "alive",
        "service": "shree-kshetra-pilgrim-helpline",
        "uptime_seconds": round(time.time() - state.started_at, 2),
    }


@app.get("/ready")
def readiness_check() -> Dict[str, Any]:
    """Readiness probe: checks KB availability, external Redis, and LLM status metadata."""
    agent = _get_agent()
    kb_count = agent.rag.collection.count()
    require_external_redis = os.getenv("REQUIRE_EXTERNAL_REDIS", "false").lower() == "true"
    redis_configured = bool(os.getenv("REDIS_URL"))
    redis_connected = agent.state_store.backend_mode == "redis"
    llm_health = agent.rag.check_llm_health(probe=False)

    dependencies = {
        "vector_kb_chunks": kb_count,
        "faq_cache_entries": len(agent.faq_cache.faq_df) if agent.faq_cache else 0,
        "conversation_state_backend": agent.state_store.backend_mode,
        "redis_configured": redis_configured,
        "redis_connected": redis_connected,
        "active_prompt_version": agent.prompt_registry.active.version,
        "gemini_key_configured": llm_health["key_configured"],
        "gemini_live_available": llm_health["available"],
        "gemini_status": llm_health["status"],
        "gemini_model": llm_health["model"],
        "whatsapp_cloud_configured": _whatsapp_cloud_configured(),
    }

    if kb_count <= 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "not_ready", "reason": "Vector KB empty", **dependencies},
        )
    if require_external_redis and not redis_connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "not_ready",
                "reason": "External Redis state store required but unreachable",
                **dependencies,
            },
        )

    return {"status": "ready", **dependencies}


@app.post("/api/llm/test")
def test_llm_connection() -> Dict[str, Any]:
    """Run an active live probe against the configured Gemini model without exposing secrets."""
    agent = _get_agent()
    return agent.rag.check_llm_health(probe=True)


@app.post("/api/chat")
def chat_with_agent(payload: ChatPayload) -> Dict[str, Any]:
    """Process a WhatsApp demo message via PilgrimAgent (Guardrail -> FAQ Cache -> Tools/RAG -> LLM/Fallback)."""
    agent = _get_agent()
    tracer = RequestTracer(trace_id=f"tr-{uuid.uuid4().hex[:12]}")

    t0 = time.perf_counter()
    response = tracer.trace_stage(
        "agent_pipeline",
        lambda: agent.handle_message(
            user_id=payload.conversation_id,
            query=payload.message,
            bypass_cache=payload.bypass_cache,
        ),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    state.live_chat_requests += 1

    source_label = _resolve_source_label(
        cache_hit=response.cache_hit,
        used_external_llm=response.used_external_llm,
        grounded=response.grounded,
    )
    history = agent.state_store.get_history(payload.conversation_id)
    llm_health = agent.rag.check_llm_health(probe=False)

    return {
        "conversation_id": payload.conversation_id,
        "trace_id": tracer.trace_id,
        "message": payload.message,
        "answer": response.answer,
        "intent": response.intent,
        "tool_used": response.tool_used,
        "source_label": source_label,
        "cache_hit": response.cache_hit,
        "grounded": response.grounded,
        "used_external_llm": response.used_external_llm,
        "llm_status": response.llm_status or llm_health["status"],
        "llm_error": response.llm_error,
        "llm_model": llm_health["model"],
        "gemini_key_configured": llm_health["key_configured"],
        "gemini_live_available": llm_health["available"],
        "rejection_reason": response.rejection_reason,
        "sources": response.sources,
        "response_time_ms": elapsed_ms,
        "llm_calls_made": response.llm_calls_made,
        "history_length": len(history),
        "state_backend": agent.state_store.backend_mode,
        "active_prompt_version": agent.prompt_registry.active.version,
        "simulated_whatsapp_channel": not _whatsapp_cloud_configured(),
        "demo_mode": not bool(llm_health["available"]),
    }


@app.post("/api/chat/clear")
def clear_chat_history(payload: ClearChatPayload) -> Dict[str, Any]:
    """Clear stored conversation turns for the specified conversation_id."""
    agent = _get_agent()
    agent.state_store.clear_history(payload.conversation_id)
    return {
        "status": "cleared",
        "conversation_id": payload.conversation_id,
        "history_length": len(agent.state_store.get_history(payload.conversation_id)),
    }


@app.get("/api/rag/kb")
def get_rag_knowledge_base() -> Dict[str, Any]:
    """Return actual dataset records and ChromaDB indexing statistics for the RAG Inspector UI."""
    agent = _get_agent()
    timings_df = pd.read_csv(DATA_DIR / "darshan_timings.csv")
    routes_df = pd.read_csv(DATA_DIR / "routes.csv")
    faqs_df = pd.read_csv(DATA_DIR / "temple_faqs.csv")
    kb_text = (DATA_DIR / "temple_information.txt").read_text(encoding="utf-8")

    top20_df = faqs_df[faqs_df["is_top_20"].astype(str).str.lower() == "true"]
    long_tail_df = faqs_df[faqs_df["is_top_20"].astype(str).str.lower() != "true"]

    return {
        "stats": {
            "chromadb_chunks": agent.rag.collection.count(),
            "embedding_mode": agent.rag.embedding_mode,
            "kb_vocabulary_size": len(agent.rag.kb_vocab),
            "total_faqs": len(faqs_df),
            "top_20_cached_faqs": len(top20_df),
            "long_tail_rag_faqs": len(long_tail_df),
            "darshan_sessions": len(timings_df),
            "routes_and_closures": len(routes_df),
            "llm_health": agent.rag.check_llm_health(probe=False),
        },
        "files": {
            "temple_information.txt": {
                "line_count": len(kb_text.splitlines()),
                "chunk_count": sum(1 for d in agent.rag.documents if d["source"] == "temple_information.txt"),
                "content": kb_text,
            },
            "darshan_timings.csv": timings_df.to_dict(orient="records"),
            "routes.csv": routes_df.to_dict(orient="records"),
            "temple_faqs.csv": faqs_df.to_dict(orient="records"),
        },
    }


@app.post("/api/rag/retrieve")
def inspect_rag_retrieval(payload: RagInspectPayload) -> Dict[str, Any]:
    """Run the actual TempleRAGEngine pipeline and return retrieved chunks, scores, and LLM context."""
    agent = _get_agent()
    t0 = time.perf_counter()
    assessment = agent.rag.assess_query(payload.query)
    rag_res = agent.rag.generate_grounded_answer(
        payload.query,
        top_k=payload.top_k,
        system_prompt=agent.prompt_registry.active.system_prompt,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "query": payload.query,
        "top_k": payload.top_k,
        "domain_assessment": assessment,
        "retrieved_chunks": rag_res.get("retrieved_chunks", []),
        "context_passed_to_llm": rag_res.get("context_passed", ""),
        "grounded": rag_res.get("grounded", False),
        "used_external_llm": rag_res.get("used_external_llm", False),
        "llm_model": rag_res.get("llm_model", agent.rag.gemini_model),
        "llm_status": rag_res.get("llm_status"),
        "llm_error": rag_res.get("llm_error"),
        "rejection_reason": rag_res.get("rejection_reason"),
        "sources": rag_res.get("sources", []),
        "answer": rag_res.get("answer", ""),
        "response_time_ms": elapsed_ms,
    }


@app.get("/api/dashboard")
def get_dashboard_data() -> Dict[str, Any]:
    """Return capacity, traffic, cost, and live session overview metrics."""
    agent = _get_agent()
    cap_df = build_capacity_comparison_df()
    normal_cap = cap_df.iloc[0].to_dict()
    festival_cap = cap_df.iloc[1].to_dict()

    normal_24h = generate_hourly_traffic_profile(NORMAL_DAY_CONVERSATIONS, peak_hour=10)
    festival_24h = generate_hourly_traffic_profile(FESTIVAL_DAY_CONVERSATIONS, peak_hour=10)

    fest_uncached = calculate_daily_llm_cost(FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=0.0)
    fest_cached = calculate_daily_llm_cost(
        FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=TOP_20_FAQ_SHARE
    )
    normal_uncached = calculate_daily_llm_cost(NORMAL_DAY_CONVERSATIONS, faq_cache_hit_rate=0.0)
    fest_containers = calculate_container_cost(num_containers=9, days=7)

    live_cache_stats = agent.faq_cache.get_stats() if agent.faq_cache else {}
    llm_health = agent.rag.check_llm_health(probe=False)

    return {
        "labels": {
            "capacity_source": "Problem Statement Formula Calculations (Verified)",
            "queue_source": "Local Asyncio Simulation",
            "live_chat_source": "Live Local Demo Session",
        },
        "normal_day": normal_cap,
        "festival_day": festival_cap,
        "costs": {
            "normal_day_uncached_llm_inr": normal_uncached["uncached_cost_inr"],
            "festival_day_uncached_llm_inr": fest_uncached["uncached_cost_inr"],
            "festival_day_cached_llm_inr": fest_cached["effective_cost_inr"],
            "festival_daily_savings_inr": fest_cached["daily_savings_inr"],
            "festival_week_container_cost_inr": fest_containers["total_period_container_cost_inr"],
            "assumed_faq_cache_share_pct": int(TOP_20_FAQ_SHARE * 100),
        },
        "hourly_profiles": {
            "hours": normal_24h["hour_label"].tolist(),
            "normal_conversations": normal_24h["conversations"].tolist(),
            "festival_conversations": festival_24h["conversations"].tolist(),
            "normal_llm_rpm": [round(v, 1) for v in normal_24h["llm_requests_per_min"].tolist()],
            "festival_llm_rpm": [round(v, 1) for v in festival_24h["llm_requests_per_min"].tolist()],
        },
        "live_session": {
            "chat_requests_handled": state.live_chat_requests,
            "faq_cache": live_cache_stats,
            "kb_documents_indexed": agent.rag.collection.count(),
            "total_faqs_in_csv": len(agent.faq_cache.all_faq_df) if agent.faq_cache else 0,
            "state_backend": agent.state_store.backend_mode,
            "gemini_key_configured": llm_health["key_configured"],
            "llm_health": llm_health,
            "whatsapp_cloud_configured": _whatsapp_cloud_configured(),
        },
        "queue_simulation": state.last_queue_sim,
    }


@app.get("/api/monitoring")
async def get_monitoring_data() -> Dict[str, Any]:
    """Return message queue, container, LLM gateway, FAQ cache, webhook queue, and release hygiene status."""
    agent = _get_agent()
    if state.last_queue_sim is None or state.last_autoscale_summary is None:
        await _run_queue_and_autoscale_simulation()

    proc = psutil.Process(os.getpid())
    host_cpu_pct = psutil.cpu_percent(interval=0.05)
    vm = psutil.virtual_memory()
    proc_mem_mb = round(proc.memory_info().rss / (1024 * 1024), 1)

    live_cache = agent.faq_cache.get_stats() if agent.faq_cache else {}
    llm_health = agent.rag.check_llm_health(probe=False)

    release_hygiene = [
        {
            "practice": "1. Health Checks",
            "description": "Liveness (/health), Readiness (/ready) & K8s startupProbe.",
            "status": "Implemented & Verified",
            "evidence": "src/api.py & deployment/k8s-deployment.yaml",
        },
        {
            "practice": "2. Versioned Prompts",
            "description": "Immutable v1/v2/v3 registry with active switching & rollback.",
            "status": "Implemented & Verified",
            "evidence": f"src/release_hygiene.py (Active: {agent.prompt_registry.active.version})",
        },
        {
            "practice": "3. Canary Releases",
            "description": "95% stable / 5% canary rollout simulation with error-rate gate.",
            "status": "Simulated Locally",
            "evidence": "src/release_hygiene.py & Notebook 05",
        },
        {
            "practice": "4. Secrets Management",
            "description": ".env gitignored, .env.example placeholders, K8s secretKeyRef.",
            "status": "Implemented & Verified",
            "evidence": ".gitignore, .env.example & deployment/k8s-deployment.yaml",
        },
        {
            "practice": "5. Distributed Tracing",
            "description": "Unique trace_id generated per request across pipeline stages.",
            "status": "Implemented (In-Process)",
            "evidence": "src/release_hygiene.py (RequestTracer), /api/chat & /webhook",
        },
        {
            "practice": "6. Festival Change Freeze",
            "description": "7-day freeze policy, emergency-only fixes & pre-warm schedule.",
            "status": "Documented Policy",
            "evidence": "Notebook 05 Section 5F & reports/project_report.md",
        },
    ]

    return {
        "queue": state.last_queue_sim,
        "live_webhook_queue": {
            "queue_backend": "asyncio.PriorityQueue (in-process worker)",
            "pending_in_queue": state.webhook_queue.qsize() if state.webhook_queue else 0,
            "whatsapp_cloud_configured": _whatsapp_cloud_configured(),
            **state.webhook_metrics,
        },
        "containers": {
            "normal_day_required": 1,
            "festival_day_required_with_headroom": 9,
            "capacity_per_container_concurrent_turns": CONCURRENT_TURNS_PER_CONTAINER,
            "cold_start_seconds": 45,
            "autoscaler_simulation": state.last_autoscale_summary,
            "local_host_metrics": {
                "available": True,
                "note": "Local single-process FastAPI host metrics (not a multi-pod Kubernetes cluster)",
                "host_cpu_percent": host_cpu_pct,
                "host_memory_percent": vm.percent,
                "process_memory_mb": proc_mem_mb,
            },
        },
        "llm_gateway": {
            "normal_peak_rpm": 324,
            "festival_peak_rpm": 6480,
            "original_limit_rpm": CURRENT_API_LIMIT_RPM,
            "upgraded_limit_rpm": UPGRADED_API_LIMIT_RPM,
            "original_limit_sufficient_for_festival": False,
            "advance_notice_warning": (
                "Original 3,000 RPM limit is insufficient for the 6,480 RPM festival peak "
                "(216% load). Request the 9,000 RPM upgrade at least two weeks before the festival."
            ),
            "llm_health": llm_health,
        },
        "faq_cache_and_fallback": {
            "live_session": live_cache,
            "burst_simulation": state.last_queue_sim["cache_stats_during_burst"] if state.last_queue_sim else {},
            "faq_simulation_summary": state.last_queue_sim["faq_simulation_summary"] if state.last_queue_sim else {},
            "assumed_festival_share_pct": int(TOP_20_FAQ_SHARE * 100),
            "fallback_behavior": (
                "When the LLM rate limit is reached, supported Top-20 FAQs are answered directly "
                "from the pre-approved cache without calling the LLM."
            ),
        },
        "release_hygiene": release_hygiene,
    }


@app.post("/api/monitoring/run-simulation")
async def rerun_monitoring_simulation() -> Dict[str, Any]:
    """Re-run the real asyncio queue & autoscaling simulation on demand."""
    sim_result = await _run_queue_and_autoscale_simulation()
    return {"status": "completed", **sim_result}


@app.get("/api/architecture")
def get_architecture_data() -> Dict[str, Any]:
    """Return architecture summary, sizing table, cost breakdown, and state-store rationale."""
    cap_df = build_capacity_comparison_df()
    normal = cap_df.iloc[0].to_dict()
    festival = cap_df.iloc[1].to_dict()
    normal_raw_containers = normal["concurrent_turns"] / CONCURRENT_TURNS_PER_CONTAINER
    festival_raw_containers = festival["concurrent_turns"] / CONCURRENT_TURNS_PER_CONTAINER
    fest_uncached = calculate_daily_llm_cost(FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=0.0)
    fest_cached = calculate_daily_llm_cost(
        FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=TOP_20_FAQ_SHARE
    )
    fest_containers = calculate_container_cost(num_containers=9, days=7)

    return {
        "diagram_url": "/diagrams/deployment_architecture.png",
        "workflow_url": "/diagrams/agent_workflow.png",
        "fallback_url": "/diagrams/fallback_workflow.png",
        "pipeline_flow": [
            "WhatsApp User",
            "WhatsApp Webhook",
            "Message Queue",
            "Stateless Agent Containers",
            "RAG / FAQ Cache",
            "LLM Gateway",
            "External LLM API",
            "Response to WhatsApp",
        ],
        "external_state_rationale": [
            "Agent containers scale from 1 to 9+ instances during festival peaks and can restart at any time.",
            "If conversation history stays inside a single container's local memory, the next turn routed to another container loses context.",
            "Using an external shared Conversation-State Store (SQLite file store locally, or optional Redis) lets any stateless container read/write session history seamlessly.",
        ],
        "sizing_table": [
            {"metric": "Conversations / day", "normal": "30,000", "festival": "600,000"},
            {"metric": "Peak-hour conversations (12%)", "normal": f"{normal['peak_hour_conversations']:,}", "festival": f"{festival['peak_hour_conversations']:,}"},
            {"metric": "Peak-hour turns (x3)", "normal": f"{normal['total_peak_turns']:,}", "festival": f"{festival['total_peak_turns']:,}"},
            {"metric": "Turns / second", "normal": f"{int(normal['turns_per_second'])}", "festival": f"{int(festival['turns_per_second'])}"},
            {"metric": "Concurrent turns (x4s)", "normal": f"{int(normal['concurrent_turns'])}", "festival": f"{int(festival['concurrent_turns'])}"},
            {"metric": "Containers before headroom (/40)", "normal": f"{normal_raw_containers:.1f}", "festival": f"{festival_raw_containers:.1f}"},
            {"metric": "Containers with 50% headroom", "normal": f"{int(normal['containers_with_headroom'])}", "festival": f"{int(festival['containers_with_headroom'])}"},
            {"metric": "LLM requests / minute", "normal": f"{int(normal['llm_requests_per_minute']):,}", "festival": f"{int(festival['llm_requests_per_minute']):,}"},
        ],
        "cost_comparison": {
            "uncached": {
                "scope": "1 Festival Day",
                "total_turns": fest_uncached["total_turns"],
                "llm_requests": fest_uncached["uncached_requests"],
                "cost_per_request_inr": 0.30,
                "total_cost_inr": fest_uncached["uncached_cost_inr"],
            },
            "cached": {
                "scope": "1 Festival Day (55% FAQ Cache)",
                "llm_requests": fest_cached["effective_requests"],
                "total_cost_inr": fest_cached["effective_cost_inr"],
                "daily_savings_inr": fest_cached["daily_savings_inr"],
            },
            "containers": {
                "scope": "7-Day Festival Week (9 containers x ₹9/hr x 24h x 7d)",
                "total_cost_inr": fest_containers["total_period_container_cost_inr"],
            },
            "scope_disclaimer": (
                "LLM figures cover one festival day while container cost covers seven days at peak size. "
                "Other infrastructure costs (storage, network, monitoring) are excluded."
            ),
        },
    }


@app.get("/webhook", response_class=PlainTextResponse)
def verify_whatsapp_webhook(
    hub_mode: Optional[str] = Query(None, alias="hub.mode"),
    hub_verify_token: Optional[str] = Query(None, alias="hub.verify_token"),
    hub_challenge: Optional[str] = Query(None, alias="hub.challenge"),
) -> str:
    """Meta WhatsApp Cloud API webhook verification handshake."""
    expected_token = (os.getenv("WHATSAPP_VERIFY_TOKEN") or "").strip()
    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WHATSAPP_VERIFY_TOKEN is not configured in environment.",
        )
    if hub_mode == "subscribe" and hub_verify_token == expected_token and hub_challenge is not None:
        return hub_challenge
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Webhook verification failed.")


def _parse_webhook_body(raw_json: Dict[str, Any]) -> WebhookPayload:
    """Normalize either direct WebhookPayload or Meta WhatsApp Cloud API JSON envelope."""
    if "entry" in raw_json:
        try:
            msg = raw_json["entry"][0]["changes"][0]["value"]["messages"][0]
            body_text = msg.get("text", {}).get("body", "")
            return WebhookPayload(
                message_id=str(msg["id"]),
                user_id=str(msg["from"]),
                text=str(body_text),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid Meta WhatsApp webhook envelope: {type(exc).__name__}",
            ) from exc
    try:
        return WebhookPayload.model_validate(raw_json)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid webhook payload: {exc}",
        ) from exc


def _get_webhook_mode() -> str:
    """Return explicit webhook security mode ('production' or 'demo')."""
    raw_mode = (
        os.getenv("WHATSAPP_WEBHOOK_MODE") or os.getenv("APP_ENV") or "demo"
    ).strip().lower()
    if raw_mode in {"production", "prod"}:
        return "production"
    if raw_mode in {"demo", "development", "dev", "local", "test"}:
        return "demo"
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Unsupported WHATSAPP_WEBHOOK_MODE/APP_ENV value: {raw_mode}",
    )


def _verify_webhook_signature(
    raw_bytes: bytes,
    sig_header: Optional[str],
    webhook_mode: str,
) -> bool:
    """Verify HMAC SHA-256 webhook signatures cleanly in production and demo modes."""
    app_secret = (os.getenv("WHATSAPP_APP_SECRET") or "").strip()

    if webhook_mode == "production" and not app_secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WHATSAPP_APP_SECRET is required in production mode.",
        )

    if not app_secret:
        # Explicit local academic demo mode only when WHATSAPP_APP_SECRET is unset
        return False

    if not sig_header or not sig_header.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Hub-Signature-256 header.",
        )

    expected = "sha256=" + hmac.new(
        app_secret.encode("utf-8"), raw_bytes, hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig_header.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid X-Hub-Signature-256 signature.",
        )
    return True


@app.post("/webhook")
async def receive_whatsapp_webhook(request: Request) -> Dict[str, Any]:
    """Queue-backed WhatsApp webhook endpoint (asyncio.PriorityQueue + optional Cloud API delivery)."""
    raw_bytes = await request.body()
    webhook_mode = _get_webhook_mode()
    sig_verified = _verify_webhook_signature(
        raw_bytes=raw_bytes,
        sig_header=request.headers.get("X-Hub-Signature-256"),
        webhook_mode=webhook_mode,
    )

    try:
        raw_json = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Invalid JSON body.") from exc

    payload = _parse_webhook_body(raw_json)
    state.webhook_metrics["received"] += 1
    tracer = RequestTracer(trace_id=f"tr-{uuid.uuid4().hex[:12]}")

    if payload.message_id in state.seen_message_ids:
        state.webhook_metrics["deduplicated"] += 1
        return {
            "status": "duplicate_ignored",
            "webhook_mode": webhook_mode,
            "simulated_whatsapp_endpoint": not _whatsapp_cloud_configured(),
            "whatsapp_cloud_configured": _whatsapp_cloud_configured(),
            "signature_verified": sig_verified,
            "trace_id": tracer.trace_id,
            "message_id": payload.message_id,
        }

    state.seen_message_ids.add(payload.message_id)
    queue = await _ensure_webhook_worker()
    state.webhook_seq += 1
    priority = 1 if payload.is_emergency else 2
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    await queue.put((priority, state.webhook_seq, payload, tracer, fut))
    state.webhook_metrics["enqueued"] += 1

    worker_out = await asyncio.wait_for(fut, timeout=30.0)
    response = worker_out["response"]

    return {
        "status": "processed",
        "webhook_mode": webhook_mode,
        "queued_via": "asyncio.PriorityQueue",
        "queue_priority": "EMERGENCY (P1)" if priority == 1 else "NORMAL (P2)",
        "simulated_whatsapp_endpoint": not _whatsapp_cloud_configured(),
        "whatsapp_cloud_configured": _whatsapp_cloud_configured(),
        "outbound_delivery_status": worker_out["outbound_delivery_status"],
        "outbound_error": worker_out["outbound_error"],
        "signature_verified": sig_verified,
        "trace_id": tracer.trace_id,
        "message_id": payload.message_id,
        "user_id": payload.user_id,
        "prompt_version": _get_agent().prompt_registry.active.version,
        "intent": response.intent,
        "tool_used": response.tool_used,
        "cache_hit": response.cache_hit,
        "grounded": response.grounded,
        "used_external_llm": response.used_external_llm,
        "sources": response.sources,
        "answer": response.answer,
    }
