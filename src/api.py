"""FastAPI service exposing health probes, queue-backed WhatsApp webhook, and static HTML/CSS/JS UI.

Note:
- `/webhook` simulates WhatsApp ingestion locally and enqueues incoming messages into a
  single-process `asyncio.PriorityQueue` drained by async worker tasks (not RabbitMQ/Kafka).
- `PilgrimAgent` uses optional Gemini via `LLMGateway` with deterministic local KB fallback,
  Top-20 `FAQCache`, and Redis / local SQLite / dict conversation state.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.agent import PilgrimAgent
from src.queue_manager import WebhookMessage
from src.release_hygiene import RequestTracer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"

load_dotenv(PROJECT_ROOT / ".env")


class WebhookPayload(BaseModel):
    """Validated incoming simulated WhatsApp webhook payload."""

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


class ClearHistoryPayload(BaseModel):
    """Optional payload to reset a user's stored session history."""

    user_id: str = Field(..., min_length=1, max_length=64)


class ServiceState:
    """Holds initialized agent resources, deduplication set, and async queue worker state."""

    def __init__(self) -> None:
        self.agent: Optional[PilgrimAgent] = None
        self.seen_message_ids: Set[str] = set()
        self.started_at: float = time.time()

        # Local single-process asyncio.PriorityQueue (models queue ingestion without external broker)
        self.queue: Optional[asyncio.PriorityQueue] = None
        self.worker_tasks: List[asyncio.Task] = []
        self.queue_seq: int = 0
        self.dead_letter_queue: List[Dict[str, Any]] = []
        self.queue_metrics: Dict[str, int] = {
            "enqueued": 0,
            "deduplicated": 0,
            "processed": 0,
            "retried": 0,
            "failed_dlq": 0,
            "emergency_prioritized": 0,
        }


state = ServiceState()


def _get_agent() -> PilgrimAgent:
    if state.agent is None:
        state.agent = PilgrimAgent(DATA_DIR, use_faq_cache=True)
    return state.agent


async def _queue_worker(worker_id: int) -> None:
    """Async worker draining webhook items in priority order without blocking the event loop."""
    assert state.queue is not None
    max_retries = 2
    while True:
        priority, _seq, msg, tracer, fut = await state.queue.get()
        try:
            agent = _get_agent()
            last_exc: Optional[Exception] = None
            response = None

            for attempt in range(max_retries + 1):
                try:
                    response = await asyncio.to_thread(
                        lambda: tracer.trace_stage(
                            "agent_pipeline",
                            lambda: agent.handle_message(
                                user_id=msg.user_id,
                                query=msg.text,
                                bypass_cache=msg.bypass_cache,
                            ),
                            metadata={"worker_id": worker_id, "priority": priority, "attempt": attempt + 1},
                        )
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < max_retries:
                        state.queue_metrics["retried"] += 1
                        await asyncio.sleep(0.05 * (2**attempt))

            if response is None:
                state.queue_metrics["failed_dlq"] += 1
                state.dead_letter_queue.append(
                    {
                        "message_id": msg.message_id,
                        "user_id": msg.user_id,
                        "text": msg.text,
                        "error": type(last_exc).__name__ if last_exc else "UnknownError",
                    }
                )
                if not fut.done():
                    fut.set_exception(last_exc or RuntimeError("Queue worker processing failed"))
            else:
                state.queue_metrics["processed"] += 1
                if not fut.done():
                    fut.set_result({"response": response, "worker_id": worker_id, "priority": priority})
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)
        finally:
            state.queue.task_done()


async def _ensure_queue_workers() -> asyncio.PriorityQueue:
    """Start or rebind the async queue and workers inside the running event loop."""
    loop = asyncio.get_running_loop()
    needs_init = (
        state.queue is None
        or getattr(state.queue, "_loop", loop) is not loop
        or not state.worker_tasks
        or all(t.done() for t in state.worker_tasks)
    )
    if needs_init:
        await _shutdown_queue_workers()
        state.queue = asyncio.PriorityQueue()
        state.worker_tasks = [asyncio.create_task(_queue_worker(i + 1)) for i in range(2)]
    return state.queue


async def _shutdown_queue_workers() -> None:
    """Gracefully cancel queue worker tasks on application shutdown."""
    for task in state.worker_tasks:
        if not task.done():
            task.cancel()
    if state.worker_tasks:
        await asyncio.gather(*state.worker_tasks, return_exceptions=True)
    state.worker_tasks = []


@asynccontextmanager
async def lifespan(_: FastAPI):
    _get_agent()
    await _ensure_queue_workers()
    try:
        yield
    finally:
        await _shutdown_queue_workers()


app = FastAPI(
    title="Shree Kshetra Pilgrim Helpline API (Simulated Webhook)",
    version="1.1.0",
    description=(
        "FastAPI service exposing health probes, local asyncio.PriorityQueue WhatsApp "
        "webhook ingestion backed by RAG + Top-20 FAQ Cache + LLMGateway + 5 Agent Tools, "
        "and a lightweight HTML/CSS/JS demo frontend."
    ),
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the simple HTML/CSS/JS WhatsApp-style demo interface."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
def health_liveness() -> Dict[str, Any]:
    """Liveness probe: confirms the HTTP server process is alive and responsive."""
    active_workers = sum(1 for t in state.worker_tasks if not t.done())
    return {
        "status": "alive",
        "service": "shree-kshetra-pilgrim-helpline",
        "uptime_seconds": round(time.time() - state.started_at, 2),
        "queue_workers_active": active_workers,
    }


@app.get("/ready")
def readiness_check() -> Dict[str, Any]:
    """Readiness probe: checks KB availability, FAQ cache, LLMGateway status, and state backend."""
    agent = _get_agent()
    kb_count = agent.rag.collection.count()
    require_external_redis = os.getenv("REQUIRE_EXTERNAL_REDIS", "false").lower() == "true"
    redis_configured = bool(os.getenv("REDIS_URL"))
    redis_connected = agent.state_store.backend_mode == "redis"

    dependencies = {
        "vector_kb_chunks": kb_count,
        "faq_cache_entries": len(agent.faq_cache.faq_df) if agent.faq_cache else 0,
        "conversation_state_backend": agent.state_store.backend_mode,
        "redis_configured": redis_configured,
        "redis_connected": redis_connected,
        "active_prompt_version": agent.prompt_registry.active.version,
        "llm_gateway": agent.rag.gateway.check_health(probe=False),
        "queue_backend": "local_asyncio_priority_queue",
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


@app.get("/api/status")
def service_status() -> Dict[str, Any]:
    """Expose runtime queue, FAQ cache, and LLMGateway stats without leaking secrets."""
    agent = _get_agent()
    return {
        "simulated_whatsapp_endpoint": True,
        "queue_backend": "local_asyncio_priority_queue",
        "queue_depth": state.queue.qsize() if state.queue is not None else 0,
        "queue_metrics": dict(state.queue_metrics),
        "dead_letter_queue_count": len(state.dead_letter_queue),
        "conversation_state_backend": agent.state_store.backend_mode,
        "faq_cache_stats": agent.faq_cache.get_stats() if agent.faq_cache else None,
        "llm_gateway_stats": agent.rag.gateway.get_stats(),
    }


@app.post("/api/clear")
def clear_user_history(payload: ClearHistoryPayload) -> Dict[str, Any]:
    """Clear stored conversation turns for a given user_id."""
    agent = _get_agent()
    agent.state_store.clear_history(payload.user_id)
    return {"status": "cleared", "user_id": payload.user_id}


@app.post("/webhook")
async def receive_whatsapp_webhook(payload: WebhookPayload) -> Dict[str, Any]:
    """Simulated WhatsApp webhook submitting messages to the async PriorityQueue worker pool."""
    agent = _get_agent()
    tracer = RequestTracer(trace_id=f"tr-{uuid.uuid4().hex[:12]}")

    if payload.message_id in state.seen_message_ids:
        state.queue_metrics["deduplicated"] += 1
        return {
            "status": "duplicate_ignored",
            "simulated_whatsapp_endpoint": True,
            "queue_backend": "local_asyncio_priority_queue",
            "trace_id": tracer.trace_id,
            "message_id": payload.message_id,
        }

    state.seen_message_ids.add(payload.message_id)
    queue = await _ensure_queue_workers()

    # Reuse WebhookMessage contract with local bypass_cache flag carried cleanly
    q_msg = WebhookMessage(
        message_id=payload.message_id,
        user_id=payload.user_id,
        text=payload.text,
        is_emergency=payload.is_emergency,
        idempotency_key=payload.message_id,
    )
    setattr(q_msg, "bypass_cache", payload.bypass_cache)

    priority = 1 if payload.is_emergency else 2
    if priority == 1:
        state.queue_metrics["emergency_prioritized"] += 1

    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()
    state.queue_seq += 1
    state.queue_metrics["enqueued"] += 1
    await queue.put((priority, state.queue_seq, q_msg, tracer, fut))

    try:
        outcome = await asyncio.wait_for(fut, timeout=25.0)
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Queued webhook request timed out.") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Queued agent processing failed ({type(exc).__name__}).",
        ) from exc

    response = outcome["response"]
    total_ms = round(sum(s.duration_ms for s in tracer.spans), 2)

    return {
        "status": "processed",
        "simulated_whatsapp_endpoint": True,
        "queue_backend": "local_asyncio_priority_queue",
        "queue_priority": outcome["priority"],
        "queue_worker_id": outcome["worker_id"],
        "trace_id": tracer.trace_id,
        "processing_ms": total_ms,
        "message_id": payload.message_id,
        "user_id": payload.user_id,
        "prompt_version": agent.prompt_registry.active.version,
        "intent": response.intent,
        "tool_used": response.tool_used,
        "cache_hit": response.cache_hit,
        "grounded": response.grounded,
        "sources": response.sources,
        "answer": response.answer,
        "used_external_llm": response.used_external_llm,
        "actual_llm_requests": response.actual_llm_requests,
        "estimated_co3_requests_per_turn": response.estimated_co3_requests_per_turn,
        "llm_status": response.llm_status,
        "fallback_used": response.fallback_used,
        "state_backend": agent.state_store.backend_mode,
    }
