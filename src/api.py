"""FastAPI webhook and health-probe service for Shree Kshetra Pilgrim Helpline.

Note: The `/webhook` endpoint simulates WhatsApp Business Cloud API ingestion
for container readiness and integration testing without live Meta credentials.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional, Set

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from src.agent import PilgrimAgent
from src.release_hygiene import RequestTracer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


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


class ServiceState:
    """Holds initialized stateless agent resources and lightweight deduplication set."""

    def __init__(self) -> None:
        self.agent: Optional[PilgrimAgent] = None
        self.seen_message_ids: Set[str] = set()
        self.started_at: float = time.time()


state = ServiceState()


def _get_agent() -> PilgrimAgent:
    if state.agent is None:
        state.agent = PilgrimAgent(DATA_DIR, use_faq_cache=True)
    return state.agent


@asynccontextmanager
async def lifespan(_: FastAPI):
    _get_agent()
    yield


app = FastAPI(
    title="Shree Kshetra Pilgrim Helpline API (Simulated Webhook)",
    version="1.0.0",
    description=(
        "Containerized FastAPI service exposing liveness/readiness probes and a "
        "simulated WhatsApp webhook backed by RAG, Top-20 FAQ Cache, and Agentic AI."
    ),
    lifespan=lifespan,
)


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
    """Readiness probe: checks KB availability and external Redis state dependency."""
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


@app.post("/webhook")
def receive_whatsapp_webhook(payload: WebhookPayload) -> Dict[str, Any]:
    """Simulated WhatsApp webhook endpoint forwarding messages to PilgrimAgent."""
    agent = _get_agent()
    tracer = RequestTracer(trace_id=f"tr-{uuid.uuid4().hex[:12]}")

    if payload.message_id in state.seen_message_ids:
        return {
            "status": "duplicate_ignored",
            "simulated_whatsapp_endpoint": True,
            "trace_id": tracer.trace_id,
            "message_id": payload.message_id,
        }

    state.seen_message_ids.add(payload.message_id)

    response = tracer.trace_stage(
        "agent_pipeline",
        lambda: agent.handle_message(
            user_id=payload.user_id,
            query=payload.text,
            bypass_cache=payload.bypass_cache,
        ),
        metadata={"intent_hint": "emergency" if payload.is_emergency else "standard"},
    )

    return {
        "status": "processed",
        "simulated_whatsapp_endpoint": True,
        "trace_id": tracer.trace_id,
        "message_id": payload.message_id,
        "user_id": payload.user_id,
        "prompt_version": agent.prompt_registry.active.version,
        "intent": response.intent,
        "tool_used": response.tool_used,
        "cache_hit": response.cache_hit,
        "grounded": response.grounded,
        "sources": response.sources,
        "answer": response.answer,
    }
