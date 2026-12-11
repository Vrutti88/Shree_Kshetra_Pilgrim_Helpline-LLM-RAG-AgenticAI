"""Agentic AI Pilgrim Assistant with rule-based tool routing, FAQ cache, and SQLite/Redis state."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.faq_cache import FAQCache
from src.rag_engine import TempleRAGEngine
from src.release_hygiene import PromptRegistry
from src.traffic_simulator import LLM_REQUESTS_PER_TURN

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data" / ".runtime_state" / "conversation_state.sqlite3"


class ConversationStateStore:
    """Stores multi-turn pilgrim conversation state in Redis, local SQLite, or RAM fallback.

    Architecture Note:
    - Production multi-container deployments must use shared external Redis (`REDIS_URL`)
      so any container pod can continue any pilgrim's conversation.
    - When Redis is unavailable locally, this store persists turns to a local SQLite file
      (`sqlite_local`) so history survives single-process restarts on this host; local
      SQLite is NOT shared across independent containers.
    - Only if both Redis and SQLite fail does it degrade to an ephemeral `local_dict`.
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        max_turns: int = 20,
        sqlite_path: Optional[str | Path] = None,
    ) -> None:
        self.redis_url = redis_url or os.getenv("REDIS_URL")
        self.max_turns = max_turns
        self.redis_client = None
        self._memory: Dict[str, List[Dict[str, str]]] = {}
        self._lock = threading.Lock()
        self.sqlite_path = Path(
            sqlite_path or os.getenv("CONVERSATION_SQLITE_PATH") or DEFAULT_SQLITE_PATH
        )
        self.backend_mode = "local_dict"

        if self.redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(self.redis_url, decode_responses=True, socket_timeout=1)
                client.ping()
                self.redis_client = client
                self.backend_mode = "redis"
                return
            except Exception:
                self.redis_client = None

        # Local persistent SQLite fallback (single-node persistence only; not shared across pods)
        try:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self.sqlite_path, check_same_thread=False) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversation_turns (
                        user_id TEXT PRIMARY KEY,
                        history_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            self.backend_mode = "sqlite_local"
        except Exception as exc:
            logger.warning("SQLite conversation store unavailable (%s); using local_dict fallback.", type(exc).__name__)
            self.backend_mode = "local_dict"

    def get_history(self, user_id: str) -> List[Dict[str, str]]:
        if self.redis_client is not None:
            try:
                raw = self.redis_client.get(f"conv:{user_id}")
                if raw:
                    return json.loads(raw)
            except Exception:
                pass

        if self.backend_mode == "sqlite_local":
            try:
                with self._lock, sqlite3.connect(self.sqlite_path, check_same_thread=False) as conn:
                    row = conn.execute(
                        "SELECT history_json FROM conversation_turns WHERE user_id = ?",
                        (user_id,),
                    ).fetchone()
                    if row:
                        return json.loads(row[0])
            except Exception:
                pass

        return list(self._memory.get(user_id, []))

    def append_turn(self, user_id: str, role: str, content: str) -> None:
        history = self.get_history(user_id)
        history.append({"role": role, "content": content})
        history = history[-self.max_turns :]
        self._memory[user_id] = history

        if self.redis_client is not None:
            try:
                self.redis_client.set(f"conv:{user_id}", json.dumps(history))
                return
            except Exception:
                pass

        if self.backend_mode == "sqlite_local":
            try:
                now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                with self._lock, sqlite3.connect(self.sqlite_path, check_same_thread=False) as conn:
                    conn.execute(
                        """
                        INSERT INTO conversation_turns (user_id, history_json, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(user_id) DO UPDATE SET
                            history_json = excluded.history_json,
                            updated_at = excluded.updated_at
                        """,
                        (user_id, json.dumps(history), now_utc),
                    )
                    conn.commit()
            except Exception:
                pass

    def clear_history(self, user_id: str) -> None:
        """Delete stored conversation history for a user."""
        self._memory.pop(user_id, None)
        if self.redis_client is not None:
            try:
                self.redis_client.delete(f"conv:{user_id}")
            except Exception:
                pass
        if self.backend_mode == "sqlite_local":
            try:
                with self._lock, sqlite3.connect(self.sqlite_path, check_same_thread=False) as conn:
                    conn.execute("DELETE FROM conversation_turns WHERE user_id = ?", (user_id,))
                    conn.commit()
            except Exception:
                pass


@dataclass
class AgentResponse:
    """Structured response returned by the PilgrimAgent."""

    user_id: str
    query: str
    intent: str
    tool_used: str
    answer: str
    cache_hit: bool
    llm_calls_made: float
    sources: List[str]
    grounded: bool
    actual_llm_requests: int = 0
    used_external_llm: bool = False
    llm_status: Optional[str] = None
    llm_error: Optional[str] = None
    fallback_used: bool = False
    estimated_co3_requests_per_turn: float = LLM_REQUESTS_PER_TURN


class PilgrimAgent:
    """Tool-based Agentic AI assistant with rule-based intent detection and 5 tools."""

    def __init__(self, data_dir: str | Path, use_faq_cache: bool = True) -> None:
        self.data_dir = Path(data_dir)
        self.rag = TempleRAGEngine(self.data_dir)
        self.faq_cache = FAQCache(self.data_dir / "temple_faqs.csv") if use_faq_cache else None
        self.state_store = ConversationStateStore()
        self.prompt_registry = PromptRegistry()

        self.timings_df = pd.read_csv(self.data_dir / "darshan_timings.csv")
        self.routes_df = pd.read_csv(self.data_dir / "routes.csv")
        self.lost_found_tickets: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Explicit Agent Tools (Preserved 5 Tools)
    # ------------------------------------------------------------------
    def tool_search_temple_information(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
        client_override: Any = None,
    ) -> Dict[str, Any]:
        """Tool 1: Semantic RAG search over the local temple knowledge base."""
        return self.rag.generate_grounded_answer(
            query,
            top_k=3,
            conversation_history=history,
            system_prompt=self.prompt_registry.active.system_prompt,
            client_override=client_override,
        )

    def tool_check_darshan_timings(self, query: str) -> Dict[str, Any]:
        """Tool 2: Structured lookup of normal and festival darshan/aarti schedules."""
        q_lower = query.lower().strip()
        if "tomorrow" in q_lower:
            return {
                "answer": (
                    "Verified schedule data for a specific date like tomorrow is unavailable "
                    "(darshan_timings.csv only holds static Normal Day and Maha Utsav demo timings)."
                ),
                "grounded": False,
                "used_external_llm": False,
                "actual_llm_requests": 0,
                "sources": [],
            }

        generic_words = {
            "what", "when", "where", "how", "why", "which", "today", "todays", "temple",
            "shree", "kshetra", "darshan", "timing", "timings", "schedule", "hours", "hour",
            "open", "close", "normal", "festival", "daily", "general", "for", "and", "the", "are",
        }
        specific_tokens = [t for t in re.findall(r"[a-z]{3,}", q_lower) if t not in generic_words]
        if specific_tokens:
            expanded = set(specific_tokens)
            if "closure" in expanded or "closed" in expanded:
                expanded.update({"closed", "closing", "closure", "cleaning", "sanitization"})
            if "meal" in expanded or "meals" in expanded or "food" in expanded:
                expanded.update({"annakshetra", "annadan", "meal", "satvik"})

            matches = self.timings_df[
                self.timings_df.apply(
                    lambda r: any(
                        tok in f"{r['session_name']} {r['entry_gate']} {r['normal_day_status']} {r['festival_day_status']} {r['notes']}".lower()
                        for tok in expanded
                    ),
                    axis=1,
                )
            ]
            matched_tokens = {
                tok
                for tok in expanded
                if any(
                    tok in f"{r['session_name']} {r['entry_gate']} {r['normal_day_status']} {r['festival_day_status']} {r['notes']}".lower()
                    for _, r in matches.iterrows()
                )
            }
            unmatched = [
                t for t in specific_tokens
                if t not in matched_tokens and t not in {"closure", "closed", "close", "meal", "meals", "food"}
            ]
            if matches.empty or unmatched:
                return {
                    "answer": (
                        f"Verified schedule information for '{query.strip()}' is unavailable in "
                        "darshan_timings.csv."
                    ),
                    "grounded": False,
                    "used_external_llm": False,
                    "actual_llm_requests": 0,
                    "sources": [],
                }
        else:
            matches = self.timings_df

        lines = ["[DEMO DATA] Shree Kshetra Darshan & Aarti Schedule:"]
        for _, row in matches.head(5).iterrows():
            lines.append(
                f"- {row['session_name']} ({row['start_time']}–{row['end_time']}, {row['entry_gate']}): "
                f"Normal: {row['normal_day_status']} | Festival: {row['festival_day_status']}"
            )
        return {
            "answer": "\n".join(lines),
            "grounded": True,
            "used_external_llm": False,
            "actual_llm_requests": 0,
            "sources": ["darshan_timings.csv"],
        }

    def tool_search_routes(self, query: str) -> Dict[str, Any]:
        """Tool 3: Structured lookup of temple routes, parking shuttles, and road closures."""
        q_lower = query.lower().strip()
        generic_words = {
            "route", "routes", "reach", "from", "how", "where", "road", "roads", "directions",
            "temple", "shree", "kshetra", "get", "go", "to", "can", "the", "are", "what", "is",
            "status", "festival", "normal", "closed", "closure", "closures", "travel",
        }
        q_tokens = [t for t in re.findall(r"[a-z0-9\-]{3,}", q_lower) if t not in generic_words]
        corpus_haystack = " ".join(
            f"{r['origin']} {r['destination']} {r['transport_mode']} {r['road_closure_status']} {r['festival_advisory']}".lower()
            for _, r in self.routes_df.iterrows()
        )
        unmatched = [t for t in q_tokens if t not in corpus_haystack]
        if unmatched and any(
            u in {"airport", "metro", "pune", "mumbai", "delhi", "nagpur", "helicopter", "flight", "mall"}
            for u in unmatched
        ):
            return {
                "answer": (
                    f"No verified route for '{query.strip()}' was found in routes.csv "
                    f"(unsupported terms: {', '.join(unmatched)})."
                ),
                "grounded": False,
                "used_external_llm": False,
                "actual_llm_requests": 0,
                "sources": [],
            }

        scored = []
        for _, row in self.routes_df.iterrows():
            haystack = (
                f"{row['origin']} {row['destination']} {row['transport_mode']} "
                f"{row['road_closure_status']} {row['festival_advisory']}"
            ).lower()
            hits = sum(1 for tok in q_tokens if tok in haystack)
            scored.append((hits, row))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_rows = [r for h, r in scored if h > 0][:3]
        if not top_rows:
            if "closure" in q_lower or "closed" in q_lower or "reach" in q_lower:
                top_rows = [r for _, r in scored[:3]]
            else:
                return {
                    "answer": f"No verified route matching '{query.strip()}' was found in routes.csv.",
                    "grounded": False,
                    "used_external_llm": False,
                    "actual_llm_requests": 0,
                    "sources": [],
                }

        lines = ["[DEMO DATA] Routes, Parking Shuttles & Road Advisories:"]
        for row in top_rows:
            lines.append(
                f"- {row['route_id']}: {row['origin']} -> {row['destination']} ({row['distance_km']} km) | "
                f"Normal: {row['estimated_time_normal']}, Festival: {row['estimated_time_festival']} "
                f"[{row['transport_mode']}] | Road Status: {row['road_closure_status']} | "
                f"Advisory: {row['festival_advisory']}"
            )
        return {
            "answer": "\n".join(lines),
            "grounded": True,
            "used_external_llm": False,
            "actual_llm_requests": 0,
            "sources": ["routes.csv"],
        }

    def tool_register_lost_and_found(
        self,
        description: str,
        last_seen: str = "Not specified",
        reporter_contact: str = "Demo Pilgrim",
    ) -> Dict[str, Any]:
        """Tool 4: Register a simulated Lost & Found ticket in memory."""
        clean_desc = re.sub(r"\s+", " ", str(description or "").strip())[:240]
        if len(clean_desc) < 4:
            return {
                "answer": "Please describe the lost item or person and where it was last seen before I can create a ticket.",
                "grounded": False,
                "used_external_llm": False,
                "actual_llm_requests": 0,
                "sources": [],
            }

        ticket_id = f"LF-{str(uuid.uuid4())[:6].upper()}"
        record = {
            "ticket_id": ticket_id,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "description": clean_desc,
            "last_seen": last_seen,
            "reporter_contact": reporter_contact,
            "status": "REGISTERED_DEMO",
            "assigned_booth": "Gate 2 Central Lost & Found Desk",
        }
        self.lost_found_tickets.append(record)
        answer = (
            f"[DEMO SIMULATION] Lost & Found ticket registered!\n"
            f"- Ticket ID: {ticket_id}\n"
            f"- Details: {clean_desc}\n"
            f"- Last Seen: {last_seen}\n"
            f"- Assigned Booth: Gate 2 Central Lost & Found Desk (Demo Helpline: 1800-000-9108)\n"
            f"Note: For missing children or elderly pilgrims, alert the nearest Police Chowki immediately."
        )
        return {
            "answer": answer,
            "grounded": True,
            "used_external_llm": False,
            "actual_llm_requests": 0,
            "sources": ["simulated_lost_and_found_registry"],
            "ticket": record,
        }

    def tool_get_emergency_assistance(self, query: str) -> Dict[str, Any]:
        """Tool 5: Priority emergency response with medical/police locations and demo helplines."""
        answer = (
            "[PRIORITY EMERGENCY RESPONSE - FICTIONAL DEMO DATA]\n"
            "1. Medical Aid & Ambulances: Gate 1 Holding Pandal, Gate 3 South Ramp, and Yatri Niwas Courtyard.\n"
            "2. Police Chowki & Crowd Control: Adjacent to Gate 2 Central Reception Desk.\n"
            "3. Fire & Disaster Unit: Zone A East Ring Road.\n"
            "4. Demo Helpline Numbers (Fictional - Do Not Dial): Control Room 1800-000-9100 | "
            "Medical Bay 1800-000-9102 | National Emergency Reference: 112.\n"
            "If trapped in a crowd surge, stay calm, move sideways toward marked emergency exits, "
            "and alert the nearest volunteer in high-visibility vests."
        )
        return {
            "answer": answer,
            "grounded": True,
            "used_external_llm": False,
            "actual_llm_requests": 0,
            "sources": ["temple_information.txt (Section 8: Emergency Assistance & Safety)"],
        }

    # ------------------------------------------------------------------
    # Rule-Based Intent Detection & Tool Selection Loop
    # ------------------------------------------------------------------
    def detect_intent(self, query: str) -> str:
        """Classify pilgrim intent cleanly via deterministic rule matching."""
        if not self.rag._is_query_safe_and_in_scope(query):
            return "out_of_scope"
        q = query.lower()
        if any(
            w in q
            for w in [
                "emergency", "ambulance", "medical", "fainted", "faint", "injured",
                "police", "fire", "stampede", "urgent", "doctor", "breathing",
                "dizzy", "unconscious", "child is missing", "missing child", "dangerous",
            ]
        ):
            return "emergency_assistance"
        if any(w in q for w in ["lost", "missing", "found", "stolen", "misplaced", "register lost", "bag missing", "child missing"]):
            return "lost_and_found"
        if any(w in q for w in ["darshan", "aarti", "kakad", "shej", "abhishek", "timing", "timings", "open", "close", "schedule"]):
            return "darshan_timings"
        if any(w in q for w in ["route", "reach", "railway", "bus stand", "shuttle", "road closure", "closed", "diversion", "parking", "how to go", "directions"]):
            return "routes_and_parking"
        return "general_temple_info"

    def handle_message(
        self,
        user_id: str,
        query: str,
        bypass_cache: bool = False,
        client_override: Any = None,
    ) -> AgentResponse:
        """Process one pilgrim turn: state -> guardrails -> FAQ cache -> rule intent -> tool -> state."""
        history = self.state_store.get_history(user_id)
        intent = self.detect_intent(query)

        if intent == "out_of_scope":
            return AgentResponse(
                user_id=user_id,
                query=query,
                intent="out_of_scope",
                tool_used="domain_guardrail",
                answer=self.rag.UNAVAILABLE_MSG,
                cache_hit=False,
                llm_calls_made=0.0,
                sources=[],
                grounded=False,
                actual_llm_requests=0,
                used_external_llm=False,
                llm_status="blocked_out_of_scope",
                fallback_used=True,
            )

        # Emergency and active Lost & Found registration always bypass FAQ cache for action
        if self.faq_cache is not None and not bypass_cache and intent not in {"emergency_assistance", "lost_and_found"}:
            cache_res = self.faq_cache.lookup(query)
            if cache_res["hit"]:
                self.state_store.append_turn(user_id, "user", query)
                self.state_store.append_turn(user_id, "assistant", cache_res["answer"])
                return AgentResponse(
                    user_id=user_id,
                    query=query,
                    intent=intent,
                    tool_used=f"faq_cache ({cache_res['faq_id']})",
                    answer=cache_res["answer"],
                    cache_hit=True,
                    llm_calls_made=0.0,
                    sources=[f"temple_faqs.csv ({cache_res['faq_id']})"],
                    grounded=True,
                    actual_llm_requests=0,
                    used_external_llm=False,
                    llm_status="bypassed_by_cache",
                    fallback_used=False,
                )

        # Tool selection and execution (actual provider requests separated from 1.8 assumption)
        if intent == "emergency_assistance":
            tool_name = "get_emergency_assistance"
            result = self.tool_get_emergency_assistance(query)
        elif intent == "lost_and_found":
            q_low = query.lower().strip()
            if not q_low.startswith(("where", "how", "what", "when")) and any(
                w in q_low for w in ["register", "report", "my ", "lost my", "missing "]
            ):
                tool_name = "register_lost_and_found"
                result = self.tool_register_lost_and_found(
                    description=query,
                    last_seen="Reported via WhatsApp Helpline",
                    reporter_contact=user_id,
                )
            else:
                tool_name = "search_temple_information"
                result = self.tool_search_temple_information(query, history, client_override=client_override)
        elif intent == "darshan_timings":
            tool_name = "check_darshan_timings"
            result = self.tool_check_darshan_timings(query)
        elif intent == "routes_and_parking":
            tool_name = "search_routes"
            result = self.tool_search_routes(query)
        else:
            tool_name = "search_temple_information"
            result = self.tool_search_temple_information(query, history, client_override=client_override)

        actual_reqs = int(result.get("actual_llm_requests", 0))

        # Rate-limit fallback: check Top-20 FAQ cache before returning safe temporary-unavailable notice
        if result.get("llm_status") == "rate_limit_exceeded":
            if self.faq_cache is not None and intent not in {"emergency_assistance", "lost_and_found"}:
                rl_cache = self.faq_cache.lookup(query)
                if rl_cache["hit"]:
                    self.state_store.append_turn(user_id, "user", query)
                    self.state_store.append_turn(user_id, "assistant", rl_cache["answer"])
                    return AgentResponse(
                        user_id=user_id,
                        query=query,
                        intent=intent,
                        tool_used=f"faq_cache_fallback ({rl_cache['faq_id']})",
                        answer=rl_cache["answer"],
                        cache_hit=True,
                        llm_calls_made=float(actual_reqs),
                        sources=[f"temple_faqs.csv ({rl_cache['faq_id']})"],
                        grounded=True,
                        actual_llm_requests=actual_reqs,
                        used_external_llm=False,
                        llm_status="rate_limit_faq_fallback",
                        llm_error=result.get("llm_error"),
                        fallback_used=True,
                    )

        self.state_store.append_turn(user_id, "user", query)
        self.state_store.append_turn(user_id, "assistant", result["answer"])

        return AgentResponse(
            user_id=user_id,
            query=query,
            intent=intent,
            tool_used=tool_name,
            answer=result["answer"],
            cache_hit=False,
            llm_calls_made=float(actual_reqs),
            sources=result["sources"],
            grounded=bool(result["grounded"]),
            actual_llm_requests=actual_reqs,
            used_external_llm=bool(result.get("used_external_llm", False)),
            llm_status=result.get("llm_status") or self.rag.gateway.last_status["status"],
            llm_error=result.get("llm_error"),
            fallback_used=bool(result.get("fallback_used", False)),
        )
