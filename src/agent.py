"""Agentic AI Pilgrim Assistant with tool routing, FAQ cache, and conversation state."""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.faq_cache import FAQCache
from src.rag_engine import TempleRAGEngine
from src.release_hygiene import PromptRegistry


class ConversationStateStore:
    """Stores multi-turn pilgrim conversation state externally in Redis (local dict fallback for offline demos)."""

    def __init__(self, redis_url: Optional[str] = None, max_turns: int = 20) -> None:
        self.redis_url = redis_url or os.getenv("REDIS_URL")
        self.max_turns = max_turns
        self.redis_client = None
        self._memory: Dict[str, List[Dict[str, str]]] = {}
        self.backend_mode = "local_dict"

        if self.redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(self.redis_url, decode_responses=True, socket_timeout=1)
                client.ping()
                self.redis_client = client
                self.backend_mode = "redis"
            except Exception:
                self.redis_client = None

    def get_history(self, user_id: str) -> List[Dict[str, str]]:
        if self.redis_client is not None:
            try:
                raw = self.redis_client.get(f"conv:{user_id}")
                if raw:
                    return json.loads(raw)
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
            except Exception:
                pass

    def clear_history(self, user_id: str) -> None:
        """Clear stored conversation history for a user session."""
        self._memory.pop(user_id, None)
        if self.redis_client is not None:
            try:
                self.redis_client.delete(f"conv:{user_id}")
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
    used_external_llm: bool = False
    llm_status: Optional[str] = None
    llm_error: Optional[str] = None
    rejection_reason: Optional[str] = None


class PilgrimAgent:
    """Intent-routing Agentic AI assistant for Shree Kshetra Pilgrim Helpline."""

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
    # Explicit Agent Tools
    # ------------------------------------------------------------------
    def tool_search_temple_information(
        self, query: str, history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """Tool 1: Semantic RAG search over the local temple knowledge base."""
        return self.rag.generate_grounded_answer(
            query,
            top_k=3,
            conversation_history=history,
            system_prompt=self.prompt_registry.active.system_prompt,
        )

    def tool_check_darshan_timings(self, query: str) -> Dict[str, Any]:
        """Tool 2: Structured lookup of normal and festival darshan/aarti schedules."""
        q_lower = query.lower()
        generic_timing_words = {
            "what", "when", "where", "how", "today", "temple", "shree", "kshetra",
            "status", "darshan", "timing", "timings", "schedule", "hours", "hour",
            "open", "close", "free", "book", "zone", "rides", "available", "info",
        }
        tokens = [t for t in re.findall(r"[a-z]{3,}", q_lower) if t not in generic_timing_words]
        # Expand "closure" to also match "closed" / "closing" / "sanitization" rows
        expanded_tokens = set(tokens)
        if "closure" in expanded_tokens or "closed" in expanded_tokens:
            expanded_tokens.update({"closed", "closing", "closure", "cleaning", "sanitization"})

        if expanded_tokens:
            matches = self.timings_df[
                self.timings_df.apply(
                    lambda r: any(
                        tok
                        in f"{r['session_name']} {r['entry_gate']} {r['normal_day_status']} {r['festival_day_status']} {r['notes']}".lower()
                        for tok in expanded_tokens
                    ),
                    axis=1,
                )
            ]
        else:
            matches = self.timings_df

        if matches.empty:
            matches = self.timings_df

        lines = ["[DEMO DATA] Shree Kshetra Darshan, Aarti & Sanctum Closure Schedule:"]
        for _, row in matches.head(5).iterrows():
            lines.append(
                f"- {row['session_name']} ({row['start_time']}–{row['end_time']}, {row['entry_gate']}): "
                f"Normal: {row['normal_day_status']} | Festival: {row['festival_day_status']}"
            )
        return {
            "answer": "\n".join(lines),
            "grounded": True,
            "used_external_llm": False,
            "sources": ["darshan_timings.csv"],
        }

    def tool_search_routes(self, query: str) -> Dict[str, Any]:
        """Tool 3: Structured lookup of temple routes, parking shuttles, and road closures."""
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower())) - {
            "route", "routes", "reach", "from", "how", "where", "road", "directions", "temple"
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
            # Return general arrival routes if query was broad (e.g. "road closures")
            top_rows = [r for _, r in scored[:3]]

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
            "sources": ["routes.csv"],
        }

    def tool_register_lost_and_found(
        self,
        description: str,
        last_seen: str = "Not specified",
        reporter_contact: str = "Demo Pilgrim",
    ) -> Dict[str, Any]:
        """Tool 4: Register a simulated Lost & Found ticket in memory."""
        ticket_id = f"LF-{str(uuid.uuid4())[:6].upper()}"
        record = {
            "ticket_id": ticket_id,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "description": description,
            "last_seen": last_seen,
            "reporter_contact": reporter_contact,
            "status": "REGISTERED_DEMO",
            "assigned_booth": "Gate 2 Central Lost & Found Desk",
        }
        self.lost_found_tickets.append(record)
        answer = (
            f"[DEMO SIMULATION] Lost & Found ticket registered!\n"
            f"- Ticket ID: {ticket_id}\n"
            f"- Details: {description}\n"
            f"- Last Seen: {last_seen}\n"
            f"- Assigned Booth: Gate 2 Central Lost & Found Desk (Demo Helpline: 1800-000-9108)\n"
            f"Note: For missing children or elderly pilgrims, alert the nearest Police Chowki immediately."
        )
        return {
            "answer": answer,
            "grounded": True,
            "used_external_llm": False,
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
            "sources": ["temple_information.txt (Section 7: Emergency Assistance)"],
        }

    # ------------------------------------------------------------------
    # Intent Detection & Agent Loop
    # ------------------------------------------------------------------
    def detect_intent(self, query: str) -> str:
        """Classify pilgrim intent to route to the appropriate tool or guardrail."""
        assessment = self.rag.assess_query(query)
        if not assessment["allowed"]:
            return "out_of_scope"

        q = query.lower()
        if any(w in q for w in ["emergency", "ambulance", "medical", "fainted", "injured", "police", "fire", "stampede", "urgent", "doctor"]):
            return "emergency_assistance"
        if any(w in q for w in ["lost", "missing", "found", "stolen", "misplaced", "register lost", "bag missing", "child missing"]):
            return "lost_and_found"
        # Check road/traffic closures before general darshan timings so road-closure queries hit routes
        if any(w in q for w in ["route", "reach", "railway", "bus stand", "shuttle", "road closure", "road", "diversion", "parking", "how to go", "directions"]):
            return "routes_and_parking"
        # Rules, permissions, or donation questions use RAG KB even if "darshan" appears in passing
        if any(w in q for w in ["allowed", "permitted", "prohibited", "donation", "bitcoin", "camera", "leather", "dress"]) and not any(w in q for w in ["timing", "timings", "schedule", "aarti", "closure"]):
            return "general_temple_info"
        if any(w in q for w in ["darshan", "aarti", "kakad", "shej", "abhishek", "timing", "timings", "closure", "open", "close", "schedule"]):
            return "darshan_timings"
        return "general_temple_info"

    def handle_message(
        self,
        user_id: str,
        query: str,
        bypass_cache: bool = False,
    ) -> AgentResponse:
        """Process one pilgrim turn: domain guardrail -> state -> FAQ cache -> tool -> state."""
        assessment = self.rag.assess_query(query)
        if not assessment["allowed"]:
            refusal = assessment["message"] or self.rag.UNAVAILABLE_MSG
            self.state_store.append_turn(user_id, "user", query)
            self.state_store.append_turn(user_id, "assistant", refusal)
            return AgentResponse(
                user_id=user_id,
                query=query,
                intent="out_of_scope",
                tool_used="domain_guardrail",
                answer=refusal,
                cache_hit=False,
                llm_calls_made=0.0,
                sources=[],
                grounded=False,
                used_external_llm=False,
                llm_status=self.rag.last_llm_status.get("status"),
                llm_error=None,
                rejection_reason=assessment["reason"],
            )

        history = self.state_store.get_history(user_id)
        intent = self.detect_intent(query)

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
                    used_external_llm=False,
                    llm_status="bypassed_by_cache",
                    llm_error=None,
                )

        # Tool selection and execution
        if intent == "emergency_assistance":
            tool_name = "get_emergency_assistance"
            result = self.tool_get_emergency_assistance(query)
            llm_calls = 0.0
        elif intent == "lost_and_found":
            q_lower = query.lower().strip()
            is_info_question = q_lower.startswith(("where", "how", "what", "when"))
            if (not is_info_question) and any(
                w in q_lower for w in ["register", "report", "my ", "lost my", "missing "]
            ):
                tool_name = "register_lost_and_found"
                result = self.tool_register_lost_and_found(
                    description=query,
                    last_seen="Reported via WhatsApp Helpline",
                    reporter_contact=user_id,
                )
                llm_calls = 1.0
            else:
                tool_name = "search_temple_information"
                result = self.tool_search_temple_information(query, history)
                llm_calls = 1.8 if result["grounded"] else 1.0
        elif intent == "darshan_timings":
            tool_name = "check_darshan_timings"
            result = self.tool_check_darshan_timings(query)
            llm_calls = 1.0
        elif intent == "routes_and_parking":
            tool_name = "search_routes"
            result = self.tool_search_routes(query)
            llm_calls = 1.0
        else:
            tool_name = "search_temple_information"
            result = self.tool_search_temple_information(query, history)
            llm_calls = 1.8 if result["grounded"] else 1.0

        self.state_store.append_turn(user_id, "user", query)
        self.state_store.append_turn(user_id, "assistant", result["answer"])

        return AgentResponse(
            user_id=user_id,
            query=query,
            intent=intent,
            tool_used=tool_name,
            answer=result["answer"],
            cache_hit=False,
            llm_calls_made=llm_calls,
            sources=result["sources"],
            grounded=result["grounded"],
            used_external_llm=bool(result.get("used_external_llm", False)),
            llm_status=result.get("llm_status"),
            llm_error=result.get("llm_error"),
            rejection_reason=result.get("rejection_reason"),
        )
