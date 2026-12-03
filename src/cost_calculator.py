"""Financial and unit-cost calculations for LLM API usage and container hosting."""

from __future__ import annotations

from typing import Dict

import pandas as pd

from src.traffic_simulator import (
    AVG_TURNS_PER_CONVERSATION,
    CONTAINER_HOURLY_COST_INR,
    FESTIVAL_DAY_CONVERSATIONS,
    LLM_COST_PER_REQUEST_INR,
    LLM_REQUESTS_PER_TURN,
    NORMAL_DAY_CONVERSATIONS,
    TOP_20_FAQ_SHARE,
)


def calculate_daily_llm_cost(
    daily_conversations: int,
    turns_per_conversation: int = AVG_TURNS_PER_CONVERSATION,
    requests_per_turn: float = LLM_REQUESTS_PER_TURN,
    cost_per_request_inr: float = LLM_COST_PER_REQUEST_INR,
    faq_cache_hit_rate: float = 0.0,
) -> Dict[str, float]:
    """Compute daily turns, LLM requests, and cost in INR with optional FAQ caching."""
    total_turns = daily_conversations * turns_per_conversation
    uncached_requests = total_turns * requests_per_turn
    cache_miss_share = 1.0 - faq_cache_hit_rate
    effective_requests = uncached_requests * cache_miss_share
    avoided_requests = uncached_requests * faq_cache_hit_rate

    uncached_cost = uncached_requests * cost_per_request_inr
    effective_cost = effective_requests * cost_per_request_inr
    savings = uncached_cost - effective_cost

    return {
        "daily_conversations": daily_conversations,
        "total_turns": int(total_turns),
        "uncached_requests": int(round(uncached_requests)),
        "faq_cache_hit_rate": faq_cache_hit_rate,
        "effective_requests": int(round(effective_requests)),
        "avoided_requests": int(round(avoided_requests)),
        "uncached_cost_inr": round(uncached_cost, 2),
        "effective_cost_inr": round(effective_cost, 2),
        "daily_savings_inr": round(savings, 2),
    }


def calculate_container_cost(
    num_containers: int,
    hourly_cost_inr: float = CONTAINER_HOURLY_COST_INR,
    hours_per_day: int = 24,
    days: int = 7,
) -> Dict[str, float]:
    """Calculate container infrastructure cost for a given fleet size and duration."""
    daily_cost = num_containers * hourly_cost_inr * hours_per_day
    total_cost = daily_cost * days
    return {
        "num_containers": num_containers,
        "hourly_cost_per_container_inr": hourly_cost_inr,
        "hours_per_day": hours_per_day,
        "days": days,
        "daily_container_cost_inr": round(daily_cost, 2),
        "total_period_container_cost_inr": round(total_cost, 2),
    }


def build_cost_summary_table() -> pd.DataFrame:
    """Build a clear comparison table separating 1-day LLM costs and 7-day container costs."""
    fest_uncached = calculate_daily_llm_cost(
        FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=0.0
    )
    fest_cached = calculate_daily_llm_cost(
        FESTIVAL_DAY_CONVERSATIONS, faq_cache_hit_rate=TOP_20_FAQ_SHARE
    )
    normal_uncached = calculate_daily_llm_cost(
        NORMAL_DAY_CONVERSATIONS, faq_cache_hit_rate=0.0
    )
    normal_cached = calculate_daily_llm_cost(
        NORMAL_DAY_CONVERSATIONS, faq_cache_hit_rate=TOP_20_FAQ_SHARE
    )
    fest_containers_week = calculate_container_cost(num_containers=9, days=7)
    normal_container_day = calculate_container_cost(num_containers=1, days=1)

    rows = [
        {
            "Line Item": "Festival Day LLM Cost (Without Caching, 1 Day)",
            "Scope": "1 Festival Day",
            "Quantity": f"{fest_uncached['uncached_requests']:,} LLM requests",
            "Cost (INR)": fest_uncached["uncached_cost_inr"],
        },
        {
            "Line Item": "Festival Day LLM Cost (With 55% FAQ Cache, 1 Day)",
            "Scope": "1 Festival Day",
            "Quantity": f"{fest_cached['effective_requests']:,} LLM requests",
            "Cost (INR)": fest_cached["effective_cost_inr"],
        },
        {
            "Line Item": "Daily LLM Savings from 55% FAQ Cache (1 Day)",
            "Scope": "1 Festival Day",
            "Quantity": f"{fest_cached['avoided_requests']:,} requests avoided",
            "Cost (INR)": fest_cached["daily_savings_inr"],
        },
        {
            "Line Item": "Festival Week Container Cost (9 Containers, 7 Days)",
            "Scope": "7-Day Festival Week",
            "Quantity": "9 containers x 24 hrs x 7 days = 1,512 container-hrs",
            "Cost (INR)": fest_containers_week["total_period_container_cost_inr"],
        },
        {
            "Line Item": "Normal Day LLM Cost (Without Caching, 1 Day)",
            "Scope": "1 Normal Day",
            "Quantity": f"{normal_uncached['uncached_requests']:,} LLM requests",
            "Cost (INR)": normal_uncached["uncached_cost_inr"],
        },
        {
            "Line Item": "Normal Day LLM Cost (With 55% FAQ Cache, 1 Day)",
            "Scope": "1 Normal Day",
            "Quantity": f"{normal_cached['effective_requests']:,} LLM requests",
            "Cost (INR)": normal_cached["effective_cost_inr"],
        },
        {
            "Line Item": "Normal Day Container Cost (1 Container, 1 Day)",
            "Scope": "1 Normal Day",
            "Quantity": "1 container x 24 hrs = 24 container-hrs",
            "Cost (INR)": normal_container_day["daily_container_cost_inr"],
        },
    ]
    return pd.DataFrame(rows)
