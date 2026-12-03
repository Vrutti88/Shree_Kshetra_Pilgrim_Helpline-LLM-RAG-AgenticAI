"""Traffic modeling and capacity calculation utilities for Shree Kshetra Pilgrim Helpline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

# Core system parameters from the project specification
NORMAL_DAY_CONVERSATIONS = 30_000
FESTIVAL_DAY_CONVERSATIONS = 600_000
PEAK_HOUR_SHARE = 0.12
AVG_TURNS_PER_CONVERSATION = 3
AVG_TURN_DURATION_SEC = 4.0
LLM_REQUESTS_PER_TURN = 1.8
CONCURRENT_TURNS_PER_CONTAINER = 40
HEADROOM_FACTOR = 1.5
COLD_START_SECONDS = 45
CONTAINER_HOURLY_COST_INR = 9.0
CURRENT_API_LIMIT_RPM = 3_000
UPGRADED_API_LIMIT_RPM = 9_000
LLM_COST_PER_REQUEST_INR = 0.30
TOP_20_FAQ_SHARE = 0.55


@dataclass(frozen=True)
class CapacityMetrics:
    """Structured container for peak-hour traffic and capacity metrics."""

    scenario: str
    daily_conversations: int
    peak_hour_conversations: int
    total_peak_turns: int
    turns_per_second: float
    concurrent_turns: float
    containers_without_headroom: int
    containers_with_headroom: int
    llm_requests_per_minute: float
    utilization_current_limit_pct: float
    utilization_upgraded_limit_pct: float
    fits_current_api_limit: bool
    fits_upgraded_api_limit: bool


def calculate_capacity_metrics(
    daily_conversations: int,
    scenario: str = "Custom",
    peak_hour_share: float = PEAK_HOUR_SHARE,
    avg_turns_per_conversation: int = AVG_TURNS_PER_CONVERSATION,
    avg_turn_duration_sec: float = AVG_TURN_DURATION_SEC,
    llm_requests_per_turn: float = LLM_REQUESTS_PER_TURN,
    concurrent_turns_per_container: int = CONCURRENT_TURNS_PER_CONTAINER,
    headroom_factor: float = HEADROOM_FACTOR,
    current_api_limit_rpm: int = CURRENT_API_LIMIT_RPM,
    upgraded_api_limit_rpm: int = UPGRADED_API_LIMIT_RPM,
) -> CapacityMetrics:
    """Calculate peak-hour load, container counts, and LLM request rates.

    Formulas follow Little's Law (concurrent_turns = turns_per_second * turn_duration)
    and apply upward integer rounding (ceiling) for container counts.
    """
    peak_conversations = int(round(daily_conversations * peak_hour_share))
    total_peak_turns = peak_conversations * avg_turns_per_conversation
    turns_per_second = total_peak_turns / 3600.0
    concurrent_turns = turns_per_second * avg_turn_duration_sec

    containers_no_headroom = math.ceil(concurrent_turns / concurrent_turns_per_container)
    containers_with_headroom = math.ceil(
        (concurrent_turns / concurrent_turns_per_container) * headroom_factor
    )

    llm_requests_per_minute = turns_per_second * llm_requests_per_turn * 60.0
    util_current = (llm_requests_per_minute / current_api_limit_rpm) * 100.0
    util_upgraded = (llm_requests_per_minute / upgraded_api_limit_rpm) * 100.0

    return CapacityMetrics(
        scenario=scenario,
        daily_conversations=daily_conversations,
        peak_hour_conversations=peak_conversations,
        total_peak_turns=total_peak_turns,
        turns_per_second=turns_per_second,
        concurrent_turns=concurrent_turns,
        containers_without_headroom=containers_no_headroom,
        containers_with_headroom=containers_with_headroom,
        llm_requests_per_minute=llm_requests_per_minute,
        utilization_current_limit_pct=util_current,
        utilization_upgraded_limit_pct=util_upgraded,
        fits_current_api_limit=llm_requests_per_minute <= current_api_limit_rpm,
        fits_upgraded_api_limit=llm_requests_per_minute <= upgraded_api_limit_rpm,
    )


def build_capacity_comparison_df() -> pd.DataFrame:
    """Return a comparison DataFrame for Normal Day vs Festival Day."""
    normal = calculate_capacity_metrics(NORMAL_DAY_CONVERSATIONS, scenario="Normal Day")
    festival = calculate_capacity_metrics(FESTIVAL_DAY_CONVERSATIONS, scenario="Festival Day")
    rows = [normal.__dict__, festival.__dict__]
    return pd.DataFrame(rows)


def generate_hourly_traffic_profile(
    daily_conversations: int,
    peak_hour_share: float = PEAK_HOUR_SHARE,
    peak_hour: int = 10,
) -> pd.DataFrame:
    """Generate a realistic 24-hour pilgrim arrival curve.

    Ensures the busiest hour equals `peak_hour_share` (12%) of daily conversations
    and the 24-hour sum equals `daily_conversations`.
    """
    hours = np.arange(24)
    # Bimodal temple traffic weights (morning darshan peak + evening aarti peak)
    raw_weights = (
        0.95 * np.exp(-0.5 * ((hours - peak_hour) / 2.6) ** 2)
        + 0.72 * np.exp(-0.5 * ((hours - 18) / 2.4) ** 2)
        + 0.08
    )
    # Set peak hour explicitly to 12% and normalize remaining 23 hours to 88%
    other_mask = hours != peak_hour
    weights = np.zeros(24, dtype=float)
    weights[peak_hour] = peak_hour_share
    weights[other_mask] = (raw_weights[other_mask] / raw_weights[other_mask].sum()) * (
        1.0 - peak_hour_share
    )

    conversations = np.round(weights * daily_conversations).astype(int)
    # Fix rounding delta on a non-peak hour so sum matches daily_conversations exactly
    diff = daily_conversations - int(conversations.sum())
    conversations[(peak_hour + 3) % 24] += diff

    turns = conversations * AVG_TURNS_PER_CONVERSATION
    tps = turns / 3600.0
    concurrent_turns = tps * AVG_TURN_DURATION_SEC
    llm_rpm = tps * LLM_REQUESTS_PER_TURN * 60.0

    return pd.DataFrame(
        {
            "hour": hours,
            "hour_label": [f"{h:02d}:00" for h in hours],
            "conversations": conversations,
            "share_pct": (conversations / daily_conversations) * 100.0,
            "turns": turns,
            "turns_per_second": tps,
            "concurrent_turns": concurrent_turns,
            "llm_requests_per_min": llm_rpm,
        }
    )


def generate_traffic_spike_timeline(
    total_minutes: int = 90,
    step_seconds: int = 15,
    base_tps: float = 3.0,
    festival_tps: float = 60.0,
    spike_tps: float = 82.0,
) -> pd.DataFrame:
    """Generate a high-resolution timeline containing normal, festival, and spike phases.

    Phases (for 90 minutes):
    - 0-15 min: Normal baseline (~3 TPS)
    - 15-35 min: Rapid festival surge to 60 TPS
    - 35-50 min: Sudden viral/crowd-advisory spike up to 82 TPS
    - 50-70 min: Sustained festival peak (~60 TPS)
    - 70-90 min: Evening cool-down back toward 12 TPS
    """
    steps = int((total_minutes * 60) / step_seconds)
    rows = []
    for i in range(steps):
        t_sec = i * step_seconds
        t_min = t_sec / 60.0
        if t_min < 15:
            tps = base_tps
            phase = "Normal Baseline"
        elif t_min < 20:
            # Steep 5-minute ramp from 3 TPS to 60 TPS
            frac = (t_min - 15.0) / 5.0
            tps = base_tps + frac * (festival_tps - base_tps)
            phase = "Festival Surge Ramp"
        elif t_min < 35:
            tps = festival_tps
            phase = "Festival Steady Peak"
        elif t_min < 45:
            # Sudden spike to 82 TPS
            frac = math.sin(((t_min - 35.0) / 10.0) * math.pi)
            tps = festival_tps + frac * (spike_tps - festival_tps)
            phase = "Sudden Traffic Spike"
        elif t_min < 65:
            tps = festival_tps
            phase = "Festival Steady Peak"
        else:
            frac = (t_min - 65.0) / max(1.0, total_minutes - 65.0)
            tps = festival_tps - frac * (festival_tps - 10.0)
            phase = "Post-Peak Cooldown"

        rows.append(
            {
                "step": i,
                "time_sec": t_sec,
                "time_min": round(t_min, 2),
                "phase": phase,
                "incoming_tps": round(tps, 2),
                "concurrent_demand": round(tps * AVG_TURN_DURATION_SEC, 2),
            }
        )
    return pd.DataFrame(rows)


def summary_dict() -> Dict[str, float]:
    """Return key constants as a dictionary for reporting."""
    return {
        "normal_day_conversations": NORMAL_DAY_CONVERSATIONS,
        "festival_day_conversations": FESTIVAL_DAY_CONVERSATIONS,
        "peak_hour_share": PEAK_HOUR_SHARE,
        "avg_turns_per_conversation": AVG_TURNS_PER_CONVERSATION,
        "avg_turn_duration_sec": AVG_TURN_DURATION_SEC,
        "llm_requests_per_turn": LLM_REQUESTS_PER_TURN,
        "concurrent_turns_per_container": CONCURRENT_TURNS_PER_CONTAINER,
        "headroom_factor": HEADROOM_FACTOR,
        "cold_start_seconds": COLD_START_SECONDS,
        "current_api_limit_rpm": CURRENT_API_LIMIT_RPM,
        "upgraded_api_limit_rpm": UPGRADED_API_LIMIT_RPM,
    }
