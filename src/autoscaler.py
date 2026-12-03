"""Container autoscaling simulator comparing reactive vs pre-warmed strategies."""

from __future__ import annotations

import math
from typing import List

import pandas as pd

from src.traffic_simulator import (
    AVG_TURN_DURATION_SEC,
    COLD_START_SECONDS,
    CONCURRENT_TURNS_PER_CONTAINER,
    HEADROOM_FACTOR,
)


def simulate_autoscaling(
    traffic_df: pd.DataFrame,
    strategy: str = "reactive",
    min_containers: int = 1,
    max_containers: int = 15,
    prewarm_containers: int = 9,
    prewarm_start_min: float = 10.0,
    cold_start_sec: int = COLD_START_SECONDS,
    capacity_per_container: int = CONCURRENT_TURNS_PER_CONTAINER,
    headroom_factor: float = HEADROOM_FACTOR,
    scale_up_util_threshold: float = 0.67,
    scale_down_util_threshold: float = 0.35,
    scale_down_cooldown_sec: int = 180,
) -> pd.DataFrame:
    """Simulate container pool behavior with 45s cold-start delays and queue backlog.

    Args:
        traffic_df: Output from `generate_traffic_spike_timeline()`.
        strategy: 'reactive' or 'predictive_prewarm'.
        min_containers: Minimum baseline containers (1 on normal day).
        max_containers: Hard upper limit on pods/containers.
        prewarm_containers: Target container count pre-warmed before festival rush (9).
        prewarm_start_min: Minute mark when predictive pre-warming begins.
    """
    if len(traffic_df) < 2:
        raise ValueError("traffic_df must contain at least 2 time steps.")

    step_sec = int(traffic_df["time_sec"].iloc[1] - traffic_df["time_sec"].iloc[0])
    # Each container holds 40 concurrent turns * (1 / 4s) = 10 turns/sec throughput
    tps_per_container = capacity_per_container / AVG_TURN_DURATION_SEC

    active_containers = min_containers
    # List of remaining cold-start seconds for containers currently booting
    warming_timers: List[int] = []
    queue_depth = 0.0
    low_util_streak_sec = 0

    records = []
    for _, row in traffic_df.iterrows():
        t_sec = int(row["time_sec"])
        t_min = float(row["time_min"])
        incoming_tps = float(row["incoming_tps"])

        # 1. Advance warming containers
        still_warming: List[int] = []
        for rem in warming_timers:
            rem_next = rem - step_sec
            if rem_next <= 0:
                active_containers += 1
            else:
                still_warming.append(rem_next)
        warming_timers = still_warming

        # 2. Process incoming turns + backlog
        arrivals = incoming_tps * step_sec
        total_demand_turns = queue_depth + arrivals
        max_processable_turns = active_containers * tps_per_container * step_sec

        processed = min(total_demand_turns, max_processable_turns)
        queue_depth = max(0.0, total_demand_turns - processed)

        active_capacity_concurrent = active_containers * capacity_per_container
        current_concurrent_load = (processed / step_sec) * AVG_TURN_DURATION_SEC
        utilization_pct = (
            min(100.0, (current_concurrent_load / active_capacity_concurrent) * 100.0)
            if active_capacity_concurrent > 0
            else 100.0
        )

        # Estimated wait time caused by queued backlog
        est_queue_wait_sec = (
            queue_depth / max(1.0, active_containers * tps_per_container)
        )

        # 3. Scaling decision (Reactive vs Predictive Pre-Warming)
        total_in_flight = active_containers + len(warming_timers)
        desired = total_in_flight

        # Required containers with 50% headroom for current demand
        demand_containers = math.ceil(
            ((incoming_tps * AVG_TURN_DURATION_SEC) / capacity_per_container) * headroom_factor
        )
        queue_pressure_containers = math.ceil(queue_depth / capacity_per_container)

        if strategy == "predictive_prewarm":
            # Pre-warm festival capacity ahead of peak window (until cooldown starts at 65 min)
            if prewarm_start_min <= t_min < 65.0:
                target_floor = max(min_containers, prewarm_containers)
            else:
                target_floor = min_containers

            needed = max(target_floor, demand_containers + queue_pressure_containers)
            if needed > total_in_flight:
                desired = min(max_containers, needed)
                low_util_streak_sec = 0
            elif utilization_pct < scale_down_util_threshold * 100 and total_in_flight > target_floor:
                low_util_streak_sec += step_sec
                if low_util_streak_sec >= scale_down_cooldown_sec:
                    desired = max(target_floor, total_in_flight - 1)
                    low_util_streak_sec = 0
            else:
                low_util_streak_sec = 0
        else:
            # Purely reactive autoscaler: only reacts when utilization > threshold or queue > 0
            if (utilization_pct >= scale_up_util_threshold * 100) or queue_depth > 20:
                needed = max(total_in_flight + 1, demand_containers)
                desired = min(max_containers, needed)
                low_util_streak_sec = 0
            elif utilization_pct < scale_down_util_threshold * 100 and total_in_flight > min_containers:
                low_util_streak_sec += step_sec
                if low_util_streak_sec >= scale_down_cooldown_sec:
                    desired = max(min_containers, total_in_flight - 1)
                    low_util_streak_sec = 0
            else:
                low_util_streak_sec = 0

        # Apply scale-up (with 45s cold start) or immediate scale-down
        if desired > total_in_flight:
            to_launch = desired - total_in_flight
            for _ in range(to_launch):
                warming_timers.append(cold_start_sec)
        elif desired < total_in_flight:
            to_remove = total_in_flight - desired
            while to_remove > 0 and warming_timers:
                warming_timers.pop()
                to_remove -= 1
            if to_remove > 0:
                active_containers = max(min_containers, active_containers - to_remove)

        records.append(
            {
                "time_sec": t_sec,
                "time_min": t_min,
                "phase": row["phase"],
                "strategy": strategy,
                "incoming_tps": incoming_tps,
                "active_containers": active_containers,
                "warming_containers": len(warming_timers),
                "total_capacity_turns": active_capacity_concurrent,
                "queue_depth": round(queue_depth, 1),
                "utilization_pct": round(utilization_pct, 1),
                "est_queue_wait_sec": round(est_queue_wait_sec, 2),
            }
        )

    return pd.DataFrame(records)
