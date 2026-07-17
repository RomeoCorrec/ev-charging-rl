from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.models import Vehicle


def _priority_policy(
    env: ChargingEnv, key_fn: Callable[[Vehicle], float]
) -> np.ndarray:
    sim = env.simulator
    max_kw = np.array([cp.max_power_kw for cp in sim.station.charge_points])
    occupied_indices = [i for i, v in enumerate(sim.assignments) if v is not None]
    order = sorted(occupied_indices, key=lambda i: key_fn(sim.assignments[i]))

    remaining_budget = sim.station.total_power_budget_kw
    requested_kw = np.zeros(len(max_kw))
    for i in order:
        take = min(max_kw[i], remaining_budget)
        requested_kw[i] = take
        remaining_budget -= take

    fraction = np.divide(
        requested_kw, max_kw, out=np.zeros_like(requested_kw), where=max_kw > 0
    )
    return fraction * 2.0 - 1.0


def fcfs_policy(env: ChargingEnv, obs: np.ndarray | None) -> np.ndarray:
    return _priority_policy(env, key_fn=lambda v: v.arrival_step)


def edf_policy(env: ChargingEnv, obs: np.ndarray | None) -> np.ndarray:
    return _priority_policy(env, key_fn=lambda v: v.departure_step)


def equal_share_policy(env: ChargingEnv, obs: np.ndarray | None) -> np.ndarray:
    sim = env.simulator
    max_kw = np.array([cp.max_power_kw for cp in sim.station.charge_points])
    occupied_indices = [i for i, v in enumerate(sim.assignments) if v is not None]

    requested_kw = np.zeros(len(max_kw))
    if occupied_indices:
        share = sim.station.total_power_budget_kw / len(occupied_indices)
        for i in occupied_indices:
            requested_kw[i] = min(share, max_kw[i])

    fraction = np.divide(
        requested_kw, max_kw, out=np.zeros_like(requested_kw), where=max_kw > 0
    )
    return fraction * 2.0 - 1.0
