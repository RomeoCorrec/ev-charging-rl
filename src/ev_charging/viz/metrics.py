from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ev_charging.env.charging_env import ChargingEnv


@dataclass
class EpisodeMetrics:
    total_reward: float
    mean_deficit: float
    deficit_variance: float
    mean_utilization: float
    n_departed: int
    n_missed_arrivals: int


def run_episode(
    env: ChargingEnv,
    policy_fn: Callable[[ChargingEnv, np.ndarray], np.ndarray],
    seed: int,
    collect_trace: bool = False,
) -> tuple[EpisodeMetrics, list[dict]]:
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    all_deficits: list[float] = []
    utilizations: list[float] = []
    missed_arrivals = 0
    trace: list[dict] = []
    done = False

    while not done:
        if collect_trace:
            for i, vehicle in enumerate(env.simulator.assignments):
                if vehicle is not None:
                    trace.append(
                        {
                            "step": env.simulator.current_step,
                            "charge_point": i,
                            "vehicle_id": vehicle.id,
                            "soc": vehicle.soc_current,
                        }
                    )
        action = policy_fn(env, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        utilizations.append(info["utilization"])
        all_deficits.extend(info["deficits"])
        missed_arrivals += info["missed_arrivals"]
        done = terminated or truncated

    if collect_trace:
        for i, vehicle in enumerate(env.simulator.assignments):
            if vehicle is not None:
                trace.append(
                    {
                        "step": env.simulator.current_step,
                        "charge_point": i,
                        "vehicle_id": vehicle.id,
                        "soc": vehicle.soc_current,
                    }
                )

    deficits_arr = np.array(all_deficits)
    metrics = EpisodeMetrics(
        total_reward=total_reward,
        mean_deficit=float(deficits_arr.mean()) if all_deficits else 0.0,
        deficit_variance=float(deficits_arr.var()) if all_deficits else 0.0,
        mean_utilization=float(np.mean(utilizations)) if utilizations else 0.0,
        n_departed=len(all_deficits),
        n_missed_arrivals=missed_arrivals,
    )
    return metrics, trace
