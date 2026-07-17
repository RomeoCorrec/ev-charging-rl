from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ev_charging.env.charging_env import ChargingEnv


def build_playback_data(
    env: ChargingEnv,
    policy_fn: Callable[[ChargingEnv, np.ndarray], np.ndarray],
    seed: int,
) -> list[dict]:
    obs, _ = env.reset(seed=seed)
    sim = env.simulator
    n = sim.station.n_charge_points
    budget_kw = sim.station.total_power_budget_kw
    episode_steps = sim.episode_steps

    frames: list[dict] = []
    done = False

    while not done:
        step_index = sim.current_step
        # Snapshot references before stepping: Simulator.step() mutates each
        # Vehicle's soc_current in place *before* removing departed vehicles
        # from sim.assignments, so reading soc/soc_target off these captured
        # references after the step still gives the correct final SoC even
        # for a vehicle that departs on this exact step.
        pre_step_assignments = list(sim.assignments)

        action = policy_fn(env, obs)
        obs, _, terminated, truncated, info = env.step(action)

        allocated_kw = info["allocated_kw"]
        charge_points = []
        for i in range(n):
            vehicle = pre_step_assignments[i]
            if vehicle is not None:
                charge_points.append(
                    {
                        "vehicle_id": vehicle.id,
                        "soc": vehicle.soc_current,
                        "soc_target": vehicle.soc_target,
                        "power_kw": float(allocated_kw[i]),
                    }
                )
            else:
                charge_points.append(
                    {"vehicle_id": None, "soc": None, "soc_target": None, "power_kw": 0.0}
                )

        frames.append(
            {
                "step": step_index,
                "hour_fraction": step_index / episode_steps,
                "total_power_kw": float(sum(allocated_kw)),
                "budget_kw": budget_kw,
                "charge_points": charge_points,
            }
        )
        done = terminated or truncated

    return frames
