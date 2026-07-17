from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ev_charging.simulation.simulator import Simulator


class ChargingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        simulator: Simulator,
        fairness_weight: float = 0.5,
        efficiency_bonus_weight: float = 0.05,
    ):
        super().__init__()
        self.simulator = simulator
        self.fairness_weight = fairness_weight
        self.efficiency_bonus_weight = efficiency_bonus_weight
        n = simulator.station.n_charge_points
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(n,), dtype=np.float32)
        obs_dim = n * 4 + 2
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.simulator.reset(seed=seed)
        return self._build_obs(), {}

    def step(self, action: np.ndarray):
        max_kw = np.array([cp.max_power_kw for cp in self.simulator.station.charge_points])
        fraction = (np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0) + 1.0) / 2.0
        requested_kw = fraction * max_kw
        result = self.simulator.step(requested_kw)
        reward, info = self._compute_reward(result)
        obs = self._build_obs()
        return obs, reward, result.done, False, info

    def _build_obs(self) -> np.ndarray:
        sim = self.simulator
        n = sim.station.n_charge_points
        features = np.zeros((n, 4), dtype=np.float32)
        for i, vehicle in enumerate(sim.assignments):
            if vehicle is not None:
                time_remaining = max(0, vehicle.departure_step - sim.current_step)
                features[i] = [
                    vehicle.soc_current,
                    vehicle.soc_target,
                    min(1.0, time_remaining / sim.episode_steps),
                    1.0,
                ]
        hour_frac = sim.current_step / sim.episode_steps
        global_ctx = np.array([hour_frac, 1.0], dtype=np.float32)
        return np.concatenate([features.flatten(), global_ctx])

    def _compute_reward(self, result) -> tuple[float, dict]:
        deficits = [
            max(0.0, vehicle.soc_target - vehicle.soc_current)
            for vehicle in result.departed_vehicles
        ]
        deficit_penalty = float(sum(deficits))
        fairness_penalty = float(np.var(deficits)) if deficits else 0.0
        budget = self.simulator.station.total_power_budget_kw
        utilization = float(result.allocated_kw.sum() / budget) if budget > 0 else 0.0

        reward = (
            -deficit_penalty
            - self.fairness_weight * fairness_penalty
            + self.efficiency_bonus_weight * utilization
        )
        info = {
            "deficit_penalty": deficit_penalty,
            "fairness_penalty": fairness_penalty,
            "utilization": utilization,
            "deficits": deficits,
            "missed_arrivals": result.missed_arrivals,
            "allocated_kw": [float(v) for v in result.allocated_kw],
        }
        return reward, info
