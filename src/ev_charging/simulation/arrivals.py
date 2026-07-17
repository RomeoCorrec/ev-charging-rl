from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ev_charging.simulation.models import Vehicle


@dataclass
class ArrivalConfig:
    arrival_rate_per_step: float = 0.6
    soc_initial_range: tuple[float, float] = (0.1, 0.5)
    soc_target_range: tuple[float, float] = (0.7, 1.0)
    stay_steps_range: tuple[int, int] = (4, 40)
    battery_capacity_kwh: float = 60.0


class ArrivalProcess:
    def __init__(self, config: ArrivalConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        self._next_id = 0

    def sample_arrivals(self, current_step: int, episode_steps: int) -> list[Vehicle]:
        n_arrivals = self.rng.poisson(self.config.arrival_rate_per_step)
        vehicles = []
        for _ in range(n_arrivals):
            soc_initial = float(self.rng.uniform(*self.config.soc_initial_range))
            soc_target = float(self.rng.uniform(*self.config.soc_target_range))
            soc_target = max(soc_target, soc_initial + 0.05)
            soc_target = min(soc_target, 1.0)
            stay_steps = int(
                self.rng.integers(
                    self.config.stay_steps_range[0], self.config.stay_steps_range[1] + 1
                )
            )
            departure_step = min(current_step + max(stay_steps, 1), episode_steps)
            vehicles.append(
                Vehicle(
                    id=self._next_id,
                    arrival_step=current_step,
                    departure_step=departure_step,
                    soc_initial=soc_initial,
                    soc_target=soc_target,
                    battery_capacity_kwh=self.config.battery_capacity_kwh,
                )
            )
            self._next_id += 1
        return vehicles
