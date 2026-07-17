from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ev_charging.simulation.allocation import allocate_power
from ev_charging.simulation.arrivals import ArrivalConfig, ArrivalProcess
from ev_charging.simulation.models import Station, Vehicle


@dataclass
class StepResult:
    allocated_kw: np.ndarray
    departed_vehicles: list[Vehicle]
    done: bool
    missed_arrivals: int


class Simulator:
    def __init__(
        self,
        station: Station,
        arrival_config: ArrivalConfig,
        episode_steps: int = 96,
        dt_hours: float = 0.25,
        seed: int | None = None,
    ):
        self.station = station
        self.arrival_config = arrival_config
        self.episode_steps = episode_steps
        self.dt_hours = dt_hours
        self.rng = np.random.default_rng(seed)
        self.arrival_process = ArrivalProcess(arrival_config, self.rng)
        self.assignments: list[Vehicle | None] = [None] * station.n_charge_points
        self.current_step = 0

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.arrival_process = ArrivalProcess(self.arrival_config, self.rng)
        self.current_step = 0
        self.assignments = [None] * self.station.n_charge_points
        self._assign_new_vehicles(
            self.arrival_process.sample_arrivals(self.current_step, self.episode_steps)
        )

    def step(self, requested_kw: np.ndarray) -> StepResult:
        max_kw = np.array([cp.max_power_kw for cp in self.station.charge_points])
        occupied_mask = np.array([v is not None for v in self.assignments])
        requested = np.where(occupied_mask, requested_kw, 0.0)
        allocated = allocate_power(requested, max_kw, self.station.total_power_budget_kw)

        for i, vehicle in enumerate(self.assignments):
            if vehicle is not None:
                delta_soc = allocated[i] * self.dt_hours / vehicle.battery_capacity_kwh
                vehicle.soc_current = min(1.0, vehicle.soc_current + delta_soc)

        self.current_step += 1
        departed: list[Vehicle] = []
        for i, vehicle in enumerate(self.assignments):
            if vehicle is not None and vehicle.departure_step <= self.current_step:
                departed.append(vehicle)
                self.assignments[i] = None

        done = self.current_step >= self.episode_steps
        missed_arrivals = 0
        if done:
            for i, vehicle in enumerate(self.assignments):
                if vehicle is not None:
                    departed.append(vehicle)
                    self.assignments[i] = None
        else:
            new_vehicles = self.arrival_process.sample_arrivals(
                self.current_step, self.episode_steps
            )
            missed_arrivals = self._assign_new_vehicles(new_vehicles)

        return StepResult(
            allocated_kw=allocated,
            departed_vehicles=departed,
            done=done,
            missed_arrivals=missed_arrivals,
        )

    def _assign_new_vehicles(self, vehicles: list[Vehicle]) -> int:
        missed = 0
        for vehicle in vehicles:
            free_slot = next(
                (i for i, v in enumerate(self.assignments) if v is None), None
            )
            if free_slot is None:
                missed += 1
            else:
                self.assignments[free_slot] = vehicle
        return missed
