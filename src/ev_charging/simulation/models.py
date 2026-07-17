from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChargePoint:
    id: int
    max_power_kw: float


@dataclass
class Station:
    charge_points: list[ChargePoint]
    total_power_budget_kw: float

    @property
    def n_charge_points(self) -> int:
        return len(self.charge_points)


@dataclass
class Vehicle:
    id: int
    arrival_step: int
    departure_step: int
    soc_initial: float
    soc_target: float
    battery_capacity_kwh: float
    soc_current: float = field(init=False)

    def __post_init__(self) -> None:
        self.soc_current = self.soc_initial
