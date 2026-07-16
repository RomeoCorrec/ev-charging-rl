# EV Charging Station Simulation + RL Agent — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a simulation of an EV charging station with limited total power, wrap it in
a Gymnasium environment, implement FCFS/equal-share/EDF baselines, train a PPO agent, and
visualize the comparison via matplotlib + a Streamlit dashboard.

**Architecture:** 4 independent layers, each testable on its own: (1) `simulation/` — pure
Python physics core with zero RL dependencies; (2) `env/` — thin Gymnasium wrapper around
the simulation; (3) `baselines/` — heuristic policies consuming the same env interface as
the RL agent; (4) `agent/` + `viz/` — PPO training (stable-baselines3) and visualization
(matplotlib notebook script + Streamlit dashboard).

**Tech Stack:** Python 3.11+, uv, gymnasium, stable-baselines3 (PPO), numpy, matplotlib,
streamlit, pytest, ruff.

## Global Constraints

- Simulation code (`src/ev_charging/simulation/`) MUST NOT import `gymnasium` or
  `stable_baselines3` — verified by the test suite importing only `simulation` modules in
  isolation.
- Time step: 15 minutes (`dt_hours = 0.25`). Episode length: 96 steps (1 day).
- Station: default config is 15 charge points, 22 kW max per charge point, 100 kW total
  station budget (overridable via constructor args, not hardcoded elsewhere).
- Baselines (FCFS, equal share, EDF) and the RL agent all interact with the environment
  through the identical `policy_fn(env, obs) -> action` contract, so comparisons are
  apples-to-apples.
- Reward: `-Σ(deficit) - λ·variance(deficit) + β·utilization`, computed entirely inside
  `env/charging_env.py` (not duplicated in baselines or metrics code).
- Lint with `ruff`, dependencies managed with `uv`, tests with `pytest`.

---

### Task 0: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/ev_charging/__init__.py`
- Create: `src/ev_charging/simulation/__init__.py`
- Create: `src/ev_charging/env/__init__.py`
- Create: `src/ev_charging/baselines/__init__.py`
- Create: `src/ev_charging/agent/__init__.py`
- Create: `src/ev_charging/viz/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/simulation/__init__.py`
- Create: `tests/env/__init__.py`
- Create: `tests/baselines/__init__.py`

**Interfaces:**
- Produces: installable package `ev_charging` importable from `src/` via editable install;
  `pytest` discovers tests under `tests/`.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "ev-charging-rl"
version = "0.1.0"
description = "Simulation de station de recharge VE + agent RL"
requires-python = ">=3.11"
dependencies = [
    "gymnasium>=0.29",
    "stable-baselines3>=2.3",
    "numpy>=1.26",
    "matplotlib>=3.8",
    "streamlit>=1.35",
]

[dependency-groups]
dev = [
    "pytest>=8.0",
    "ruff>=0.5",
]

[tool.ruff]
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/ev_charging"]
```

- [ ] **Step 2: Create `.gitignore`**

```
__pycache__/
*.pyc
.venv/
.pytest_cache/
.ruff_cache/
*.egg-info/
ppo_ev_charging.zip
```

- [ ] **Step 3: Create empty `__init__.py` files**

Create each of these as empty files:
`src/ev_charging/__init__.py`, `src/ev_charging/simulation/__init__.py`,
`src/ev_charging/env/__init__.py`, `src/ev_charging/baselines/__init__.py`,
`src/ev_charging/agent/__init__.py`, `src/ev_charging/viz/__init__.py`,
`tests/__init__.py`, `tests/simulation/__init__.py`, `tests/env/__init__.py`,
`tests/baselines/__init__.py`.

- [ ] **Step 4: Install dependencies and verify the environment**

Run: `uv sync`
Expected: creates `.venv/` and `uv.lock`, no errors.

Run: `uv run pytest --collect-only`
Expected: "no tests ran" (collection succeeds, 0 items) — confirms pytest can discover the
(currently empty) `tests/` tree.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore src tests uv.lock
git commit -m "chore: scaffold ev_charging package and test tree"
```

---

### Task 1: Core data model + `allocate_power`

**Files:**
- Create: `src/ev_charging/simulation/models.py`
- Create: `src/ev_charging/simulation/allocation.py`
- Test: `tests/simulation/test_models.py`
- Test: `tests/simulation/test_allocation.py`

**Interfaces:**
- Produces:
  - `ChargePoint(id: int, max_power_kw: float)` — dataclass.
  - `Station(charge_points: list[ChargePoint], total_power_budget_kw: float)` — dataclass
    with `n_charge_points` property.
  - `Vehicle(id: int, arrival_step: int, departure_step: int, soc_initial: float,
    soc_target: float, battery_capacity_kwh: float)` — dataclass; `soc_current` is set to
    `soc_initial` in `__post_init__` and is mutated in place by the simulator.
  - `allocate_power(requested_kw: np.ndarray, charge_point_max_kw: np.ndarray,
    total_budget_kw: float) -> np.ndarray` — pure function.

- [ ] **Step 1: Write failing tests for the data model**

```python
# tests/simulation/test_models.py
from ev_charging.simulation.models import ChargePoint, Station, Vehicle


def test_station_n_charge_points():
    station = Station(
        charge_points=[ChargePoint(id=0, max_power_kw=22.0), ChargePoint(id=1, max_power_kw=22.0)],
        total_power_budget_kw=30.0,
    )
    assert station.n_charge_points == 2


def test_vehicle_soc_current_initializes_to_soc_initial():
    vehicle = Vehicle(
        id=0,
        arrival_step=0,
        departure_step=10,
        soc_initial=0.2,
        soc_target=0.8,
        battery_capacity_kwh=60.0,
    )
    assert vehicle.soc_current == 0.2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/simulation/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.simulation.models'`

- [ ] **Step 3: Implement the data model**

```python
# src/ev_charging/simulation/models.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/simulation/test_models.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Write failing tests for `allocate_power`**

```python
# tests/simulation/test_allocation.py
import numpy as np

from ev_charging.simulation.allocation import allocate_power


def test_allocation_respects_per_charge_point_max():
    requested = np.array([50.0, 10.0])
    max_kw = np.array([22.0, 22.0])
    allocated = allocate_power(requested, max_kw, total_budget_kw=100.0)
    assert np.all(allocated <= max_kw)


def test_allocation_respects_total_budget():
    requested = np.array([22.0, 22.0, 22.0])
    max_kw = np.array([22.0, 22.0, 22.0])
    allocated = allocate_power(requested, max_kw, total_budget_kw=30.0)
    assert allocated.sum() <= 30.0 + 1e-9


def test_allocation_scales_down_proportionally_when_over_budget():
    requested = np.array([20.0, 10.0])
    max_kw = np.array([22.0, 22.0])
    allocated = allocate_power(requested, max_kw, total_budget_kw=15.0)
    # requested ratio is 2:1, allocation should preserve that ratio
    assert np.isclose(allocated[0] / allocated[1], 2.0)
    assert np.isclose(allocated.sum(), 15.0)


def test_allocation_passes_through_when_under_budget():
    requested = np.array([5.0, 5.0])
    max_kw = np.array([22.0, 22.0])
    allocated = allocate_power(requested, max_kw, total_budget_kw=100.0)
    assert np.allclose(allocated, requested)


def test_allocation_never_negative():
    requested = np.array([-5.0, 10.0])
    max_kw = np.array([22.0, 22.0])
    allocated = allocate_power(requested, max_kw, total_budget_kw=100.0)
    assert np.all(allocated >= 0.0)
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `uv run pytest tests/simulation/test_allocation.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.simulation.allocation'`

- [ ] **Step 7: Implement `allocate_power`**

```python
# src/ev_charging/simulation/allocation.py
from __future__ import annotations

import numpy as np


def allocate_power(
    requested_kw: np.ndarray,
    charge_point_max_kw: np.ndarray,
    total_budget_kw: float,
) -> np.ndarray:
    """Project requested power onto per-charge-point and station-wide constraints.

    Caps each request at its charge point's max, then scales the whole vector down
    proportionally if the sum still exceeds the station's total power budget.
    """
    capped = np.clip(requested_kw, 0.0, charge_point_max_kw)
    total = capped.sum()
    if total <= total_budget_kw or total <= 0.0:
        return capped
    return capped * (total_budget_kw / total)
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `uv run pytest tests/simulation/test_allocation.py -v`
Expected: PASS (5 passed)

- [ ] **Step 9: Lint and commit**

Run: `uv run ruff check src/ev_charging/simulation/`
Expected: no errors.

```bash
git add src/ev_charging/simulation/models.py src/ev_charging/simulation/allocation.py \
        tests/simulation/test_models.py tests/simulation/test_allocation.py
git commit -m "feat: add core station/vehicle models and allocate_power"
```

---

### Task 2: Arrival process

**Files:**
- Create: `src/ev_charging/simulation/arrivals.py`
- Test: `tests/simulation/test_arrivals.py`

**Interfaces:**
- Consumes: `Vehicle` from `src/ev_charging/simulation/models.py`.
- Produces:
  - `ArrivalConfig(arrival_rate_per_step: float = 0.6, soc_initial_range: tuple[float, float]
    = (0.1, 0.5), soc_target_range: tuple[float, float] = (0.7, 1.0),
    stay_steps_range: tuple[int, int] = (4, 40), battery_capacity_kwh: float = 60.0)` —
    dataclass.
  - `ArrivalProcess(config: ArrivalConfig, rng: np.random.Generator)` with method
    `sample_arrivals(current_step: int, episode_steps: int) -> list[Vehicle]`.

- [ ] **Step 1: Write failing tests**

```python
# tests/simulation/test_arrivals.py
import numpy as np

from ev_charging.simulation.arrivals import ArrivalConfig, ArrivalProcess


def test_sampled_vehicles_have_valid_soc_and_departure():
    rng = np.random.default_rng(42)
    process = ArrivalProcess(ArrivalConfig(arrival_rate_per_step=5.0), rng)
    vehicles = process.sample_arrivals(current_step=10, episode_steps=96)
    assert len(vehicles) > 0
    for v in vehicles:
        assert 0.0 <= v.soc_initial <= 1.0
        assert v.soc_target > v.soc_initial
        assert v.soc_target <= 1.0
        assert v.arrival_step == 10
        assert v.departure_step > v.arrival_step
        assert v.departure_step <= 96


def test_vehicle_ids_increment_across_calls():
    rng = np.random.default_rng(0)
    process = ArrivalProcess(ArrivalConfig(arrival_rate_per_step=3.0), rng)
    first_batch = process.sample_arrivals(current_step=0, episode_steps=96)
    second_batch = process.sample_arrivals(current_step=1, episode_steps=96)
    all_ids = [v.id for v in first_batch] + [v.id for v in second_batch]
    assert all_ids == sorted(set(all_ids))


def test_departure_step_capped_at_episode_end():
    rng = np.random.default_rng(1)
    process = ArrivalProcess(
        ArrivalConfig(arrival_rate_per_step=5.0, stay_steps_range=(50, 60)), rng
    )
    vehicles = process.sample_arrivals(current_step=90, episode_steps=96)
    for v in vehicles:
        assert v.departure_step <= 96
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/simulation/test_arrivals.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.simulation.arrivals'`

- [ ] **Step 3: Implement the arrival process**

```python
# src/ev_charging/simulation/arrivals.py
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
            departure_step = min(current_step + stay_steps, episode_steps)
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/simulation/test_arrivals.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Lint and commit**

Run: `uv run ruff check src/ev_charging/simulation/arrivals.py`
Expected: no errors.

```bash
git add src/ev_charging/simulation/arrivals.py tests/simulation/test_arrivals.py
git commit -m "feat: add Poisson arrival process for EVs"
```

---

### Task 3: Simulator core loop

**Files:**
- Create: `src/ev_charging/simulation/simulator.py`
- Test: `tests/simulation/test_simulator.py`

**Interfaces:**
- Consumes: `Station`, `Vehicle` (models.py); `ArrivalConfig`, `ArrivalProcess`
  (arrivals.py); `allocate_power` (allocation.py).
- Produces:
  - `StepResult(allocated_kw: np.ndarray, departed_vehicles: list[Vehicle], done: bool,
    missed_arrivals: int)` — dataclass.
  - `Simulator(station: Station, arrival_config: ArrivalConfig, episode_steps: int = 96,
    dt_hours: float = 0.25, seed: int | None = None)` with:
    - `reset(seed: int | None = None) -> None`
    - `step(requested_kw: np.ndarray) -> StepResult`
    - public attributes read by `env/`: `assignments: list[Vehicle | None]`,
      `current_step: int`, `station: Station`, `episode_steps: int`.

- [ ] **Step 1: Write failing tests**

```python
# tests/simulation/test_simulator.py
import numpy as np

from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station
from ev_charging.simulation.simulator import Simulator


def make_simulator(seed=0, arrival_rate=0.0, n_charge_points=3, max_kw=22.0, budget_kw=30.0):
    station = Station(
        charge_points=[ChargePoint(id=i, max_power_kw=max_kw) for i in range(n_charge_points)],
        total_power_budget_kw=budget_kw,
    )
    config = ArrivalConfig(arrival_rate_per_step=arrival_rate)
    return Simulator(station=station, arrival_config=config, episode_steps=96, seed=seed)


def test_reset_with_no_arrivals_leaves_all_slots_empty():
    sim = make_simulator(arrival_rate=0.0)
    sim.reset(seed=0)
    assert all(v is None for v in sim.assignments)
    assert sim.current_step == 0


def test_step_charges_occupied_vehicle_and_advances_step():
    sim = make_simulator(arrival_rate=0.0)
    sim.reset(seed=0)
    sim.assignments[0] = _make_test_vehicle()
    result = sim.step(requested_kw=np.array([22.0, 0.0, 0.0]))
    assert sim.current_step == 1
    assert result.allocated_kw[0] > 0.0
    assert sim.assignments[0].soc_current > 0.2


def test_soc_never_exceeds_one():
    sim = make_simulator(arrival_rate=0.0)
    sim.reset(seed=0)
    vehicle = _make_test_vehicle(soc_initial=0.98, departure_step=90)
    sim.assignments[0] = vehicle
    for _ in range(5):
        sim.step(requested_kw=np.array([22.0, 0.0, 0.0]))
    assert vehicle.soc_current <= 1.0


def test_vehicle_departs_and_frees_slot():
    sim = make_simulator(arrival_rate=0.0)
    sim.reset(seed=0)
    vehicle = _make_test_vehicle(departure_step=1)
    sim.assignments[0] = vehicle
    result = sim.step(requested_kw=np.array([0.0, 0.0, 0.0]))
    assert sim.assignments[0] is None
    assert vehicle in result.departed_vehicles


def test_unoccupied_charge_points_get_zero_power_regardless_of_request():
    sim = make_simulator(arrival_rate=0.0)
    sim.reset(seed=0)
    result = sim.step(requested_kw=np.array([22.0, 22.0, 22.0]))
    assert np.allclose(result.allocated_kw, 0.0)


def test_new_arrivals_fill_free_slots_and_excess_is_missed():
    sim = make_simulator(arrival_rate=50.0, n_charge_points=2)
    sim.reset(seed=0)
    occupied = sum(1 for v in sim.assignments if v is not None)
    assert occupied == 2
    result = sim.step(requested_kw=np.array([0.0, 0.0]))
    assert result.missed_arrivals >= 0


def test_episode_ends_after_episode_steps_and_force_departs_remaining():
    sim = make_simulator(arrival_rate=0.0, n_charge_points=1)
    sim.reset(seed=0)
    vehicle = _make_test_vehicle(departure_step=96)
    sim.assignments[0] = vehicle
    result = None
    for _ in range(96):
        result = sim.step(requested_kw=np.array([0.0]))
    assert result.done
    assert vehicle in result.departed_vehicles
    assert sim.assignments[0] is None


def _make_test_vehicle(soc_initial=0.2, soc_target=0.8, departure_step=50):
    from ev_charging.simulation.models import Vehicle

    return Vehicle(
        id=999,
        arrival_step=0,
        departure_step=departure_step,
        soc_initial=soc_initial,
        soc_target=soc_target,
        battery_capacity_kwh=60.0,
    )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/simulation/test_simulator.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.simulation.simulator'`

- [ ] **Step 3: Implement the simulator**

```python
# src/ev_charging/simulation/simulator.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/simulation/test_simulator.py -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Run the full simulation test suite to confirm no RL dependency leaked in**

Run: `uv run python -c "import ast, pathlib; [print(f) for f in pathlib.Path('src/ev_charging/simulation').glob('*.py') if 'gymnasium' in f.read_text() or 'stable_baselines3' in f.read_text()]"`
Expected: no output (no file references those modules).

- [ ] **Step 6: Lint and commit**

Run: `uv run ruff check src/ev_charging/simulation/simulator.py`
Expected: no errors.

```bash
git add src/ev_charging/simulation/simulator.py tests/simulation/test_simulator.py
git commit -m "feat: add Simulator core loop (charging, departures, arrivals)"
```

---

### Task 4: Gymnasium environment

**Files:**
- Create: `src/ev_charging/env/charging_env.py`
- Test: `tests/env/test_charging_env.py`

**Interfaces:**
- Consumes: `Simulator`, `StepResult` (simulation/simulator.py).
- Produces:
  - `ChargingEnv(simulator: Simulator, fairness_weight: float = 0.5,
    efficiency_bonus_weight: float = 0.05)` — a `gymnasium.Env` subclass with:
    - `action_space: spaces.Box` shape `(n_charge_points,)`, range `[0, 1]`.
    - `observation_space: spaces.Box` shape `(n_charge_points * 4 + 2,)`, range `[0, 1]`.
    - `reset(*, seed=None, options=None) -> tuple[np.ndarray, dict]`
    - `step(action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]` where `info`
      contains `deficit_penalty: float`, `fairness_penalty: float`, `utilization: float`,
      `deficits: list[float]`, `missed_arrivals: int`.

- [ ] **Step 1: Write failing tests**

```python
# tests/env/test_charging_env.py
import numpy as np
from gymnasium.utils.env_checker import check_env

from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station
from ev_charging.simulation.simulator import Simulator


def make_env(arrival_rate=0.6, n_charge_points=5, max_kw=22.0, budget_kw=50.0):
    station = Station(
        charge_points=[ChargePoint(id=i, max_power_kw=max_kw) for i in range(n_charge_points)],
        total_power_budget_kw=budget_kw,
    )
    simulator = Simulator(
        station=station,
        arrival_config=ArrivalConfig(arrival_rate_per_step=arrival_rate),
        episode_steps=96,
    )
    return ChargingEnv(simulator=simulator)


def test_env_passes_gymnasium_check_env():
    env = make_env()
    check_env(env, skip_render_check=True)


def test_reset_returns_obs_within_bounds():
    env = make_env()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)


def test_step_returns_expected_types():
    env = make_env()
    env.reset(seed=0)
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "deficit_penalty" in info
    assert "fairness_penalty" in info
    assert "utilization" in info
    assert "deficits" in info
    assert "missed_arrivals" in info


def test_episode_terminates_after_96_steps():
    env = make_env()
    env.reset(seed=0)
    terminated = False
    steps = 0
    while not terminated:
        _, _, terminated, _, _ = env.step(env.action_space.sample())
        steps += 1
        assert steps <= 96
    assert steps == 96


def test_full_power_action_never_exceeds_budget():
    env = make_env(n_charge_points=5, max_kw=22.0, budget_kw=50.0)
    env.reset(seed=1)
    action = np.ones(5, dtype=np.float32)
    _, _, _, _, info = env.step(action)
    # utilization is allocated/budget, so it can never exceed 1.0 (within float tolerance)
    assert info["utilization"] <= 1.0 + 1e-6
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/env/test_charging_env.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.env.charging_env'`

- [ ] **Step 3: Implement the environment**

```python
# src/ev_charging/env/charging_env.py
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
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(n,), dtype=np.float32)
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
        requested_kw = np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0) * max_kw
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
        }
        return reward, info
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/env/test_charging_env.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Lint and commit**

Run: `uv run ruff check src/ev_charging/env/charging_env.py`
Expected: no errors.

```bash
git add src/ev_charging/env/charging_env.py tests/env/test_charging_env.py
git commit -m "feat: add Gymnasium ChargingEnv wrapper with reward shaping"
```

---

### Task 5: Baseline policies (FCFS, equal share, EDF)

**Files:**
- Create: `src/ev_charging/baselines/policies.py`
- Test: `tests/baselines/test_policies.py`

**Interfaces:**
- Consumes: `ChargingEnv` (env/charging_env.py) — reads `env.simulator.assignments` and
  `env.simulator.station` directly (baselines are hand-coded heuristics, not learned
  policies, so they may use richer state than the flattened observation vector).
- Produces: three functions with the identical signature `policy_fn(env: ChargingEnv, obs:
  np.ndarray) -> np.ndarray` (the `obs` argument is accepted for interface uniformity with
  the RL agent but unused by these heuristics):
  - `fcfs_policy(env, obs) -> np.ndarray`
  - `equal_share_policy(env, obs) -> np.ndarray`
  - `edf_policy(env, obs) -> np.ndarray`

- [ ] **Step 1: Write failing tests**

```python
# tests/baselines/test_policies.py
import numpy as np

from ev_charging.baselines.policies import edf_policy, equal_share_policy, fcfs_policy
from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station, Vehicle
from ev_charging.simulation.simulator import Simulator


def make_env_with_vehicles(vehicles_by_slot, max_kw=22.0, budget_kw=30.0):
    n = len(vehicles_by_slot)
    station = Station(
        charge_points=[ChargePoint(id=i, max_power_kw=max_kw) for i in range(n)],
        total_power_budget_kw=budget_kw,
    )
    simulator = Simulator(
        station=station, arrival_config=ArrivalConfig(arrival_rate_per_step=0.0)
    )
    simulator.reset(seed=0)
    simulator.assignments = list(vehicles_by_slot)
    env = ChargingEnv(simulator=simulator)
    return env


def _vehicle(id, arrival_step=0, departure_step=50, soc_initial=0.2, soc_target=0.8):
    return Vehicle(
        id=id,
        arrival_step=arrival_step,
        departure_step=departure_step,
        soc_initial=soc_initial,
        soc_target=soc_target,
        battery_capacity_kwh=60.0,
    )


def test_fcfs_prioritizes_earliest_arrival_when_budget_is_tight():
    env = make_env_with_vehicles(
        [_vehicle(0, arrival_step=5), _vehicle(1, arrival_step=1)], max_kw=22.0, budget_kw=22.0
    )
    action = fcfs_policy(env, obs=None)
    # only the earliest-arrived vehicle (slot 1) should get power
    assert action[1] > 0.0
    assert action[0] == 0.0


def test_edf_prioritizes_earliest_departure_when_budget_is_tight():
    env = make_env_with_vehicles(
        [_vehicle(0, departure_step=80), _vehicle(1, departure_step=10)],
        max_kw=22.0,
        budget_kw=22.0,
    )
    action = edf_policy(env, obs=None)
    assert action[1] > 0.0
    assert action[0] == 0.0


def test_equal_share_splits_budget_evenly():
    env = make_env_with_vehicles([_vehicle(0), _vehicle(1)], max_kw=22.0, budget_kw=20.0)
    action = equal_share_policy(env, obs=None)
    max_kw = np.array([22.0, 22.0])
    allocated = action * max_kw
    assert np.isclose(allocated[0], allocated[1])
    assert np.isclose(allocated.sum(), 20.0)


def test_policies_return_zero_for_empty_slots():
    env = make_env_with_vehicles([_vehicle(0), None], max_kw=22.0, budget_kw=30.0)
    for policy in (fcfs_policy, edf_policy, equal_share_policy):
        action = policy(env, obs=None)
        assert action[1] == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/baselines/test_policies.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.baselines.policies'`

- [ ] **Step 3: Implement the baseline policies**

```python
# src/ev_charging/baselines/policies.py
from __future__ import annotations

from typing import Callable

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

    return np.divide(
        requested_kw, max_kw, out=np.zeros_like(requested_kw), where=max_kw > 0
    )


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

    return np.divide(
        requested_kw, max_kw, out=np.zeros_like(requested_kw), where=max_kw > 0
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/baselines/test_policies.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Lint and commit**

Run: `uv run ruff check src/ev_charging/baselines/policies.py`
Expected: no errors.

```bash
git add src/ev_charging/baselines/policies.py tests/baselines/test_policies.py
git commit -m "feat: add FCFS, equal-share and EDF baseline policies"
```

---

### Task 6: Episode runner + metrics

**Files:**
- Create: `src/ev_charging/viz/metrics.py`
- Test: `tests/viz/test_metrics.py`
- Create: `tests/viz/__init__.py`

**Interfaces:**
- Consumes: `ChargingEnv` (env/charging_env.py); any `policy_fn(env, obs) -> np.ndarray`
  (baselines/policies.py or an RL model wrapper).
- Produces:
  - `EpisodeMetrics(total_reward: float, mean_deficit: float, deficit_variance: float,
    mean_utilization: float, n_departed: int, n_missed_arrivals: int)` — dataclass.
  - `run_episode(env, policy_fn, seed: int, collect_trace: bool = False) ->
    tuple[EpisodeMetrics, list[dict]]` — the trace list is empty when `collect_trace` is
    `False`; when `True` each entry is
    `{"step": int, "charge_point": int, "vehicle_id": int, "soc": float}`.

- [ ] **Step 1: Create `tests/viz/__init__.py`**

Create empty file `tests/viz/__init__.py`.

- [ ] **Step 2: Write failing tests**

```python
# tests/viz/test_metrics.py
from ev_charging.baselines.policies import fcfs_policy
from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station
from ev_charging.simulation.simulator import Simulator
from ev_charging.viz.metrics import EpisodeMetrics, run_episode


def make_env():
    station = Station(
        charge_points=[ChargePoint(id=i, max_power_kw=22.0) for i in range(5)],
        total_power_budget_kw=50.0,
    )
    simulator = Simulator(
        station=station, arrival_config=ArrivalConfig(arrival_rate_per_step=0.6)
    )
    return ChargingEnv(simulator=simulator)


def test_run_episode_returns_metrics_and_empty_trace_by_default():
    env = make_env()
    metrics, trace = run_episode(env, fcfs_policy, seed=0)
    assert isinstance(metrics, EpisodeMetrics)
    assert trace == []
    assert metrics.n_departed >= 0
    assert 0.0 <= metrics.mean_utilization <= 1.0 + 1e-6


def test_run_episode_collects_trace_when_requested():
    env = make_env()
    metrics, trace = run_episode(env, fcfs_policy, seed=0, collect_trace=True)
    assert len(trace) > 0
    for record in trace:
        assert set(record.keys()) == {"step", "charge_point", "vehicle_id", "soc"}


def test_run_episode_is_deterministic_given_same_seed():
    env_a = make_env()
    env_b = make_env()
    metrics_a, _ = run_episode(env_a, fcfs_policy, seed=7)
    metrics_b, _ = run_episode(env_b, fcfs_policy, seed=7)
    assert metrics_a == metrics_b
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/viz/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.viz.metrics'`

- [ ] **Step 4: Implement the episode runner and metrics**

```python
# src/ev_charging/viz/metrics.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/viz/test_metrics.py -v`
Expected: PASS (3 passed)

- [ ] **Step 6: Lint and commit**

Run: `uv run ruff check src/ev_charging/viz/metrics.py`
Expected: no errors.

```bash
git add src/ev_charging/viz/metrics.py tests/viz/__init__.py tests/viz/test_metrics.py
git commit -m "feat: add episode runner and comparison metrics"
```

---

### Task 7: PPO training script

**Files:**
- Create: `src/ev_charging/agent/train_ppo.py`
- Test: `tests/agent/test_train_ppo.py`
- Create: `tests/agent/__init__.py`

**Interfaces:**
- Consumes: `ChargingEnv`, `Simulator`, `Station`, `ChargePoint`, `ArrivalConfig` (already
  built modules).
- Produces:
  - `make_default_env(seed: int | None = None) -> ChargingEnv` — builds the default 15
    charge point / 100 kW station used across baselines, training and the dashboard.
  - `train(total_timesteps: int = 200_000, seed: int = 0) -> PPO` — trains and returns an
    SB3 `PPO` model; does not save to disk (the CLI entry point does that).

- [ ] **Step 1: Create `tests/agent/__init__.py`**

Create empty file `tests/agent/__init__.py`.

- [ ] **Step 2: Write failing test**

Training a full PPO model is too slow for a unit test, so the test only exercises the env
factory and a tiny training run (a handful of timesteps) to catch wiring errors, not to
validate learning.

```python
# tests/agent/test_train_ppo.py
from ev_charging.agent.train_ppo import make_default_env, train
from ev_charging.env.charging_env import ChargingEnv


def test_make_default_env_returns_valid_charging_env():
    env = make_default_env(seed=0)
    assert isinstance(env, ChargingEnv)
    assert env.simulator.station.n_charge_points == 15
    assert env.simulator.station.total_power_budget_kw == 100.0


def test_train_runs_for_a_few_timesteps_without_error():
    model = train(total_timesteps=64, seed=0)
    assert model is not None
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/agent/test_train_ppo.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.agent.train_ppo'`

- [ ] **Step 4: Implement the training script**

```python
# src/ev_charging/agent/train_ppo.py
from __future__ import annotations

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station
from ev_charging.simulation.simulator import Simulator

DEFAULT_N_CHARGE_POINTS = 15
DEFAULT_MAX_POWER_KW = 22.0
DEFAULT_TOTAL_BUDGET_KW = 100.0
DEFAULT_EPISODE_STEPS = 96


def make_default_env(seed: int | None = None) -> ChargingEnv:
    charge_points = [
        ChargePoint(id=i, max_power_kw=DEFAULT_MAX_POWER_KW)
        for i in range(DEFAULT_N_CHARGE_POINTS)
    ]
    station = Station(
        charge_points=charge_points, total_power_budget_kw=DEFAULT_TOTAL_BUDGET_KW
    )
    simulator = Simulator(
        station=station,
        arrival_config=ArrivalConfig(),
        episode_steps=DEFAULT_EPISODE_STEPS,
        seed=seed,
    )
    return ChargingEnv(simulator=simulator)


def train(total_timesteps: int = 200_000, seed: int = 0) -> PPO:
    env = make_default_env(seed=seed)
    check_env(env, warn=True)
    model = PPO("MlpPolicy", env, verbose=0, seed=seed)
    model.learn(total_timesteps=total_timesteps)
    return model


if __name__ == "__main__":
    trained_model = train()
    trained_model.save("ppo_ev_charging")
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/agent/test_train_ppo.py -v`
Expected: PASS (2 passed)

- [ ] **Step 6: Lint and commit**

Run: `uv run ruff check src/ev_charging/agent/train_ppo.py`
Expected: no errors.

```bash
git add src/ev_charging/agent/train_ppo.py tests/agent/__init__.py tests/agent/test_train_ppo.py
git commit -m "feat: add PPO training script with default station config"
```

- [ ] **Step 7: Run the real training job (not part of the automated test suite)**

Run: `uv run python -m ev_charging.agent.train_ppo`
Expected: training logs print for 200,000 timesteps, then `ppo_ev_charging.zip` is written
to the project root. This can take several minutes; it is a one-time manual run to produce
the model artifact consumed by Task 9's dashboard.

---

### Task 8: Matplotlib comparison script

**Files:**
- Create: `src/ev_charging/viz/plots.py`
- Create: `src/ev_charging/viz/compare_strategies.py`
- Test: `tests/viz/test_plots.py`

**Interfaces:**
- Consumes: `EpisodeMetrics`, `run_episode` (viz/metrics.py); `fcfs_policy`,
  `equal_share_policy`, `edf_policy` (baselines/policies.py); `make_default_env`
  (agent/train_ppo.py).
- Produces:
  - `plot_soc_traces(trace: list[dict], title: str, ax: plt.Axes | None = None) -> plt.Axes`
  - `plot_strategy_comparison(metrics_by_strategy: dict[str, EpisodeMetrics]) -> plt.Figure`
  - `src/ev_charging/viz/compare_strategies.py` — CLI script producing
    `comparison.png` in the project root when run directly.

- [ ] **Step 1: Write failing tests**

```python
# tests/viz/test_plots.py
import matplotlib

matplotlib.use("Agg")

from ev_charging.viz.metrics import EpisodeMetrics
from ev_charging.viz.plots import plot_soc_traces, plot_strategy_comparison


def test_plot_soc_traces_returns_axes_with_one_line_per_vehicle():
    trace = [
        {"step": 0, "charge_point": 0, "vehicle_id": 1, "soc": 0.2},
        {"step": 1, "charge_point": 0, "vehicle_id": 1, "soc": 0.3},
        {"step": 0, "charge_point": 1, "vehicle_id": 2, "soc": 0.5},
    ]
    ax = plot_soc_traces(trace, title="test")
    assert len(ax.lines) == 2


def test_plot_strategy_comparison_returns_figure_with_three_axes():
    metrics_by_strategy = {
        "FCFS": EpisodeMetrics(0.0, 0.1, 0.01, 0.5, 10, 0),
        "EDF": EpisodeMetrics(0.0, 0.05, 0.005, 0.6, 10, 0),
    }
    fig = plot_strategy_comparison(metrics_by_strategy)
    assert len(fig.axes) == 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/viz/test_plots.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ev_charging.viz.plots'`

- [ ] **Step 3: Implement the plotting functions**

```python
# src/ev_charging/viz/plots.py
from __future__ import annotations

import matplotlib.pyplot as plt

from ev_charging.viz.metrics import EpisodeMetrics


def plot_soc_traces(
    trace: list[dict], title: str, ax: plt.Axes | None = None
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots()
    by_vehicle: dict[int, list[tuple[int, float]]] = {}
    for record in trace:
        by_vehicle.setdefault(record["vehicle_id"], []).append(
            (record["step"], record["soc"])
        )
    for vehicle_id, points in by_vehicle.items():
        points.sort()
        steps = [p[0] for p in points]
        socs = [p[1] for p in points]
        ax.plot(steps, socs, label=f"VE {vehicle_id}")
    ax.set_xlabel("Pas de temps (15 min)")
    ax.set_ylabel("SoC")
    ax.set_title(title)
    return ax


def plot_strategy_comparison(
    metrics_by_strategy: dict[str, EpisodeMetrics],
) -> plt.Figure:
    strategies = list(metrics_by_strategy.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(strategies, [m.mean_deficit for m in metrics_by_strategy.values()])
    axes[0].set_title("Déficit SoC moyen au départ")
    axes[1].bar(strategies, [m.deficit_variance for m in metrics_by_strategy.values()])
    axes[1].set_title("Variance du déficit (équité)")
    axes[2].bar(strategies, [m.mean_utilization for m in metrics_by_strategy.values()])
    axes[2].set_title("Taux d'utilisation de la puissance")
    fig.tight_layout()
    return fig
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/viz/test_plots.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Implement the comparison CLI script**

```python
# src/ev_charging/viz/compare_strategies.py
from __future__ import annotations

from stable_baselines3 import PPO

from ev_charging.agent.train_ppo import make_default_env
from ev_charging.baselines.policies import edf_policy, equal_share_policy, fcfs_policy
from ev_charging.viz.metrics import run_episode
from ev_charging.viz.plots import plot_strategy_comparison

SEED = 123
STRATEGIES = {
    "FCFS": fcfs_policy,
    "Répartition égale": equal_share_policy,
    "EDF": edf_policy,
}


def ppo_policy_factory(model: PPO):
    def policy(env, obs):
        action, _ = model.predict(obs, deterministic=True)
        return action

    return policy


def main() -> None:
    metrics_by_strategy = {}
    for name, policy_fn in STRATEGIES.items():
        env = make_default_env(seed=SEED)
        metrics, _ = run_episode(env, policy_fn, seed=SEED)
        metrics_by_strategy[name] = metrics

    try:
        model = PPO.load("ppo_ev_charging")
        env = make_default_env(seed=SEED)
        metrics, _ = run_episode(env, ppo_policy_factory(model), seed=SEED)
        metrics_by_strategy["PPO"] = metrics
    except FileNotFoundError:
        print("ppo_ev_charging.zip not found — skipping PPO in the comparison.")

    fig = plot_strategy_comparison(metrics_by_strategy)
    fig.savefig("comparison.png")
    print("Saved comparison.png")
    for name, m in metrics_by_strategy.items():
        print(name, m)


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Lint and commit**

Run: `uv run ruff check src/ev_charging/viz/`
Expected: no errors.

```bash
git add src/ev_charging/viz/plots.py src/ev_charging/viz/compare_strategies.py \
        tests/viz/test_plots.py
git commit -m "feat: add matplotlib comparison plots and CLI script"
```

- [ ] **Step 7: Run the comparison script manually to confirm end-to-end wiring**

Run: `uv run python -m ev_charging.viz.compare_strategies`
Expected: prints metrics for FCFS/Répartition égale/EDF (and PPO if
`ppo_ev_charging.zip` exists from Task 7 Step 7), writes `comparison.png` to the project
root.

---

### Task 9: Streamlit dashboard

**Files:**
- Create: `src/ev_charging/viz/dashboard.py`

**Interfaces:**
- Consumes: `make_default_env` (agent/train_ppo.py); `fcfs_policy`, `equal_share_policy`,
  `edf_policy` (baselines/policies.py); `run_episode` (viz/metrics.py); `plot_soc_traces`
  (viz/plots.py); `ppo_policy_factory` (viz/compare_strategies.py).
- Produces: a runnable Streamlit app with no importable functions consumed elsewhere (this
  is the final, top-level UI layer).

This task has no automated test — Streamlit apps are verified by manual inspection, which
is the last step below. Everything it calls (`run_episode`, `plot_soc_traces`, the
baseline policies, `make_default_env`) is already covered by Tasks 5, 6 and 8's tests.

- [ ] **Step 1: Implement the dashboard**

```python
# src/ev_charging/viz/dashboard.py
from __future__ import annotations

import streamlit as st
from stable_baselines3 import PPO

from ev_charging.agent.train_ppo import make_default_env
from ev_charging.baselines.policies import edf_policy, equal_share_policy, fcfs_policy
from ev_charging.viz.compare_strategies import ppo_policy_factory
from ev_charging.viz.metrics import run_episode
from ev_charging.viz.plots import plot_soc_traces

BASELINE_STRATEGIES = {
    "FCFS": fcfs_policy,
    "Répartition égale": equal_share_policy,
    "EDF": edf_policy,
}


def main() -> None:
    st.title("Station de recharge VE — comparaison de stratégies")

    strategy_names = list(BASELINE_STRATEGIES.keys())
    model = None
    try:
        model = PPO.load("ppo_ev_charging")
        strategy_names.append("PPO")
    except FileNotFoundError:
        st.info("ppo_ev_charging.zip introuvable — seules les baselines sont disponibles.")

    strategy = st.selectbox("Stratégie", strategy_names)
    seed = st.number_input("Seed de l'épisode", value=0, step=1)

    if st.button("Rejouer l'épisode"):
        env = make_default_env(seed=int(seed))
        policy_fn = (
            ppo_policy_factory(model) if strategy == "PPO" else BASELINE_STRATEGIES[strategy]
        )
        metrics, trace = run_episode(env, policy_fn, seed=int(seed), collect_trace=True)

        st.subheader("Métriques de l'épisode")
        st.json(metrics.__dict__)

        st.subheader("SoC par véhicule dans le temps")
        ax = plot_soc_traces(trace, title=f"SoC par VE — {strategy}")
        st.pyplot(ax.figure)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Lint**

Run: `uv run ruff check src/ev_charging/viz/dashboard.py`
Expected: no errors.

- [ ] **Step 3: Launch the dashboard manually and verify it works**

Run: `uv run streamlit run src/ev_charging/viz/dashboard.py`
Expected: browser opens to the dashboard. Select "FCFS", set a seed, click "Rejouer
l'épisode", confirm the metrics JSON and the SoC-over-time chart render without errors.
Repeat for "Répartition égale" and "EDF"; if `ppo_ev_charging.zip` exists, repeat for
"PPO" too. Stop the server (Ctrl+C) once confirmed.

- [ ] **Step 4: Commit**

```bash
git add src/ev_charging/viz/dashboard.py
git commit -m "feat: add Streamlit dashboard to replay episodes per strategy"
```

---

### Task 10: README

**Files:**
- Create: `README.md`

**Interfaces:**
- None — documentation only.

- [ ] **Step 1: Write the README**

```markdown
# Simulation de station de recharge VE + agent RL

Simulation d'une station de recharge de véhicules électriques à puissance totale limitée,
environnement Gymnasium, baselines (FCFS, répartition égale, Earliest Deadline First) et
agent PPO (stable-baselines3), avec visualisation matplotlib et dashboard Streamlit.

## Architecture

- `src/ev_charging/simulation/` — cœur physique pur (aucune dépendance Gymnasium/SB3) :
  modèle de bornes/véhicules, arrivées Poisson, allocation de puissance sous contraintes.
- `src/ev_charging/env/` — wrapper Gymnasium (`ChargingEnv`) autour de la simulation.
- `src/ev_charging/baselines/` — politiques FCFS, répartition égale, EDF.
- `src/ev_charging/agent/` — entraînement PPO.
- `src/ev_charging/viz/` — métriques, graphiques matplotlib, dashboard Streamlit.

## Installation

\`\`\`bash
uv sync
\`\`\`

## Tests

\`\`\`bash
uv run pytest
uv run ruff check src/
\`\`\`

## Entraîner l'agent PPO

\`\`\`bash
uv run python -m ev_charging.agent.train_ppo
\`\`\`

## Comparer les stratégies

\`\`\`bash
uv run python -m ev_charging.viz.compare_strategies
\`\`\`

## Dashboard interactif

\`\`\`bash
uv run streamlit run src/ev_charging/viz/dashboard.py
\`\`\`

## Périmètre v1 — pistes d'amélioration

- Prix de l'électricité variable / arbitrage économique.
- V2G, dégradation batterie, contraintes réseau au-delà du budget total de la station.
- Rejeu de données réelles (dataset public) plutôt que des arrivées synthétiques.
- Épisodes multi-jours.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add project README"
```
