import numpy as np

from ev_charging.baselines.policies import fcfs_policy
from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station, Vehicle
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


class _FakeSimulator:
    """Minimal stand-in that, unlike the real Simulator, leaves a vehicle in a
    slot on the terminal step (mirrors envs that don't force-clear on done)."""

    def __init__(self):
        self.current_step = 0
        self.assignments = [
            Vehicle(
                id=0,
                arrival_step=0,
                departure_step=2,
                soc_initial=0.2,
                soc_target=0.8,
                battery_capacity_kwh=60.0,
            )
        ]

    def reset(self, seed=None):
        self.current_step = 0


class _FakeEnv:
    def __init__(self):
        self.simulator = _FakeSimulator()

    def reset(self, *, seed=None):
        self.simulator.reset(seed=seed)
        return np.zeros(1), {}

    def step(self, action):
        self.simulator.current_step += 1
        vehicle = self.simulator.assignments[0]
        vehicle.soc_current = min(1.0, vehicle.soc_current + 0.1)
        done = self.simulator.current_step >= 2
        info = {"utilization": 0.5, "deficits": [], "missed_arrivals": 0}
        return np.zeros(1), 0.0, done, False, info


def _fake_policy(env, obs):
    return np.zeros(1)


def test_run_episode_trace_includes_final_step():
    env = _FakeEnv()
    _, trace = run_episode(env, _fake_policy, seed=0, collect_trace=True)
    assert len(trace) > 0
    last_step = max(record["step"] for record in trace)
    assert last_step == env.simulator.current_step


def test_run_episode_is_deterministic_given_same_seed():
    env_a = make_env()
    env_b = make_env()
    metrics_a, _ = run_episode(env_a, fcfs_policy, seed=7)
    metrics_b, _ = run_episode(env_b, fcfs_policy, seed=7)
    assert metrics_a == metrics_b
