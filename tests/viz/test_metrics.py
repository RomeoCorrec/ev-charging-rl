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
