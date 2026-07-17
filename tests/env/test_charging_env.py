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


def test_info_includes_per_charge_point_allocated_power():
    env = make_env(n_charge_points=5, max_kw=22.0, budget_kw=50.0)
    env.reset(seed=1)
    action = np.ones(5, dtype=np.float32)
    _, _, _, _, info = env.step(action)
    assert "allocated_kw" in info
    assert len(info["allocated_kw"]) == 5
    assert isinstance(info["allocated_kw"], list)
    assert all(isinstance(v, float) for v in info["allocated_kw"])
    assert sum(info["allocated_kw"]) <= 50.0 + 1e-6
