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
    assert action[1] > -1.0
    assert action[0] == -1.0


def test_edf_prioritizes_earliest_departure_when_budget_is_tight():
    env = make_env_with_vehicles(
        [_vehicle(0, departure_step=80), _vehicle(1, departure_step=10)],
        max_kw=22.0,
        budget_kw=22.0,
    )
    action = edf_policy(env, obs=None)
    assert action[1] > -1.0
    assert action[0] == -1.0


def test_equal_share_splits_budget_evenly():
    env = make_env_with_vehicles([_vehicle(0), _vehicle(1)], max_kw=22.0, budget_kw=20.0)
    action = equal_share_policy(env, obs=None)
    max_kw = np.array([22.0, 22.0])
    fraction = (action + 1.0) / 2.0
    allocated = fraction * max_kw
    assert np.isclose(allocated[0], allocated[1])
    assert np.isclose(allocated.sum(), 20.0)


def test_policies_return_zero_for_empty_slots():
    env = make_env_with_vehicles([_vehicle(0), None], max_kw=22.0, budget_kw=30.0)
    for policy in (fcfs_policy, edf_policy, equal_share_policy):
        action = policy(env, obs=None)
        assert action[1] == -1.0
