from ev_charging.baselines.policies import fcfs_policy
from ev_charging.env.charging_env import ChargingEnv
from ev_charging.simulation.arrivals import ArrivalConfig
from ev_charging.simulation.models import ChargePoint, Station
from ev_charging.simulation.simulator import Simulator
from ev_charging.viz.playback import build_playback_data


def make_env(arrival_rate=0.6, n_charge_points=5, max_kw=22.0, budget_kw=50.0, episode_steps=96):
    station = Station(
        charge_points=[ChargePoint(id=i, max_power_kw=max_kw) for i in range(n_charge_points)],
        total_power_budget_kw=budget_kw,
    )
    simulator = Simulator(
        station=station,
        arrival_config=ArrivalConfig(arrival_rate_per_step=arrival_rate),
        episode_steps=episode_steps,
    )
    return ChargingEnv(simulator=simulator)


def test_build_playback_data_has_one_frame_per_step_and_full_grid():
    env = make_env(n_charge_points=5, episode_steps=96)
    frames = build_playback_data(env, fcfs_policy, seed=0)
    assert len(frames) == 96
    for frame in frames:
        assert len(frame["charge_points"]) == 5
        assert frame["budget_kw"] == 50.0
        assert 0.0 <= frame["hour_fraction"] <= 1.0


def test_charge_point_fields_are_none_together_or_populated_together():
    env = make_env(n_charge_points=5)
    frames = build_playback_data(env, fcfs_policy, seed=0)
    for frame in frames:
        for cp in frame["charge_points"]:
            none_flags = [cp["vehicle_id"] is None, cp["soc"] is None, cp["soc_target"] is None]
            assert all(none_flags) or not any(none_flags)
            if cp["vehicle_id"] is None:
                assert cp["power_kw"] == 0.0


def test_soc_is_monotonic_while_the_same_vehicle_occupies_a_slot():
    env = make_env(n_charge_points=5)
    frames = build_playback_data(env, fcfs_policy, seed=0)
    for i in range(5):
        prev_vehicle_id = None
        prev_soc = None
        for frame in frames:
            cp = frame["charge_points"][i]
            if cp["vehicle_id"] is not None and cp["vehicle_id"] == prev_vehicle_id:
                assert cp["soc"] >= prev_soc - 1e-9
            prev_vehicle_id = cp["vehicle_id"]
            prev_soc = cp["soc"]


def test_at_least_one_vehicle_appears_across_the_episode():
    env = make_env(n_charge_points=5, arrival_rate=0.6)
    frames = build_playback_data(env, fcfs_policy, seed=0)
    all_ids = {
        cp["vehicle_id"]
        for frame in frames
        for cp in frame["charge_points"]
        if cp["vehicle_id"] is not None
    }
    assert len(all_ids) > 0
