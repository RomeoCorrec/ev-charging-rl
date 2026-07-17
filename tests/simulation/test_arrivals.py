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


def test_departure_step_strictly_greater_with_zero_stay_steps():
    rng = np.random.default_rng(42)
    process = ArrivalProcess(
        ArrivalConfig(arrival_rate_per_step=5.0, stay_steps_range=(0, 0)), rng
    )
    vehicles = process.sample_arrivals(current_step=10, episode_steps=96)
    assert len(vehicles) > 0
    for v in vehicles:
        assert v.departure_step > v.arrival_step
