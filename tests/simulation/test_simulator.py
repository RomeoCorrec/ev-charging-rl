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
    sim = make_simulator(arrival_rate=20.0, n_charge_points=1, seed=42)
    sim.reset(seed=42)
    occupied = sum(1 for v in sim.assignments if v is not None)
    assert occupied == 1  # Single slot filled by arrivals during reset
    result = sim.step(requested_kw=np.array([0.0]))
    assert result.missed_arrivals > 0  # New arrivals exceed available slots and are missed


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
