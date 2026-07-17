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
    assert np.isclose(allocated.sum(), 30.0)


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
